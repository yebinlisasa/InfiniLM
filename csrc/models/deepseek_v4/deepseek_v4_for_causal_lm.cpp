#include "deepseek_v4_for_causal_lm.hpp"
#include "deepseek_v4_cache.hpp"

#include "../../layers/quantization/none_quantization.hpp"
#include "../../models/models_registry.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../engine/distributed/communication_group.hpp"

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <string>
#include <unistd.h>
#include <pthread.h>
#include <vector>

namespace {
bool v4_fused_w13_enabled() {
    const char *disabled = std::getenv("INFINILM_DISABLE_FUSED_W13");
    return !(disabled && disabled[0] == '1' && disabled[1] == '\0');
}

infinilm::runtime::Tensor v4_cat_alloc(infinilm::runtime::Runtime &runtime,
                                          const std::vector<infinilm::runtime::Tensor> &inputs,
                                          size_t axis, const infinilm::runtime::Shape &shape) {
    auto output = infinilm::runtime::Tensor::empty(runtime, shape, inputs.front()->dtype());
    if (output->numel()) {
        infinilm::execution::submit<infini::ops::Cat>(
            runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()),
            inputs, static_cast<int64_t>(axis), output);
    }
    return output;
}

infinilm::runtime::Tensor v4_broadcast_materialized(infinilm::runtime::Runtime &runtime,
                                                    const infinilm::runtime::Tensor &input,
                                                    const std::vector<int64_t> &shape) {
    infinilm::runtime::Shape unsigned_shape;
    unsigned_shape.reserve(shape.size());
    for (auto dim : shape) {
        if (dim < 0) throw std::invalid_argument("V4 broadcast shape must be nonnegative");
        unsigned_shape.push_back(static_cast<size_t>(dim));
    }
    auto output = infinilm::runtime::Tensor::empty(runtime, unsigned_shape, input->dtype());
    if (output->numel()) {
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), input, false, output);
    }
    return output;
}
// ---- INFINILM_DIAG_HCSHAPE: validate HC operands against every contract the
// vendor HcPre/HcPost kernels rely on (contiguity, dtype, address alignment,
// declared extents vs the tensors the kernel actually indexes).
inline void hc_diag_validate(const char *tag, const infinilm::runtime::Tensor &t,
                             size_t want_ndim, size_t want_n0, size_t want_n1,
                             size_t want_n2, size_t want_n3, size_t elem_bytes) {
    bool bad = !t || t->ndim() != want_ndim;
    size_t got[4] = {0, 0, 0, 0};
    if (!bad) {
        for (size_t i = 0; i < t->ndim(); ++i) got[i] = t->size(i);
        if (want_n0 && got[0] != want_n0) bad = true;
        if (want_n1 && got[1] != want_n1) bad = true;
        if (want_n2 && got[2] != want_n2) bad = true;
        if (want_n3 && got[3] != want_n3) bad = true;
    }
    uintptr_t addr = !bad ? reinterpret_cast<uintptr_t>(t->data()) : 0;
    if (!bad && (addr % 32u) != 0) bad = true;
    size_t numel = !bad ? t->numel() : 0;
    std::fprintf(stderr, "HCSHAPE %s %s ndim=%zu shape=[%zu,%zu,%zu,%zu] addr=0x%llx numel=%zu%s\n",
                 tag, bad ? "BAD" : "OK", t ? t->ndim() : 0, got[0], got[1], got[2], got[3],
                 (unsigned long long)addr, numel,
                 (!bad && t->numel() != 0 && (t->stride(t->ndim() - 1) != 1)) ? " NONCONTIG" : "");
    std::fflush(stderr);
}
} // namespace

// Stage tracing for the MTP draft forward: every probe writes a marker plus the
// current tensor shape straight to file descriptor 2, so the last marker before
// a crash pinpoints the stage that faulted.
#define INFINILM_MTP_STAGE(tag, t)                                             \
  do {                                                                         \
    if (std::getenv("INFINILM_DIAG_MTPSTAGE") != nullptr) {                     \
      std::string _s;                                                          \
      try {                                                                    \
        if (t) {                                                               \
          _s = " shape=[";                                                     \
          for (size_t _i = 0; _i < (t)->ndim(); ++_i) {                         \
            _s += std::to_string((t)->size(_i));                               \
            if (_i + 1 < (t)->ndim()) _s += ",";                               \
          }                                                                    \
          _s += "]";                                                           \
        } else {                                                               \
          _s = " <null>";                                                      \
        }                                                                      \
      } catch (...) { _s = " <shape-threw>"; }                                  \
      const std::string _line = "[MTPSTAGE][tid=" +                            \
          std::to_string(static_cast<long long>(::pthread_self())) + "] " +    \
          std::string(tag) + _s + "\n";                                       \
      const auto _w = ::write(2, _line.data(), _line.size());                  \
      (void)_w;                                                                \
    }                                                                          \
  } while (0)

#define INFINILM_MTP_STAGE_NT(tag)                                             \
  do {                                                                         \
    if (std::getenv("INFINILM_DIAG_MTPSTAGE") != nullptr) {                     \
      const std::string _l = "[MTPSTAGE] " + std::string(tag) + "\n";          \
      const auto _w = ::write(2, _l.data(), _l.size());                        \
      (void)_w;                                                                \
    }                                                                          \
  } while (0)

#include "../../layers/mlp/fused_activation.hpp"
#include <infini/ops.h>
#include "../../global_state/forward_context.hpp"
#include "runtime/runtime.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../layers/rotary_embedding/rotary_embedding_factory.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace infinilm::models::deepseek_v4 {

namespace {
// Depth of the decoder-layer loop; set by DeepseekV4Model before dispatch so
// the per-stage probes can report which layer they are in.
thread_local std::size_t lstage_layer = 0;
inline std::size_t lstage_current_layer() { return lstage_layer; }

// Async H2D copies must not read host memory that has already been freed.
// These call sites fill a small int32 table on the stack; the copy is only
// enqueued, so the buffer has to outlive the function. Each slot is reused on
// the same submission thread, and the fill plus the copy are both ordered on
// that thread's stream, so recycling a slot after the previous copy was
// enqueued is safe.
std::vector<std::int32_t> &async_i32_staging(std::size_t slot, std::size_t n) {
    thread_local std::array<std::vector<std::int32_t>, 8> staging{};
    auto &buf = staging.at(slot);
    buf.assign(n, 0);
    return buf;
}
} // namespace
namespace {
using NoneQuant = infinilm::quantization::NoneQuantization;

float v4_bfloat16_to_float(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}


void v4_debug_stats(infinilm::runtime::Runtime &runtime,
                    const infinilm::runtime::Tensor &tensor,
                    const std::string &label) {
    if (std::getenv("INFINILM_V4_DEBUG_STATS") == nullptr ||
        runtime.device().index() != 0 || !tensor) {
        return;
    }
    auto host = tensor->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    const size_t count = host->numel();
    double sum = 0.0;
    double square_sum = 0.0;
    double max_abs = 0.0;
    std::array<float, 8> first{};
    std::array<float, 8> last_token_first{};
    const size_t hidden = host->shape().back();
    const size_t streams = host->ndim() >= 2 && host->size(host->ndim() - 2) == 4 ? 4 : 1;
    const size_t last_token_offset = count >= streams * hidden
        ? count - streams * hidden : 0;
    const auto accumulate = [&](size_t index, float value) {
        sum += value;
        square_sum += static_cast<double>(value) * value;
        max_abs = std::max(max_abs, std::abs(static_cast<double>(value)));
        if (index < first.size()) first[index] = value;
        if (index >= last_token_offset &&
            index < last_token_offset + last_token_first.size()) {
            last_token_first[index - last_token_offset] = value;
        }
    };
    if (host->dtype() == infinilm::runtime::DataType::kBFloat16) {
        const auto *data = reinterpret_cast<const uint16_t *>(host->data());
        for (size_t i = 0; i < count; ++i) accumulate(i, v4_bfloat16_to_float(data[i]));
    } else if (host->dtype() == infinilm::runtime::DataType::kFloat32) {
        const auto *data = reinterpret_cast<const float *>(host->data());
        for (size_t i = 0; i < count; ++i) accumulate(i, data[i]);
    } else {
        std::cout << "V4STAT " << label << " unsupported_dtype="
                  << static_cast<int>(host->dtype()) << std::endl;
        return;
    }
    std::cout << std::setprecision(10) << "V4STAT " << label
              << " count=" << count << " sum=" << sum
              << " rms=" << std::sqrt(square_sum / std::max<size_t>(count, 1))
              << " maxabs=" << max_abs << " first=";
    for (size_t i = 0; i < first.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << first[i];
    }
    std::cout << " last_token_first=";
    for (size_t i = 0; i < last_token_first.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << last_token_first[i];
    }
    std::cout << std::endl;
}

void v4_debug_indices(infinilm::runtime::Runtime &runtime,
                      const infinilm::runtime::Tensor &tensor,
                      const std::string &label) {
    if (std::getenv("INFINILM_V4_DEBUG_STATS") == nullptr ||
        runtime.device().index() != 0 || !tensor) {
        return;
    }
    auto host = tensor->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    std::cout << "V4META " << label << " shape=";
    for (size_t i = 0; i < host->shape().size(); ++i) {
        if (i) std::cout << "x";
        std::cout << host->shape()[i];
    }
    std::cout << " values=";
    const size_t count = std::min<size_t>(host->numel(), 32);
    if (host->dtype() == infinilm::runtime::DataType::kInt32) {
        const auto *data = reinterpret_cast<const int32_t *>(host->data());
        for (size_t i = 0; i < count; ++i) {
            if (i) std::cout << ",";
            std::cout << data[i];
        }
    } else if (host->dtype() == infinilm::runtime::DataType::kInt64) {
        const auto *data = reinterpret_cast<const int64_t *>(host->data());
        for (size_t i = 0; i < count; ++i) {
            if (i) std::cout << ",";
            std::cout << data[i];
        }
    } else {
        std::cout << "unsupported_dtype=" << static_cast<int>(host->dtype());
    }
    std::cout << std::endl;
}

int64_t v4_debug_first_index(infinilm::runtime::Runtime &runtime,
                             const infinilm::runtime::Tensor &tensor) {
    auto host = tensor->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    if (host->numel() == 0) return -1;
    if (host->dtype() == infinilm::runtime::DataType::kInt32) {
        return reinterpret_cast<const int32_t *>(host->data())[0];
    }
    if (host->dtype() == infinilm::runtime::DataType::kInt64) {
        return reinterpret_cast<const int64_t *>(host->data())[0];
    }
    return -1;
}

void v4_debug_topk(infinilm::runtime::Runtime &runtime,
                   const infinilm::runtime::Tensor &logits,
                   const std::string &label) {
    if (std::getenv("INFINILM_V4_DEBUG_STATS") == nullptr ||
        runtime.device().index() != 0 || !logits || logits->numel() == 0) {
        return;
    }
    auto host = logits->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    const size_t width = host->shape().back();
    const size_t offset = host->numel() - width;
    std::array<std::pair<float, size_t>, 10> top;
    for (auto &item : top) item = {-std::numeric_limits<float>::infinity(), 0};
    for (size_t i = 0; i < width; ++i) {
        float value;
        if (host->dtype() == infinilm::runtime::DataType::kBFloat16) {
            value = v4_bfloat16_to_float(
                reinterpret_cast<const uint16_t *>(host->data())[offset + i]);
        } else if (host->dtype() == infinilm::runtime::DataType::kFloat32) {
            value = reinterpret_cast<const float *>(host->data())[offset + i];
        } else {
            return;
        }
        if (value <= top.back().first) continue;
        size_t position = top.size() - 1;
        while (position > 0 && value > top[position - 1].first) {
            top[position] = top[position - 1];
            --position;
        }
        top[position] = {value, i};
    }
    std::cout << "V4TOPK " << label << " ids=";
    for (size_t i = 0; i < top.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << top[i].second;
    }
    std::cout << " values=";
    for (size_t i = 0; i < top.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << top[i].first;
    }
    std::cout << std::endl;
}

std::shared_ptr<infinilm::quantization::BaseQuantization> dense_quant() {
    return std::make_shared<NoneQuant>(nullptr);
}

std::shared_ptr<infinilm::quantization::BaseQuantization> w8a8_quant(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    return config->get_quantization_method();
}

struct QliRowSchedule {
    int64_t cost{0};
    int64_t last_block_cost{0};
};

int64_t qli_block_cost(size_t query_rows, size_t key_rows) {
    const size_t aligned_key_rows = key_rows <= 1024
        ? (1536 + key_rows) / 2
        : (2560 + key_rows) / 2;
    return static_cast<int64_t>(query_rows * aligned_key_rows);
}

std::array<int32_t, 1024> make_qli_metadata_host(
    size_t query_length, size_t key_length, size_t requests = 1) {
    constexpr size_t kGroupSize = 64;
    constexpr size_t kQueryBlock = 256;
    constexpr size_t kKeyBlock = 2048;
    constexpr size_t kCompressRatio = 4;
    constexpr size_t kAicCoreCount = 20;  // Ascend 910C
    constexpr size_t kLiMetadataSize = 8;

    if (query_length == 0 || key_length == 0) {
        throw std::invalid_argument("DeepseekV4 QLI metadata requires nonzero lengths");
    }
    // Packed decode: one query token per request. The vendor metadata kernel
    // emits a single enabled core with bn2_end equal to the request count;
    // per-request key ranges come from the length tensors, not the schedule.
    if (query_length == requests) {
        std::array<int32_t, 1024> decode_metadata{};
        decode_metadata[0] = 1;
        decode_metadata[4] = static_cast<int32_t>(requests);
        return decode_metadata;
    }

    std::array<int32_t, 1024> metadata{};
    const size_t query_blocks =
        (query_length * kGroupSize + kQueryBlock - 1) / kQueryBlock;
    std::vector<QliRowSchedule> rows;
    rows.reserve(query_blocks);
    int64_t total_cost = 0;
    int64_t max_row_cost = 0;
    int64_t last_block_cost = 0;

    for (size_t row = 0; row < query_blocks; ++row) {
        const size_t query_tail = (query_length * kGroupSize) % kQueryBlock;
        const size_t query_width = row + 1 == query_blocks && query_tail != 0
            ? query_tail
            : kQueryBlock;
        const size_t first_query_token = row * kQueryBlock / kGroupSize;
        const size_t last_query_token =
            (std::min((row + 1) * kQueryBlock, query_length * kGroupSize) - 1)
            / kGroupSize;
        const int64_t causal_key_end = std::clamp<int64_t>(
            static_cast<int64_t>(last_query_token)
                + static_cast<int64_t>(key_length)
                - static_cast<int64_t>(query_length),
            0, static_cast<int64_t>(key_length - 1));
        (void)first_query_token;
        const size_t compressed_key_length =
            static_cast<size_t>(causal_key_end + 1) / kCompressRatio;
        const size_t key_blocks = compressed_key_length == 0
            ? 0
            : (compressed_key_length + kKeyBlock - 1) / kKeyBlock;
        const size_t key_tail = compressed_key_length % kKeyBlock;
        const size_t normal_blocks = key_blocks - (key_tail != 0 ? 1 : 0);
        const size_t query_rows = query_width / kGroupSize;
        const int64_t normal_cost = qli_block_cost(query_rows, kKeyBlock);
        const int64_t tail_cost = key_tail == 0
            ? 0
            : qli_block_cost(query_rows, key_tail);
        const int64_t row_cost =
            static_cast<int64_t>(normal_blocks) * normal_cost + tail_cost;
        const int64_t row_last_cost = key_blocks == 0
            ? 0
            : (key_tail == 0 ? normal_cost : tail_cost);
        rows.push_back({row_cost, row_last_cost});
        total_cost += row_cost;
        max_row_cost = std::max(max_row_cost, row_cost);
        if (key_blocks != 0) {
            last_block_cost = row_last_cost;
        }
    }

    // The vendor metadata kernel emits one enabled empty core for an all-empty
    // compressed causal range. QLI uses this to advance the single batch.
    if (total_cost == 0) {
        metadata[0] = 1;
        metadata[4] = 1;
        return metadata;
    }

    size_t row_cursor = 0;
    int64_t remaining_cost = total_cost;
    int32_t previous_batch_end = 0;
    int32_t previous_row_end = 0;
    for (size_t core = 0; core < kAicCoreCount && remaining_cost > 0; ++core) {
        const int64_t cost_limit = std::max(
            remaining_cost / static_cast<int64_t>(kAicCoreCount - core),
            max_row_cost);
        int64_t core_cost = 0;
        int64_t batch_remaining_cost = 0;
        for (size_t row = row_cursor; row < rows.size(); ++row) {
            batch_remaining_cost += rows[row].cost;
        }

        int32_t batch_end = 0;
        int32_t row_end = 0;
        if (cost_limit + last_block_cost / 2 >= batch_remaining_cost) {
            core_cost = batch_remaining_cost;
            row_cursor = rows.size();
            batch_end = 1;
        } else {
            while (row_cursor < rows.size()
                   && cost_limit + rows[row_cursor].last_block_cost / 2
                          >= core_cost + rows[row_cursor].cost) {
                core_cost += rows[row_cursor].cost;
                ++row_cursor;
            }
            if (row_cursor == rows.size()) {
                batch_end = 1;
            } else {
                row_end = static_cast<int32_t>(row_cursor);
            }
        }
        if (core_cost <= 0) {
            throw std::logic_error("DeepseekV4 QLI host scheduler made no progress");
        }
        remaining_cost -= core_cost;

        const size_t offset = core * kLiMetadataSize;
        metadata[offset] = 1;
        metadata[offset + 1] = previous_batch_end;
        metadata[offset + 2] = previous_row_end;
        metadata[offset + 4] = batch_end;
        metadata[offset + 5] = row_end;
        previous_batch_end = batch_end;
        previous_row_end = row_end;
    }
    if (remaining_cost != 0) {
        throw std::logic_error("DeepseekV4 QLI metadata exceeds Ascend 910C core capacity");
    }
    metadata[19 * kLiMetadataSize] = static_cast<int32_t>(requests);
    return metadata;
}

static std::mutex qli_h2d_mutex;

void refresh_qli_metadata(infinilm::runtime::Runtime &runtime,
                          infinilm::runtime::Tensor destination,
                          size_t query_length,
                          size_t key_length,
                          size_t requests = 1) {
    // The H2D below is asynchronous, so the host staging buffer must outlive the
    // enqueue. A per-thread slot is reused across calls instead of being freed at
    // return: each rank worker owns one submission thread, so consecutive
    // refreshes on that thread are ordered on the same stream and overwriting the
    // slot after the previous copy was enqueued is safe. Freeing a per-call
    // buffer here left the DMA reading a released block (use-after-free).
    thread_local std::array<int32_t, 1024> qli_host_staging{};
    qli_host_staging = make_qli_metadata_host(query_length, key_length, requests);
    auto host_storage = std::shared_ptr<std::array<int32_t, 1024>>(
        &qli_host_staging, [](std::array<int32_t, 1024> *) {});
    auto host_tensor = infinilm::runtime::Tensor::from_blob(
        host_storage->data(), {host_storage->size()},
        infinilm::runtime::DataType::kInt32,
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu},
        host_storage);
    // Enqueue without syncStream: concurrent syncStream calls on different
    // rank threads trigger ACL 507015. Stream ordering ensures the copy
    // completes before subsequent kernels read the metadata.
    runtime.memcpyH2D(
        destination->data(), host_tensor->data(),
        destination->nbytes(), /*async=*/true);
}

infinilm::runtime::Tensor make_qli_metadata(
    infinilm::runtime::Runtime &runtime,
    size_t query_length,
    size_t key_length,
    size_t requests = 1) {
    auto device_tensor = infinilm::runtime::Tensor::empty(
        runtime, {size_t{1024}}, infinilm::runtime::DataType::kInt32);
    refresh_qli_metadata(
        runtime, device_tensor, query_length, key_length, requests);
    return device_tensor;
}


void prepare_v4_qli_metadata_before_kernels(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    auto &metadata = forward_context.attn_metadata;
    if (!input.input_ids || !input.input_ids.value()
        || !metadata.input_offsets || !metadata.input_offsets.value()
        || !metadata.total_sequence_lengths
        || !metadata.total_sequence_lengths.value()) {
        return;
    }
    auto &runtime = forward_context.require_runtime();
    const size_t query_rows = input.input_ids.value()->numel();
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    if (query_rows == 0 || query_rows == requests) {
        return;  // Decode schedules were pre-uploaded with the cache.
    }

    auto offsets_cpu = metadata.input_offsets.value()->to(
        runtime, infinilm::runtime::Device{
                     infinilm::runtime::Device::Type::kCpu});
    const auto *offsets = reinterpret_cast<const int32_t *>(offsets_cpu->data());
    // H2D 是异步的，host 侧缓冲必须活到拷贝完成之后。原先用局部
    // shared_ptr，函数返回即析构，异步拷贝读到已释放内存
    // （use-after-free，随机 SIGSEGV）。这里改用 thread_local 静态
    // 缓冲，容量足够覆盖所有 batch，生命周期与线程一致。
    static thread_local std::vector<int64_t> qli_last_token_staging;
    if (qli_last_token_staging.size() < requests) {
        qli_last_token_staging.resize(requests);
    }
    for (size_t row = 0; row < requests; ++row) {
        qli_last_token_staging[row] =
            static_cast<int64_t>(offsets[row + 1] - 1);
    }
    auto indices_device = infinilm::runtime::Tensor::empty(
        runtime, {requests}, infinilm::runtime::DataType::kInt64);
    runtime.memcpyH2D(
        indices_device->data(), qli_last_token_staging.data(),
        requests * sizeof(int64_t), /*async=*/true);
    metadata.last_token_ids = std::move(indices_device);

    const size_t max_query = metadata.max_query_length != 0
        ? metadata.max_query_length
        : (query_rows + requests - 1) / requests;
    const size_t max_kv = metadata.max_sequence_length != 0
        ? metadata.max_sequence_length : max_query;
    auto &states = forward_context.deepseek_v4_qli_metadata;
    auto state = std::make_shared<
        infinilm::global_state::DeepseekV4QliMetadataState>();
    // Vendor metadata for a packed B x q prefill matches the single-sequence
    // q-row schedule, with its final batch field replaced by B.
    state->tensor = make_qli_metadata(
        runtime, max_query, max_kv, requests);
    state->query_length = query_rows;
    state->last_key_length = metadata.first_total_sequence_length.value_or(
        max_kv);
    state->pre_uploaded = true;
    states.insert_or_assign(query_rows, std::move(state));
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
rms_norm_dynamic_quant(infinilm::runtime::Runtime &runtime,
                       const infinilm::runtime::Tensor &input,
                       const infinilm::runtime::Tensor &gamma,
                       double epsilon) {
    if (!input || input->ndim() == 0 || !gamma ||
        gamma->shape() != infinilm::runtime::Shape{input->shape().back()}) {
        throw std::invalid_argument(
            "DeepSeek V4 fused RMSNorm quantization geometry is invalid");
    }
    size_t rows = 1;
    for (size_t dim = 0; dim + 1 < input->ndim(); ++dim) {
        rows *= input->shape()[dim];
    }
    const size_t columns = input->shape().back();
    auto flat = input->view({rows, columns});
    auto packed = infinilm::runtime::Tensor::empty(
        runtime, flat->shape(), infinilm::runtime::DataType::kInt8);
    auto packed2 = infinilm::runtime::Tensor::empty(
        runtime, {1}, infinilm::runtime::DataType::kInt8);
    auto scale = infinilm::runtime::Tensor::empty(
        runtime, {rows}, infinilm::runtime::DataType::kFloat32);
    auto scale2 = infinilm::runtime::Tensor::empty(
        runtime, {rows}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::RmsNormDynamicQuant>(
        runtime,
        infini::ops::RmsNormDynamicQuant::DefaultConfig(runtime.device().type()),
        packed, packed2, scale, scale2, flat, gamma, epsilon);
    return {packed, scale->view({rows, 1})};
}

// Sliding-window (band) mask left extent used by the vendor sparse attention
// ops. vLLM derives it as sliding_window - 1 (see vllm_ascend dsa_v41.py).
// DSV4-Flash declares sliding_window = 128, i.e. ori_win_left = 127.
constexpr int64_t kOriWinLeft = 128 - 1;

std::shared_ptr<infinilm::layers::RoPE> make_deepseek_v4_rope(
    infinilm::runtime::Runtime &runtime,
    const std::shared_ptr<infinilm::config::ModelConfig> &config,
    bool compressed) {
    const size_t head_dim = config->get<size_t>("head_dim");
    const size_t rotary_dim = config->get_or<size_t>("qk_rope_head_dim", 64);
    size_t max_pos = config->get_or<size_t>("max_position_embeddings", 4096);
    if (const char *override_value = std::getenv("INFINILM_V4_ROPE_CACHE_LEN")) {
        const auto requested = std::stoull(override_value);
        if (requested == 0 || requested > max_pos) {
            throw std::invalid_argument("INFINILM_V4_ROPE_CACHE_LEN is out of range");
        }
        max_pos = static_cast<size_t>(requested);
    }
    const double theta = compressed
        ? config->get_or<double>("compress_rope_theta", 160000.0)
        : config->get_or<double>("rope_theta", 10000.0);
    auto scaling = infinilm::layers::rotary_embedding::make_scaling_config(config);
    return std::make_shared<infinilm::layers::RoPE>(
        runtime, head_dim, rotary_dim, max_pos, theta,
        infinilm::layers::RoPE::Algo::GPT_J, config->get_dtype(),
        runtime.device(), std::move(scaling), std::nullopt, false, true);
}

void apply_v4_partial_rope(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const std::shared_ptr<infinilm::layers::RoPE> &rope,
    infinilm::global_state::ForwardContext &forward_context,
    size_t start_position,
    const infinilm::runtime::Tensor &positions,
    bool inverse) {
    if (!x || x->ndim() != 3 || !rope) {
        throw std::invalid_argument(
            "DeepseekV4 partial RoPE expects [tokens, heads, head_dim]");
    }
    const size_t tokens = x->size(0);
    const size_t head_dim = x->size(2);
    const size_t rotary_dim = rope->rotary_dim();
    if (rope->interleaved_cos_cache()->size(0) < tokens
        || rotary_dim > head_dim
        || start_position + tokens
               > rope->interleaved_cos_cache()->size(0)) {
        throw std::invalid_argument(
            "DeepseekV4 partial RoPE cache range is invalid");
    }
    // Graph replay cannot rebind the address of a cache narrow view, so route
    // RoPE tables through stable holders refreshed at the current position.
    auto &states = forward_context.deepseek_v4_rope;
    auto [state_it, inserted] = states.try_emplace(
        std::make_pair(reinterpret_cast<size_t>(rope.get()), tokens),
        std::make_shared<infinilm::global_state::DeepseekV4RopeState>());
    auto state = state_it->second;
    if (inserted || !state->cos || !state->sin || !state->inverse_sin) {
        state->cos = infinilm::runtime::Tensor::empty(
            runtime, {tokens, 1, 1, rotary_dim}, rope->dtype());
        state->sin = infinilm::runtime::Tensor::empty(
            runtime, state->cos->shape(), rope->dtype());
        state->inverse_sin = infinilm::runtime::Tensor::empty(
            runtime, state->cos->shape(), rope->dtype());
        state->refresh =
            [runtime_ptr = &runtime,
             rope,
             cos = state->cos,
             sin = state->sin,
             inverse_sin = state->inverse_sin,
             tokens](size_t start) mutable {
                const auto &cos_cache = rope->interleaved_cos_cache();
                const auto &sin_cache = rope->interleaved_sin_cache();
                const auto &inverse_sin_cache =
                    rope->interleaved_inverse_sin_cache();
                if (!cos_cache || !sin_cache || !inverse_sin_cache
                    || start + tokens > cos_cache->size(0)) {
                    throw std::invalid_argument(
                        "DeepseekV4 RoPE replay cache range is invalid");
                }
                const size_t rotary_dim = rope->rotary_dim();
                if (std::getenv("INFINILM_LOG_ROPE") != nullptr) {
                    std::fprintf(stderr,
                                 "V4_ROPE_REFRESH rows=%zu start=%zu\n",
                                 tokens, start);
                }
                cos->copy_from(
                    *runtime_ptr,
                    cos_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
                sin->copy_from(
                    *runtime_ptr,
                    sin_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
                inverse_sin->copy_from(
                    *runtime_ptr,
                    inverse_sin_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
            };
    }
    const bool gather_positions = positions
        && positions->numel() == tokens && tokens > 1
        && positions->dtype() == infinilm::runtime::DataType::kInt64
        && std::getenv("INFINILM_DISABLE_ROPE_GATHER") == nullptr;
    state->device_gathered = gather_positions;
    if (gather_positions) {
        // Batch decode places each row at an independent sequence position;
        // gather once per rope type and reuse the rows across all layers.
        if (!state->gathered_this_forward) {
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            positions, rope->interleaved_cos_cache(),
            state->cos->view({tokens, rotary_dim}));
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            positions, rope->interleaved_sin_cache(),
            state->sin->view({tokens, rotary_dim}));
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            positions, rope->interleaved_inverse_sin_cache(),
            state->inverse_sin->view({tokens, rotary_dim}));
        state->gathered_this_forward = true;
        }
    } else if (runtime.graphCaptureState()
               == infinilm::execution::graph::GraphManager::CaptureState::
                   kInactive) {
        // EAGER: use cache views directly. Zero-copy, zero-H2D.
        // Concurrent H2D from multiple rank workers triggers ACL 507015.
        const auto &cache = inverse
            ? rope->interleaved_inverse_sin_cache()
            : rope->interleaved_sin_cache();
        auto eager_cos = rope->interleaved_cos_cache()
            ->narrow({{0, start_position, tokens}})
            ->view({tokens, 1, 1, rotary_dim});
        auto eager_sin = cache
            ->narrow({{0, start_position, tokens}})
            ->view({tokens, 1, 1, rotary_dim});
        auto eager_x4 = x->view({tokens, 1, x->size(1), head_dim});
        infinilm::execution::submit<infini::ops::PartialRotaryMul>(
            runtime, infini::ops::PartialRotaryMul::DefaultConfig(
                         runtime.device().type()),
            eager_x4, eager_cos, eager_sin, int64_t{1},
            static_cast<int64_t>(head_dim - rotary_dim),
            static_cast<int64_t>(head_dim));
        return;
    }
    const auto &cos = state->cos;
    const auto &sin = inverse ? state->inverse_sin : state->sin;
    auto x4 = x->view({tokens, 1, x->size(1), head_dim});
    infinilm::execution::submit<infini::ops::PartialRotaryMul>(
        runtime, infini::ops::PartialRotaryMul::DefaultConfig(
                     runtime.device().type()),
        x4, cos, sin, int64_t{1},
        static_cast<int64_t>(head_dim - rotary_dim),
        static_cast<int64_t>(head_dim));
}



// DIAG: synchronises the stream after each submit and reports the verdict, so
// an asynchronous device fault is attributed to the submit that caused it
// instead of to whichever op the next D2H lands on.
inline void v4_checkpoint(const char *kind, size_t layer_idx,
                          size_t compress_ratio, size_t rows,
                          infinilm::global_state::ForwardContext &forward_context) {
    if (std::getenv("INFINILM_DIAG_SYNC") == nullptr) {
        return;
    }
    auto &runtime = forward_context.require_runtime();
    long past = -1;
    const auto &m = forward_context.attn_metadata;
    if (m.past_sequence_lengths) {
        auto host = m.past_sequence_lengths.value()->to(
            runtime, infinilm::runtime::Device{
                         infinilm::runtime::Device::Type::kCpu});
        if (host->numel()) {
            past = reinterpret_cast<const int32_t *>(host->data())[0];
        }
    }
    static std::atomic<long> ck_no{0};
    const long n = ck_no.fetch_add(1);
    // syncStream() throws when the device reports an error, which is exactly
    // the attribution point we want.
    runtime.syncStream();
    std::fprintf(stderr, "V4CHECK n=%ld %s L=%zu r=%zu rows=%zu past=%ld ok\n",
                 n, kind, layer_idx, compress_ratio, rows, past);
    std::fflush(stderr);
}

// CompressorMetadata marks rows it could not resolve with a (-1, pad) slot.
// ScatterNdUpdateV2 indexes the destination cache directly, so handing it a
// negative block id turns into a bogus (or, via the view-stride path, a huge
// unsigned) device offset: the AiCore writes outside the cache tensor and the
// corruption only surfaces later in an unrelated kernel. Drop those rows on
// the host before scattering; the caller passes the surviving row indices to
// compact the matching updates tensor.
struct ValidCompressedSlots {
    // Compacted {k, 2} int32 slot tensor, null when no row survived.
    infinilm::runtime::Tensor slots;
    // Row indices into the original updates tensor, ascending.
    std::vector<int64_t> source_rows;
};

ValidCompressedSlots filter_compressed_slots(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &slots) {
    ValidCompressedSlots out;
    if (!slots) {
        return out;
    }
    const auto cpu = infinilm::runtime::Device{
        infinilm::runtime::Device::Type::kCpu};
    auto host = slots->device().type() == cpu.type() ? slots : slots->to(runtime, cpu);
    if (host->dtype() != infinilm::runtime::DataType::kInt32
        || host->ndim() != 2 || host->size(1) != 2) {
        throw std::invalid_argument(
            "DeepseekV4 compressor slots must be {rows, 2} int32");
    }
    const size_t count = host->size(0);
    const auto *src = reinterpret_cast<const int32_t *>(host->data());
    std::vector<int32_t> kept;
    kept.reserve(count * 2);
    out.source_rows.reserve(count);
    for (size_t r = 0; r < count; ++r) {
        const int32_t block = src[r * 2];
        const int32_t offset = src[r * 2 + 1];
        if (block < 0 || offset < 0) {
            continue;  // vendor sentinel: this row has no destination.
        }
        kept.push_back(block);
        kept.push_back(offset);
        out.source_rows.push_back(static_cast<int64_t>(r));
    }
    if (out.source_rows.empty()) {
        return out;  // every row is a sentinel: nothing to scatter.
    }
    if (out.source_rows.size() == count) {
        out.source_rows.clear();  // no compaction needed; reuse the input.
        out.slots = slots;
        return out;
    }
    out.slots = infinilm::runtime::Tensor::empty(
        runtime, {out.source_rows.size(), 2}, infinilm::runtime::DataType::kInt32);
    {
        auto &staging = async_i32_staging(0, kept.size());
        std::copy(kept.begin(), kept.end(), staging.begin());
        runtime.memcpyH2D(out.slots->data(), staging.data(),
                          staging.size() * sizeof(int32_t), /*async=*/true);
    }
    return out;
}

// Gather the rows of `updates` selected by `source_rows` into a compact
// tensor. The pinned OpSet does not expose IndexSelect/Gather on device, so
// rows are copied one by one; the surviving row count is tiny (at most one per
// compression ratio per request), so this stays off the hot path.
infinilm::runtime::Tensor gather_compressed_updates(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &updates,
    const std::vector<int64_t> &source_rows) {
    auto shape = updates->shape();
    shape[0] = source_rows.size();
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, updates->dtype());
    for (size_t i = 0; i < source_rows.size(); ++i) {
        auto dst_row = out->narrow({{0, i, 1}});
        auto src_row = updates->narrow({{0, source_rows[i], 1}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            src_row, false, dst_row);
    }
    return out;
}

void update_shared_kv_cache(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &kv,
    infinilm::runtime::Tensor &cache,
    const infinilm::runtime::Tensor &slot_mapping) {
    if (!cache || cache->ndim() != 5 || cache->size(0) != 2) {
        throw std::invalid_argument("DeepseekV4 sliding-window cache is invalid");
    }
    auto k_cache = cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache = cache->narrow({{0, 1, 1}})->squeeze(0);
    if (std::getenv("INFINILM_DIAG_RSAC") != nullptr) {
        static int seq = 0;
        int s = ++seq;
        auto dump = [&](const char *tag, const infinilm::runtime::Tensor &t) {
            std::string s2 = std::string("[RSAC] #") + std::to_string(s) + " " + tag + " shape=[";
            for (auto d : t->shape()) { s2 += std::to_string(d) + ","; }
            s2 += "]";
            std::fprintf(stderr, "%s\\n", s2.c_str());
        };
        dump("kv", kv); dump("kc", k_cache); dump("vc", v_cache);
        dump("slots", slot_mapping);
        auto h = slot_mapping->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        const auto *p = reinterpret_cast<const int32_t *>(h->data());
        long mn = 1L<<40, mx = -(1L<<40);
        for (size_t i = 0; i < slot_mapping->numel(); ++i) { if (p[i]<mn) mn=p[i]; if (p[i]>mx) mx=p[i]; }
        std::fprintf(stderr, "[RSAC] #%d slot_min=%ld slot_max=%ld numel=%ld\\n", s, mn, mx, (long)slot_mapping->numel());
    }

    auto config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache, v_cache, kv, kv, slot_mapping);
    if (!config) {
        return;
    }
    const infini::ops::Tensor scale{
        nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
    infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *config,
        kv, kv, slot_mapping, scale, scale, std::string{"auto"},
        k_cache, v_cache);
    {
        static std::atomic<long> rk_no{0};
        if (std::getenv("INFINILM_DIAG_SYNC") != nullptr) {
            const long n = rk_no.fetch_add(1);
            runtime.syncStream();
            std::fprintf(stderr, "V4CHECK n=%ld ReshapeAndCacheFlash rows=%zu ok\n",
                         n, kv->size(0));
            std::fflush(stderr);
        }
    }
    INFINILM_TRACE_OP(PagedCaching, k_cache);
}

infinilm::runtime::Tensor sparse_shared_kv_attention(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &kv,
    size_t layer_idx,
    size_t local_heads,
    size_t head_dim,
    const infinilm::runtime::Tensor &sinks,
    infinilm::global_state::ForwardContext &forward_context) {
    auto &metadata = forward_context.attn_metadata;
    if (!metadata.input_offsets || !metadata.cu_seqlens
        || !metadata.total_sequence_lengths || !metadata.block_tables
        || !metadata.slot_mapping) {
        throw std::invalid_argument(
            "DeepseekV4 sparse attention requires paged sequence metadata");
    }
    const size_t index = cache_index(layer_idx, CacheSlot::SlidingWindow);
    if (index >= forward_context.kv_cache_vec.size()
        || !forward_context.kv_cache_vec[index]) {
        throw std::invalid_argument("DeepseekV4 sliding-window cache is missing");
    }
    auto &cache = forward_context.kv_cache_vec[index];
    update_shared_kv_cache(runtime, kv, cache, *metadata.slot_mapping);
    auto ori_kv = cache->narrow({{0, 0, 1}})->squeeze(0);
    const size_t past = metadata.first_past_sequence_length.value_or(0);
    if (layer_idx == 0 && std::getenv("INFINILM_V4_DEBUG_STATS") != nullptr) {
        const std::string suffix = ".past" + std::to_string(past);
        v4_debug_indices(runtime, *metadata.input_offsets,
                         "layer0.input_offsets" + suffix);
        v4_debug_indices(runtime, *metadata.total_sequence_lengths,
                         "layer0.total_sequence_lengths" + suffix);
        v4_debug_indices(runtime, *metadata.block_tables,
                         "layer0.block_tables" + suffix);
        v4_debug_indices(runtime, *metadata.slot_mapping,
                         "layer0.slot_mapping" + suffix);
        const int64_t block = v4_debug_first_index(runtime, *metadata.block_tables);
        const int64_t total = v4_debug_first_index(
            runtime, *metadata.total_sequence_lengths);
        if (block >= 0 && static_cast<size_t>(block) < ori_kv->size(0) && total > 0) {
            const size_t rows = std::min<size_t>(
                static_cast<size_t>(total), ori_kv->size(1));
            auto active = ori_kv->narrow({
                {0, static_cast<size_t>(block), 1}, {1, 0, rows}})
                ->view({rows, ori_kv->size(3)});
            v4_debug_stats(runtime, active, "layer0.k_cache_active" + suffix);
        }
    }
    const size_t block_size = ori_kv->size(1);
    const size_t max_query = metadata.max_query_length != 0
        ? metadata.max_query_length : query->size(0);
    const size_t table_capacity = metadata.block_tables.value()->size(1) * block_size;
    const size_t max_kv = metadata.max_sequence_length != 0
        ? metadata.max_sequence_length : table_capacity;

    auto empty_i32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kInt32);
    auto empty_f32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kFloat32);
    auto empty_bf16 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kBFloat16);
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    auto query_lengths = metadata.input_offsets.value()
        ->narrow({{0, 1, requests}})->contiguous(runtime);
    const bool packed_decode = requests > 1 && query->size(0) == requests;
    const bool prefill_cu_seqlens =
        requests > 1 ? !packed_decode : past == 0;
    auto cu_seqlens_ori_kv = prefill_cu_seqlens
        ? *metadata.input_offsets : empty_i32;
    // The vendor decode contract derives query lengths from cu_seqlens_q and
    // requires seqused_q to stay empty; non-empty seqused_q marks varlen
    // prefill and rejects batched decode metadata.
    const auto &seqused_q = static_cast<const infinilm::runtime::Tensor &>(empty_i32);
    auto &sas_states = forward_context.deepseek_v4_sas_metadata;
    auto [sas_state_it, sas_inserted] = sas_states.try_emplace(
        size_t{1},
        std::make_shared<
            infinilm::global_state::DeepseekV4SasMetadataState>());
    auto sas_state = sas_state_it->second;
    if (sas_inserted || !sas_state->tensor) {
        sas_state->tensor = infinilm::runtime::Tensor::empty(
            runtime, {1024}, infinilm::runtime::DataType::kInt32);
    }
    if (!sas_state->ready) {
    infinilm::execution::submit<infini::ops::SparseAttnSharedkvMetadata>(
        runtime, infini::ops::SparseAttnSharedkvMetadata::DefaultConfig(runtime.device().type()),
        sas_state->tensor, *metadata.input_offsets, cu_seqlens_ori_kv,
        empty_i32, seqused_q, *metadata.total_sequence_lengths,
        static_cast<int64_t>(local_heads), int64_t{1},
        static_cast<int64_t>(head_dim),
        static_cast<int64_t>(requests),
        static_cast<int64_t>(max_query), static_cast<int64_t>(max_kv),
        int64_t{0}, int64_t{0}, int64_t{1}, int64_t{4}, int64_t{3},
        kOriWinLeft, int64_t{0}, std::string{"TND"},
        std::string{"PA_ND"}, true, false);
        sas_state->ready = true;
    }
    auto sas_metadata = sas_state->tensor;

    auto output = infinilm::runtime::Tensor::empty(
        runtime, query->shape(), query->dtype());
    infinilm::execution::submit<infini::ops::SparseAttnSharedkv>(
        runtime, infini::ops::SparseAttnSharedkv::DefaultConfig(runtime.device().type()),
        output, empty_f32, query, ori_kv, empty_bf16, empty_i32, empty_i32,
        *metadata.block_tables, empty_i32,
        *metadata.input_offsets, cu_seqlens_ori_kv, empty_i32, empty_i32,
        *metadata.total_sequence_lengths, sinks, sas_metadata,
        1.0 / std::sqrt(static_cast<double>(head_dim)), int64_t{1},
        int64_t{4}, int64_t{3}, static_cast<int64_t>(ori_kv->stride(0)),
        int64_t{0}, kOriWinLeft, int64_t{0},
        std::string{"TND"}, std::string{"PA_ND"}, false);
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, output);
    return output;
}

infinilm::runtime::Tensor compressed_sparse_shared_kv_attention(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &kv,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &hid_om_positions,
    const infinilm::runtime::Tensor &indexer_query,
    const infinilm::runtime::Tensor &indexer_weights,
    size_t layer_idx,
    size_t local_heads,
    size_t head_dim,
    size_t compress_ratio,
    size_t indexer_heads,
    size_t indexer_head_dim,
    size_t index_topk,
    const infinilm::runtime::Tensor &sinks,
    const infinilm::runtime::Tensor &compressor_ape,
    const infinilm::runtime::Tensor &compressor_wkv,
    const infinilm::runtime::Tensor &compressor_wgate,
    const infinilm::runtime::Tensor &compressor_norm,
    const infinilm::runtime::Tensor &indexer_ape,
    const infinilm::runtime::Tensor &indexer_wkv,
    const infinilm::runtime::Tensor &indexer_wgate,
    const infinilm::runtime::Tensor &indexer_norm,
    const std::shared_ptr<infinilm::layers::RoPE> &rope,
    infinilm::global_state::ForwardContext &forward_context) {
    if (compress_ratio != 4 && compress_ratio != 128) {
        throw std::invalid_argument("DeepseekV4 compressed attention requires ratio 4 or 128");
    }
    auto &metadata = forward_context.attn_metadata;
    if (!metadata.input_offsets || !metadata.past_sequence_lengths
        || !metadata.total_sequence_lengths || !metadata.block_tables
        || !metadata.slot_mapping) {
        throw std::invalid_argument(
            "DeepseekV4 compressed attention requires paged sequence metadata");
    }
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    // DIAG: CSSA entry. `sample_all=True` feeds the whole prompt as query rows;
    // printing the magnitudes shows whether the compressor path is being asked
    // to reduce far more rows than a decode step would.
    if (std::getenv("INFINILM_DIAG_CSSA") != nullptr) {
        std::fprintf(stderr,
                     "CSSA L=%zu r=%zu qrows=%zu reqs=%zu past=%d\n",
                     layer_idx, compress_ratio,
                     static_cast<size_t>(query->size(0)),
                     static_cast<size_t>(requests),
                     metadata.first_past_sequence_length.value_or(-1));
        std::fflush(stderr);
    }
    // DIAG: body checksum. Identical dumps from every layer reachable at a
    // given past step prove the layer forward bodies are not the differentiator
    // for a step that only crashes on some ranks.
    if (std::getenv("INFINILM_DIAG_BODYSUM") != nullptr) {
        auto cpu_dev = infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu};
        char bb[512];
        int m = std::snprintf(bb, sizeof bb, "BODYSUM L=%zu r=%zu", layer_idx, compress_ratio);
        auto add_i32 = [&](const char *name, const infinilm::runtime::Tensor &t) {
            if (!t) { m += std::snprintf(bb + m, sizeof bb - m, " %s=none", name); return; }
            auto h = t->to(runtime, cpu_dev);
            const auto *v = reinterpret_cast<const int32_t *>(h->data());
            long long acc = 0;
            for (size_t i = 0; i < h->numel(); ++i) acc = acc * 131 + v[i];
            m += std::snprintf(bb + m, sizeof bb - m, " %s=%lld", name, acc);
        };
        auto add_bytes = [&](const char *name, const infinilm::runtime::Tensor &t) {
            if (!t) { m += std::snprintf(bb + m, sizeof bb - m, " %s=none", name); return; }
            auto h = t->to(runtime, cpu_dev);
            const auto *v = reinterpret_cast<const unsigned char *>(h->data());
            long long acc = 0;
            for (size_t i = 0; i < h->nbytes(); ++i) acc = acc * 131 + v[i];
            m += std::snprintf(bb + m, sizeof bb - m, " %s=%lld", name, acc);
        };
        auto add_i64 = [&](const char *name, const infinilm::runtime::Tensor &t) {
            if (!t) { m += std::snprintf(bb + m, sizeof bb - m, " %s=none", name); return; }
            auto h = t->to(runtime, cpu_dev);
            const size_t n = h->nbytes() / 8;
            const auto *v = reinterpret_cast<const long long *>(h->data());
            long long acc = 0;
            for (size_t i = 0; i < n; ++i) acc = acc * 131 + v[i];
            m += std::snprintf(bb + m, sizeof bb - m, " %s=%lld", name, acc);
        };
        add_i32("iofs", *metadata.input_offsets);
        add_i32("past", *metadata.past_sequence_lengths);
        add_i32("total", *metadata.total_sequence_lengths);
        add_i32("btab", *metadata.block_tables);
        if (metadata.ratio4_block_tables) add_i32("btab4", *metadata.ratio4_block_tables);
        if (metadata.state4_block_tables) add_i32("sbt4", *metadata.state4_block_tables);
        add_i64("pos", hid_om_positions);
        add_bytes("hid", hidden_states);
        add_bytes("q", query);
        add_bytes("kv", kv);
        m += std::snprintf(bb + m, sizeof bb - m, "\n");
        std::fwrite(bb, 1, static_cast<size_t>(m), stderr);
        std::fflush(stderr);
    }
    const auto &compressed_block_table =
        compress_ratio == 4
            ? (metadata.ratio4_block_tables
                   ? *metadata.ratio4_block_tables
                   : metadata.block_tables.value())
            : (metadata.ratio128_block_tables
                   ? *metadata.ratio128_block_tables
                   : metadata.block_tables.value());
    // DIAG: when SBTZERO is set, submit an all-zero state block table so the
    // kernel's `if (idInBlockTable != 0)` guard (compressor_block_vec_full_load.h:689)
    // skips every state read/write. Decides whether EZ9999 comes from state addressing.
    std::optional<infinilm::runtime::Tensor> sbtzero_hold;
    const auto &sbtzero_src_ptr =
        compress_ratio == 4 ? metadata.state4_block_tables
                            : metadata.state128_block_tables;
    if (sbtzero_src_ptr
        && std::getenv("INFINILM_DIAG_SBTZERO") != nullptr) {
        const auto &src = *sbtzero_src_ptr;
        // In-tree recipe (see the slots fill near :747): allocate the tensor on
        // the runtime device, then memcpyH2D the zero payload into it.
        std::vector<int32_t> zeros(src->numel(), 0);
        auto zbuf = infinilm::runtime::Tensor::empty(
            runtime, src->shape(), infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(zbuf->data(), zeros.data(),
                          zeros.size() * sizeof(int32_t), /*async=*/true);
        sbtzero_hold = zbuf;
        if (getenv("INFINILM_DIAG_SBTZERO_ALL") != nullptr
            || (layer_idx == 2)) {
            std::fprintf(stderr, "SBTZERO L=%zu r=%zu n=%zu\n",
                         layer_idx, compress_ratio, zbuf->numel());
            std::fflush(stderr);
        }
    }
    auto state_block_table =
        compress_ratio == 4
            ? (sbtzero_hold ? *sbtzero_hold
               : (metadata.state4_block_tables
                   ? *metadata.state4_block_tables
                   : metadata.block_tables.value()))
            : (metadata.state128_block_tables
                   ? *metadata.state128_block_tables
                   : metadata.block_tables.value());

    // DIAG: the state block table (and the compressed block table) as the
    // kernel will read them. The kernel indexes blockTableGm as
    // batchIdx*maxBlockNumPerBatch + seqIdx/blockSize, so a per-forward table
    // that is exactly as wide as one request's own blocks under-addresses as
    // soon as seqIdx runs past it -- the kernel then reads whatever int32 sits
    // past the tensor and turns it into a stateCache GM offset (SCALAR EZ9999).
    auto &ori_cache_storage = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::SlidingWindow));
    auto &cmp_cache_storage = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::CompressedKv));
    auto &state_cache = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::CompressorState));
    if (!ori_cache_storage || !cmp_cache_storage || !state_cache) {
        throw std::invalid_argument("DeepseekV4 compressed attention cache is missing");
    }

    // DIAG: report the Compressor state table as the kernel sees it, together
    // with the real capacity of the cache it indexes. The vendor kernel does
    //   idInBlockTable = blockTableGm.GetValue(...)               (int32)
    //   stateOffset    = idInBlockTable * stateCacheStrideDim0    (uint64)
    // with no negative/sentinel guard, so BOTH a -1 pad and an id >= capacity
    // become an MTE invalid-GM-address. Printing min/max plus the pad count is
    // what distinguishes those two failure modes.
    if (std::getenv("INFINILM_DIAG_SBTMAX") != nullptr) {
        auto cpu_d = infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu};
        auto h_sbt = state_block_table->to(runtime, cpu_d);
        auto h_cbt = compressed_block_table->to(runtime, cpu_d);
        const auto *vs = reinterpret_cast<const int32_t *>(h_sbt->data());
        const auto *vc = reinterpret_cast<const int32_t *>(h_cbt->data());
        int sbt_min = 0x7fffffff, sbt_max = -0x7fffffff;
        int cbt_min = 0x7fffffff, cbt_max = -0x7fffffff;
        size_t sbt_pad = 0, cbt_pad = 0;
        for (size_t i = 0; i < h_sbt->numel(); ++i) {
            const int v = vs[i];
            if (v < sbt_min) sbt_min = v;
            if (v > sbt_max) sbt_max = v;
            if (v < 0) ++sbt_pad;
        }
        for (size_t i = 0; i < h_cbt->numel(); ++i) {
            const int v = vc[i];
            if (v < cbt_min) cbt_min = v;
            if (v > cbt_max) cbt_max = v;
            if (v < 0) ++cbt_pad;
        }
        const size_t state_cap = state_cache->size(0);
        const size_t cmp_cap = cmp_cache_storage->size(1);
        std::fprintf(
            stderr,
            "SBTMAX L=%zu r=%zu sbt=[%zu,%zu] cap=%zu min=%d max=%d pad=%zu "
            "cbt=[%zu,%zu] cbtcap=%zu cbtmin=%d cbtmax=%d cbtpad=%zu\n",
            layer_idx, compress_ratio, h_sbt->size(0), h_sbt->size(1),
            state_cap, sbt_min, sbt_max, sbt_pad, h_cbt->size(0),
            h_cbt->size(1), cmp_cap, cbt_min, cbt_max, cbt_pad);
        std::fflush(stderr);
        if (sbt_max >= static_cast<int>(state_cap)
            || cbt_max >= static_cast<int>(cmp_cap)
            || sbt_min < 0 || cbt_min < 0) {
            std::fprintf(stderr,
                         "SBTMAX_OOB L=%zu r=%zu sbt_oob=%d cbt_oob=%d\n",
                         layer_idx, compress_ratio,
                         sbt_max >= static_cast<int>(state_cap) ? 1 : 0,
                         cbt_max >= static_cast<int>(cmp_cap) ? 1 : 0);
            std::fflush(stderr);
        }
        // DIAG: the Compressor also takes cu_seqlens (input_offsets) and
        // start_pos (past_sequence_lengths) as int32 vectors. A negative value
        // in EITHER one becomes a wrapped 64-bit address exactly like a -1
        // block id, so dump both alongside the table.
        auto h_off = metadata.input_offsets.value()->to(runtime, cpu_d);
        auto h_pos = metadata.past_sequence_lengths.value()->to(runtime, cpu_d);
        const auto *vo = reinterpret_cast<const int32_t *>(h_off->data());
        const auto *vp = reinterpret_cast<const int32_t *>(h_pos->data());
        std::fprintf(stderr, "SBTIN L=%zu r=%zu off=[", layer_idx, compress_ratio);
        for (size_t i = 0; i < h_off->numel() && i < 8; ++i) {
            std::fprintf(stderr, "%d,", (int)vo[i]);
        }
        std::fprintf(stderr, "] pos=[");
        for (size_t i = 0; i < h_pos->numel() && i < 8; ++i) {
            std::fprintf(stderr, "%d,", (int)vp[i]);
        }
        std::fprintf(stderr, "]\n");
        std::fflush(stderr);
    }
    update_shared_kv_cache(
        runtime, kv, ori_cache_storage, *metadata.slot_mapping);
    auto ori_kv = ori_cache_storage->narrow({{0, 0, 1}})->squeeze(0);
    auto cmp_kv = cmp_cache_storage->narrow({{0, 0, 1}})->squeeze(0);
    const size_t block_size = cmp_kv->size(1);
    const auto &exact_rows =
        compress_ratio == 4
            ? metadata.compressed_rows_ratio4
            : metadata.compressed_rows_ratio128;
    size_t rows;
    if (std::getenv("INFINILM_DIAG_ROWSPROBE2") != nullptr) {
        std::fprintf(stderr, "ROWSPROBE2 L=%zu r=%zu has_exact=%d exact=%zu q0=%zu reqs=%ld\n",
                     layer_idx, compress_ratio, (int)exact_rows.has_value(),
                     exact_rows.has_value() ? exact_rows.value() : (size_t)0,
                     query->size(0), (long)requests);
    }
    // Hard contract from the vendor tiling (compressor_tiling.cpp:835):
    //   ropeSin/ropeCos/cmpKvOut dim0 == min(tokenSize, tokenSize/r + B) <= tokenSize
    // tokenSize is the number of hidden rows fed to the kernel, so `rows` can
    // never exceed it; exceeding it makes the tiling reject the call (561002).
    const size_t token_rows = query->size(0);
    if (exact_rows.has_value()) {
        rows = exact_rows.value();
        if (rows == 0) {
            rows = 1;  // Minimal allocation for compressor state updates.
        }
    } else {
        rows = std::min(
            query->size(0), query->size(0) / compress_ratio + requests);
        if (rows == 0) {
            rows = 1;
        }
    }
    if (rows > token_rows) {
        rows = token_rows == 0 ? 1 : token_rows;
    }
    // The vendor metadata emits [-1,31] sentinel slots for every
    // over-allocated row. Exact sizing eliminates all sentinels; when the
    // exact count is zero there are no complete groups so skip the scatter.
    // The compressor still runs with 1 row to maintain streaming state.
    const bool skip_compressed_scatter =
        (exact_rows.has_value() && exact_rows.value() == 0)
        || std::getenv("INFINILM_DIAG_NOSCATTER") != nullptr;
    if (!rope || !rope->compressor_cos_cache()
        || !rope->compressor_sin_cache()) {
        throw std::invalid_argument("DeepseekV4 compressor requires fp32 interleaved RoPE caches");
    }
    auto &compressor_states =
        forward_context.deepseek_v4_compressor_metadata;
    auto [compressor_state_it, compressor_inserted] =
        compressor_states.try_emplace(
            compress_ratio,
            std::make_shared<infinilm::global_state::
                                 DeepseekV4CompressorMetadataState>());
    auto compressor_state = compressor_state_it->second;
    const bool compressor_shape_valid =
        compressor_state->cos
        && compressor_state->cos->shape()
               == infinilm::runtime::Shape{
                   rows, 1, 1, rope->rotary_dim()}
        && compressor_state->sin
        && compressor_state->sin->shape() == compressor_state->cos->shape()
        && compressor_state->slots
        && compressor_state->slots->shape()
               == infinilm::runtime::Shape{rows, 2};
    if (compressor_inserted || !compressor_shape_valid
        || compressor_state->force_refresh) {
        // The vendor Compressor kernel declares ropeSin/ropeCos as DT_FLOAT
        // only (DTYPE_SUPPORT_MAP in compressor_tiling.h). CompressorMetadata
        // requires its rope and compress outputs to share one dtype, so both
        // the source tables and these buffers are fp32.
        compressor_state->cos = infinilm::runtime::Tensor::empty(
            runtime, {rows, 1, 1, rope->rotary_dim()},
            infinilm::runtime::DataType::kFloat32);
        compressor_state->sin = infinilm::runtime::Tensor::empty(
            runtime, compressor_state->cos->shape(),
            infinilm::runtime::DataType::kFloat32);
        compressor_state->slots = infinilm::runtime::Tensor::empty(
            runtime, {rows, 2}, infinilm::runtime::DataType::kInt32);
        // The freshly allocated buffers hold uninitialised device memory.
        // Compressor reads slots/sin unconditionally, so the metadata kernel
        // must run again to fill them for the new row count. Without this
        // reset, prefill (rows=3) would mark ready once and decode (rows=1)
        // would reuse stale/garbage metadata, making the vendor kernel
        // compute an invalid state-cache address (ACL 507015 / MTE).
        compressor_state->ready = false;
    }
    compressor_state->force_refresh = false;
    const auto &compress_cos = compressor_state->cos;
    const auto &compress_sin = compressor_state->sin;
    auto compress_slots = compressor_state->slots;
    const bool fresh_forward = compressor_inserted;
    // DIAG: dump the per-step compressor metadata as computed (slots/sin/cos)
    // once per forward, before any layer mutates the state buffers.
    if (std::getenv("INFINILM_DIAG_SLOTS") != nullptr) {
        static std::atomic<long> slot_dump_no{0};
        const long nd = slot_dump_no.fetch_add(1);
        if (compress_ratio == 4) {
            auto cpu_dev = infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu};
            auto hs = compress_slots->to(runtime, cpu_dev);
            auto hn = compress_sin->to(runtime, cpu_dev);
            auto hc = compress_cos->to(runtime, cpu_dev);
            const auto *sl = reinterpret_cast<const int32_t *>(hs->data());
            const auto *sn = reinterpret_cast<const float *>(hn->data());
            const auto *cs = reinterpret_cast<const float *>(hc->data());
            std::fprintf(stderr, "SLOTS n=%ld L=%zu r=%zu rows=%zu ready=%d slots=",
                nd, layer_idx, compress_ratio, rows,
                (int)compressor_state->ready);
            for (size_t i = 0; i < hs->numel(); ++i) std::fprintf(stderr, "%d,", (int)sl[i]);
            std::fprintf(stderr, " sin0=%.5f cos0=%.5f sin16=%.5f cos16=%.5f\n",
                hn->numel() ? sn[0] : 0.0f, hc->numel() ? cs[0] : 0.0f,
                hn->numel() > 16 ? sn[16] : 0.0f,
                hc->numel() > 16 ? cs[16] : 0.0f);
            std::fflush(stderr);
        }
    }
    if (std::getenv("INFINILM_DIAG_FWDNO") != nullptr) {
        static std::atomic<long> fwd_no{0};
        const long n = fwd_no.fetch_add(1);
        auto hp = metadata.past_sequence_lengths.value()->to(runtime, infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu});
        auto ho = metadata.input_offsets.value()->to(runtime, infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu});
        auto ht = metadata.total_sequence_lengths.value()->to(runtime, infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu});
        const int32_t *pp = reinterpret_cast<const int32_t*>(hp->data());
        const int32_t *po = reinterpret_cast<const int32_t*>(ho->data());
        const int32_t *pt = reinterpret_cast<const int32_t*>(ht->data());
        std::string extra;
        {
            char eb[256];
            for (size_t i = 0; i < hp->numel() && i < 2; ++i) {
                std::snprintf(eb, sizeof eb, " r%zu[%d/%d/%d]",
                    i, pp[i], po[i], pt[i]);
                extra += eb;
            }
        }
        std::fprintf(stderr, "FWDBEGIN n=%ld rows=%zu reqs=%zu past=[%d,%d] off=[%d,%d] total=[%d,%d]%s\n",
            n, rows, hp->numel(), pp[0], hp->numel()>1?pp[1]:-1,
            po[0], ho->numel()>1?po[1]:-1, pt[0], ht->numel()>1?pt[1]:-1,
            extra.c_str());
        std::fflush(stderr);
    }
    // CompressorMetadata writes the SAME `compressor_state->ready` flag as the
    // next layer's Compressor invocation, and the state lives in the per-forward
    // context. Sharing `ready` across layers made the metadata step depend on
    // which layer happened to run first: with several in-flight requests the
    // mask differs per layer (see the hook in rank_worker), yet the first
    // layer's mask was reused by every other layer. Compute it on EVERY layer
    // pass so each layer sees the mask for its own inputs. (INFINILM_DIAG_SKIP_CMP
    // still skips the Compressor submit itself, for bisection only.)
    if (true) {
    infinilm::execution::submit<infini::ops::CompressorMetadata>(
        runtime, infini::ops::CompressorMetadata::DefaultConfig(runtime.device().type()),
        compress_cos, compress_sin, compress_slots,
        rope->compressor_cos_cache(), rope->compressor_sin_cache(),
        *metadata.input_offsets, *metadata.past_sequence_lengths,
        compressed_block_table, static_cast<int64_t>(block_size), int64_t{2},
        static_cast<int64_t>(compress_ratio), static_cast<int64_t>(requests));
        compressor_state->ready = true;
        if (std::getenv("INFINILM_DIAG_CMPMETA") != nullptr) {
            auto &rt2 = forward_context.require_runtime();
            try {
                auto h_slots = compress_slots->to(rt2, infinilm::runtime::Device{
                    infinilm::runtime::Device::Type::kCpu});
                auto h_past = metadata.past_sequence_lengths.value()->to(rt2, infinilm::runtime::Device{
                    infinilm::runtime::Device::Type::kCpu});
                auto h_total = metadata.total_sequence_lengths.value()->to(rt2, infinilm::runtime::Device{
                    infinilm::runtime::Device::Type::kCpu});
                auto h_off = metadata.input_offsets.value()->to(rt2, infinilm::runtime::Device{
                    infinilm::runtime::Device::Type::kCpu});
                auto h_tab = compressed_block_table->to(rt2, infinilm::runtime::Device{
                    infinilm::runtime::Device::Type::kCpu});
                const int32_t *sl = reinterpret_cast<const int32_t *>(h_slots->data());
                std::string s;
                char buf[384];
                std::snprintf(buf, sizeof buf, "META r=%zu L=%zu rows=%zu skip=%d past=",
                    compress_ratio, layer_idx, rows, (int)skip_compressed_scatter);
                s += buf;
                const uint32_t *pi = reinterpret_cast<const uint32_t*>(h_past->data());
                for (size_t i=0;i<h_past->numel();++i){std::snprintf(buf,sizeof buf,"%d,",(int)pi[i]); s+=buf;}
                s += " total=";
                pi = reinterpret_cast<const uint32_t*>(h_total->data());
                for (size_t i=0;i<h_total->numel();++i){std::snprintf(buf,sizeof buf,"%d,",(int)pi[i]); s+=buf;}
                s += " off=";
                pi = reinterpret_cast<const uint32_t*>(h_off->data());
                for (size_t i=0;i<h_off->numel();++i){std::snprintf(buf,sizeof buf,"%d,",(int)pi[i]); s+=buf;}
                s += " tab=";
                pi = reinterpret_cast<const uint32_t*>(h_tab->data());
                for (size_t i=0;i<std::min<size_t>(h_tab->numel(),8);++i){std::snprintf(buf,sizeof buf,"%d,",(int)pi[i]); s+=buf;}
                s += " slots=";
                for (size_t i=0;i<h_slots->numel();++i){std::snprintf(buf,sizeof buf,"%d,",(int)sl[i]); s+=buf;}
                std::fprintf(stderr, "%s\n", s.c_str());
            } catch (const std::exception &e) {
                std::fprintf(stderr, "META dump threw: %s\n", e.what());
            }
            std::fflush(stderr);
        }
    }

    // DIAG: after meta ran, dump slots/sin/cos despite the util masks
    if (std::getenv("INFINILM_DIAG_CMPMETA") != nullptr) {
        auto &rt3 = forward_context.require_runtime();
        try {
            auto hs = compress_slots->to(rt3, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            auto hsin = compress_sin->to(rt3, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            const int32_t *sl = reinterpret_cast<const int32_t*>(hs->data());
            const float *sn = reinterpret_cast<const float*>(hsin->data());
            std::string s; char b[128];
            std::snprintf(b,sizeof b,"SLOTDUMP r=%zu L=%zu rows=%zu slots=", compress_ratio, layer_idx, rows); s+=b;
            for (size_t i=0;i<hs->numel();++i){std::snprintf(b,sizeof b,"%d,",(int)sl[i]); s+=b;}
            s+=" sin=";
            for (size_t i=0;i<std::min<size_t>(hsin->numel(),8);++i){std::snprintf(b,sizeof b,"%.4f,",sn[i]); s+=b;}
            std::fprintf(stderr, "%s\n", s.c_str());
        } catch (const std::exception &e) { std::fprintf(stderr,"SLOTDUMP threw %s\n", e.what()); }
        std::fflush(stderr);
    }
    if (std::getenv("INFINILM_DIAG_CROWROWS") != nullptr) {
        char cb[512]; int cm=0;
        auto hist = metadata.past_sequence_lengths.value()->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        const int32_t *pv2 = reinterpret_cast<const int32_t*>(hist->data());
        cm += std::snprintf(cb+cm, sizeof(cb)-cm, "CROWROWS r=%zu L=%zu rows=%zu skip=%d past=", compress_ratio, layer_idx, rows, (int)skip_compressed_scatter);
        for (size_t z=0; z<hist->numel() && cm<(int)sizeof(cb)-16; ++z) cm += std::snprintf(cb+cm, sizeof(cb)-cm, "%d,", (int)pv2[z]);
        cm += std::snprintf(cb+cm, sizeof(cb)-cm, "\n");
        std::fwrite(cb,1,(size_t)cm,stderr); std::fflush(stderr);
    }
    // ---- PROBE_B: dump compressor metadata buffers + ready flag ----
    if (std::getenv("CMP_PROBE") != nullptr) {
        char b2[2048];
        int m = 0;
        auto app2 = [&](const char *fmt, auto... args) {
            m += std::snprintf(b2 + m, sizeof(b2) - m, fmt, args...);
        };
        app2("PROBE_B ratio=%zu rows=%zu skip=%d ready=%d slots=[", compress_ratio, rows,
             (int)skip_compressed_scatter, (int)compressor_state->ready);
        for (size_t d = 0; d < compress_slots->ndim(); ++d) app2("%s%zu", d ? "," : "", compress_slots->size(d));
        app2("]{");
        auto hs = compress_slots->to(runtime, infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu});
        const int32_t *sv = reinterpret_cast<const int32_t *>(hs->data());
        for (size_t i = 0; i < hs->numel(); ++i) app2("%s%d", i ? "," : "", sv[i]);
        app2("} sin=[");
        for (size_t d = 0; d < compress_sin->ndim(); ++d) app2("%s%zu", d ? "," : "", compress_sin->size(d));
        app2("]\\n");
        std::fwrite(b2, 1, static_cast<size_t>(m), stderr);
        std::fflush(stderr);
    }
    if (const char *forced = std::getenv("INFINILM_DIAG_FORCE_SLOT")) {
        const int32_t v0 = forced[0] >= 0 ? forced[0] - '0' : -1;
        auto hs = compress_slots->to(runtime, infinilm::runtime::Device{
            infinilm::runtime::Device::Type::kCpu});
        auto *ds = reinterpret_cast<int32_t *>(hs->data());
        for (size_t i = 0; i + 1 < hs->numel(); i += 2) { ds[i] = v0; ds[i + 1] = 31; }
        compress_slots->copy_from(runtime, hs);
        auto p_new = infinilm::runtime::Tensor::empty(
            runtime, compress_slots->shape(), infinilm::runtime::DataType::kInt32);
        p_new->copy_from(runtime, hs);
        compress_slots = p_new;
        std::fprintf(stderr, "FORCESLOT r=%zu L=%zu rows=%zu slot=(%d,31) ptr=%p\n",
                     compress_ratio, layer_idx, rows, v0, (void*)p_new->data());
        std::fflush(stderr);
    }
    const size_t coff = compressor_wkv->size(0) / head_dim;
    if ((coff != 1 && coff != 2)
        || compressor_wkv->size(0) != compressor_wgate->size(0)) {
        throw std::invalid_argument("DeepseekV4 compressor projection shape is invalid");
    }
    auto compressed_kv = infinilm::runtime::Tensor::empty(
        runtime, {rows, head_dim}, query->dtype());
    auto flat_hidden = hidden_states->view(
        {hidden_states->numel() / hidden_states->shape().back(),
         hidden_states->shape().back()});
    // tokenSize is the full hidden row count (see compressor_tiling.cpp:835);
    // ropeSin must be min(tokenSize, tokenSize/r+batchSize) rows instead.
    (void)rows;
    // ---- PROBE_A: single-buffer atomic dump (avoids multi-rank interleave) ----
    {
        static std::atomic<long> probe_count{0};
        const long call_no = ++probe_count;
        if (std::getenv("CMP_PROBE") != nullptr) {
            char buf[4096];
            int n = 0;
            auto append = [&](const char *fmt, auto... args) {
                n += std::snprintf(buf + n, sizeof(buf) - n, fmt, args...);
            };
            append("PROBE_A call=%ld rows=%zu ratio=%zu coff=%zu state_cache=[", call_no, rows, compress_ratio, coff);
            for (size_t d = 0; d < state_cache->ndim(); ++d) append("%s%zu", d ? "," : "", state_cache->size(d));
            append("] hidden=[");
            for (size_t d = 0; d < flat_hidden->ndim(); ++d) append("%s%zu", d ? "," : "", flat_hidden->size(d));
            append("]");
            auto append_i32 = [&](const char *name, const infinilm::runtime::Tensor &t, size_t limit) {
                append(" %s=[", name);
                for (size_t d = 0; d < t->ndim(); ++d) append("%s%zu", d ? "," : "", t->size(d));
                append("]{");
                if (t->numel() <= limit) {
                    auto host = t->to(runtime, infinilm::runtime::Device{
                        infinilm::runtime::Device::Type::kCpu});
                    const int32_t *v = reinterpret_cast<const int32_t *>(host->data());
                    for (size_t i = 0; i < host->numel(); ++i) append("%s%d", i ? "," : "", v[i]);
                } else {
                    append("...");
                }
                append("}");
            };
            append_i32("sbt", state_block_table, 256);
            append_i32("iofs", *metadata.input_offsets, 16);
            append_i32("past", *metadata.past_sequence_lengths, 16);
            if (metadata.total_sequence_lengths)
                append_i32("total", metadata.total_sequence_lengths.value(), 16);
            append("\n");
            std::fwrite(buf, 1, static_cast<size_t>(n), stderr);
            std::fflush(stderr);
        }
    }
    // ---- END PROBE_A ----
    if (std::getenv("INFINILM_DIAG_CMP_ZERO") != nullptr) {
        runtime.setDeviceMemoryAsync(flat_hidden->data(), 0, flat_hidden->nbytes(),
                                     runtime.stream());
        std::fprintf(stderr, "CMPZERO ratio=%zu rows=%zu L=%zu\n", compress_ratio, rows, layer_idx);
    }
    if (std::getenv("INFINILM_DIAG_SLOTPROBE") != nullptr && compress_ratio == 4) {
        static std::atomic<long> sp_no{0};
        const long n = sp_no.fetch_add(1);
        char sb[700]; int sm = 0;
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "SLOTPROBE n=%ld L=%zu r=%zu rows=%zu slots=[", (long)n, layer_idx, compress_ratio, rows);
        { auto hs = compress_slots->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
          const int32_t *sv = reinterpret_cast<const int32_t*>(hs->data());
          for (size_t i=0;i<hs->numel() && i<12 && sm<(int)sizeof(sb)-32;++i) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%d,", (int)sv[i]); }
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] sbt=[");
        { auto ht = state_block_table->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
          const int32_t *tv = reinterpret_cast<const int32_t*>(ht->data());
          for (size_t i=0;i<ht->numel() && i<8 && sm<(int)sizeof(sb)-32;++i) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%d,", (int)tv[i]); }
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] sbt_shape=[");
        for (size_t d=0; d<state_block_table->ndim(); ++d) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%s%zu", d?",":"", state_block_table->size(d));
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] state_cache=[");
        for (size_t d=0; d<state_cache->ndim(); ++d) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%s%zu", d?",":"", state_cache->size(d));
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] hidden=[");
        for (size_t d=0; d<flat_hidden->ndim(); ++d) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%s%zu", d?",":"", flat_hidden->size(d));
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] past=[");
        { auto hp = metadata.past_sequence_lengths.value()->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
          const int32_t *pv = reinterpret_cast<const int32_t*>(hp->data());
          for (size_t i=0;i<hp->numel() && i<6 && sm<(int)sizeof(sb)-32;++i) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%d,", (int)pv[i]); }
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "] iofs=[");
        { auto ho = metadata.input_offsets.value()->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
          const int32_t *ov = reinterpret_cast<const int32_t*>(ho->data());
          for (size_t i=0;i<ho->numel() && i<6 && sm<(int)sizeof(sb)-32;++i) sm += std::snprintf(sb+sm, sizeof(sb)-sm, "%d,", (int)ov[i]); }
        sm += std::snprintf(sb+sm, sizeof(sb)-sm, "]\n");
        std::fwrite(sb,1,(size_t)sm,stderr); std::fflush(stderr);
    }
    // NOTE: `skip_compressed_scatter` gates ONLY the ScatterNdUpdate below.
    // The Compressor itself must run on EVERY forward: it reads the in-flight
    // partial group from stateCache (headHolderSeqCnt/tailHolderSeqCnt in
    // compressor_tools.h:234-260), accumulates the new tokens and writes it
    // back. Skipping a step would drop that partial group. The `+batchSize`
    // rows of the tiling formula exist exactly to hold that partial group.
    // DIAG: dump every pointer/dtype/dim the vendor kernel sees, so an
    // out-of-range address can be traced to a specific argument.
    if (std::getenv("INFINILM_DIAG_CMPARGS") != nullptr) {
        auto dump = [&](const char *name, const infinilm::runtime::Tensor &t) {
            std::fprintf(stderr, "CMPARG %s ptr=%p dt=%d dims=", name,
                         (const void *)t->data(), (int)t->dtype());
            for (size_t d = 0; d < t->ndim(); ++d) std::fprintf(stderr, "%s%zu", d ? "," : "", t->size(d));
            if (t->ndim() == 0) std::fprintf(stderr, "-");
            std::fprintf(stderr, "\n");
        };
        dump("cmp_kv", compressed_kv);
        dump("state_cache", state_cache);
        dump("x(hidden)", flat_hidden);
        dump("sin", compress_sin->contiguous(runtime)->view({compress_sin->numel() / rope->rotary_dim(), rope->rotary_dim()})->narrow({{0, 0, rows}}));
        dump("sbt", state_block_table);
        dump("cu_seqlens", *metadata.input_offsets);
        dump("start_pos", *metadata.past_sequence_lengths);
        std::fprintf(stderr, "CMPARG rows=%zu past=", rows);
        { auto hp = metadata.past_sequence_lengths.value()->to(runtime, infinilm::runtime::Device{
              infinilm::runtime::Device::Type::kCpu});
          const int32_t *v = reinterpret_cast<const int32_t *>(hp->data());
          for (size_t i = 0; i < hp->numel(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", v[i]); }
        std::fprintf(stderr, " iofs=");
        { auto ho = metadata.input_offsets.value()->to(runtime, infinilm::runtime::Device{
              infinilm::runtime::Device::Type::kCpu});
          const int32_t *v = reinterpret_cast<const int32_t *>(ho->data());
          for (size_t i = 0; i < ho->numel(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", v[i]); }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    // DIAG BISECT: swap one argument at a time with an independent buffer of the
    // same shape so the crashing argument is identified by elimination.
    auto cmp_bisect_isolate = [&](const char *which,
                                  const infinilm::runtime::Tensor &t)
        -> infinilm::runtime::Tensor {
        // Freshly allocated, un-initialised device buffer of identical shape.
        auto fresh = infinilm::runtime::Tensor::empty(runtime, t->shape(), t->dtype());
        return fresh;
    };
    auto cmp_arg_state = state_cache;
    auto cmp_arg_out = compressed_kv;
    const bool bisect_state = std::getenv("INFINILM_DIAG_BISECT_STATE") != nullptr;
    const bool bisect_out = std::getenv("INFINILM_DIAG_BISECT_OUT") != nullptr;
    if (bisect_state) cmp_arg_state = cmp_bisect_isolate("state", state_cache);
    if (bisect_out) cmp_arg_out = cmp_bisect_isolate("out", compressed_kv);
    if ((bisect_state || bisect_out) && compress_ratio == 4 && layer_idx == 2) {
        std::fprintf(stderr, "BISECT state_iso=%d out_iso=%d rows=%zu\\n",
                     (int)bisect_state, (int)bisect_out, rows);
        std::fflush(stderr);
    }
    if (std::getenv("INFINILM_DIAG_SKIP_CMP") == nullptr)
    infinilm::execution::submit<infini::ops::Compressor>(
        runtime, infini::ops::Compressor::DefaultConfig(runtime.device().type()),
        cmp_arg_out, cmp_arg_state, flat_hidden, compressor_wkv,
        compressor_wgate, compressor_ape, compressor_norm,
        compress_sin->contiguous(runtime)->view({compress_sin->numel() / rope->rotary_dim(),
                                                 rope->rotary_dim()})
            ->narrow({{0, 0, rows}}),
        compress_cos->contiguous(runtime)->view({compress_cos->numel() / rope->rotary_dim(),
                                                 rope->rotary_dim()})
            ->narrow({{0, 0, rows}}),
        state_block_table, *metadata.input_offsets,
        *metadata.past_sequence_lengths,
        static_cast<int64_t>(rope->rotary_dim()),
        static_cast<int64_t>(compress_ratio), static_cast<int64_t>(coff),
        1e-6, int64_t{2}, int64_t{1});
    v4_checkpoint("Compressor", layer_idx, compress_ratio, rows, forward_context);
    // DIAG(compress): INSTANTIATE the failing call without executing it.
    // ScatterNdUpdateV2 on compress_slots ({rows,2} int32 token-relative group
    // indices) faults with ACL 507015 on the very first call. Reproduce with
    // zero side effects so the exact shape/pointer combination is visible.
    if (std::getenv("INFINILM_DIAG_SETADDR_COMPRESS") != nullptr) {
        try {
            infini::ops::Tensor v = infinilm::execution::detail::view(cmp_kv);
            infini::ops::Tensor i = infinilm::execution::detail::view(compress_slots);
            infini::ops::Tensor u = infinilm::execution::detail::view(compressed_kv);
            std::fprintf(stderr,
                "COMPRESS_PTRS layer=%zu ratio=%zu cmp_kv=%p compress_slots=%p ckv=%p ckv_delta=%lld\n",
                layer_idx, compress_ratio, (void*)cmp_kv->data(), (void*)compress_slots->data(),
                (void*)compressed_kv->data(),
                (long long)((const char*)compressed_kv->data() - (const char*)cmp_kv->data()));
            auto inst = infini::ops::ScatterNdUpdateV2::Make(
                infini::ops::ScatterNdUpdateV2::DefaultConfig(runtime.device().type()), v, i, u);
            std::fprintf(stderr,
                "COMPRESS_INSTANTIATE ok: ratio=%zu rows=%zu var=[%zu,%zu] idx=[%zu,%zu] upd=[%zu,%zu]\n",
                compress_ratio, rows, cmp_kv->size(0), cmp_kv->size(1),
                compress_slots->size(0), compress_slots->size(1),
                compressed_kv->size(0), compressed_kv->size(1));
            if (inst && std::getenv("INFINILM_DIAG_SETADDR_CALL") != nullptr) {
                inst->operator()(v, i, u);
                std::fprintf(stderr, "COMPRESS_CALL returned\n");
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr, "COMPRESS_INSTANTIATE threw: %s\n", e.what());
        }
        std::fflush(stderr);
    }
    // Drop vendor sentinel rows (-1 block id) before scattering: a raw
    // ScatterNdUpdateV2 would translate them into out-of-cache device writes.
    auto cmp_slot_filter = skip_compressed_scatter
                               ? ValidCompressedSlots{}
                               : filter_compressed_slots(runtime, compress_slots);
    if (!skip_compressed_scatter && cmp_slot_filter.slots)
    {
        auto cmp_updates = cmp_slot_filter.source_rows.empty()
                               ? compressed_kv
                               : gather_compressed_updates(
                                     runtime, compressed_kv, cmp_slot_filter.source_rows);
        v4_checkpoint("PreScatter", layer_idx, compress_ratio, rows, forward_context);
        infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
            runtime, infini::ops::ScatterNdUpdateV2::DefaultConfig(runtime.device().type()),
            cmp_kv, cmp_slot_filter.slots, cmp_updates);
        v4_checkpoint("PostScatter", layer_idx, compress_ratio, rows, forward_context);
    }

    auto empty_i32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kInt32);
    auto empty_f32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kFloat32);
    // QLI v2 OpDef declares sparse_values as BF16; a dummy tensor is still
    // dtype-validated even when return_values is false.
    auto empty_bf16 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kBFloat16);
    auto query_lengths = metadata.input_offsets.value()
        ->narrow({{0, 1, requests}})->contiguous(runtime);
    const bool packed_decode = requests > 1 && query->size(0) == requests;
    const bool prefill_cu_seqlens = requests > 1
        ? !packed_decode
        : metadata.first_past_sequence_length.value_or(0) == 0;
    auto cu_seqlens_ori_kv = prefill_cu_seqlens
        ? *metadata.input_offsets : empty_i32;
    const auto &seqused_q = static_cast<const infinilm::runtime::Tensor &>(empty_i32);
    const size_t max_query = metadata.max_query_length != 0
        ? metadata.max_query_length : query->size(0);
    const size_t table_capacity = compressed_block_table->size(1) * block_size;
    const size_t max_kv = metadata.max_sequence_length != 0
        ? metadata.max_sequence_length : table_capacity;
    infinilm::runtime::Tensor compressed_sparse_indices = empty_i32;
    if (compress_ratio == 4) {
        // QLI v2 (TND x PA_BBND) contract, matching vLLM
        // dsa_v1.py::_build_qli_metadata: cu_seqlens_q is the cumulative
        // query offset array, seqused_k is the *compressed* K length
        // (len / 4) and cmp_residual_k is (len % 4). The vendor tiling also
        // requires size(cu_seqlens_q) == size(seqused_k) + 1.
        auto qli_seqused_k = infinilm::runtime::Tensor::empty(
            runtime, {requests}, infinilm::runtime::DataType::kInt32);
        auto qli_cmp_residual_k = infinilm::runtime::Tensor::empty(
            runtime, {requests}, infinilm::runtime::DataType::kInt32);
        {
            auto total_cpu = metadata.total_sequence_lengths.value()->to(
                runtime, infinilm::runtime::Device{
                             infinilm::runtime::Device::Type::kCpu});
            const auto *total = reinterpret_cast<const int32_t *>(
                total_cpu->data());
            auto &seqused_k_vec = async_i32_staging(1, requests);
            auto &residual_vec = async_i32_staging(2, requests);
            for (size_t r = 0; r < requests; ++r) {
                const int32_t len = total[r];
                seqused_k_vec[r] = len / 4;
                residual_vec[r] = len - (len / 4) * 4;
            }
            runtime.memcpyH2D(qli_seqused_k->data(), seqused_k_vec.data(),
                              requests * sizeof(int32_t), /*async=*/true);
            runtime.memcpyH2D(qli_cmp_residual_k->data(), residual_vec.data(),
                              requests * sizeof(int32_t), /*async=*/true);
        }
        // QLI v2 consumes cu_seqlens_q as a TND *cumulative* table and reads
        // element [batchSize] (kernel arch22 DealActSeqLenIsZero). input_offsets
        // / cu_seqlens are per-request *start rows* whose last entry is the row
        // count, so a 2-token decode over 1 request yields [0, 2]: element [1]
        // (=2) is then misread as the sequence end, actS1Size becomes
        // 2 - 2 = 0, and the all-zero-length branch walks CleanInvalidOutput
        // using an unsigned s1Start that ran to 0xFFFFFFFF, so the AIV MTE3
        // writes an illegal GM address (EZ9999 aivector error).
        // Rebuild the table as [0, len_0, len_0+len_1, ...] with exactly
        // requests + 1 entries, which is the contract documented above
        // (size(cu_seqlens_q) == size(seqused_k) + 1).
        const size_t qli_len_entries = requests + 1;
        infinilm::runtime::Tensor qli_cu_seqlens_q_tensor;
        {
            auto starts_cpu = metadata.input_offsets.value()->to(
                runtime, infinilm::runtime::Device{
                             infinilm::runtime::Device::Type::kCpu});
            const auto *starts = reinterpret_cast<const int32_t *>(
                starts_cpu->data());
            const size_t starts_numel = metadata.input_offsets.value()->numel();
            if (starts_numel < qli_len_entries) {
                throw std::invalid_argument(
                    "DeepseekV4 QLI requires input_offsets to cover every request");
            }
            auto &cum = async_i32_staging(3, qli_len_entries);
            for (size_t r = 0; r < requests; ++r) {
                const int32_t row_start = starts[r];
                const int32_t row_end = starts[r + 1];
                if (row_start < 0 || row_end < row_start) {
                    throw std::invalid_argument(
                        "DeepseekV4 QLI input_offsets are not monotonic");
                }
                cum[r + 1] = cum[r] + (row_end - row_start);
            }
            qli_cu_seqlens_q_tensor = infinilm::runtime::Tensor::empty(
                runtime, {qli_len_entries}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D(qli_cu_seqlens_q_tensor->data(), cum.data(),
                              qli_len_entries * sizeof(int32_t), /*async=*/true);
        }
        const auto &qli_cu_seqlens_q = qli_cu_seqlens_q_tensor;

        auto &indexer_state_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerState));
        auto &indexer_key_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerKey));
        auto &indexer_scale_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerScale));
        if (!indexer_query || !indexer_weights || !indexer_state_cache
            || !indexer_key_cache || !indexer_scale_cache
            || !indexer_ape || !indexer_wkv || !indexer_wgate || !indexer_norm) {
            throw std::invalid_argument("DeepseekV4 ratio-4 indexer state is incomplete");
        }
        if (indexer_query->shape() != infinilm::runtime::Shape{
                query->size(0), indexer_heads, indexer_head_dim}
            || indexer_weights->shape() != infinilm::runtime::Shape{
                query->size(0), indexer_heads}) {
            throw std::invalid_argument("DeepseekV4 indexer query shape is invalid");
        }
        const size_t indexer_coff = indexer_wkv->size(0) / indexer_head_dim;
        if ((indexer_coff != 1 && indexer_coff != 2)
            || indexer_wkv->size(0) != indexer_wgate->size(0)) {
            throw std::invalid_argument("DeepseekV4 indexer compressor shape is invalid");
        }
        auto indexer_kv = infinilm::runtime::Tensor::empty(
            runtime, {rows, indexer_head_dim}, query->dtype());
        if (!skip_compressed_scatter && std::getenv("INFINILM_DIAG_SKIP_CMP") == nullptr)
        infinilm::execution::submit<infini::ops::Compressor>(
            runtime, infini::ops::Compressor::DefaultConfig(runtime.device().type()),
            indexer_kv, indexer_state_cache, flat_hidden, indexer_wkv,
            indexer_wgate, indexer_ape, indexer_norm,
            compress_sin->contiguous(runtime)->view({compress_sin->numel() / rope->rotary_dim(),
                                                     rope->rotary_dim()})
                ->narrow({{0, 0, rows}}),
            compress_cos->contiguous(runtime)->view({compress_cos->numel() / rope->rotary_dim(),
                                                     rope->rotary_dim()})
                ->narrow({{0, 0, rows}}),
            state_block_table, *metadata.input_offsets,
            *metadata.past_sequence_lengths,
            static_cast<int64_t>(rope->rotary_dim()),
            static_cast<int64_t>(compress_ratio), static_cast<int64_t>(indexer_coff),
            1e-6, int64_t{2}, int64_t{1});

        auto indexer_query_flat = indexer_query->view(
            {query->size(0) * indexer_heads, indexer_head_dim});
        auto indexer_query_i8_flat = infinilm::runtime::Tensor::empty(
            runtime, indexer_query_flat->shape(), infinilm::runtime::DataType::kInt8);
        auto indexer_query_scale_f32 = infinilm::runtime::Tensor::empty(
            runtime, {query->size(0) * indexer_heads, 1},
            infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
            runtime, infini::ops::PerChannelQuantI8::DefaultConfig(runtime.device().type()),
            indexer_query_flat, indexer_query_i8_flat, indexer_query_scale_f32);
        auto indexer_query_scale_f16 = infinilm::runtime::Tensor::empty(
            runtime, indexer_query_scale_f32->shape(),
            infinilm::runtime::DataType::kFloat16);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
            indexer_query_scale_f32, indexer_query_scale_f16);

        auto indexer_key_i8 = infinilm::runtime::Tensor::empty(
            runtime, indexer_kv->shape(), infinilm::runtime::DataType::kInt8);
        auto indexer_key_scale_f32 = infinilm::runtime::Tensor::empty(
            runtime, {rows, 1}, infinilm::runtime::DataType::kFloat32);
        if (!skip_compressed_scatter)
        infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
            runtime, infini::ops::PerChannelQuantI8::DefaultConfig(runtime.device().type()),
            indexer_kv, indexer_key_i8, indexer_key_scale_f32);
        auto indexer_key_scale_f16 = infinilm::runtime::Tensor::empty(
            runtime, indexer_key_scale_f32->shape(),
            infinilm::runtime::DataType::kFloat16);
        if (!skip_compressed_scatter)
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
            indexer_key_scale_f32, indexer_key_scale_f16);
        if (std::getenv("INFINILM_DIAG_SETADDR_COMPRESS") != nullptr) {
            std::fprintf(stderr,
                "IDX_PTRS layer=%zu key_lo=%p key_row=%p scale_row=%p upd_key=%p upd_scale=%p\n",
                layer_idx, (void*)indexer_key_cache->data(),
                (void*)indexer_key_cache->narrow({{0, 0, 1}})->data(),
                (void*)indexer_scale_cache->narrow({{0, 0, 1}})->data(),
                (void*)indexer_key_i8->data(), (void*)indexer_key_scale_f16->data());
            std::fprintf(stderr,
                "IDX_INSTANTIATE ratio=%zu rows=%zu key=[%zu,%zu,%zu,%zu] scale=[%zu,%zu,%zu] slots=[%zu,%zu]\n",
                compress_ratio, rows,
                indexer_key_cache->size(0), indexer_key_cache->size(1),
                indexer_key_cache->size(2), indexer_key_cache->size(3),
                indexer_scale_cache->size(0), indexer_scale_cache->size(1), indexer_scale_cache->size(2),
                compress_slots->size(0), compress_slots->size(1));
            std::fflush(stderr);
        }
        if (!skip_compressed_scatter && cmp_slot_filter.slots)
        {
            auto key_updates = cmp_slot_filter.source_rows.empty()
                                   ? indexer_key_i8
                                   : gather_compressed_updates(
                                         runtime, indexer_key_i8,
                                         cmp_slot_filter.source_rows);
            auto scale_updates = cmp_slot_filter.source_rows.empty()
                                     ? indexer_key_scale_f16
                                     : gather_compressed_updates(
                                           runtime, indexer_key_scale_f16,
                                           cmp_slot_filter.source_rows);
            auto &key_cache_2d = indexer_key_cache;
            auto &scale_cache_2d = indexer_scale_cache;
            infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
                runtime, infini::ops::ScatterNdUpdateV2::DefaultConfig(runtime.device().type()),
                key_cache_2d, cmp_slot_filter.slots, key_updates);
            infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
                runtime, infini::ops::ScatterNdUpdateV2::DefaultConfig(runtime.device().type()),
                scale_cache_2d, cmp_slot_filter.slots, scale_updates);
        }

        auto indexer_weights_f16 = infinilm::runtime::Tensor::empty(
            runtime, indexer_weights->shape(), infinilm::runtime::DataType::kFloat16);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
            indexer_weights, indexer_weights_f16);
        infinilm::runtime::Tensor qli_metadata;
        if (requests == 1) {
            const size_t qli_key_length =
                metadata.first_total_sequence_length.value_or(max_kv);
            auto &qli_states = forward_context.deepseek_v4_qli_metadata;
            // All ratio-4 layers share identical QLI scheduling geometry. A
            // single stable buffer also lets graph replay refresh it once pe
            // decode step.
            // Key the shared schedule by query rows: each captured decode
            // batch size needs its own host-side scheduling geometry.
            auto [qli_state_it, inserted] = qli_states.try_emplace(
                query->size(0),
                std::make_shared<
                    infinilm::global_state::DeepseekV4QliMetadataState>());
            auto qli_state = qli_state_it->second;
            qli_state->query_length = query->size(0);
            const size_t scheduled_query_length =
                std::getenv("INFINILM_QLI_QUERY1") != nullptr
                    ? 1
                    : qli_state->query_length;
            if (inserted) {
                qli_state->tensor = make_qli_metadata(
                    runtime, scheduled_query_length, qli_key_length,
                    requests);
                qli_state->refresh =
                    [runtime_ptr = &runtime,
                     tensor = qli_state->tensor,
                     query_length = scheduled_query_length,
                     requests](
                        size_t key_length) {
                        refresh_qli_metadata(
                            *runtime_ptr, tensor, query_length, key_length,
                            requests);
                    };
            } else if (!qli_state->pre_uploaded
                       && qli_state->last_key_length != qli_key_length
                       && runtime.graphCaptureState()
                              == infinilm::execution::graph::GraphManager::
                                  CaptureState::kInactive) {
                // Only refresh when geometry actually changes. Repeated H2D
                // copies from concurrent rank workers trigger ACL 507015.
                qli_state->refresh(qli_key_length);
                qli_state->last_key_length = qli_key_length;
            }
            qli_metadata = qli_state->tensor;
        } else if (std::getenv("INFINILM_ENABLE_VENDOR_QLI") == nullptr) {
            // Batched prefill uses the host schedule; decode took the branch above.
            const size_t qli_key_length =
                metadata.first_total_sequence_length.value_or(max_kv);
            auto &qli_states = forward_context.deepseek_v4_qli_metadata;
            // Key the shared schedule by query rows: each captured decode
            // batch size needs its own host-side scheduling geometry.
            auto [qli_state_it, inserted] = qli_states.try_emplace(
                query->size(0),
                std::make_shared<
                    infinilm::global_state::DeepseekV4QliMetadataState>());
            auto qli_state = qli_state_it->second;
            qli_state->query_length = query->size(0);
            const size_t scheduled_query_length =
                std::getenv("INFINILM_QLI_QUERY1") != nullptr
                    ? 1
                    : qli_state->query_length;
            if (inserted) {
                qli_state->tensor = make_qli_metadata(
                    runtime, scheduled_query_length, qli_key_length,
                    requests);
                qli_state->refresh =
                    [runtime_ptr = &runtime,
                     tensor = qli_state->tensor,
                     query_length = scheduled_query_length,
                     requests](
                        size_t key_length) {
                        refresh_qli_metadata(
                            *runtime_ptr, tensor, query_length, key_length,
                            requests);
                    };
            }
            qli_metadata = qli_state->tensor;
        } else {
            // Batched sequences have independent causal ranges; use the vendo
            // metadata kernel, which recomputes per replay as a host segment.
            qli_metadata = infinilm::runtime::Tensor::empty(
                runtime, {size_t{1024}},
                infinilm::runtime::DataType::kInt32);
            infinilm::execution::submit<
                infini::ops::VllmQuantLightningIndexerMetadata>(
                runtime,
                infini::ops::VllmQuantLightningIndexerMetadata::DefaultConfig(
                    runtime.device().type()),
                qli_metadata, query_lengths,
                *metadata.total_sequence_lengths,
                static_cast<int64_t>(indexer_heads), int64_t{1},
                static_cast<int64_t>(indexer_head_dim), int64_t{2}, int64_t{2},
                static_cast<int64_t>(requests),
                static_cast<int64_t>(packed_decode ? 1 : max_query),
                static_cast<int64_t>(max_kv), std::string{"TND"},
                std::string{"PA_BBND"}, static_cast<int64_t>(index_topk),
                int64_t{3}, std::numeric_limits<int64_t>::max(),
                std::numeric_limits<int64_t>::max(), int64_t{4});
        }
        compressed_sparse_indices = infinilm::runtime::Tensor::empty(
            runtime, {query->size(0), 1, index_topk},
            infinilm::runtime::DataType::kInt32);
        infinilm::execution::submit<infini::ops::VllmQuantLightningIndexer>(
            runtime,
            infini::ops::VllmQuantLightningIndexer::DefaultConfig(runtime.device().type()),
            compressed_sparse_indices, empty_bf16,
            indexer_query_i8_flat->view(
                {query->size(0), indexer_heads, indexer_head_dim}),
            indexer_key_cache, indexer_weights_f16,
            indexer_query_scale_f16->view({query->size(0), indexer_heads}),
            indexer_scale_cache, qli_cmp_residual_k, qli_cu_seqlens_q,
            qli_seqused_k, compressed_block_table, qli_metadata, int64_t{2},
            int64_t{2},
            std::string{"TND"}, std::string{"PA_BBND"},
            static_cast<int64_t>(index_topk), int64_t{3},
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(), int64_t{4}, false);
    }

    auto &sas_states = forward_context.deepseek_v4_sas_metadata;
    auto [sas_state_it, sas_inserted] = sas_states.try_emplace(
        compress_ratio,
        std::make_shared<
            infinilm::global_state::DeepseekV4SasMetadataState>());
    auto sas_state = sas_state_it->second;
    if (sas_inserted || !sas_state->tensor) {
        sas_state->tensor = infinilm::runtime::Tensor::empty(
            runtime, {1024}, infinilm::runtime::DataType::kInt32);
    }
    if (!sas_state->ready) {
    infinilm::execution::submit<infini::ops::SparseAttnSharedkvMetadata>(
        runtime, infini::ops::SparseAttnSharedkvMetadata::DefaultConfig(runtime.device().type()),
        sas_state->tensor, *metadata.input_offsets, cu_seqlens_ori_kv,
        empty_i32, seqused_q, *metadata.total_sequence_lengths,
        static_cast<int64_t>(local_heads), int64_t{1},
        static_cast<int64_t>(head_dim),
        static_cast<int64_t>(requests),
        static_cast<int64_t>(max_query), static_cast<int64_t>(max_kv),
        int64_t{0}, compress_ratio == 4 ? static_cast<int64_t>(index_topk) : int64_t{0},
        static_cast<int64_t>(compress_ratio), int64_t{4}, int64_t{3},
        kOriWinLeft, int64_t{0}, std::string{"TND"},
        std::string{"PA_ND"}, true, true);
        sas_state->ready = true;
    }
    auto sas_metadata = sas_state->tensor;
    if (std::getenv("INFINILM_DIAG_SASDUMP") != nullptr) {
        try {
            auto h_sas = sas_state->tensor->to(runtime, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            const int32_t *sa = reinterpret_cast<const int32_t*>(h_sas->data());
            std::string s; char b[32];
            std::snprintf(b, sizeof b, "SASV L=%zu r=%zu sas=", layer_idx, compress_ratio); s += b;
            for (size_t i = 0; i < h_sas->numel() && i < 48; ++i) {
                std::snprintf(b, sizeof b, "%d,", (int)sa[i]); s += b;
            }
            std::fprintf(stderr, "%s\n", s.c_str());
        } catch (const std::exception &e) { std::fprintf(stderr, "SASV threw %s\n", e.what()); }
        std::fflush(stderr);
    }
    if (std::getenv("INFINILM_DIAG_SMDUMP") != nullptr) {
        try {
            auto h_slots = compress_slots->to(runtime, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            auto h_sas = sas_state->tensor->to(runtime, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            auto h_sin = compress_sin->to(runtime, infinilm::runtime::Device{
                infinilm::runtime::Device::Type::kCpu});
            const int32_t *sl = reinterpret_cast<const int32_t*>(h_slots->data());
            const int32_t *sa = reinterpret_cast<const int32_t*>(h_sas->data());
            const float *sn = reinterpret_cast<const float*>(h_sin->data());
            std::string s;
            char b[256];
            std::snprintf(b, sizeof b, "SMDUMP L=%zu r=%zu rows=%zu skip=%d slots=",
                layer_idx, compress_ratio, rows, (int)skip_compressed_scatter);
            s += b;
            for (size_t i = 0; i < h_slots->numel(); ++i) {
                std::snprintf(b, sizeof b, "%d,", (int)sl[i]); s += b;
            }
            s += " sin0=";
            std::snprintf(b, sizeof b, "%.5f", h_sin->numel() ? sn[0] : 0.0f); s += b;
            s += " sas=";
            for (size_t i = 0; i < h_sas->numel() && i < 24; ++i) {
                std::snprintf(b, sizeof b, "%d,", (int)sa[i]); s += b;
            }
            std::fprintf(stderr, "%s\n", s.c_str());
        } catch (const std::exception &e) {
            std::fprintf(stderr, "SMDUMP threw %s\n", e.what());
        }
        std::fflush(stderr);
    }

    auto output = infinilm::runtime::Tensor::empty(
        runtime, query->shape(), query->dtype());
    infinilm::execution::submit<infini::ops::SparseAttnSharedkv>(
        runtime, infini::ops::SparseAttnSharedkv::DefaultConfig(runtime.device().type()),
        output, empty_f32, query, ori_kv, cmp_kv, empty_i32,
        compressed_sparse_indices, *metadata.block_tables,
        compressed_block_table, *metadata.input_offsets, cu_seqlens_ori_kv,
        empty_i32, empty_i32, *metadata.total_sequence_lengths, sinks,
        sas_metadata, 1.0 / std::sqrt(static_cast<double>(head_dim)),
        static_cast<int64_t>(compress_ratio), int64_t{4}, int64_t{3},
        static_cast<int64_t>(ori_kv->stride(0)),
        static_cast<int64_t>(cmp_kv->stride(0)), kOriWinLeft, int64_t{0},
        std::string{"TND"}, std::string{"PA_ND"}, false);
    v4_checkpoint("SparseAttnSharedkv", layer_idx, compress_ratio, rows, forward_context);
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, output);
    return output;
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
hc_pre(infinilm::runtime::Runtime &runtime,
       const infinilm::runtime::Tensor &x,
       const infinilm::runtime::Tensor &hc_fn,
       const infinilm::runtime::Tensor &hc_scale,
       const infinilm::runtime::Tensor &hc_base,
       int64_t hc_mult, int64_t sinkhorn_iters, double norm_eps, double hc_eps) {
    if (!x || (x->ndim() != 3 && x->ndim() != 4)) {
        throw std::invalid_argument("DeepseekV4 HC input must be rank 3 or 4");
    }
    const auto shape = x->shape();
    const size_t d = shape.back();
    const bool stream_input = x->ndim() == 4;
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    infinilm::runtime::Tensor y, post, comb;
    if (stream_input) {
        if (shape[2] != static_cast<size_t>(hc_mult)) {
            throw std::invalid_argument("DeepseekV4 HC stream dimension mismatch");
        }
        y = infinilm::runtime::Tensor::empty(runtime, {batch, seq, d}, x->dtype());
    } else {
        y = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    }
    post = infinilm::runtime::Tensor::empty(runtime, {batch, seq, static_cast<size_t>(hc_mult)}, infinilm::runtime::DataType::kFloat32);
    comb = infinilm::runtime::Tensor::empty(runtime, {batch, seq, static_cast<size_t>(hc_mult), static_cast<size_t>(hc_mult)}, infinilm::runtime::DataType::kFloat32);
    if (std::getenv("INFINILM_V4_HC_FALLBACK") != nullptr) {
        if (stream_input) {
            auto first_stream = x->narrow({{2, 0, 1}});
            first_stream = first_stream->squeeze(2);
            first_stream = first_stream->contiguous(runtime);
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                first_stream, false, y);
        } else if (x->numel()) {
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                x, false, y);
        }
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            post, 0.0, post);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            comb, 0.0, comb);
        return {y, post, comb};
    }
    if (std::getenv("INFINILM_DIAG_HCSHAPE") != nullptr) {
        const size_t m = x->numel() / (stream_input ? static_cast<size_t>(hc_mult) * d : d);
        const size_t hcm = static_cast<size_t>(hc_mult);
        hc_diag_validate("pre.x", x, stream_input ? 4 : 3, batch, seq,
                         stream_input ? hcm : 0, d, 0);
        hc_diag_validate("pre.y", y, stream_input ? 3 : 3, batch, seq, d, 0, 0);
        hc_diag_validate("pre.post", post, 3, batch, seq, hcm, 0, 0);
        hc_diag_validate("pre.comb", comb, 4, batch, seq, hcm, hcm, 0);
        hc_diag_validate("pre.fn", hc_fn, 2, 24, 4 * d, 0, 0, 0);
        hc_diag_validate("pre.scale", hc_scale, 1, 3, 0, 0, 0, 0);
        hc_diag_validate("pre.base", hc_base, 1, 24, 0, 0, 0, 0);
        std::fprintf(stderr, "HCSHAPE pre.m=%zu d=%zu sink=%ld\n", m, d, (long)sinkhorn_iters);
        std::fflush(stderr);
    }
    infinilm::execution::submit<infini::ops::HcPre>(
        runtime, infini::ops::HcPre::DefaultConfig(runtime.device().type()),
        y, post, comb, x, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
    if (std::getenv("INFINILM_V4_HC_FALLBACK") == nullptr
        && std::getenv("INFINILM_DIAG_HCPRE") != nullptr) {
        static std::atomic<long> hcpre_no{0};
        char hb[256];
        int hm = std::snprintf(hb, sizeof hb, "HCPRE n=%ld x=", hcpre_no.fetch_add(1));
        for (size_t d = 0; d < x->ndim(); ++d) hm += std::snprintf(hb + hm, sizeof hb - hm, "%s%zu", d ? "," : "", x->size(d));
        hm += std::snprintf(hb + hm, sizeof hb - hm, " y=");
        for (size_t d = 0; d < y->ndim(); ++d) hm += std::snprintf(hb + hm, sizeof hb - hm, "%s%zu", d ? "," : "", y->size(d));
        hm += std::snprintf(hb + hm, sizeof hb - hm, "\n");
        std::fwrite(hb, 1, (size_t)hm, stderr); std::fflush(stderr);
    }
    return {y, post, comb};
}


infinilm::runtime::Tensor hc_post(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &x,
                                  const infinilm::runtime::Tensor &residual,
                                  const infinilm::runtime::Tensor &post,
                                  const infinilm::runtime::Tensor &comb) {
    auto out = infinilm::runtime::Tensor::empty(runtime, residual->shape(), residual->dtype());
    if (std::getenv("INFINILM_V4_HC_FALLBACK") != nullptr) {
        const auto &shape = residual->shape();
        auto broadcast = v4_broadcast_materialized(
            runtime, x, {static_cast<int64_t>(shape[0]), static_cast<int64_t>(shape[1]), 4, static_cast<int64_t>(shape[3])});
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            residual, broadcast, out);
        return out;
    }
    if (std::getenv("INFINILM_DIAG_HCSHAPE") != nullptr) {
        const size_t b = residual->size(0), sq = residual->size(1), dd = residual->size(3);
        hc_diag_validate("post.x", x, 3, b, sq, dd, 0, 0);
        hc_diag_validate("post.res", residual, 4, b, sq, 4, dd, 0);
        hc_diag_validate("post.out", out, 4, b, sq, 4, dd, 0);
        hc_diag_validate("post.post", post, 3, b, sq, 4, 0, 0);
        hc_diag_validate("post.comb", comb, 4, b, sq, 4, 4, 0);
        std::fprintf(stderr, "HCSHAPE post.m=%zu d=%zu\n", x->numel() / (dd ? dd : 1), dd);
        std::fflush(stderr);
    }
    infinilm::execution::submit<infini::ops::HcPost>(
        runtime, infini::ops::HcPost::DefaultConfig(runtime.device().type()),
        out, x, residual, post, comb);
    if (std::getenv("INFINILM_DIAG_HCPOST") != nullptr) {
        static std::atomic<long> hcp_no{0};
        std::fprintf(stderr, "HCPOST n=%ld xndim=%zu x=[%zu,%zu,%zu] res=[%zu,%zu,%zu,%zu] \n",
                     hcp_no.fetch_add(1), x->ndim(),
                     x->size(0), x->size(1), x->size(2),
                     residual->size(0), residual->size(1), residual->size(2), residual->size(3));
        std::fflush(stderr);
    }
    return out;
}

infinilm::runtime::Tensor apply_hc_head(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &hc_fn,
    const infinilm::runtime::Tensor &hc_scale,
    const infinilm::runtime::Tensor &hc_base,
    const infinilm::runtime::Tensor &rms_weight,
    double eps) {
    if (!x || (x->ndim() != 3 && x->ndim() != 4)) {
        throw std::invalid_argument(
            "DeepseekV4 HC head input must be [tokens, streams, hidden] or "
            "[batch, seq, streams, hidden]");
    }
    const auto shape = x->shape();
    const size_t hidden = shape.back();
    const size_t streams = shape[shape.size() - 2];
    const size_t rows = x->numel() / (streams * hidden);
    auto flat = x->view({rows, streams, hidden});
    auto output = infinilm::runtime::Tensor::empty(
        runtime, {rows, hidden}, x->dtype());
    infinilm::execution::submit<infini::ops::DeepseekV4HcHead>(
        runtime,
        infini::ops::DeepseekV4HcHead::DefaultConfig(runtime.device().type()),
        output, flat, hc_fn, hc_scale, hc_base, rms_weight, eps);
    if (x->ndim() == 4) {
        return output->view({shape[0], shape[1], hidden});
    }
    return output;
}

} // namespace

DeepseekV4MLA::DeepseekV4MLA(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> config,
                             size_t layer_idx,
                             const engine::distributed::RankInfo &rank_info,
                             backends::AttentionBackend attention_backend,
                             const layers::moe::EPConfig &,
                             std::shared_ptr<infinilm::layers::RoPE> rope)
    : layer_idx_(layer_idx) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const auto dtype = config->get_dtype();
    const auto q = w8a8_quant(config);
    const size_t hidden = config->get<size_t>("hidden_size");
    const size_t q_lora = config->get<size_t>("q_lora_rank");
    const size_t heads = config->get<size_t>("num_attention_heads");
    const size_t head_dim = config->get<size_t>("head_dim");
    const size_t o_groups = config->get<size_t>("o_groups");
    const size_t o_lora = config->get<size_t>("o_lora_rank");
    // wo_a is a ColumnParallelLinear whose output rows are o_groups * o_lora
    // (the checkpoint stores it as [o_groups * o_lora, local_heads * head_dim]).
    // Only that combined width has to be shardable across TP; o_groups itself is
    // a grouping factor of the latent output and does not have to divide TP.
    // (TP=16 with o_groups=8, o_lora=1024 -> 8192 rows -> 512 rows per rank.)
    const size_t tp = static_cast<size_t>(rank_info.tp_size);
    if (rank_info.tp_size <= 0 || heads % tp != 0
        || (o_groups * o_lora) % tp != 0) {
        throw std::invalid_argument("DeepseekV4 MLA heads and o_groups*o_lora_rank must divide TP size");
    }
    const size_t local_heads = heads / static_cast<size_t>(rank_info.tp_size);
    const auto &config_json = config->get_config_json();
    if (config_json.contains("compress_ratios") && layer_idx < config_json["compress_ratios"].size()) {
        compress_ratio_ = config_json["compress_ratios"][layer_idx].get<size_t>();
    }
    wq_a_ = bind_child("wq_a", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, q_lora, q, false, dtype));
    q_norm_ = bind_child("q_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, q_lora, config->get<double>("rms_norm_eps"), dtype));
    wq_b_ = bind_child("wq_b", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
        runtime, q_lora, heads * head_dim, q, false, dtype,
        rank_info.tp_rank, rank_info.tp_size, static_cast<int>(heads)));
    wkv_ = bind_child("wkv", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, head_dim, q, false, dtype));
    kv_norm_ = bind_child("kv_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim, config->get<double>("rms_norm_eps"), infinilm::runtime::DataType::kFloat32));
    // wo_a maps the attention output block (local_heads * head_dim here, which at the
    // reference tp_size of 8 covers the checkpoint's o_groups * head_dim = 4096 wide
    // input) onto the latent o_groups * o_lora space. When tp_size splits heads finer
    // than the checkpoint grouping, forward() gathers every rank's head block into the
    // full 4096-wide activation and only this rank's o_groups * o_lora / tp rows of the
    // checkpoint are loaded.
    tp_rank_ = static_cast<size_t>(rank_info.tp_rank);
    tp_size_ = static_cast<size_t>(rank_info.tp_size);
    tp_comm_ = rank_info.comm;
    wo_a_ = bind_child("wo_a", std::make_shared<infinilm::nn::WoALinear>(
        runtime, o_groups * head_dim, o_groups * o_lora, dense_quant(), false, dtype,
        rank_info.tp_rank, rank_info.tp_size));
    wo_b_ = bind_child("wo_b", std::make_shared<infinilm::layers::linear::RowParallelLinear>(
        runtime, o_groups * o_lora, hidden, dense_quant(), false, dtype,
        rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
    if (compress_ratio_ > 1) {
        // Ratio 4 retains the full latent rank and carries the sparse-attention indexer.
        // Ratio 128 uses the half-rank compressed stream and has no indexer tensors.
        const size_t compressed_rank = compress_ratio_ == 128 ? q_lora / 2 : q_lora;
        compressor_ape_ = infinilm::weights::Weight(runtime, {compress_ratio_, compressed_rank}, infinilm::runtime::DataType::kFloat32);
        compressor_wkv_ = infinilm::weights::Weight(runtime, {compressed_rank, hidden}, dtype);
        compressor_wgate_ = infinilm::weights::Weight(runtime, {compressed_rank, hidden}, dtype);
        // Vendor Compressor kernel accepts normWeight only as FP32.
        compressor_norm_ = infinilm::weights::Weight(
            runtime, {head_dim}, infinilm::runtime::DataType::kFloat32);
        bind_weight("compressor.ape", compressor_ape_);
        bind_weight("compressor.wkv.weight", compressor_wkv_);
        bind_weight("compressor.wgate.weight", compressor_wgate_);
        bind_weight("compressor.norm.weight", compressor_norm_);
        if (compress_ratio_ == 4) {
            indexer_heads_ = config->get_or<size_t>("index_n_heads", heads);
            indexer_head_dim_ = config->get_or<size_t>("index_head_dim", head_dim / 4);
            index_topk_ = config->get_or<size_t>("index_topk", 512);
            const size_t indexer_coff = head_dim / indexer_head_dim_;
            indexer_wq_b_ = bind_child("indexer.wq_b", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, q_lora, indexer_heads_ * indexer_head_dim_, q, false, dtype));
            indexer_weights_proj_ = bind_child("indexer.weights_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, indexer_heads_, dense_quant(), false, dtype));
            indexer_ape_ = infinilm::weights::Weight(runtime, {compress_ratio_, q_lora / indexer_coff}, infinilm::runtime::DataType::kFloat32);
            indexer_wkv_ = infinilm::weights::Weight(runtime, {q_lora / indexer_coff, hidden}, dtype);
            indexer_wgate_ = infinilm::weights::Weight(runtime, {q_lora / indexer_coff, hidden}, dtype);
            // Vendor Compressor accepts normWeight only as FP32; the
            // checkpoint stores indexer.compressor.norm.weight as F32 [128].
            indexer_norm_ = infinilm::weights::Weight(
                runtime, {indexer_head_dim_},
                infinilm::runtime::DataType::kFloat32);
            bind_weight("indexer.compressor.ape", indexer_ape_);
            bind_weight("indexer.compressor.wkv.weight", indexer_wkv_);
            bind_weight("indexer.compressor.wgate.weight", indexer_wgate_);
            bind_weight("indexer.compressor.norm.weight", indexer_norm_);
        }
    }
    local_heads_ = local_heads;
    head_dim_ = head_dim;
    o_groups_ = o_groups;
    o_lora_ = o_lora;
    model_dtype_ = dtype;
    attention_backend_ = attention_backend;
    rope_ = std::move(rope);
    if (!rope_) {
        throw std::invalid_argument("DeepseekV4 MLA requires shared RoPE");
    }
    q_head_norm_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {head_dim}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        q_head_norm_weight_, 1.0, q_head_norm_weight_);
    attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
        local_heads, head_dim, 1.0f / std::sqrt(static_cast<float>(head_dim)), 1,
        cache_index(layer_idx, CacheSlot::SlidingWindow),
        infinilm::runtime::Tensor{}, infinilm::runtime::Tensor{}, attention_backend_,
        config->get_kv_quant_scheme(), std::vector<int64_t>{128, 0});
    attn_sink_ = infinilm::weights::Weight(
        runtime, {heads}, infinilm::runtime::DataType::kFloat32,
        0, rank_info.tp_rank, rank_info.tp_size);
    bind_weight("attn_sink", attn_sink_);
}

infinilm::runtime::Tensor DeepseekV4MLA::forward(const infinilm::runtime::Tensor &positions,
                                                   const infinilm::runtime::Tensor &hidden_states,
                                                   infinilm::global_state::ForwardContext &forward_context,
                                                   const infinilm::runtime::Tensor &hidden_packed,
                                                   const infinilm::runtime::Tensor &hidden_scale) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden = hidden_states;
    const auto hshape = hidden->shape();
    if (hshape.size() != 3) throw std::invalid_argument("DeepseekV4 MLA expects [batch, seq, hidden]");
    const size_t batch = hshape[0];
    const size_t seq = hshape[1];
    auto hidden_flat = hidden->view({batch * seq, hshape[2]});
    auto q_a = hidden_packed
        ? wq_a_->forward_quantized(runtime, hidden_packed, hidden_scale)
        : wq_a_->forward(runtime, hidden_flat);
    auto [q_latent_packed, q_latent_scale] = rms_norm_dynamic_quant(
        runtime, q_a, q_norm_->weight(), q_norm_->eps());
    auto q_linear = wq_b_->forward_quantized(
        runtime, q_latent_packed, q_latent_scale);
    auto q_norm_input = q_linear->view({batch * seq * local_heads_, head_dim_});
    auto q_norm_output = infinilm::runtime::Tensor::empty(
        runtime, q_norm_input->shape(), q_norm_input->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        q_norm_input, q_head_norm_weight_,
        static_cast<float>(1e-6), q_norm_output);
    q_linear = q_norm_output->view({batch, seq, local_heads_ * head_dim_});
    if (layer_idx_ == 0 && std::getenv("INFINILM_V4_DEBUG_STATS") != nullptr) {
        auto last_hidden = hidden_flat->narrow(
            {{0, batch * seq - 1, 1}})->contiguous(runtime);
        auto last_q_latent = q_norm_->forward(
            runtime, wq_a_->forward(runtime, last_hidden));
        auto last_q_linear = wq_b_->forward(runtime, last_q_latent)
            ->view({local_heads_, head_dim_});
        auto last_q_norm = infinilm::runtime::Tensor::empty(
            runtime, last_q_linear->shape(), last_q_linear->dtype());
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            last_q_linear, q_head_norm_weight_, static_cast<float>(1e-6),
            last_q_norm);
        v4_debug_stats(runtime, last_q_norm, "layer0.q_last_individual");
    }
    auto kv_linear = kv_norm_->forward(
        runtime,
        hidden_packed ? wkv_->forward_quantized(runtime, hidden_packed, hidden_scale)
                       : wkv_->forward(runtime, hidden_flat));
    const bool paged = attention_backend_ != backends::AttentionBackend::STATIC_ATTN;
    infinilm::runtime::Tensor q, k, v;
    if (paged) {
        q = q_linear->view({seq, local_heads_, head_dim_});
        k = kv_linear->view({seq, 1, head_dim_});
        v = kv_linear->view({seq, 1, head_dim_});
    } else {
        q = q_linear->view({batch, seq, local_heads_, head_dim_});
        k = kv_linear->view({batch, seq, 1, head_dim_});
        v = kv_linear->view({batch, seq, 1, head_dim_});
    }
    const size_t rope_dim = std::min<size_t>(64, head_dim_);
    auto pos = positions;
    if (paged && pos->ndim() == 2) pos = pos->view({pos->numel()});
    infinilm::runtime::Tensor rope_positions;
    const auto &rope_offsets = forward_context.attn_metadata.input_offsets;
    if (rope_offsets && rope_offsets.value()->size(0) > 2
        && static_cast<size_t>(pos->numel()) + 1
               == rope_offsets.value()->size(0)) {
        // Packed decode: one new token per request at independent positions.
        rope_positions = pos;
    }
    infinilm::runtime::Tensor q_rope;
    infinilm::runtime::Tensor k_rope;
    const bool ascend_partial_rope =
        paged && runtime.device().type() == infinilm::runtime::Device::Type::kAscend;
    if (ascend_partial_rope) {
        const size_t start_position = forward_context.attn_metadata
            .first_past_sequence_length.value_or(0);
        q_rope = q->contiguous(runtime);
        k_rope = k->contiguous(runtime);
        apply_v4_partial_rope(
            runtime, q_rope, rope_, forward_context, start_position, rope_positions, false);
        apply_v4_partial_rope(
            runtime, k_rope, rope_, forward_context, start_position, rope_positions, false);
    } else {
        auto q_rot = q->narrow({
            {q->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        auto k_rot = k->narrow({
            {k->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        q_rot = rope_->forward(runtime, q_rot, pos, true);
        k_rot = rope_->forward(runtime, k_rot, pos, true);
        auto q_main = q->narrow({
            {q->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        auto k_main = k->narrow({
            {k->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        q_rope = v4_cat_alloc(
            runtime, {q_main, q_rot}, q->ndim() - 1, q->shape());
        k_rope = v4_cat_alloc(
            runtime, {k_main, k_rot}, k->ndim() - 1, k->shape());
    }
    if (layer_idx_ == 0) {
        const auto past = forward_context.attn_metadata
            .first_past_sequence_length.value_or(0);
        const std::string suffix = ".past" + std::to_string(past);
        v4_debug_stats(runtime,
                       q_rope->view({seq, local_heads_ * head_dim_}),
                       "layer0.q_rope" + suffix);
        v4_debug_stats(runtime, k_rope->view({seq, head_dim_}),
                       "layer0.k_rope" + suffix);
    }
    infinilm::runtime::Tensor attn_out;
    if (attention_backend_ != backends::AttentionBackend::STATIC_ATTN) {
        infinilm::runtime::Tensor sinks = attn_sink_;
        if (compress_ratio_ <= 1) {
            attn_out = sparse_shared_kv_attention(
                runtime, q_rope, k_rope, layer_idx_, local_heads_, head_dim_,
                sinks, forward_context);
        } else {
            infinilm::runtime::Tensor indexer_query;
            infinilm::runtime::Tensor indexer_weights;
            if (compress_ratio_ == 4) {
                auto indexer_q = indexer_wq_b_->forward_quantized(
                    runtime, q_latent_packed, q_latent_scale)
                    ->view({seq, indexer_heads_, indexer_head_dim_});
                const size_t indexer_rope_dim = std::min<size_t>(
                    rope_->rotary_dim(), indexer_head_dim_);
                if (ascend_partial_rope) {
                    indexer_query = indexer_q->contiguous(runtime);
                    const size_t start_position = forward_context.attn_metadata
                        .first_past_sequence_length.value_or(0);
                    apply_v4_partial_rope(
                        runtime, indexer_query, rope_, forward_context, start_position, rope_positions, false);
                } else {
                    auto indexer_q_rot = indexer_q->narrow({
                        {indexer_q->ndim() - 1,
                         indexer_head_dim_ - indexer_rope_dim,
                         indexer_rope_dim}})->contiguous(runtime);
                    indexer_q_rot = rope_->forward(
                        runtime, indexer_q_rot, pos, true);
                    auto indexer_q_main = indexer_q->narrow({
                        {indexer_q->ndim() - 1, 0,
                         indexer_head_dim_ - indexer_rope_dim}})->contiguous(runtime);
                    indexer_query = v4_cat_alloc(
                        runtime, {indexer_q_main, indexer_q_rot},
                        indexer_q->ndim() - 1, indexer_q->shape());
                }
                indexer_weights = indexer_weights_proj_->forward(
                    runtime, hidden_flat)->view({seq, indexer_heads_});
            }
            attn_out = compressed_sparse_shared_kv_attention(
                runtime, q_rope, k_rope, hidden, pos, indexer_query,
                indexer_weights, layer_idx_, local_heads_, head_dim_,
                compress_ratio_, indexer_heads_, indexer_head_dim_,
                index_topk_, sinks,
                static_cast<infinilm::runtime::Tensor>(compressor_ape_),
                static_cast<infinilm::runtime::Tensor>(compressor_wkv_),
                static_cast<infinilm::runtime::Tensor>(compressor_wgate_),
                static_cast<infinilm::runtime::Tensor>(compressor_norm_),
                static_cast<infinilm::runtime::Tensor>(indexer_ape_),
                static_cast<infinilm::runtime::Tensor>(indexer_wkv_),
                static_cast<infinilm::runtime::Tensor>(indexer_wgate_),
                static_cast<infinilm::runtime::Tensor>(indexer_norm_),
                rope_, forward_context);
        }
    } else {
        attn_out = attn_->forward(q_rope, k_rope, v, forward_context);
    }
    if (layer_idx_ == 0) {
        const auto past = forward_context.attn_metadata
            .first_past_sequence_length.value_or(0);
        v4_debug_stats(runtime,
                       attn_out->view({seq, local_heads_ * head_dim_}),
                       "layer0.attn_raw.past" + std::to_string(past));
    }
    if (ascend_partial_rope) {
        const size_t start_position = forward_context.attn_metadata
            .first_past_sequence_length.value_or(0);
        apply_v4_partial_rope(
            runtime, attn_out, rope_, forward_context, start_position, rope_positions, true);
    } else if (paged) {
        auto output_rot = attn_out->narrow({
            {attn_out->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        output_rot = rope_->inverse(runtime, output_rot, pos, true);
        auto output_main = attn_out->narrow({
            {attn_out->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        attn_out = v4_cat_alloc(runtime, {output_main, output_rot},
                                attn_out->ndim() - 1, attn_out->shape());
    }
    if (layer_idx_ == 0) {
        const auto past = forward_context.attn_metadata
            .first_past_sequence_length.value_or(0);
        v4_debug_stats(runtime,
                       attn_out->view({seq, local_heads_ * head_dim_}),
                       "layer0.attn_inverse.past" + std::to_string(past));
    }
    const size_t rows = attn_out->numel() / (local_heads_ * head_dim_);
    auto attn_flat = attn_out->view({rows, local_heads_ * head_dim_});
    auto projected = [&]() {
        // Reference layout (tp_size == o_groups): the local head block is already the
        // checkpoint's full 4096-wide attention output, so the rows shard directly.
        if (tp_size_ == local_heads_) {
            return wo_a_->forward(runtime, attn_flat);
        }
        // Finer TP split (tp_size_ > o_groups_): wo_a consumes the whole
        // o_groups * head_dim = 4096 wide activation while only its rows are sharded.
        // The checkpoint groups the attention heads into o_groups buckets of
        // o_groups * head_dim / o_groups = full_width / o_groups elements; this TP
        // split assigns tp_size_ / o_groups_ consecutive ranks to one bucket, so a
        // rank only needs the concatenation of its own bucket, not all ranks.
        const size_t local_width = local_heads_ * head_dim_;
        const size_t full_width = o_groups_ * head_dim_;
        if (o_groups_ == 0 || tp_size_ % o_groups_ != 0
            || (tp_size_ / o_groups_) * local_width != full_width) {
            throw std::invalid_argument(
                "DeepseekV4 wo_a bucket geometry (tp / o_groups * local_heads * head_dim) must equal o_groups * head_dim");
        }
        const size_t ranks_per_group = tp_size_ / o_groups_;
        const size_t group = tp_rank_ / ranks_per_group;
        static const bool woa_time = (std::getenv("INFINILM_DIAG_WOATIME") != nullptr);
        const auto t_alloc0 = std::chrono::steady_clock::now();
        auto gathered = infinilm::runtime::Tensor::empty(
            runtime, {tp_size_, rows, local_width}, attn_flat->dtype());
        const auto t_alloc1 = std::chrono::steady_clock::now();
        auto attn_contig = attn_flat->contiguous(runtime);
        const auto t_contig1 = std::chrono::steady_clock::now();
        infinilm::engine::distributed::allgather_(
            runtime, gathered->view({tp_size_ * rows * local_width}),
            attn_contig->view({rows * local_width}), tp_comm_);
        if (woa_time) {
            const auto t_gather1 = std::chrono::steady_clock::now();
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                "[WOATIME] L%d rank%d rows=%zu alloc=%.2fms contig=%.2fms gather=%.2fms bytes=%zu\n",
                (int)layer_idx_, (int)tp_rank_, rows,
                ms(t_alloc0, t_alloc1), ms(t_alloc1, t_contig1), ms(t_contig1, t_gather1),
                (size_t)(tp_size_ * rows * local_width * sizeof(short)));
            std::fflush(stderr);
        }
        // Interleave this rank's own bucket into the checkpoint's contiguous
        // [rows, full_width] layout. Copy goes through aclnnInplaceCopy for strided
        // views, whose workspace scales with the element count it moves, so the
        // copy is issued in row batches to keep any single workspace allocation
        // small (~tens of MB instead of >1 GB).
        auto full = infinilm::runtime::Tensor::empty(
            runtime, {rows, full_width}, attn_flat->dtype());
        constexpr size_t kCopyRows = 128;
        for (size_t row0 = 0; row0 < rows; row0 += kCopyRows) {
            const size_t nrows = std::min(kCopyRows, rows - row0);
            for (size_t j = 0; j < ranks_per_group; ++j) {
                auto chunk = gathered->narrow({
                                  {0, group * ranks_per_group + j, 1},
                                  {1, row0, nrows}})
                                 ->view({nrows, local_width});
                auto dst = full->narrow({{0, row0, nrows}, {1, j * local_width, local_width}});
                infinilm::execution::submit<infini::ops::Copy>(
                    runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                    chunk, false, dst);
            }
        }
        // The attention output may be materialised in a wider dtype than the
        // MLA input (Float32). wo_a is a BF16 projection whose loader interprets
        // the last dim by element count, so hand it a BF16 copy of this rank's
        // 4096-wide activation instead of the widened buffer.
        const auto wo_a_dtype = wo_a_->dtype();
        if (full->dtype() != wo_a_dtype) {
            auto cast_out = infinilm::runtime::Tensor::empty(
                runtime, full->shape(), wo_a_dtype);
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
                full, cast_out);
            return wo_a_->forward(runtime, cast_out);
        }
        return wo_a_->forward(runtime, full);
    }();
    auto output = wo_b_->forward(runtime, projected);
    if (layer_idx_ == 0) {
        v4_debug_stats(runtime, output, "layer0.attn_projected");
    }
    if (paged) return output->view({1, seq, hidden_states->shape()[2]});
    return output->view({batch, seq, hidden_states->shape()[2]});
}

DeepseekV4ExpertBank::DeepseekV4ExpertBank(infinilm::runtime::Runtime &runtime,
                                               const std::shared_ptr<infinilm::config::ModelConfig> &config,
                                               const engine::distributed::RankInfo &rank_info,
                                               size_t expert_count,
                                               size_t intermediate_size,
                                               bool grouped_layout)
    : expert_count_(expert_count), grouped_layout_(grouped_layout),
      fused_w13_(v4_fused_w13_enabled()) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const size_t hidden = config->get<size_t>("hidden_size");
    const auto int8 = infinilm::runtime::DataType::kInt8;
    const auto fp32 = infinilm::runtime::DataType::kFloat32;
    const auto bf16 = infinilm::runtime::DataType::kBFloat16;
    if (intermediate_size % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("DeepseekV4 expert intermediate size must be TP divisible");
    }
    local_intermediate_size_ = intermediate_size / static_cast<size_t>(rank_info.tp_size);

    if (grouped_layout_) {
        w13_bank_ = bind_derived_weight("w13_bank", infinilm::weights::Weight(
            runtime, {expert_count, hidden, 2 * local_intermediate_size_}, int8));
        w13_scale_bank_ = bind_derived_weight("w13_scale_bank", infinilm::weights::Weight(
            runtime, {expert_count, 2 * local_intermediate_size_}, fp32));
        grouped_w2_bank_ = bind_derived_weight("w2_bank", infinilm::weights::Weight(
            runtime, {expert_count, local_intermediate_size_, hidden}, int8));
        grouped_w2_scale_bank_ = bind_derived_weight("w2_scale_bank", infinilm::weights::Weight(
            runtime, {expert_count, hidden}, bf16));
        return;
    }

    w1_bank_ = bind_derived_weight("w1_bank", infinilm::weights::Weight(
        runtime, {expert_count, intermediate_size, hidden}, int8,
        1, rank_info.tp_rank, rank_info.tp_size));
    w1_scale_bank_ = bind_derived_weight("w1_scale_bank", infinilm::weights::Weight(
        runtime, {expert_count, intermediate_size, 1}, fp32,
        1, rank_info.tp_rank, rank_info.tp_size));
    w2_bank_ = bind_derived_weight("w2_bank", infinilm::weights::Weight(
        runtime, {expert_count, hidden, intermediate_size}, int8,
        2, rank_info.tp_rank, rank_info.tp_size));
    w2_scale_bank_ = bind_derived_weight("w2_scale_bank", infinilm::weights::Weight(
        runtime, {expert_count, hidden, 1}, fp32));
    w3_bank_ = bind_derived_weight("w3_bank", infinilm::weights::Weight(
        runtime, {expert_count, intermediate_size, hidden}, int8,
        1, rank_info.tp_rank, rank_info.tp_size));
    w3_scale_bank_ = bind_derived_weight("w3_scale_bank", infinilm::weights::Weight(
        runtime, {expert_count, intermediate_size, 1}, fp32,
        1, rank_info.tp_rank, rank_info.tp_size));
}

infinilm::runtime::Tensor DeepseekV4ExpertBank::slice(
    const infinilm::weights::Weight &weight, size_t expert_index) const {
    auto tensor = static_cast<infinilm::runtime::Tensor>(weight);
    if (!tensor || tensor->ndim() < 2 || expert_index >= expert_count_) {
        throw std::invalid_argument("DeepseekV4 expert bank slice is invalid");
    }
    auto narrowed = tensor->narrow({{0, expert_index, 1}});
    infinilm::runtime::Shape shape(narrowed->shape().begin() + 1,
                                    narrowed->shape().end());
    return narrowed->view(shape);
}

void DeepseekV4ExpertBank::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool) {
    if (!grouped_layout_ || !w13_bank_) {
        return;
    }
    auto repack_to_nz = [&](infinilm::weights::Weight &bank) {
        auto weight = static_cast<infinilm::runtime::Tensor>(bank);
        const auto &shape = weight->shape();
        if (shape.size() != 3 || shape[1] % 16 != 0 || shape[2] % 32 != 0) {
            throw std::invalid_argument(
                "DeepseekV4 expert bank layout cannot be converted to NZ");
        }

        const size_t experts = shape[0];
        const size_t input_channels = shape[1];
        const size_t output_channels = shape[2];
        const size_t expert_elements = input_channels * output_channels;
        for (size_t expert = 0; expert < experts; ++expert) {
            auto source = slice(bank, expert);
            auto repacked = source
                                ->view({input_channels / 16, 16,
                                        output_channels / 32, 32})
                                ->permute({2, 0, 1, 3})
                                ->contiguous(runtime);
            slice(bank, expert)
                ->view({expert_elements})
                ->copy_from(runtime, repacked->view({expert_elements}));
            runtime.syncStream();
        }

        auto nz = weight->view({experts, output_channels / 32,
                                input_channels / 16, 16, 32});
        bank.tensor() = nz;
    };
    if (fused_w13_) {
        repack_to_nz(w13_bank_);
    }
    if (std::getenv("INFINILM_DISABLE_W2_NZ") == nullptr) {
        repack_to_nz(grouped_w2_bank_);
    }
}

DeepseekV4Expert::DeepseekV4Expert(
    const std::shared_ptr<DeepseekV4ExpertBank> &bank,
    size_t expert_index,
    const std::shared_ptr<infinilm::config::ModelConfig> &config,
    const engine::distributed::RankInfo &rank_info)
    : quantization_(config->get_quantization_method()), communicator_(rank_info.comm) {
    const auto make_weight = [&](const infinilm::runtime::Tensor &tensor,
                                 int dim, int rank, int tp_size) {
        return infinilm::weights::Weight(tensor, dim, rank, tp_size);
    };

    if (bank->grouped_layout_) {
        const size_t local_i = bank->local_intermediate_size_;
        auto w13 = bank->slice(bank->w13_bank_, expert_index);
        auto w13_scale = bank->slice(bank->w13_scale_bank_, expert_index);
        auto packed_w2 = bank->slice(bank->grouped_w2_bank_, expert_index);
        auto packed_w2_scale = bank->slice(bank->grouped_w2_scale_bank_, expert_index);

        auto w1_view = w13->narrow({{1, 0, local_i}})->permute({1, 0});
        auto w3_view = w13->narrow({{1, local_i, local_i}})->permute({1, 0});
        auto w2_view = packed_w2->permute({1, 0});
        auto w1_scale_view =
            w13_scale->narrow({{0, 0, local_i}})->view({local_i, 1});
        auto w3_scale_view =
            w13_scale->narrow({{0, local_i, local_i}})->view({local_i, 1});
        auto w2_scale_view = packed_w2_scale->view({packed_w2_scale->shape()[0], 1});

        w1_ = make_weight(w1_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w1_scale_ = make_weight(w1_scale_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w2_ = make_weight(w2_view, 1, rank_info.tp_rank, rank_info.tp_size);
        w2_scale_ = make_weight(w2_scale_view, -1, 0, 1);
        w3_ = make_weight(w3_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w3_scale_ = make_weight(w3_scale_view, 0, rank_info.tp_rank, rank_info.tp_size);
    } else {
        w1_ = make_weight(bank->slice(bank->w1_bank_, expert_index),
                          0, rank_info.tp_rank, rank_info.tp_size);
        w1_scale_ = make_weight(bank->slice(bank->w1_scale_bank_, expert_index),
                                0, rank_info.tp_rank, rank_info.tp_size);
        w2_ = make_weight(bank->slice(bank->w2_bank_, expert_index),
                          1, rank_info.tp_rank, rank_info.tp_size);
        w2_scale_ = make_weight(bank->slice(bank->w2_scale_bank_, expert_index),
                                -1, 0, 1);
        w3_ = make_weight(bank->slice(bank->w3_bank_, expert_index),
                          0, rank_info.tp_rank, rank_info.tp_size);
        w3_scale_ = make_weight(bank->slice(bank->w3_scale_bank_, expert_index),
                                0, rank_info.tp_rank, rank_info.tp_size);
    }

    bind_weight("w1.weight", w1_);
    bind_weight("w1.weight_scale", w1_scale_);
    bind_weight("w2.weight", w2_);
    bind_weight("w2.weight_scale", w2_scale_);
    bind_weight("w3.weight", w3_);
    bind_weight("w3.weight_scale", w3_scale_);
}

infinilm::runtime::Tensor DeepseekV4Expert::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    bool allreduce) const {
    infinilm::quantization::ParamsMap p1{{"weight", w1_}, {"weight_scale", w1_scale_}};
    infinilm::quantization::ParamsMap p3{{"weight", w3_}, {"weight_scale", w3_scale_}};
    auto [gate, up] = quantization_->forward_gate_up(
        runtime, p1, p3, hidden_states, false, false);
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::layers::mlp::branch_activation_into(runtime, intermediate, up, gate);
    infinilm::quantization::ParamsMap p2{{"weight", w2_}, {"weight_scale", w2_scale_}};
    if (!allreduce) {
        return quantization_->forward(runtime, p2, intermediate, false);
    }
    return quantization_->forward_allreduce(runtime, p2, intermediate, false, communicator_);
}

DeepseekV4MoE::DeepseekV4MoE(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend,
    const layers::moe::EPConfig &)
    : layer_idx_(layer_idx),
      hidden_size_(config->get<size_t>("hidden_size")),
      expert_count_(config->get<size_t>("n_routed_experts")),
      topk_(config->get<size_t>("num_experts_per_tok")),
      routed_scaling_factor_(config->get_or<double>("routed_scaling_factor", 1.0)),
      swiglu_limit_(config->get_or<double>("swiglu_limit", 10.0)),
      hash_router_(layer_idx < config->get<size_t>("num_hash_layers")),
      fused_w13_(v4_fused_w13_enabled()),
      communicator_(rank_info.comm) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const size_t intermediate = config->get<size_t>("moe_intermediate_size");
    if (intermediate % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("DeepseekV4 MoE intermediate size must be TP divisible");
    }
    local_intermediate_size_ = intermediate / static_cast<size_t>(rank_info.tp_size);

    gate_ = bind_child("gate", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
        runtime, hidden_size_, expert_count_, false, config->get_dtype(),
        infinilm::runtime::DataType::kFloat32));
    if (!hash_router_) {
        gate_bias_ = infinilm::weights::Weight(
            runtime, {expert_count_}, infinilm::runtime::DataType::kFloat32);
        bind_weight("gate.bias", gate_bias_);
    } else {
        tid2eid_ = infinilm::weights::Weight(
            runtime,
            {config->get<size_t>("vocab_size"), topk_},
            infinilm::runtime::DataType::kInt32);
        bind_weight("gate.tid2eid", tid2eid_);
    }

    expert_bank_ = bind_child("expert_bank", std::make_shared<DeepseekV4ExpertBank>(
        runtime, config, rank_info, expert_count_, intermediate, true));
    experts_.reserve(expert_count_);
    for (size_t i = 0; i < expert_count_; ++i) {
        experts_.push_back(bind_child(
            "experts." + std::to_string(i),
            std::make_shared<DeepseekV4Expert>(expert_bank_, i, config, rank_info)));
    }

    const size_t shared = config->get<size_t>("n_shared_experts");
    if (shared) {
        auto shared_config = std::make_shared<infinilm::config::ModelConfig>(*config);
        const size_t shared_intermediate = intermediate * shared;
        shared_config->get_config_json()["moe_intermediate_size"] = shared_intermediate;
        shared_expert_bank_ = bind_child(
            "shared_expert_bank", std::make_shared<DeepseekV4ExpertBank>(
                runtime, shared_config, rank_info, 1, shared_intermediate, false));
        shared_experts_ = bind_child(
            "shared_experts", std::make_shared<DeepseekV4Expert>(
                shared_expert_bank_, 0, shared_config, rank_info));
    }
    if (std::getenv("INFINILM_DIAG_MOECHILD")) {
        std::fprintf(stderr, "MOECHILD L=%zu children(n=%zu):",
                     layer_idx_, children().size());
        for (const auto &kv : children()) {
            std::fprintf(stderr, " %s", kv.first.c_str());
        }
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "MOECHILD L=%zu gate_ptr=%d gate_in_children=%d\n",
                     layer_idx_, gate_ ? 1 : 0,
                     children().count("gate") ? 1 : 0);
        auto lc = loading_children();
        std::fprintf(stderr, "MOECHILD L=%zu loading_children(n=%zu) same_as_gate=%d\n",
                     layer_idx_, lc.size(),
                     (std::find(lc.begin(), lc.end(),
                                std::static_pointer_cast<infinilm::weights::ModelWeights>(gate_))
                      != lc.end()) ? 1 : 0);
    }
}

infinilm::runtime::Tensor DeepseekV4MoE::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &) const {
    if (!expert_bank_ || !expert_bank_->grouped_layout_) {
        throw std::runtime_error("DeepseekV4 routed expert bank is unavailable");
    }
    if (hidden_states->shape().back() != hidden_size_) {
        throw std::invalid_argument("DeepseekV4 MoE hidden size mismatch");
    }

    const size_t tokens = hidden_states->numel() / hidden_size_;
    auto flat = hidden_states->view({tokens, hidden_size_});
    auto flat_mutable = flat;
    const bool ms_dbg = std::getenv("INFINILM_DIAG_MOESTAGE") != nullptr;
    auto moe_mark = [&](const char *name) {
        if (!ms_dbg) return;
        std::fprintf(stderr, "MOESTAGE L=%zu tok=%zu %s\n",
                     layer_idx_, tokens, name);
        std::fflush(stderr);
    };
    moe_mark("begin");
    if (const char *gatedbg = std::getenv("INFINILM_DIAG_GATE")) {
        if (gatedbg[0] == '1') {
            const auto &hs = hidden_states->shape();
            const auto &fs = flat->shape();
            const auto &fst = flat->strides();
            std::fprintf(stderr, "GATEDBG L=%zu hs_ndim=%zu hs=[",
                         layer_idx_, hs.size());
            for (size_t i = 0; i < hs.size(); ++i) {
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)hs[i]);
            }
            std::fprintf(stderr, "] flat=[");
            for (size_t i = 0; i < fs.size(); ++i) {
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)fs[i]);
            }
            std::fprintf(stderr, "] flatstride=[");
            for (size_t i = 0; i < fst.size(); ++i) {
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)fst[i]);
            }
            std::fprintf(stderr, "] tokens=%zu\n", tokens);
        }
    }
    auto logits = gate_->forward(runtime, flat_mutable);
    moe_mark("gate_done");
    if (std::getenv("INFINILM_DIAG_GATESTAGE")) {
        const auto &ls = logits->shape();
        std::fprintf(stderr, "GATESTAGE L=%zu logits_ok=1 logits=[", layer_idx_);
        for (size_t i = 0; i < ls.size(); ++i) {
            std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)ls[i]);
        }
        std::fprintf(stderr, "]\n");
        std::fprintf(stderr, "GATESTAGE L=%zu stage=logits_done\n", layer_idx_);
    }

    std::optional<infinilm::runtime::Tensor> route_bias;
    std::optional<infinilm::runtime::Tensor> route_input_ids;
    std::optional<infinilm::runtime::Tensor> route_tid2eid;
    if (hash_router_) {
        if (!input_ids || input_ids->numel() != tokens) {
            throw std::invalid_argument(
                "DeepseekV4 hash router requires one input id per token");
        }
        route_input_ids = input_ids->view({tokens});
        route_tid2eid = static_cast<infinilm::runtime::Tensor>(tid2eid_);
    } else {
        route_bias = static_cast<infinilm::runtime::Tensor>(gate_bias_);
    }

    auto topk_weights = infinilm::runtime::Tensor::empty(
        runtime, {tokens, topk_}, infinilm::runtime::DataType::kFloat32);
    auto topk_ids = infinilm::runtime::Tensor::empty(
        runtime, {tokens, topk_}, infinilm::runtime::DataType::kInt32);
    auto normalized_scores = infinilm::runtime::Tensor::empty(
        runtime, {tokens, expert_count_}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::DeepseekV4MoeGatingTopK>(
        runtime, infini::ops::DeepseekV4MoeGatingTopK::DefaultConfig(
                     runtime.device().type()),
        topk_weights, topk_ids, normalized_scores, logits, route_bias,
        route_input_ids, route_tid2eid, static_cast<int64_t>(topk_),
        routed_scaling_factor_);
    moe_mark("gating_topk_done");

    const size_t expanded_tokens = tokens * topk_;
    auto expanded_x = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens, hidden_size_},
        infinilm::runtime::DataType::kInt8);
    auto expanded_row_idx = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens}, infinilm::runtime::DataType::kInt32);
    auto expert_tokens_count_i32 = infinilm::runtime::Tensor::empty(
        runtime, {expert_count_}, infinilm::runtime::DataType::kInt32);
    auto input_scale = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::DeepseekV4MoeInitRoutingQuant>(
        runtime, infini::ops::DeepseekV4MoeInitRoutingQuant::DefaultConfig(
                     runtime.device().type()),
        expanded_x, expanded_row_idx, expert_tokens_count_i32, input_scale,
        flat, topk_ids);
    moe_mark("init_routing_done");
    auto expert_tokens_count = infinilm::runtime::Tensor::empty(
        runtime, {expert_count_}, infinilm::runtime::DataType::kInt64);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
        expert_tokens_count_i32, expert_tokens_count);

    auto expert_token_ends = infinilm::runtime::Tensor::empty(
        runtime, {expert_count_}, infinilm::runtime::DataType::kInt64);
    infinilm::execution::submit<infini::ops::Cumsum>(
        runtime, infini::ops::Cumsum::DefaultConfig(runtime.device().type()),
        expert_tokens_count, int64_t{0},
        std::optional<infinilm::runtime::DataType>{
            infinilm::runtime::DataType::kInt64},
        expert_token_ends);
    moe_mark("cumsum_done");

    auto activated = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens, local_intermediate_size_},
        infinilm::runtime::DataType::kInt8);
    auto activated_scale = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens}, infinilm::runtime::DataType::kFloat32);
    if (fused_w13_) {
        infinilm::execution::submit<
            infini::ops::DeepseekV4MoeGroupedMatmulSwigluQuant>(
            runtime,
            infini::ops::DeepseekV4MoeGroupedMatmulSwigluQuant::DefaultConfig(
                runtime.device().type()),
            activated, activated_scale, expanded_x,
            static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_bank_),
            static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_scale_bank_),
            input_scale, expert_token_ends, swiglu_limit_);
    moe_mark("grouped_w13_done");
    } else {
        auto gate_up = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens, 2 * local_intermediate_size_},
            infinilm::runtime::DataType::kInt32);
        infinilm::execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
            runtime, infini::ops::DeepseekV4MoeGroupedMatmul::DefaultConfig(
                         runtime.device().type()),
            gate_up, expanded_x,
            static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_bank_),
            std::nullopt, std::nullopt, expert_tokens_count, 1);
    moe_mark("grouped_w2_done");
        infinilm::execution::submit<
            infini::ops::DeepseekV4MoeDequantSwigluQuant>(
            runtime, infini::ops::DeepseekV4MoeDequantSwigluQuant::DefaultConfig(
                         runtime.device().type()),
            activated, activated_scale, gate_up,
            static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_scale_bank_),
            input_scale, expert_tokens_count);
    }

    auto expert_output = infinilm::runtime::Tensor::empty(
        runtime, {expanded_tokens, hidden_size_},
        infinilm::runtime::DataType::kBFloat16);
    infinilm::execution::submit<infini::ops::DeepseekV4MoeGroupedMatmul>(
        runtime, infini::ops::DeepseekV4MoeGroupedMatmul::DefaultConfig(
                     runtime.device().type()),
        expert_output, activated,
        static_cast<infinilm::runtime::Tensor>(expert_bank_->grouped_w2_bank_),
        std::optional<infinilm::runtime::Tensor>{
            static_cast<infinilm::runtime::Tensor>(expert_bank_->grouped_w2_scale_bank_)},
        std::optional<infinilm::runtime::Tensor>{activated_scale},
        expert_tokens_count, 1);

    auto combine_weights = infinilm::runtime::Tensor::empty(
        runtime, topk_weights->shape(), infinilm::runtime::DataType::kBFloat16);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
        topk_weights, combine_weights);
    auto routed = infinilm::runtime::Tensor::empty(
        runtime, {tokens, hidden_size_}, infinilm::runtime::DataType::kBFloat16);
    infinilm::execution::submit<infini::ops::DeepseekV4MoeTokenUnpermute>(
        runtime, infini::ops::DeepseekV4MoeTokenUnpermute::DefaultConfig(runtime.device().type()),
        routed, expert_output, expanded_row_idx, combine_weights);
    moe_mark("unpermute_done");

    if (!shared_experts_) {
        infinilm::engine::distributed::allreduce_(
            runtime, routed, routed, infinicclSum, communicator_);
    moe_mark("allreduce_done");
        return routed->view(hidden_states->shape());
    }

    // Routed and shared experts both produce TP partial sums. Add locally,
    // then reduce once instead of sending two small messages per layer.
    //
    // `routed` is produced from the flattened 2-D activation
    // [{tokens}, hidden_size], while the shared expert propagates the caller's
    // rank verbatim. Feeding it the original 3-D hidden_states therefore
    // yields [B, S, hidden] and makes the residual Add fail the ACL shape
    // check ([tokens, hidden] vs [B, S, hidden]). Use the same flattened
    // activation as the routed branch so both sides share one layout.
    moe_mark("before_shared");
    auto shared = shared_experts_->forward(runtime, flat, false);
    moe_mark("shared_done");
    if (shared->shape() != routed->shape()) {
        shared = shared->view(routed->shape());
    }
    auto combined = infinilm::runtime::Tensor::empty(
        runtime, routed->shape(), routed->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        routed, shared, combined);
    infinilm::engine::distributed::allreduce_(
        runtime, combined, combined, infinicclSum, communicator_);
    return combined->view(hidden_states->shape());
}

DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<infinilm::config::ModelConfig> config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend backend,
                                               const layers::moe::EPConfig &ep_config,
                                               std::shared_ptr<infinilm::layers::RoPE> rope) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const auto hidden = config->get<size_t>("hidden_size");
    const auto eps = config->get<double>("rms_norm_eps");
    attn_norm_ = bind_child("attn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kBFloat16));
    attn_ = bind_child("attn", std::make_shared<DeepseekV4MLA>(
        runtime, config, layer_idx, rank_info, backend, ep_config, std::move(rope)));
    ffn_norm_ = bind_child("ffn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kFloat32));
    ffn_ = bind_child("ffn", std::make_shared<DeepseekV4MoE>(runtime, config, layer_idx, rank_info, backend, ep_config));
    hc_attn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_fn", hc_attn_fn_);
    hc_attn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_base", hc_attn_base_);
    hc_attn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_scale", hc_attn_scale_);
    hc_ffn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_fn", hc_ffn_fn_);
    hc_ffn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_base", hc_ffn_base_);
    hc_ffn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_scale", hc_ffn_scale_);
}

infinilm::runtime::Tensor DeepseekV4DecoderLayer::forward(const infinilm::runtime::Tensor &positions,
                                                           const infinilm::runtime::Tensor &input_ids,
                                                           infinilm::runtime::Tensor hidden_states,
                                                           infinilm::runtime::Tensor &residual,
                                                           infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    int64_t hc_sinkhorn_iters = 10;
    if (forward_context.attn_metadata.input_offsets
        && forward_context.attn_metadata.input_offsets.value()
        && forward_context.attn_metadata.input_offsets.value()->size(0) <= 5) {
        hc_sinkhorn_iters = 20;
    }
    const bool ls_dbg = std::getenv("INFINILM_DIAG_LAYERSTAGE") != nullptr;
    auto stage_mark = [&](const char *name) {
        if (!ls_dbg) return;
        std::fprintf(stderr, "LSTAGE L=%zu %s sink=%lld\n",
                     lstage_current_layer(), name, (long long)hc_sinkhorn_iters);
        std::fflush(stderr);
    };
    stage_mark("begin");
    auto [attn_input, attn_post, attn_comb] = hc_pre(
        runtime, hidden_states, hc_attn_fn_, hc_attn_scale_, hc_attn_base_, 4,
        hc_sinkhorn_iters, 1e-6, 1e-6);
    stage_mark("hc_pre_attn_done");
    auto [attn_packed, attn_scale] = rms_norm_dynamic_quant(
        runtime, attn_input, attn_norm_->weight(), attn_norm_->eps());
    stage_mark("norm_done");
    auto attn_output = attn_->forward(
        positions, attn_input, forward_context, attn_packed, attn_scale);
    stage_mark("attn_done");
    auto after_attn = hc_post(runtime, attn_output, hidden_states, attn_post, attn_comb);
    stage_mark("hc_post_attn_done");
    auto [ffn_input, ffn_post, ffn_comb] = hc_pre(
        runtime, after_attn, hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_, 4,
        hc_sinkhorn_iters, 1e-6, 1e-6);
    stage_mark("hc_pre_ffn_done");
    ffn_input = ffn_norm_->forward(runtime, ffn_input);
    stage_mark("ffn_norm_done");
    auto ffn_output = ffn_->forward(runtime, ffn_input, input_ids, forward_context);
    stage_mark("ffn_done");
    hidden_states = hc_post(runtime, ffn_output, after_attn, ffn_post, ffn_comb);
    stage_mark("hc_post_ffn_done");
    residual = hidden_states;
    return hidden_states;
}

DeepseekV4MTP::DeepseekV4MTP(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> config,
                             const engine::distributed::RankInfo &rank_info,
                             backends::AttentionBackend backend,
                             const layers::moe::EPConfig &ep_config,
                             std::shared_ptr<infinilm::layers::RoPE> rope) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const auto hidden = config->get<size_t>("hidden_size");
    const auto vocab = config->get<size_t>("vocab_size");
    const auto eps = config->get<double>("rms_norm_eps");
    hidden_size_ = hidden;
    hc_mult_ = config->get_or<size_t>("hc_mult", 4);
    norm_eps_ = eps;
    hc_eps_ = config->get_or<double>("hc_eps", 1e-6);
    attn_norm_ = bind_child("attn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kBFloat16));
    attn_ = bind_child("attn", std::make_shared<DeepseekV4MLA>(
        runtime, config, config->get<size_t>("num_hidden_layers"),
        rank_info, backend, ep_config, std::move(rope)));
    ffn_norm_ = bind_child("ffn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kFloat32));
    ffn_ = bind_child("ffn", std::make_shared<DeepseekV4MoE>(runtime, config, config->get<size_t>("num_hash_layers"), rank_info, backend, ep_config));
    enorm_ = bind_child("enorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    hnorm_ = bind_child("hnorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    e_proj_ = bind_child("e_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, hidden, dense_quant(), false, config->get_dtype()));
    h_proj_ = bind_child("h_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, hidden, dense_quant(), false, config->get_dtype()));
    tp_rank_ = static_cast<infinilm::runtime::Size>(rank_info.tp_rank);
    tp_size_ = static_cast<infinilm::runtime::Size>(rank_info.tp_size);
    if (vocab % tp_size_ != 0) {
        throw std::invalid_argument(
            "DeepseekV4 MTP head vocab must be divisible by tp size");
    }
    head_ = bind_child("head", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
        runtime, hidden, vocab, dense_quant(), false, config->get_dtype(),
        tp_rank_, tp_size_));
    norm_ = bind_child("norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    emb_ = bind_child("emb", std::make_shared<infinilm::layers::Embedding>(runtime, vocab, hidden, std::nullopt, config->get_dtype()));
    hc_attn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_fn", hc_attn_fn_);
    hc_attn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_base", hc_attn_base_);
    hc_attn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_scale", hc_attn_scale_);
    hc_ffn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_fn", hc_ffn_fn_);
    hc_ffn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_base", hc_ffn_base_);
    hc_ffn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_scale", hc_ffn_scale_);
    hc_head_fn_ = infinilm::weights::Weight(
        runtime, {hc_mult_, hc_mult_ * hidden},
        infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_fn", hc_head_fn_);
    hc_head_base_ = infinilm::weights::Weight(
        runtime, {hc_mult_}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_base", hc_head_base_);
    hc_head_scale_ = infinilm::weights::Weight(
        runtime, {1}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_scale", hc_head_scale_);
    hc_head_rms_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        hc_head_rms_weight_, 1.0, hc_head_rms_weight_);
}

infinilm::runtime::Tensor DeepseekV4MTP::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &input_ids,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!hidden_states || (hidden_states->ndim() != 3 && hidden_states->ndim() != 4)) {
        throw std::invalid_argument(
            "DeepseekV4 MTP target hidden state must be rank 3 or 4");
    }

    INFINILM_MTP_STAGE("01-enter", hidden_states);
    if (std::getenv("INFINILM_DIAG_MTPENTRY") != nullptr) {
        auto dump = [](const char *tag, const infinilm::runtime::Tensor &t) {
            std::fprintf(stderr, "[MTPENTRY] %s ndim=%zu shape=[", tag, t ? t->ndim() : 0);
            if (t) for (size_t i = 0; i < t->ndim(); ++i)
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)t->size(i));
            std::fprintf(stderr, "] strides=[");
            if (t) for (size_t i = 0; i < t->ndim(); ++i)
                std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)t->stride(i));
            std::fprintf(stderr, "]\n");
        };
        dump("positions", positions);
        dump("input_ids", input_ids);
        dump("hidden_states", hidden_states);
        std::fflush(stderr);
    }
    auto embedded = emb_->forward(runtime, input_ids);
    INFINILM_MTP_STAGE("02-embed", embedded);
    if (embedded->ndim() != 3 || embedded->shape().back() != hidden_size_) {
        throw std::invalid_argument("DeepseekV4 MTP embedding shape is invalid");
    }
    const size_t batch = embedded->size(0);
    const size_t seq = embedded->size(1);
    const size_t tokens = batch * seq;

    infinilm::runtime::Tensor target_streams;
    if (hidden_states->ndim() == 4) {
        if (hidden_states->shape() != infinilm::runtime::Shape{
                batch, seq, hc_mult_, hidden_size_}) {
            throw std::invalid_argument(
                "DeepseekV4 MTP stream target shape does not match inputs");
        }
        target_streams = hidden_states;
    } else {
        if (hidden_states->shape() != infinilm::runtime::Shape{
                batch, seq, hc_mult_ * hidden_size_}) {
            throw std::invalid_argument(
                "DeepseekV4 MTP flattened target shape does not match inputs");
        }
        target_streams = hidden_states->view(
            {batch, seq, hc_mult_, hidden_size_});
    }
    INFINILM_MTP_STAGE("03-target_streams", target_streams);

    INFINILM_MTP_STAGE_NT("04-masked_empty");
    auto masked_embedding = infinilm::runtime::Tensor::empty(
        runtime, embedded->shape(), embedded->dtype());
    INFINILM_MTP_STAGE("04b-masked_alloc", masked_embedding);
    INFINILM_MTP_STAGE_NT("04c-copy_submit");
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        embedded, false, masked_embedding);
    INFINILM_MTP_STAGE("05-copy_done", masked_embedding);
    infinilm::execution::submit<infini::ops::DeepseekV4MtpMaskEmbedding>(
        runtime,
        infini::ops::DeepseekV4MtpMaskEmbedding::DefaultConfig(
            runtime.device().type()),
        masked_embedding, positions);
    INFINILM_MTP_STAGE("06-maskembed_done", masked_embedding);
    auto normalized_embedding = enorm_->forward(runtime, masked_embedding);
    INFINILM_MTP_STAGE("07-enorm", normalized_embedding);
    auto embedding_projection = e_proj_->forward(runtime, normalized_embedding);
    INFINILM_MTP_STAGE("08-eproj", embedding_projection);
    auto embedding_stream = embedding_projection->view(
        {batch, seq, 1, hidden_size_});
    INFINILM_MTP_STAGE("09-embed_view", embedding_stream);
    auto expanded_embedding = v4_broadcast_materialized(
        runtime, embedding_stream,
        {static_cast<int64_t>(batch), static_cast<int64_t>(seq),
         static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hidden_size_)});

    INFINILM_MTP_STAGE("10-broadcast", expanded_embedding);
    auto flat_target = target_streams->view(
        {tokens * hc_mult_, hidden_size_});
    INFINILM_MTP_STAGE("11-flat_target", flat_target);
    auto normalized_target = hnorm_->forward(runtime, flat_target);
    INFINILM_MTP_STAGE("12-hnorm", normalized_target);
    auto target_projection = h_proj_->forward(runtime, normalized_target)
        ->view({batch, seq, hc_mult_, hidden_size_});
    INFINILM_MTP_STAGE("13-hproj", target_projection);
    auto x = infinilm::runtime::Tensor::empty(
        runtime, target_projection->shape(), target_projection->dtype());
    INFINILM_MTP_STAGE("14-x_empty", x);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        expanded_embedding, target_projection, x);

    INFINILM_MTP_STAGE("15-add_done", x);
    auto [attn_input, attn_post, attn_comb] = hc_pre(
        runtime, x, hc_attn_fn_, hc_attn_scale_, hc_attn_base_,
        static_cast<int64_t>(hc_mult_), 20, norm_eps_, hc_eps_);
    INFINILM_MTP_STAGE("16-hcpre_attn", attn_input);
    auto [attn_packed, attn_scale] = rms_norm_dynamic_quant(
        runtime, attn_input, attn_norm_->weight(), attn_norm_->eps());
    INFINILM_MTP_STAGE("17-quant", attn_packed);
    auto attn_output = attn_->forward(
        positions, attn_input, forward_context, attn_packed, attn_scale);
    INFINILM_MTP_STAGE("18-attn", attn_output);
    auto after_attn = hc_post(
        runtime, attn_output, x, attn_post, attn_comb);

    INFINILM_MTP_STAGE("19-hcpost_attn", after_attn);
    auto [ffn_input, ffn_post, ffn_comb] = hc_pre(
        runtime, after_attn, hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_,
        static_cast<int64_t>(hc_mult_), 20, norm_eps_, hc_eps_);
    INFINILM_MTP_STAGE("20-hcpre_ffn", ffn_input);
    ffn_input = ffn_norm_->forward(runtime, ffn_input);
    INFINILM_MTP_STAGE("21-ffnnorm", ffn_input);
    auto ffn_output = ffn_->forward(
        runtime, ffn_input, input_ids, forward_context);
    INFINILM_MTP_STAGE("22-ffn", ffn_output);
    auto output = hc_post(
        runtime, ffn_output, after_attn, ffn_post, ffn_comb);
    INFINILM_MTP_STAGE("23-hcpost_ffn", output);
    auto _mtp_flat = output->view({batch, seq, hc_mult_ * hidden_size_});
    INFINILM_MTP_STAGE("24-view_done", _mtp_flat);
    return _mtp_flat;
}

infinilm::runtime::Tensor DeepseekV4MTP::logits(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    if (!hidden_states || (hidden_states->ndim() != 3 && hidden_states->ndim() != 4)) {
        throw std::invalid_argument("DeepseekV4 MTP logits hidden state is invalid");
    }
    infinilm::runtime::Tensor streams;
    if (hidden_states->ndim() == 4) {
        streams = hidden_states;
    } else {
        const auto shape = hidden_states->shape();
        if (shape.back() != hc_mult_ * hidden_size_) {
            throw std::invalid_argument(
                "DeepseekV4 MTP logits hidden size mismatch");
        }
        streams = hidden_states->view(
            {shape[0], shape[1], hc_mult_, hidden_size_});
    }
    INFINILM_MTP_STAGE("25-logits_streams", streams);
    auto compressed = apply_hc_head(
        runtime, streams, hc_head_fn_, hc_head_scale_, hc_head_base_,
        hc_head_rms_weight_, norm_eps_);
    INFINILM_MTP_STAGE("26-hchead_done", compressed);
    auto normalized = norm_->forward(runtime, compressed);
    INFINILM_MTP_STAGE("27-norm_done", normalized);
    auto lg_input = normalized;
    size_t lg_pad = 0;
    const size_t lg_all_rows =
        static_cast<size_t>(normalized->numel() / normalized->size(normalized->ndim() - 1));
    {
        if (lg_all_rows % 128 != 0) {
            lg_pad = 128 - (lg_all_rows % 128);
            auto lg_2d = normalized->ndim() == 2
                ? normalized
                : normalized->view({static_cast<infinilm::runtime::Size>(lg_all_rows),
                                    static_cast<infinilm::runtime::Size>(normalized->size(normalized->ndim() - 1))});
            auto lshape = lg_2d->shape();
            lshape[0] = static_cast<infinilm::runtime::Size>(lg_all_rows + lg_pad);
            auto lg_padded = infinilm::runtime::Tensor::empty(runtime, lshape, lg_2d->dtype());
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                lg_2d, false,
                lg_padded->narrow({{0, 0, static_cast<infinilm::runtime::Size>(lg_all_rows)}}));
            // lg_padded is always the flat [all_rows + pad, width] layout: the
            // Gemm only needs the row count aligned, so feed it that 2-D form
            // directly. Re-using normalized->shape() here would rewrite dim 0
            // (the *batch* dim of a [1, rows, width] tensor) and build
            // [rows + pad, rows, width] instead of [1, rows + pad, width].
            (void)normalized->ndim();
            lg_input = lg_padded;
        }
        if (std::getenv("INFINI_GEMM_WS_DIAG") != nullptr) {
            std::fprintf(stderr, "[MTPLMPAD] pad=%zu\n", lg_pad);
            std::fflush(stderr);
        }
    }
    ::infinilm::layers::linear::dense_probe_tag() = "MTPHEAD";
    auto lg_padded_out = head_->forward(runtime, lg_input);
    ::infinilm::layers::linear::dense_probe_tag() = "?";
    // lg_padded_out is [all_rows + pad, vocab / tp]: head_ is column-parallel,
    // so each rank owns one contiguous vocab shard. Keep only the real rows, then
    // restore the [1, rows, vocab / tp] layout the caller gathers from. The
    // gather lives in ForCausalLM::forward, which owns the TP communicator.
    auto lg = lg_pad == 0
        ? lg_padded_out
        : lg_padded_out->narrow({{0, 0, static_cast<infinilm::runtime::Size>(lg_all_rows)}});
    if (lg->ndim() == 2) {
        lg = lg->view({1, static_cast<infinilm::runtime::Size>(lg_all_rows),
                       lg->size(1)});
    }
    INFINILM_MTP_STAGE("28-head_done", lg);
    return lg;
}

DeepseekV4Model::DeepseekV4Model(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> config,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend backend,
                                 const layers::moe::EPConfig &ep_config,
                                 bool,
                                 std::shared_ptr<infinilm::layers::RoPE> rope,
                                 std::shared_ptr<infinilm::layers::RoPE> compressed_rope)
    {
    models::validate_runtime_construction(config, runtime, rank_info);
    config_ = config;
    const auto dtype = config->get_dtype();
    const size_t vocab = config->get<size_t>("vocab_size");
    const size_t hidden = config->get<size_t>("hidden_size");
    embed_tokens_ = bind_child("embed_tokens", std::make_shared<infinilm::layers::Embedding>(runtime, vocab, hidden, std::nullopt, dtype));
    const size_t layers = config->get<size_t>("num_hidden_layers");
    const auto &config_json = config->get_config_json();
    layers_.reserve(layers);
    for (size_t i = 0; i < layers; ++i) {
        size_t compress_ratio = 0;
        if (config_json.contains("compress_ratios") &&
            i < config_json["compress_ratios"].size()) {
            compress_ratio = config_json["compress_ratios"][i].get<size_t>();
        }
        auto layer_rope = compress_ratio > 1 ? compressed_rope : rope;
        auto layer = std::make_shared<DeepseekV4DecoderLayer>(
            runtime, config, i, rank_info, backend, ep_config,
            std::move(layer_rope));
        layers_.push_back(bind_child("layers." + std::to_string(i), std::move(layer)));
    }
    norm_ = bind_child("norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, config->get<double>("rms_norm_eps"), config->get_dtype()));
    hc_mult_ = config->get_or<size_t>("hc_mult", 4);
    hc_sinkhorn_iters_ = config->get_or<size_t>("hc_sinkhorn_iters", 20);
    hc_eps_ = config->get_or<double>("hc_eps", 1e-6);
    hc_head_fn_ = infinilm::weights::Weight(runtime, {hc_mult_, hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    hc_head_base_ = infinilm::weights::Weight(runtime, {hc_mult_}, infinilm::runtime::DataType::kFloat32);
    hc_head_scale_ = infinilm::weights::Weight(runtime, {1}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_fn", hc_head_fn_);
    bind_weight("hc_head_base", hc_head_base_);
    bind_weight("hc_head_scale", hc_head_scale_);
    hc_head_rms_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        hc_head_rms_weight_, 1.0, hc_head_rms_weight_);

}

infinilm::runtime::Tensor DeepseekV4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto input_ids = input.input_ids.value();
    auto positions = input.position_ids.value();
    auto embedded = embed_tokens_->forward(runtime, input_ids);
    const auto shape = embedded->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("DeepseekV4 embedding must be rank 3");
    }
    auto stream_view = embedded->view({shape[0], shape[1], 1, shape[2]});
    auto hidden_states = v4_broadcast_materialized(
        runtime, stream_view,
        {static_cast<int64_t>(shape[0]), static_cast<int64_t>(shape[1]),
         static_cast<int64_t>(hc_mult_), static_cast<int64_t>(shape[2])});
    v4_debug_stats(runtime, hidden_states, "embed");
    infinilm::runtime::Tensor residual;
    for (size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
        lstage_layer = layer_index;
        hidden_states = layers_[layer_index]->forward(
            positions, input_ids, hidden_states, residual, forward_context);
        v4_debug_stats(runtime, hidden_states,
                       "layer." + std::to_string(layer_index));
    }
    return hidden_states->view(
        {shape[0], shape[1], hc_mult_ * shape[2]});
}

infinilm::runtime::Tensor DeepseekV4Model::head_hidden(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &target_hidden_states) const {
    if (!target_hidden_states || target_hidden_states->ndim() != 3) {
        throw std::invalid_argument(
            "DeepseekV4 target hidden state must be [batch, seq, 4 * hidden]");
    }
    const auto shape = target_hidden_states->shape();
    const size_t hidden = config_->get<size_t>("hidden_size");
    if (shape.back() != hc_mult_ * hidden) {
        throw std::invalid_argument("DeepseekV4 target hidden size mismatch");
    }
    auto streams = target_hidden_states->view(
        {shape[0], shape[1], hc_mult_, hidden});
    auto compressed = apply_hc_head(
        runtime, streams, hc_head_fn_, hc_head_scale_, hc_head_base_,
        hc_head_rms_weight_, config_->get<double>("rms_norm_eps"));
    v4_debug_stats(runtime, compressed, "hc_head");
    auto normalized = norm_->forward(runtime, compressed);
    v4_debug_stats(runtime, normalized, "final_norm");
    return normalized;
}

DeepseekV4ForCausalLM::DeepseekV4ForCausalLM(infinilm::runtime::Runtime &runtime,
                                             std::shared_ptr<infinilm::config::ModelConfig> config,
                                             const engine::distributed::RankInfo &rank_info,
                                             backends::AttentionBackend backend,
                                             const layers::moe::EPConfig &ep_config,
                                             bool use_mla)
    : use_mla_(use_mla) {
    models::validate_runtime_construction(config, runtime, rank_info);
    model_config_ = config;
    rope_ = make_deepseek_v4_rope(runtime, config, false);
    compressed_rope_ = make_deepseek_v4_rope(runtime, config, true);
    model_ = bind_child("model", std::make_shared<DeepseekV4Model>(
        runtime, config, rank_info, backend, ep_config, use_mla, rope_,
        compressed_rope_));
    tp_rank_ = static_cast<infinilm::runtime::Size>(rank_info.tp_rank);
    tp_size_ = static_cast<infinilm::runtime::Size>(rank_info.tp_size);
    tp_comm_ = rank_info.comm;
    lm_head_ = bind_child(
        "lm_head",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, config->get<size_t>("hidden_size"),
            config->get<size_t>("vocab_size"), dense_quant(), false,
            config->get_dtype(), tp_rank_, tp_size_));
    if (config->get<size_t>("num_nextn_predict_layers") > 0
        && std::getenv("INFINILM_DISABLE_MTP") == nullptr) {
        mtp_ = bind_child("mtp.0", std::make_shared<DeepseekV4MTP>(
            runtime, config, rank_info, backend, ep_config, rope_));
    }
}

infinilm::InfinilmModel::Output DeepseekV4ForCausalLM::forward(const Input &input, infinilm::global_state::ForwardContext &forward_context) const {
    for (auto &[ratio, state] : forward_context.deepseek_v4_sas_metadata) {
        if (state) {
            state->ready = false;
        }
    }
    for (auto &[ratio, state] :
             forward_context.deepseek_v4_compressor_metadata) {
        if (state) {
            state->ready = false;
        }
    }
    // The compressor metadata depends on this forward's positions, not only on
    // its row count: a decode step must recompute slots/sin instead of reusing
    // the metadata of the previous forward.
    for (auto &[ratio, state] : forward_context.deepseek_v4_compressor_metadata) {
        if (state) {
            state->force_refresh = true;
        }
    }
    for (auto &[key, state] : forward_context.deepseek_v4_rope) {
        if (state) {
            state->gathered_this_forward = false;
        }
    }

    prepare_v4_qli_metadata_before_kernels(input, forward_context, model_config_);
    if (std::getenv("INFINILM_DIAG_MTPSTAGE") != nullptr) {
        auto dbg_shape = [](const infinilm::runtime::Tensor &t) {
            std::string s = " <null>";
            if (t) {
                s = " shape=[";
                for (size_t i = 0; i < t->ndim(); ++i) {
                    s += std::to_string(t->size(i));
                    if (i + 1 < t->ndim()) s += ",";
                }
                s += "]";
            }
            return s;
        };
        std::fprintf(stderr, "[MTPSIDE] input_ids%s positions%s target%s\n",
                     dbg_shape(input.input_ids.value()).c_str(),
                     dbg_shape(input.position_ids.value()).c_str(),
                     dbg_shape(input.target_hidden_states.value_or(infinilm::runtime::Tensor())).c_str());
        std::fflush(stderr);
    }
    if (input.target_hidden_states && mtp_) {
        auto mtp_hidden = mtp_->forward(input.position_ids.value(), input.input_ids.value(),
                                        input.target_hidden_states.value(), forward_context);
        auto &runtime = forward_context.require_runtime();
        auto mtp_logits = mtp_->logits(runtime, mtp_hidden);
        // head_ is column-parallel, so mtp_logits is [batch, seq, vocab / tp].
        // The sampler derives the vocabulary from the last axis, so gather the
        // shards back into the full [batch, seq, vocab] layout here, using the
        // same rank-major gather the main lm_head path uses below.
        if (tp_size_ > 1) {
            const auto &mtp_shape = mtp_logits->shape();
            const size_t mtp_batch = mtp_shape[0];
            const size_t mtp_seq = mtp_shape[1];
            const size_t mtp_local_vocab = mtp_shape[2];
            auto mtp_gathered = infinilm::runtime::Tensor::empty(
                runtime,
                {tp_size_ * mtp_batch * mtp_seq * mtp_local_vocab},
                mtp_logits->dtype());
            infinilm::engine::distributed::allgather_(
                runtime, mtp_gathered,
                mtp_logits->view({mtp_batch * mtp_seq * mtp_local_vocab}),
                tp_comm_);
            mtp_logits = mtp_gathered
                ->view({tp_size_, mtp_batch, mtp_seq, mtp_local_vocab})
                ->permute({1, 2, 0, 3})
                ->contiguous(runtime)
                ->view({mtp_batch, mtp_seq, tp_size_ * mtp_local_vocab});
        }
        v4_debug_topk(runtime, mtp_logits, "mtp");
        return {mtp_logits, mtp_hidden};
    }
    auto target_hidden = model_->forward(input, forward_context);
    auto &runtime = forward_context.require_runtime();
    if (!input.sample_all_positions
        && forward_context.attn_metadata.last_token_ids
        && forward_context.attn_metadata.last_token_ids.value()
        && target_hidden->size(0) == 1 && target_hidden->size(1) > 1) {
        const auto &indices =
            forward_context.attn_metadata.last_token_ids.value();
        const size_t requests = indices->size(0);
        const size_t hidden_width = target_hidden->size(2);
        auto selected = infinilm::runtime::Tensor::empty(
            runtime, {requests, hidden_width}, target_hidden->dtype());
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(
                         runtime.device().type()),
            indices,
            target_hidden->view({target_hidden->numel() / hidden_width,
                                 hidden_width}),
            selected);
        target_hidden = selected->view({requests, 1, hidden_width});
    }
    if (std::getenv("INFINILM_DIAG_DENSEPROBE") != nullptr) {
        std::fprintf(stderr, "[FWDIN] target_hidden=[");
        for (size_t d = 0; d < target_hidden->ndim(); ++d)
            std::fprintf(stderr, "%s%lld", d ? "," : "", (long long)target_hidden->size(d));
        std::fprintf(stderr, "] sample_all=%d\n", (int)input.sample_all_positions);
        std::fflush(stderr);
    }
    auto hidden = model_->head_hidden(runtime, target_hidden);
    if (std::getenv("INFINILM_DIAG_DENSEPROBE") != nullptr) {
        std::fprintf(stderr, "[FWDHID] hidden=[");
        for (size_t d = 0; d < hidden->ndim(); ++d)
            std::fprintf(stderr, "%s%lld", d ? "," : "", (long long)hidden->size(d));
        std::fprintf(stderr, "]\n");
        std::fflush(stderr);
    }
    // MTP appends a few draft rows on top of the prompt batch (e.g. 4100 = 4096 + 4).
    // aclnnAddmm picks a workspace-heavy tiling for such off-alignment shapes
    // (~1 GB at [4100,4096] x [4096,vocab]), which cannot be satisfied once the
    // KV pool owns most of HBM. Pad the rows to a 128 multiple so the aligned
    // tiling is used, then trim the padded rows off the logits.
    // MTP appends draft rows on top of the prompt (e.g. 4100 = 4096 + 4).
    auto lm_hidden_width = static_cast<size_t>(hidden->size(hidden->ndim() - 1));
    size_t lm_rows = static_cast<size_t>(hidden->numel() / lm_hidden_width);
    size_t lm_pad_rows = 0;
    if (lm_rows % 128 != 0) {
        lm_pad_rows = 128 - (lm_rows % 128);
    }
    auto lm_input = hidden->ndim() == 2
        ? hidden
        : hidden->view({static_cast<infinilm::runtime::Size>(lm_rows),
                        static_cast<infinilm::runtime::Size>(lm_hidden_width)});
    const bool lm_do_pad = lm_pad_rows != 0 && std::getenv("INFINILM_DISABLE_LMPAD") == nullptr;
    if (lm_do_pad) {
        auto padded_shape = lm_input->shape();
        padded_shape[0] = static_cast<infinilm::runtime::Size>(lm_rows + lm_pad_rows);
        auto padded_full = infinilm::runtime::Tensor::empty(runtime, padded_shape, lm_input->dtype());
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            lm_input, false,
            padded_full->narrow({{0, 0, static_cast<infinilm::runtime::Size>(lm_rows)}}));
        lm_input = padded_full;
    }
    ::infinilm::layers::linear::dense_probe_tag() = "LMHEAD";
    auto local_logits_full = lm_head_->forward(runtime, lm_input);
    ::infinilm::layers::linear::dense_probe_tag() = "?";
    // MTP adds draft rows on top of the prompt, so the Gemm output carries
    // lm_rows + lm_pad_rows rows. Rows are a packed [1, N, vocab] buffer after
    // the allgather below; prefill only needs one row per request (its last
    // token, which is s-1 in every request block) and verify needs one row per
    // fed position, in which case every row is kept.
    // Trim the pad rows before anything downstream sees them: the sampler derives
    // its output count from the logits middle axis (see rank_worker.cpp), so a
    // padded [1, rows + pad, vocab] buffer would make it emit one token per pad
    // row as well. Flatten to [rows, width] first, narrow to the real rows, then
    // restore the [1, rows, width] packed layout.
    auto local_logits = local_logits_full;
    {
        const size_t width =
            static_cast<size_t>(local_logits->size(local_logits->ndim() - 1));
        const size_t all_rows =
            static_cast<size_t>(local_logits->numel() / width);
        if (all_rows != lm_rows) {
            local_logits = local_logits
                ->view({static_cast<infinilm::runtime::Size>(all_rows),
                        static_cast<infinilm::runtime::Size>(width)})
                ->narrow({{0, 0, static_cast<infinilm::runtime::Size>(lm_rows)}});
        }
        local_logits = local_logits->view(
            {1, static_cast<infinilm::runtime::Size>(lm_rows),
             static_cast<infinilm::runtime::Size>(width)});
    }
    if (tp_size_ == 1) {
        v4_debug_topk(runtime, local_logits, "target");
        return {local_logits, target_hidden};
    }
    const auto &shape = local_logits->shape();
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    const size_t local_vocab = shape[2];
    auto gathered = infinilm::runtime::Tensor::empty(
        runtime,
        {tp_size_ * batch * seq * local_vocab},
        local_logits->dtype());
    infinilm::engine::distributed::allgather_(
        runtime, gathered,
        local_logits->view({batch * seq * local_vocab}), tp_comm_);
    auto logits = gathered
        ->view({tp_size_, batch, seq, local_vocab})
        ->permute({1, 2, 0, 3})
        ->contiguous(runtime)
        ->view({batch, seq, tp_size_ * local_vocab});
    v4_debug_topk(runtime, logits, "target");
    return {logits, target_hidden};
}

void DeepseekV4ForCausalLM::reset_cache(const cache::CacheConfig *cache_config,
                                        global_state::ForwardContext &forward_context,
                                        backends::AttentionBackend backend,
                                        const engine::distributed::RankInfo &rank) {
    (void)use_mla_;
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }
    auto next_config = cache_config->unique_copy();
    auto next_caches = allocate_cache_tensors(
        forward_context.require_runtime(), rank, cache_config, model_config_, backend);
    cache_config_ = std::move(next_config);
    forward_context.kv_cache_vec = std::move(next_caches);

    size_t max_batch_size = 1;
    if (const auto *paged_config =
            dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config)) {
        max_batch_size = paged_config->max_batch_size();
    } else if (const auto *static_config =
            dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config)) {
        max_batch_size = static_config->max_batch_size();
    }

    auto &runtime = forward_context.require_runtime();
    forward_context.deepseek_v4_qli_metadata.clear();
    for (size_t batch_size = 1; batch_size <= max_batch_size; ++batch_size) {
        auto state =
            std::make_shared<global_state::DeepseekV4QliMetadataState>();
        state->tensor = make_qli_metadata(
            runtime, batch_size, batch_size, batch_size);
        state->query_length = batch_size;
        state->pre_uploaded = true;
        forward_context.deepseek_v4_qli_metadata.emplace(
            batch_size, std::move(state));
    }
}

std::shared_ptr<infinilm::config::ModelConfig> create_deepseek_v4_model_config(std::shared_ptr<infinilm::config::ModelConfig> config) {
    if (!config || config->get<std::string>("model_type") != "deepseek_v4") {
        throw std::invalid_argument("DeepseekV4 requires model_type=deepseek_v4");
    }
    auto &j = config->get_config_json();
    for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "head_dim", "q_lora_rank", "o_lora_rank", "o_groups", "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"}) {
        if (config->get<int64_t>(key) <= 0) throw std::invalid_argument(std::string("DeepseekV4 requires positive ") + key);
    }
    j["num_key_value_heads"] = 1;
    j["intermediate_size"] = j["moe_intermediate_size"];
    j["num_experts"] = j["n_routed_experts"];
    j["mlp_bias"] = false;
    j["attention_bias"] = false;
    j["attention_output_bias"] = false;
    if (!j.contains("dtype") && j.contains("torch_dtype")) j["dtype"] = j["torch_dtype"];
    j["quantization_config"] = {
        {"quant_method", "compressed-tensors"},
        {"format", "int-quantized"},
        {"config_groups", {{"group_0", {
            {"weights", {{"num_bits", 8}, {"type", "int"}, {"strategy", "channel"}, {"symmetric", true}, {"dynamic", false}}},
            {"input_activations", {{"num_bits", 8}, {"type", "int"}, {"strategy", "token"}, {"symmetric", true}, {"dynamic", true}}}
        }}}}
    };
    if (!j.contains("num_hash_layers")) j["num_hash_layers"] = 3;
    if (!j.contains("num_nextn_predict_layers")) j["num_nextn_predict_layers"] = 1;
    return config;
}

} // namespace infinilm::models::deepseek_v4

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    deepseek_v4,
    infinilm::models::deepseek_v4::DeepseekV4ForCausalLM,
    infinilm::models::deepseek_v4::create_deepseek_v4_model_config);
}

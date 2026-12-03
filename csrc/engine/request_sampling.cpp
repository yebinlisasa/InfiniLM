#include "request_sampling.hpp"

#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include "runtime/custom_types.h"

#include "../execution/submit.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::engine {

// Request composition for the rank worker. RNG is supplied
// by the caller after forward; sampling remains outside graph recording.
void sample_request_token(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor indices,
    infinilm::runtime::Tensor logits, float random_value,
    float top_p, int top_k, float temperature) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;
    runtime.assertOwnerThread();
    INFINILM_ASSERT_TENSORS_SAME_DEVICE(indices, logits);
    if (runtime.device() != logits->device()) {
        throw std::invalid_argument("sampling runtime and tensor devices differ");
    }
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("sampling cannot be recorded before request RNG is explicit");
    }

    const auto dtype = logits->dtype();
    const auto device_type = logits->device().type();
    const bool batched = logits->ndim() == 2;
    const size_t num_rows = batched ? logits->size(0) : 1;
    const bool greedy = random_value == 0.0f || top_p == 0.0f
                     || top_k == 1 || temperature == 0.0f;
    if (greedy) {
        INFINILM_ASSERT((logits->ndim() == 1 || batched) && logits->numel() > 0);
        INFINILM_ASSERT(indices->numel() == num_rows);

        // Greedy reduction on the host.
        //
        // The device path used to submit `infini::ops::Argmax` (aclnnMaxDim).
        // On CANN 9.1.0 that operator corrupts the process heap even for a
        // plain `[129280]` BF16 operand: a standalone ACLNN program returns
        // success, but glibc aborts on exit with "corrupted size vs.
        // prev_size in fastbins", and the long-running server dies with
        // SIGSEGV on the next heap touch. The corruption reproduces with FP32,
        // with a workspace enlarged by 1 MB and with guards around the
        // descriptors, so it is not a sizing or geometry problem.
        //
        // Vocabulary rows are only a few hundred kilobytes, and a single row
        // per request is needed, so the reduction is done on the host instead:
        // one synchronous D2H of <= 4 * vocab bytes per request, followed by a
        // plain max over floats. This removes the operator from the sampling
        // path entirely. The index write-back keeps the previous dtype.
        const auto vocab = batched ? logits->size(1) : logits->numel();
        const auto elem_bytes =
            dtype == DataType::kFloat32 ? 4
            : (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16) ? 2
                                                                           : 0;
        INFINILM_ASSERT(elem_bytes != 0 && "greedy sampling supports fp32/fp16/bf16");
        INFINILM_ASSERT(indices->dtype() == DataType::kInt32 ||
                        indices->dtype() == DataType::kInt64);

        std::vector<std::byte> row_bytes(vocab * elem_bytes);
        // `TensorImpl::data()` already accounts for the view offset and
        // `narrow` folds the row start into it, so the base pointer of a
        // `[1, 1, vocab]` slice points straight at its row and needs no extra
        // advance. Only a genuine `[rows, vocab]` operand steps by stride.
        const auto row_stride = batched && logits->shape().size() >= 2
                                    ? static_cast<size_t>(logits->strides()[0])
                                    : static_cast<size_t>(vocab);
        auto host_values = [&](size_t row) {
            const auto *base = logits->data()
                             + static_cast<size_t>(row) * row_stride * elem_bytes;
            runtime.memcpyD2H(row_bytes.data(), base, row_bytes.size());
            auto at = [&](size_t i) -> float {
                if (dtype == DataType::kFloat32) {
                    return reinterpret_cast<const float *>(row_bytes.data())[i];
                }
                const auto raw = reinterpret_cast<const uint16_t *>(row_bytes.data())[i];
                if (dtype == DataType::kBFloat16) {
                    return ::_bf16_to_f32(bf16_t{raw});
                }
                return ::_f16_to_f32(fp16_t{raw});
            };
            return at;
        };

        const bool as_int64 = indices->dtype() == DataType::kInt64;
        std::vector<int32_t> picked_int32(as_int64 ? 0 : num_rows);
        std::vector<int64_t> picked_int64(as_int64 ? num_rows : 0);

        for (size_t row = 0; row < num_rows; ++row) {
            auto value_at = host_values(row);
            size_t best = 0;
            float best_value = value_at(0);
            // First occurrence wins so ties resolve the same way as the
            // previous device reduction.
            for (size_t col = 1; col < vocab; ++col) {
                const float candidate = value_at(col);
                if (candidate > best_value) {
                    best_value = candidate;
                    best = col;
                }
            }
            if (as_int64) {
                picked_int64[row] = static_cast<int64_t>(best);
            } else {
                picked_int32[row] = static_cast<int32_t>(best);
            }
        }

        if (as_int64) {
            runtime.memcpyH2D(indices->data(), picked_int64.data(),
                              picked_int64.size() * sizeof(int64_t), false);
        } else {
            runtime.memcpyH2D(indices->data(), picked_int32.data(),
                              picked_int32.size() * sizeof(int32_t), false);
        }
        runtime.syncStream();
        return;


    }

    // Validate request scalars and the LM single-row/output-scalar layout.
    INFINILM_ASSERT(logits->ndim() == 1 && logits->numel() > 0 && logits->is_contiguous());
    INFINILM_ASSERT(indices->numel() == 1 && indices->is_contiguous());
    INFINILM_ASSERT(indices->dtype() == DataType::kInt32 || indices->dtype() == DataType::kInt64);
    INFINILM_ASSERT(std::isfinite(random_value));
    INFINILM_ASSERT(std::isfinite(top_p));
    INFINILM_ASSERT(top_k > 0);
    INFINILM_ASSERT(std::isfinite(temperature));
    INFINILM_ASSERT(greedy || temperature > 0.0f);

    const auto fill_config = infini::ops::Fill::DefaultConfig(device_type);
    const auto mul_config = infini::ops::Mul::DefaultConfig(device_type);
    const auto sampling_config = infini::ops::TopKTopPSamplingFromLogits::DefaultConfig(device_type);
    auto logits_2d = logits->view({1, logits->numel()});
    Tensor sampled_logits = logits_2d;
    Tensor scaled_logits;
    Tensor inverse_temperature;
    if (!greedy && temperature != 1.0f) {
        scaled_logits = Tensor::empty(runtime, logits_2d->shape(), dtype);
        inverse_temperature = Tensor::empty(runtime, {1, 1}, dtype);
        execution::submit<infini::ops::Fill>(
            runtime, execution::RecordingPolicy::AllowHostReplay, fill_config,
            inverse_temperature, static_cast<double>(1.0f / temperature), inverse_temperature);
        execution::submit<infini::ops::Mul>(
            runtime, execution::RecordingPolicy::AllowHostReplay, mul_config,
            logits_2d, inverse_temperature, scaled_logits);
        sampled_logits = scaled_logits;
    }

    // Host control views are eagerly copied into provider staging.
    // They are not Runtime-owned operands; the recording rejection above is required.
    int64_t top_k_value = greedy ? 1 : static_cast<int64_t>(top_k);
    float top_p_value = greedy ? 1.0f : top_p;
    const infini::ops::Device cpu{infini::ops::Device::Type::kCpu};
    const infini::ops::Tensor top_k_tensor(
        &top_k_value, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kInt64, cpu);
    const infini::ops::Tensor top_p_tensor(
        &top_p_value, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kFloat32, cpu);
    int64_t row_index = 0;
    std::optional<infini::ops::Tensor> row_indices;
    if (indices->dtype() == DataType::kInt64) {
        row_indices.emplace(
            &row_index, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kInt64, cpu);
    }
    auto output = indices->as_strided({1}, {1});
    uint32_t random_bits;
    static_assert(sizeof(random_bits) == sizeof(random_value));
    std::memcpy(&random_bits, &random_value, sizeof(random_bits));
    const std::optional<int64_t> seed{
        static_cast<int64_t>(uint64_t{0x4c4d5f73616d706cULL} ^ random_bits)};
    const std::optional<int64_t> offset{0};
    execution::submit<infini::ops::TopKTopPSamplingFromLogits>(
        runtime, execution::RecordingPolicy::AllowHostReplay, sampling_config,
        sampled_logits, top_k_tensor, top_p_tensor, row_indices,
        std::string{"joint"}, true, false, seed, offset, output);
}

} // namespace infinilm::engine

from ... import _core as infinicore

import os as _os
import sys as _sys


def _tr(tag):
    if _os.environ.get("INFINILM_DIAG_MTPTRACE") == "1":
        # Timestamped so the caller can attribute wall time to each phase
        # (target / draft / verify / refresh) instead of guessing which
        # forward dominates the step.
        import time as _t
        _sys.stderr.write("MTPTRC %.6f %s\n" % (_t.time(), tag))
        _sys.stderr.flush()


class DeepseekV4MtpRunner:
    """One-step speculative runner backed by the checkpoint's MTP layer."""

    def __init__(self, config, target_model_engine):
        if config.cache_type != "paged":
            raise ValueError("DeepSeek V4 MTP requires paged KV cache")
        if config.num_draft_tokens < 1:
            raise ValueError("DeepSeek V4 MTP requires num_draft_tokens >= 1")
        self.config = config
        self.target_model_engine = target_model_engine
        self.mtp_accept_count = 0
        self.mtp_total_count = 0

    def forward(self, scheduler_output, model_input):
        _tr("A_enter reqs=%d prefill=%s" % (
            len(getattr(scheduler_output, "scheduled_requests", [])),
            getattr(scheduler_output, "is_prefill", "?")))
        cache_ops = getattr(scheduler_output, "speculative_cache_ops", None)
        _tr("B_cacheops=%s" % (cache_ops is not None))
        if cache_ops is None:
            return self.target_model_engine.forward(**model_input).to_numpy().tolist()

        requests = scheduler_output.scheduled_requests
        if not requests:
            return []
        # MTP is speculative decoding, not a batch-size limit.  Every helper on
        # this path already works per-request:
        #   * ``_build_mtp_input`` walks ``input_offsets`` and emits one shifted
        #     row (tokens followed by that request's next token) per request,
        #   * ``_build_paged_verify_batch_input`` concatenates every candidate into
        #     one packed ``cu_seqlens`` batch,
        #   * ``SpeculativeCacheOps.verify_batch`` appends slots per candidate and
        #     rejects overlapping writable slots.
        # The previous ``len(requests) != 1`` guard serialised decode to one
        # request per step, which made concurrency useless (4 requests ran one
        # after another while the accelerator idled).  Keep only the shape
        # invariant the packers rely on, so ``max_batch_size`` can be raised.
        if model_input["input_offsets"].to_numpy().size - 1 != len(requests):
            raise ValueError(
                "Deepseek V4 MTP input_offsets must contain one entry per request plus sentinel"
            )

        target_input = dict(model_input)
        target_input["sample_all_positions"] = scheduler_output.is_prefill
        _tr("C_before_target_forward sample_all=%s" % target_input.get("sample_all_positions"))
        target_output = self.target_model_engine.forward_raw(**target_input)
        _tr("D_after_target_forward keys=%s" % sorted(target_output.keys()))
        target_token_ids = target_output["output_ids"].to_numpy().tolist()
        _tr("E_after_outids_n=%d" % len(target_token_ids))
        if not target_token_ids:
            return target_token_ids

        input_offsets = model_input["input_offsets"].to_numpy().tolist()
        # The sampler returns one row per request, not one row per prompt
        # position: prefill reduces the last token of each request only, so the
        # packed offset table cannot be used as an index into the result. A
        # decode step also contributes exactly one position per request. Both
        # cases therefore read ``output_ids`` positionally.
        n_requests = len(requests)
        if len(target_token_ids) < n_requests:
            raise RuntimeError(
                "DeepSeek V4 MTP expected at least %d sampled tokens, got %d"
                % (n_requests, len(target_token_ids))
            )
        target_tokens = [int(target_token_ids[index]) for index in range(n_requests)]
        outputs: list[list[int]] = [[] for _ in requests]
        candidates = []
        for index, (request, target_token) in enumerate(
            zip(requests, target_tokens)
        ):
            max_tokens = request.sampling_params.max_tokens
            remaining = (
                None
                if max_tokens is None
                else max_tokens - request.get_num_generated_tokens()
            )
            if remaining is not None and remaining <= 1:
                outputs[index] = [target_token]
                continue
            candidates.append(
                {
                    "req_idx": index,
                    "req": request,
                    "base_len": request.get_total_length(),
                    "remaining": remaining,
                    "target_token": target_token,
                }
            )

        if not candidates:
            return outputs

        mtp_input = self._build_mtp_input(
            model_input, target_output["hidden_states"], target_tokens
        )
        _tr("F_before_mtp_forward")
        mtp_output = self.target_model_engine.forward_raw(**mtp_input)
        _tr("G_after_mtp_forward")
        mtp_tokens = mtp_output["output_ids"].to_numpy().tolist()
        _tr("H_after_mtp_to_numpy")
        if len(mtp_tokens) != len(requests):
            raise RuntimeError("DeepSeek V4 MTP output count does not match batch")

        verify_candidates = []
        for candidate in candidates:
            req_idx = candidate["req_idx"]
            draft_tokens = [
                candidate["target_token"],
                int(mtp_tokens[req_idx]),
            ]
            verify_candidates.append({**candidate, "draft_tokens": draft_tokens})
            self.mtp_total_count += 1

        with cache_ops.verify_batch(verify_candidates) as reservation:
            verify_input = self._build_paged_verify_batch_input(verify_candidates)
            reservation.mark_submitted()
            _tr("I_before_verify_forward cands=%d" % len(verify_candidates))
            verify_output = self.target_model_engine.forward_raw(**verify_input)
            _tr("J_after_verify_forward")
            verify_token_ids = verify_output["output_ids"].to_numpy().tolist()
            _tr("K_after_verify_to_numpy n=%d" % len(verify_token_ids))
            expected_count = sum(
                len(row["draft_tokens"]) for row in verify_candidates
            )
            if len(verify_token_ids) != expected_count:
                _sys.stderr.write(
                    "MTP_VERIFY_MISMATCH got=%d expected=%d cands=%d offsets=%s "
                    "verify_input_offsets=%s\n"
                    % (len(verify_token_ids), expected_count,
                       len(verify_candidates), input_offsets,
                       verify_input["input_offsets"].to_numpy().tolist()))
                _sys.stderr.flush()
                raise RuntimeError(
                    "DeepSeek V4 MTP verification output count does not match batch"
                )
            if any(type(token) is not int or token < 0 for token in verify_token_ids):
                raise RuntimeError(
                    "DeepSeek V4 MTP verification requires integer token IDs"
                )

            verify_offsets = verify_input["input_offsets"].to_numpy().tolist()
            refresh_tokens = [
                int(verify_token_ids[int(verify_offsets[index + 1]) - 1])
                for index in range(len(verify_candidates))
            ]
            refresh_input = self._build_mtp_input(
                verify_input, verify_output["hidden_states"], refresh_tokens
            )
            _tr("L_before_refresh_forward")
            self.target_model_engine.forward_raw(**refresh_input)
            _tr("M_after_refresh_forward")
            reservation.mark_completed()

            keep_lengths = []
            offset = 0
            for candidate in verify_candidates:
                request = candidate["req"]
                draft_tokens = candidate["draft_tokens"]
                segment = verify_token_ids[offset : offset + len(draft_tokens)]
                offset += len(draft_tokens)

                accepted = 1
                if draft_tokens[1] == segment[0]:
                    accepted = 2
                    correction = int(segment[1])
                    self.mtp_accept_count += 1
                else:
                    correction = int(segment[0])
                output_tokens = draft_tokens[:accepted] + [correction]
                remaining = candidate["remaining"]
                if remaining is not None:
                    output_tokens = output_tokens[:remaining]
                if not request.sampling_params.ignore_eos:
                    for token_index, token in enumerate(output_tokens):
                        if token in request.eos_token_ids:
                            output_tokens = output_tokens[: token_index + 1]
                            break
                accepted = min(accepted, len(output_tokens))
                keep_lengths.append(candidate["base_len"] + accepted)
                outputs[candidate["req_idx"]] = output_tokens

            _tr("N_before_commit")
            reservation.commit(keep_lengths)
            _tr("O_after_commit")

        return outputs

    @staticmethod
    def _v4_width(tables, field_name, seq_lens):
        """Select the narrowest width that every row can address safely.

        The vendor Compressor indexes its state table with the ABSOLUTE
        position ``past / blockSize`` (compressor_block_vec_full_load.h:681-683,
        714-716). A table that trails ``past / blockSize`` makes that read land
        in the next request's row (or off the tensor end on the last row), so
        size from both ``len(table) + 1`` and ``(seq_len + 2) // blockSize + 2``.
        """
        # The scheduler allocates the real state blocks during verify_batch;
        # here we only need one zero column of headroom so the Compressor's
        # absolute-position probe stays inside the tensor.
        return max(len(t) for t in tables) + 1

    def _build_paged_verify_batch_input(self, candidates):
        tokens = []
        position_ids = []
        past_lens = []
        seq_lens = []
        input_offsets = [0]
        cu_seqlens = [0]
        slot_mapping = []
        block_tables = []
        # DeepSeek V4 heterogeneous caches. Source these from the underlying
        # per-ratio tables, NOT from block_table: the Compressor kernel addresses
        # its own state_cache with that cache's block size, and the KV table uses
        # 32-token pages. Dim 0 of the rope table additionally has to satisfy
        # min(T, T/cmpRatio+batch) from the vendor tiling, so the ratio128 group
        # needs a r128-length table of its own (r4-length would under-address).
        v4_tables = {
            "ratio4_block_tables": [],
            "ratio128_block_tables": [],
            "state4_block_tables": [],
            "state128_block_tables": [],
        }
        table_sources = {
            "ratio4_block_tables": "ratio4_block_table",
            "ratio128_block_tables": "ratio128_block_table",
            "state4_block_tables": "state4_block_table",
            "state128_block_tables": "state128_block_table",
        }
        # Pad the KV table with 0, not -1.  deepseek_v4_for_causal_lm.cpp:1174
        # falls back to metadata.block_tables whenever the state table for a
        # ratio is absent, so the KV table can reach the Compressor.  A -1 pad
        # there is widened to 0xFFFFFFFFFFFFFFFF and overflows the 48-bit GM
        # address ("The GM address accessed by scalar exceeds 48 bits"), i.e.
        # the same fault as a -1 state pad.  Padded columns belong to no live
        # sequence, so a valid, in-range block id keeps them unreachable.
        max_block_table_len = max(
            len(candidate["block_table"]) for candidate in candidates
        )

        for candidate in candidates:
            base_len = candidate["base_len"]
            draft_tokens = candidate["draft_tokens"]
            tokens.extend(draft_tokens)
            position_ids.extend(range(base_len, base_len + len(draft_tokens)))
            past_lens.append(base_len)
            seq_lens.append(base_len + len(draft_tokens))
            input_offsets.append(input_offsets[-1] + len(draft_tokens))
            cu_seqlens.append(cu_seqlens[-1] + base_len + len(draft_tokens))
            slot_mapping.extend(candidate["slot_mapping"])
            block_tables.append(
                candidate["block_table"]
                + [0] * (max_block_table_len - len(candidate["block_table"]))
            )
            # DeepSeek V4 heterogeneous caches: the Compressor kernel addresses
            # state_cache with its OWN block size (state_cache.shape()[1]), so
            # these tables must be forwarded. Without them the model falls back
            # to block_tables (KV table, 32-token pages) and the Compressor
            # computes an out-of-table block id -> MTE invalid-GM-address.
            for field_name, attr in table_sources.items():
                v4_tables[field_name].append(list(getattr(candidate["req"], attr)))

        return {
            "input_ids": infinicore.from_list_host(
                [tokens], dtype=infinicore.int64
            ),
            "position_ids": infinicore.from_list_host(
                position_ids, dtype=infinicore.int64
            ),
            "past_kv_lengths": infinicore.from_list_host(
                past_lens, dtype=infinicore.int32
            ),
            "total_kv_lengths": infinicore.from_list_host(
                seq_lens, dtype=infinicore.int32
            ),
            "input_offsets": infinicore.from_list_host(
                input_offsets, dtype=infinicore.int32
            ),
            "cu_seqlens": infinicore.from_list_host(
                cu_seqlens, dtype=infinicore.int32
            ),
            "block_tables": infinicore.from_list_host(
                block_tables, dtype=infinicore.int32
            ),
            # Pad the heterogeneous block tables to a common width with 0, not -1.
            # The Compressor reads these tables as
            #   ``idInBlockTable = blockTableGm.GetValue(...)``   (int32)
            #   ``stateOffset = idInBlockTable * stateCacheStrideDim0 + ...`` (uint64)
            # inside ``ReadFromCacheState`` (compressor_block_vec_full_load.h:716-721)
            # WITHOUT the ``!= 0`` guard that ``WriteToCacheState`` has.  A -1 pad is
            # therefore widened to 0xFFFFFFFFFFFFFFFF and multiplied into the state
            # cache offset, so the kernel issues ``MTE invalid GM address``/EZ9999.
            # It only shows up once a verify batch mixes requests with different
            # ``past`` values, because that is when the tables need padding; equal
            # length batches never allocate the offending column.  0 is a valid,
            # in-range block id, so the padded columns stay harmless.
            # One extra zero column of headroom for the per-request tables.
            # The vendor Compressor indexes its state table with the ABSOLUTE
            # sequence position:
            #   idInBlockTable = blockTableGm[batchIdx * width + past / blockSize]
            # (compressor_block_vec_full_load.h:681-683 / 714-716).  A step that
            # starts exactly on a block boundary (past % blockSize == 0, e.g.
            # past=1344 with blockSize=32 -> offset 42) legitimately needs the
            # block holding positions [past, past + step).  A table sized to
            # exactly past / blockSize columns ends one int32 short, so the
            # kernel reads past the tensor, turns the garbage into a state-cache
            # GM offset and raises "scalar exceeds 48 bits" / EZ9999.  Padding
            # with 0 is safe because 0 is the kernel's "no block" sentinel
            # (`if (idInBlockTable != 0)`).
            **{
                field_name: infinicore.from_list_host(
                    [list(t) + [0] * (self._v4_width(tables, field_name, seq_lens) - len(t))
                     for t in tables],
                    dtype=infinicore.int32,
                )
                for field_name, tables in v4_tables.items()
                if tables
            },
            "slot_mapping": infinicore.from_list_host(
                slot_mapping, dtype=infinicore.int64
            ),
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
            "sample_all_positions": True,
        }

    def _build_mtp_input(self, base_input, target_hidden_states, next_tokens):
        input_offsets = base_input["input_offsets"].to_numpy().tolist()
        flat_tokens = base_input["input_ids"].to_numpy().reshape(-1).tolist()
        if len(next_tokens) != len(input_offsets) - 1:
            raise ValueError("DeepSeek V4 MTP next-token batch mismatch")

        shifted_tokens = []
        for index, next_token in enumerate(next_tokens):
            start = int(input_offsets[index])
            end = int(input_offsets[index + 1])
            if end <= start:
                raise ValueError("DeepSeek V4 MTP requires non-empty query rows")
            shifted_tokens.extend(int(token) for token in flat_tokens[start + 1 : end])
            shifted_tokens.append(int(next_token))

        mtp_input = dict(base_input)
        mtp_input["input_ids"] = infinicore.from_list_host(
            [shifted_tokens], dtype=infinicore.int64
        )
        mtp_input["target_hidden_states"] = target_hidden_states
        mtp_input["temperature"] = 1.0
        mtp_input["top_k"] = 1
        mtp_input["top_p"] = 1.0
        mtp_input["sample_all_positions"] = False
        mtp_input.pop("sampling_rows", None)
        mtp_input.pop("random_values", None)
        return mtp_input

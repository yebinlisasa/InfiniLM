from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .processor import InfinilmProcessor


class BasicLLMProcessor(InfinilmProcessor):
    def __init__(self, model_dir_path: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir_path, trust_remote_code=True
        )

    def _tensor_from_list(self, data, dtype):
        from .. import _core as infinicore

        return infinicore.from_list(data, dtype=dtype)

    @override
    def __call__(self, prompt: str, return_tensors: str = None, **kwargs) -> dict:
        # add_special_tokens=False Prevent duplicate BOS token for Llama-3/3.1 models.
        # The `prompt` string here is already rendered by `apply_chat_template(tokenize=False)`,
        # which explicitly includes the `<|begin_of_text|>` (BOS) token at the start.
        # Since `LlamaTokenizerFast` defaults to `add_bos_token=True`, calling the tokenizer
        # with the default `add_special_tokens=True` would prepend a second BOS token.
        # This shifts the RoPE positional encodings by 1 and causes greedy decoding outputs
        # to diverge significantly from HuggingFace. We must explicitly disable it.
        if return_tensors is None:
            return self.tokenizer(prompt, add_special_tokens=False)
        if return_tensors == "infini":
            from .. import _core as infinicore

            arrays = self.tokenizer(
                prompt, return_tensors="np", add_special_tokens=False
            )
            return {key: infinicore.from_numpy(array) for key, array in arrays.items()}

        # Delegate native tokenizer formats (and their unsupported-mode errors).
        return self.tokenizer(
            prompt, return_tensors=return_tensors, add_special_tokens=False
        )

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = self._normalize_text_messages(conversation)
        return self.tokenizer.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @staticmethod
    def _normalize_text_messages(conversation):
        normalized_conversation = []
        for message in conversation:
            if isinstance(message["content"], list):
                assert len(message["content"]) == 1, (
                    "Only one content item supported in list"
                )
                content_item = message["content"][0]
                assert "type" in content_item and "text" in content_item, (
                    "Content dict must have 'type' and 'text' keys"
                )
                normalized_conversation.append(
                    {**message, "content": content_item["text"]}
                )
            else:
                normalized_conversation.append(message)
        return normalized_conversation

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        """Process a batch of data and return a dictionary of model inputs."""
        if isinstance(scheduler_output, StaticSchedulerOutput):
            return self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        elif isinstance(scheduler_output, SchedulerOutput):
            return self._build_model_input_from_batch_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        else:
            raise ValueError(
                "scheduler_output must be an instance of SchedulerOutput or StaticSchedulerOutput"
            )

    def _build_model_input_from_static_scheduler_output(
        self, scheduler_output: StaticSchedulerOutput, temperature, top_p, top_k
    ) -> dict:
        """Construct model inputs for prefill or decode phase.

        Static cache model inputs:

        Prefill phase (with prefix cache reuse):
            - input_ids: Tokens after the cached prefix [1, prompt_length - prefix_hit_len]
            - position_ids: [prefix_hit_len, ..., prompt_length-1]
            - past_kv_lengths: [prefix_hit_len]  (reuse cached prefix)
            - total_kv_lengths: [prompt_length]

        Decode phase:
            - input_ids: Only the last generated token [1, 1]
            - position_ids: [current_position] (position in full sequence)
            - past_kv_lengths: [num_local_cached_tokens]
            - total_kv_lengths: [total_tokens]
        """
        from .. import _core as infinicore

        """Build model input from static scheduler output."""
        if scheduler_output.num_requests > 1:
            if scheduler_output.is_prefill:
                raise ValueError("static multi-row forward only supports decode")
            rows = scheduler_output.physical_rows
            count = scheduler_output.num_requests
            if (
                len(scheduler_output.scheduled_requests) != count
                or len(rows) != count
                or len(set(rows)) != count
                or any(
                    row < 0 or row >= scheduler_output.cache_capacity for row in rows
                )
                or scheduler_output.cache_row_length <= 0
            ):
                raise ValueError("static decode requires two distinct physical rows")
            input_ids = []
            position_ids = []
            past_lengths = []
            total_lengths = []
            slots = []
            for req, row in zip(scheduler_output.scheduled_requests, rows):
                total = req.get_total_length()
                past = total - 1
                if (
                    past < 0
                    or total > scheduler_output.cache_row_length
                    or total > 2**31 - 1
                    or (not req.generated_token_ids and not req.prompt_token_ids)
                ):
                    raise ValueError(
                        "static decode length or token exceeds its cache row"
                    )
                last_token = (
                    req.generated_token_ids[-1]
                    if req.generated_token_ids
                    else req.prompt_token_ids[-1]
                )
                input_ids.append([last_token])
                position_ids.append([past])
                past_lengths.append(past)
                total_lengths.append(total)
                slots.append(row * scheduler_output.cache_row_length + past)
            if sum(total_lengths) > 2**31 - 1:
                raise ValueError(
                    "static decode cumulative sequence length overflows int32"
                )
            return {
                "input_ids": self._tensor_from_list(input_ids, dtype=infinicore.int64),
                "position_ids": self._tensor_from_list(
                    position_ids, dtype=infinicore.int64
                ),
                "past_kv_lengths": self._tensor_from_list(
                    past_lengths, dtype=infinicore.int32
                ),
                "total_kv_lengths": self._tensor_from_list(
                    total_lengths, dtype=infinicore.int32
                ),
                "input_offsets": self._tensor_from_list(
                    list(range(count + 1)), dtype=infinicore.int32
                ),
                "cu_seqlens": self._tensor_from_list(
                    [0] + [sum(total_lengths[:i]) for i in range(1, count + 1)],
                    dtype=infinicore.int32,
                ),
                "block_tables": self._tensor_from_list(
                    [[row] for row in rows], dtype=infinicore.int32
                ),
                "slot_mapping": self._tensor_from_list(slots, dtype=infinicore.int64),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }
        if scheduler_output.num_requests != 1:
            raise ValueError("static scheduler output requires one or two requests")
        req = scheduler_output.scheduled_requests[0]

        if scheduler_output.is_prefill:
            # Prefill: only send tokens not already in cache
            tokens = req.get_input_tokens()
            prefix_hit_len = scheduler_output.prefix_hit_len
            input_tokens = tokens[prefix_hit_len:]
            input_ids = [input_tokens]
            position_ids = [list(range(prefix_hit_len, len(tokens)))]
            past_kv_len = prefix_hit_len
            total_kv_len = len(tokens)
            input_offsets = [0, len(input_tokens)]
        else:
            # Decode: send only the last generated token
            last_token = (
                req.generated_token_ids[-1]
                if req.generated_token_ids
                else req.prompt_token_ids[-1]
            )
            current_position = req.get_total_length() - 1
            input_ids = [[last_token]]
            position_ids = [[current_position]]
            past_kv_len = current_position
            total_kv_len = req.get_total_length()
            input_offsets = [0, 1]

        row = scheduler_output.physical_row
        if (
            row < 0
            or row >= scheduler_output.cache_capacity
            or scheduler_output.cache_row_length <= 0
            or past_kv_len < 0
            or not input_ids[0]
            or total_kv_len != past_kv_len + len(input_ids[0])
            or total_kv_len > scheduler_output.cache_row_length
        ):
            raise ValueError("static scheduler supplied an invalid cache row")
        slot_mapping = [
            row * scheduler_output.cache_row_length + past_kv_len + token
            for token in range(len(input_ids[0]))
        ]

        return {
            "input_ids": self._tensor_from_list(input_ids, dtype=infinicore.int64),
            "position_ids": self._tensor_from_list(position_ids, dtype=infinicore.int64),
            "past_kv_lengths": self._tensor_from_list(
                [past_kv_len], dtype=infinicore.int32
            ),
            "total_kv_lengths": self._tensor_from_list(
                [total_kv_len], dtype=infinicore.int32
            ),
            "input_offsets": self._tensor_from_list(
                input_offsets, dtype=infinicore.int32
            ),
            "cu_seqlens": self._tensor_from_list(
                [0, total_kv_len], dtype=infinicore.int32
            ),
            "block_tables": (
                self._tensor_from_list([[row]], dtype=infinicore.int32)
                if scheduler_output.cache_capacity > 1
                else None
            ),
            "slot_mapping": (
                self._tensor_from_list(slot_mapping, dtype=infinicore.int64)
                if scheduler_output.cache_capacity > 1
                else None
            ),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        }

    def _build_model_input_from_batch_scheduler_output(
        self, scheduler_output: SchedulerOutput, temperature, top_p, top_k
    ) -> dict:
        """Construct model inputs for prefill or decode phase.

        Prefill phase:
            - input_ids: Flattened token list (excluding cached tokens)
            - position_ids: Position IDs for new tokens in complete sequence
            - past_kv_lengths: Number of cached tokens per request
            - total_kv_lengths: Total tokens (cached + new) per request
            - input_offsets: Start position of each request in flattened array
            - block_tables: Padded block_table for each request
            - slot_mapping: Token to slot mappings

        Decode phase:
            - input_ids: Only last generated token per request
            - position_ids: Position of last token in complete sequence
            - past_kv_lengths: Number of cached tokens per request
            - total_kv_lengths: Total sequence length per request
            - input_offsets: Offsets for each request
            - block_tables: Padded block_table for each request
            - slot_mapping: Single slot per request
        """
        from .. import _core as infinicore

        if not scheduler_output.scheduled_requests:
            raise RuntimeError(
                "build_model_inputs called with empty scheduled_requests"
            )

        tokens = []
        seq_lens = []
        seq_offsets = [0]
        block_tables = []
        deepseek_v4_block_tables = {
            "ratio4_block_tables": [],
            "ratio128_block_tables": [],
            "state4_block_tables": [],
            "state128_block_tables": [],
        }
        slot_mapping = []
        cached_lens = []
        position_ids = []
        cu_seqlens = [0]

        max_block_table_len = max(
            len(req.block_table) for req in scheduler_output.scheduled_requests
        )
        current_offset = 0

        for req in scheduler_output.scheduled_requests:
            num_cached = req.num_local_cached_tokens
            if scheduler_output.is_prefill:
                # Prefill phase
                req_tokens = req.get_input_tokens()
                # A chunked prefill schedules only part of the
                # remaining prompt; past KV covers num_cached.
                compute_end = num_cached + (
                    req.num_scheduled_tokens
                    if req.num_scheduled_tokens is not None
                    else len(req_tokens) - num_cached
                )
                tokens_to_compute = req_tokens[num_cached:compute_end]
                tokens.extend(tokens_to_compute)

                compute_len = len(tokens_to_compute)
                # KV total length: cached prefix plus this step's
                # tokens (equals the full prompt for whole prefills).
                seq_len = num_cached + compute_len
                seq_lens.append(seq_len)

                current_offset += compute_len
                seq_offsets.append(current_offset)

                slot_mapping.extend(req.slot_mapping)
                cached_lens.append(num_cached)
                position_ids.extend(range(num_cached, num_cached + compute_len))

            else:
                # Decode phase
                seq_len = req.get_total_length()
                last_token = (
                    req.generated_token_ids[-1]
                    if req.generated_token_ids
                    else req.prompt_token_ids[-1]
                )
                tokens.append(last_token)
                seq_lens.append(seq_len)

                current_offset += 1
                seq_offsets.append(current_offset)

                slot_mapping.extend(req.slot_mapping)
                cached_lens.append(num_cached)
                position_ids.append(seq_len - 1)

            # Pad block_table with 0, not -1.  deepseek_v4_for_causal_lm.cpp
            # falls back to metadata.block_tables whenever the state table for a
            # compression ratio is absent, so this KV table can reach the
            # Compressor.  Its ReadFromCacheState computes
            #   stateOffset = idInBlockTable * stateCacheStrideDim0 + ...
            # with no ``!= 0`` guard, so a -1 pad is widened to
            # 0xFFFFFFFFFFFFFFFF and overflows the 48-bit GM address
            # ("The GM address accessed by scalar exceeds 48 bits", EZ9999).
            # Padded columns belong to no live sequence, so an in-range block id
            # (0) keeps them unreachable.
            padded_block_table = req.block_table + [0] * (
                max_block_table_len - len(req.block_table)
            )
            block_tables.append(padded_block_table)
            for field_name, tables in deepseek_v4_block_tables.items():
                tables.append(getattr(req, field_name[:-1]))
            if __import__("os").environ.get("INFINILM_DIAG_PATHECK"):
                try:
                    _l = "phase=%s req=%s total=%d num_cached=%d prompt=%d gen=%d bt=%s r4=%s s4=%s s128=%s slot=%s\n" % (
                        "prefill" if scheduler_output.is_prefill else "decode",
                        str(req.request_id), req.get_total_length(),
                        num_cached, req.get_prompt_length(),
                        len(req.generated_token_ids),
                        list(req.block_table), list(req.ratio4_block_table),
                        list(req.state4_block_table), list(req.state128_block_table),
                        list(req.slot_mapping))
                    with open("/tmp/pathcek.log", "a") as _f:
                        _f.write(_l); _f.flush()
                except Exception as _e:
                    with open("/tmp/pathcek.log","a") as _f:
                        _f.write("ERR %r\n" % (_e,)); _f.flush()
            cu_seqlens.append(cu_seqlens[-1] + seq_len)

        if __import__("os").environ.get("INFINILM_DIAG_TBLEN"):
            import os as _os, sys as _sys
            try:
                _rows = []
                for _i, _req in enumerate(scheduler_output.scheduled_requests):
                    _rows.append({
                        "i": _i,
                        "total": _req.get_total_length(),
                        "s4_len": len(_req.state4_block_table),
                        "s128_len": len(_req.state128_block_table),
                        "r4_len": len(_req.ratio4_block_table),
                        "need4": _req.get_total_length() // 32,
                    })
                _sys.stderr.write("TBLEN %s\n" % __import__("json").dumps(_rows, separators=(",", ":")))
                _sys.stderr.flush()
            except Exception as _e:
                _sys.stderr.write("TBLEN_ERR %r\n" % (_e,)); _sys.stderr.flush()

        def padded_deepseek_v4_table(field_name, seq_lens_list=None):
            tables = deepseek_v4_block_tables[field_name]
            if not tables:
                return None
            # The vendor Compressor indexes its state table with the ABSOLUTE
            # sequence position:
            #   idInBlockTable = blockTableGm[batchIdx * width + past / blockSize]
            # (compressor_block_vec_full_load.h:681-683 / 714-716).  A table
            # whose length trails past/blockSize (because some paths allocate
            # slots by num_new_tokens only, or _widen_state_block_tables missed
            # this path) makes that read land in the NEXT request's row -- and
            # on the last row it walks off the tensor end and turns the
            # garbage into a state-cache GM offset ("scalar exceeds 48 bits",
            # EZ9999).  Size the table so every row can address its own
            # past/blockSize, and keep one extra column of headroom so a step
            # starting exactly on a block boundary is covered too.
            # The scheduler now allocates the real blocks (see
            # SpeculativeCacheOps.verify_batch and _widen_state_block_tables);
            # this layer only pads the batch to a common width, so a single
            # extra column of zeros is all that is needed to keep the
            # Compressor's absolute-position probe inside the tensor.
            width = max(len(t) for t in tables) + 1
            return self._tensor_from_list(
                [table + [0] * (width - len(table)) for table in tables],
                dtype=infinicore.int32,
            )
        if __import__("os").environ.get("INFINILM_DIAG_PYTAB"):
            import os, sys
            try:
                _tbl = {}
                for _req in scheduler_output.scheduled_requests:
                    _tbl[str(_req.request_id)] = {
                        "total": _req.get_total_length(),
                        "bt": list(_req.block_table),
                        "r4": list(_req.ratio4_block_table),
                        "r128": list(_req.ratio128_block_table),
                        "s4": list(_req.state4_block_table),
                        "s128": list(_req.state128_block_table),
                        "slot": list(_req.slot_mapping),
                    }
                sys.stderr.write("PYTAB pid=%d phase=%s %s\n" % (
                    os.getpid(), "prefill" if scheduler_output.is_prefill else "decode",
                    __import__("json").dumps(_tbl, separators=(",", ":"))))
                sys.stderr.flush()
            except Exception as _e:
                sys.stderr.write("PYTAB_ERR %r\n" % (_e,)); sys.stderr.flush()

        return {
            "input_ids": self._tensor_from_list([tokens], dtype=infinicore.int64),
            "position_ids": self._tensor_from_list(position_ids, dtype=infinicore.int64),
            "past_kv_lengths": self._tensor_from_list(
                cached_lens, dtype=infinicore.int32
            ),
            "total_kv_lengths": self._tensor_from_list(seq_lens, dtype=infinicore.int32),
            "input_offsets": self._tensor_from_list(seq_offsets, dtype=infinicore.int32),
            "cu_seqlens": self._tensor_from_list(cu_seqlens, dtype=infinicore.int32),
            "block_tables": self._tensor_from_list(block_tables, dtype=infinicore.int32),
            "ratio4_block_tables": padded_deepseek_v4_table("ratio4_block_tables", seq_lens),
            "ratio128_block_tables": padded_deepseek_v4_table("ratio128_block_tables", seq_lens),
            "state4_block_tables": padded_deepseek_v4_table("state4_block_tables", seq_lens),
            "state128_block_tables": padded_deepseek_v4_table("state128_block_tables", seq_lens),
            "slot_mapping": self._tensor_from_list(slot_mapping, dtype=infinicore.int64),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        }

    @override
    def get_tokenizer(self):
        return self.tokenizer

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        return []

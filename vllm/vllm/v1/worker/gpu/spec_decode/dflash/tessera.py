# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.tessera_suffix.proposer import (
    _U32,
    _Handle,
    _Size,
    _Tokens,
)


class HybridLibrary:
    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        self.new = lib.tessera_hybrid_new
        self.new.argtypes = [_Tokens, _Size, _Size, _Size, _Size]
        self.new.restype = _Handle
        self.begin = lib.tessera_hybrid_begin
        self.begin.argtypes = [
            _Handle,
            _Tokens,
            _Size,
            _Size,
            _Size,
            _Size,
            ctypes.c_bool,
            _Tokens,
            _Size,
        ]
        self.begin.restype = _Size
        self.stitch = lib.tessera_hybrid_stitch
        self.stitch.argtypes = [_Handle, _Tokens, _Size, _Size, ctypes.POINTER(_Size)]
        self.stitch.restype = _Size
        self.free = lib.tessera_suffix_free
        self.free.argtypes = [_Handle]
        self.free.restype = None


@dataclass
class HybridRequest:
    handle: int
    length: int
    end: int
    base: int = 0


class TesseraDFlashSpeculator(DFlashSpeculator):
    def __init__(self, vllm_config, device):
        parallel = vllm_config.parallel_config
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or vllm_config.scheduler_config.async_scheduling
            or not vllm_config.model_config.enforce_eager
            or vllm_config.model_config.enable_prompt_embeds
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.watermark_config is not None
        ):
            raise ValueError(
                "tessera_dflash requires one GPU, eager synchronous scheduling, "
                "and disabled prefix caching, prompt embeddings and watermarking"
            )
        super().__init__(vllm_config, device)
        options = self.speculative_config.speculator_options
        assert options is not None
        self.library = HybridLibrary(options["library"])
        self.verify_limit = self.speculative_config.num_speculative_tokens
        self.suffix_max = options.get("suffix_max", 16)
        self.suffix_min = options.get("suffix_min", 4)
        self.bypass_min = options.get("bypass_min", 6)
        self.enable_bypass = options.get("enable_bypass", True)
        self.enable_stitch = options.get("enable_stitch", True)
        self.requests: dict[str, HybridRequest] = {}
        self.metrics: Counter = Counter()
        self.warming_up = False

    @contextmanager
    def synthetic_warmup(self):
        self.warming_up = True
        try:
            yield
        finally:
            self.warming_up = False

    def propose_warmup(self, *args, **kwargs):
        base = self.propose(*args, **kwargs)
        # Synthetic verification schedules the full width for every request.
        return torch.nn.functional.pad(
            base, (0, self.verify_limit - base.shape[1]), value=0
        )

    def add_request(self, req_index, new_req_data):
        if self.warming_up:
            return
        params = new_req_data.sampling_params
        if (
            params is None
            or params.temperature != 0
            or params.structured_outputs is not None
            or new_req_data.mm_features
        ):
            raise ValueError("tessera_dflash supports greedy text requests")
        self._discard(new_req_data.req_id)
        ids = new_req_data.prefill_token_ids
        handle = self.library.new(
            (_U32 * len(ids))(*ids),
            len(ids),
            self.suffix_max,
            self.suffix_min,
            self.bypass_min,
        )
        self.requests[new_req_data.req_id] = HybridRequest(
            handle, len(ids), new_req_data.prompt_len + params.max_tokens
        )

    def _discard(self, req_id):
        state = self.requests.pop(req_id, None)
        if state is not None:
            self.library.free(state.handle)

    def on_requests_finished(self, finished_req_ids):
        for req_id in finished_req_ids:
            self._discard(req_id)

    def shutdown(self):
        self.on_requests_finished(set(self.requests))
        super().shutdown()

    def _select_batch(self, batch, active):
        offsets = batch.query_start_loc_np
        rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in active])
        lengths = np.diff(offsets)[active]
        starts = np.empty(len(active) + 1, dtype=np.int32)
        starts[0] = 0
        np.cumsum(lengths, out=starts[1:])
        indices = async_tensor_h2d(torch.tensor(active, dtype=torch.long), self.device)
        selected = replace(
            batch,
            req_ids=[batch.req_ids[i] for i in active],
            num_reqs=len(active),
            num_reqs_after_padding=len(active),
            num_tokens=len(rows),
            num_tokens_after_padding=len(rows),
            num_scheduled_tokens=lengths,
            idx_mapping=batch.idx_mapping[indices],
            idx_mapping_np=batch.idx_mapping_np[active],
            positions=batch.positions[
                async_tensor_h2d(torch.from_numpy(rows), self.device)
            ],
            query_start_loc=async_tensor_h2d(torch.from_numpy(starts), self.device),
            query_start_loc_np=starts,
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound[active],
        )
        return selected, indices

    def propose_hybrid(self, output, batch, *args, **kwargs):
        attn, slots, hidden, aux, sampled, rejected, *state = args
        budget = min(kwargs.pop("num_speculative_tokens"), self.verify_limit)
        start = perf_counter()
        output.copy_event.synchronize()
        self.metrics["target_output_wait_ms"] += (perf_counter() - start) * 1000
        counts = output.num_sampled_tokens_np
        verified = output.num_verified_tokens_per_req_np
        drafts = [[] for _ in batch.req_ids]
        limits = [0] * batch.num_reqs
        active = []
        for i, req_id in enumerate(batch.req_ids):
            count = int(counts[i])
            if count == 0:
                continue
            request = self.requests[req_id]
            tokens = output.sampled_token_ids[i, :count]
            request.length += count
            limit = max(
                0,
                min(
                    budget,
                    request.end - request.length - 1,
                    self.max_model_len - request.length - 1,
                ),
            )
            limits[i] = limit
            checked = int(verified[i]) if verified is not None else 0
            accepted = min(count - 1, checked)
            base = min(request.base, checked)
            base_accepted = min(accepted, base)
            self.metrics["dflash_verified"] += base
            self.metrics["dflash_accepted"] += base_accepted
            self.metrics["suffix_verified"] += checked - base
            self.metrics["suffix_accepted"] += accepted - base_accepted
            suffix_limit = min(limit, self.suffix_max) if self.enable_bypass else 0
            out = (_U32 * suffix_limit)()
            size = self.library.begin(
                request.handle,
                (_U32 * count)(*map(int, tokens)),
                count,
                checked,
                accepted,
                base,
                self.enable_stitch,
                out,
                suffix_limit,
            )
            request.base = 0
            if size:
                self.metrics["bypass_rounds"] += 1
                self.metrics["suffix_proposed"] += size
                drafts[i] = out[:size]
            elif limit:
                active.append(i)

        if len(active) < batch.num_reqs:
            # Context KV must remain current even for requests with no query pass.
            self.propose(batch, *args, num_speculative_tokens=0, **kwargs)
        if active:
            self.metrics["dflash_launches"] += 1
            selected = batch
            compact = len(active) < batch.num_reqs
            if compact:
                selected, indices = self._select_batch(batch, active)
                sampled, rejected = sampled[indices], rejected[indices]
                self.block_tables.gather_block_tables(selected.idx_mapping, len(active))
            start = perf_counter()
            base_ids = self.propose(
                selected,
                attn,
                slots,
                hidden,
                aux,
                sampled,
                rejected,
                *state,
                num_speculative_tokens=self.num_speculative_steps,
                context_precomputed=compact,
                **kwargs,
            ).tolist()
            self.metrics["draft_and_copy_ms"] += (perf_counter() - start) * 1000
            for i, ids in zip(active, base_ids):
                request = self.requests[batch.req_ids[i]]
                prefix = ids[: limits[i]]
                if -1 in prefix:
                    prefix = prefix[: prefix.index(-1)]
                base = len(prefix)
                self.metrics["dflash_rows"] += self.num_query_per_req
                if self.enable_stitch and base:
                    limit = min(limits[i], base + self.suffix_max)
                    buf = (_U32 * limit)(*prefix)
                    chosen = _Size()
                    size = self.library.stitch(
                        request.handle, buf, base, limit, ctypes.byref(chosen)
                    )
                    base = chosen.value
                    prefix = buf[:size]
                request.base = base
                self.metrics["dflash_proposed"] += base
                self.metrics["suffix_proposed"] += len(prefix) - base
                drafts[i] = prefix
        elif any(drafts):
            self.metrics["fully_bypassed_batches"] += 1
        return drafts

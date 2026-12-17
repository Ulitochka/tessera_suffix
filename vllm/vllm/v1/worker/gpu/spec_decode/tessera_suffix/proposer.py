# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig
    from vllm.v1.request import Request

_U32 = ctypes.c_uint32
_Size = ctypes.c_size_t
_Handle = ctypes.c_void_p
_Tokens = ctypes.POINTER(_U32)


class TesseraSuffixLibrary:
    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        self.new = lib.tessera_suffix_new
        self.new.argtypes = [_Tokens, _Size, _Size]
        self.new.restype = _Handle
        self.step = lib.tessera_suffix_step
        self.step.argtypes = [_Handle, _Tokens, _Size, _Size, _Size, _Tokens, _Size]
        self.step.restype = _Size
        self.free = lib.tessera_suffix_free
        self.free.argtypes = [_Handle]
        self.free.restype = None


@dataclass
class _SequenceState:
    handle: int
    prompt_len: int
    history_len: int


class TesseraSuffixProposer:
    """Drafts from the confirmed history of one request at a time."""

    def __init__(self, speculative_config: "SpeculativeConfig"):
        assert speculative_config.speculator_options is not None
        self.library = TesseraSuffixLibrary(
            speculative_config.speculator_options["library"]
        )
        self.max_k = speculative_config.num_speculative_tokens
        self.requests: dict[str, _SequenceState] = {}

    def discard(self, req_id: str) -> None:
        if (state := self.requests.pop(req_id, None)) is not None:
            self.library.free(state.handle)

    def close(self) -> None:
        for req_id in list(self.requests):
            self.discard(req_id)

    def propose(
        self,
        request: "Request",
        committed: Sequence[int],
        verified: int,
        accepted: int,
        limit: int,
    ) -> list[int]:
        if (
            request.prompt_token_ids is None
            or request.prompt_is_token_ids is not None
            or request.has_encoder_inputs
        ):
            self.discard(request.request_id)
            return []

        state = self.requests.get(request.request_id)
        if (
            state is None
            or state.prompt_len != request.num_prompt_tokens
            or state.history_len + len(committed) != request.num_tokens
        ):
            self.discard(request.request_id)
            prompt_len = request.num_prompt_tokens
            prompt = (_U32 * prompt_len)(*request.all_token_ids[:prompt_len])
            handle = self.library.new(prompt, prompt_len, self.max_k)
            state = _SequenceState(handle, prompt_len, prompt_len)
            self.requests[request.request_id] = state
            committed = request.all_token_ids[prompt_len:]
            verified = accepted = 0

        out = (_U32 * limit)()
        new_tokens = (_U32 * len(committed))(*committed)
        count = self.library.step(
            state.handle, new_tokens, len(committed), verified, accepted, out, limit
        )
        state.history_len += len(committed)
        return out[:count]

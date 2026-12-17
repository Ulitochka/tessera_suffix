"""Exercise scheduler-side drafts with vLLM and the real Rust shared library."""

import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import OPTConfig

from tests.v1.core.utils import full_layer, new_kv_cache_group
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ObservabilityConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.spec_decode.utils import stage_scheduler_drafts


def library_path() -> str:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    default = Path(__file__).parent / (
        "high_m_suffix/vllm_ffi/target/release/libtessera_suffix_vllm" + suffix
    )
    return str(Path(os.getenv("TESSERA_TEST_LIBRARY", str(default))).resolve())


@pytest.mark.parametrize("max_k", [15, 128])
def test_tessera_scheduler_acceptance(tmp_path: Path, max_k: int):
    OPTConfig(
        architectures=["OPTForCausalLM"],
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        ffn_dim=64,
        vocab_size=512,
        max_position_embeddings=1024,
    ).save_pretrained(tmp_path)
    spec = SpeculativeConfig(
        method="tessera_suffix",
        num_speculative_tokens=max_k,
        speculator_options={"library": library_path()},
    )
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), max_model_len=1024, skip_tokenizer_init=True
        ),
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SchedulerConfig(
            max_num_seqs=2,
            max_model_len=1024,
            max_num_batched_tokens=1024,
            is_encoder_decoder=False,
        ),
        observability_config=ObservabilityConfig(
            per_request_spec_decode_metrics="detailed"
        ),
        speculative_config=spec,
    )
    assert config.scheduler_config.async_scheduling is False
    layer = full_layer(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float32)
    )
    kv_cache = KVCacheConfig(128, [], [new_kv_cache_group(["layer"], layer)])
    config.cache_config.num_gpu_blocks = kv_cache.num_blocks
    scheduler = Scheduler(
        vllm_config=config,
        kv_cache_config=kv_cache,
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
        collect_stats=True,
    )

    reference = list(range(10, 270))
    reference[70] = 500  # A rejected suffix proposal at an edit boundary.
    request = Request(
        request_id="copy-with-edit",
        prompt_token_ids=list(range(10, 400)),
        sampling_params=SamplingParams(
            temperature=0.0, max_tokens=len(reference), ignore_eos=True
        ),
        pooling_params=None,
    )
    scheduler.add_request(request)
    accepted_total = 0
    drafted_total = 0
    verify_rounds = 0
    peak_width = 0
    offset = 0
    while offset < len(reference):
        scheduled = scheduler.schedule()
        draft = scheduled.scheduled_spec_decode_tokens.get(request.request_id, [])
        assert scheduled.total_num_scheduled_tokens > 0
        assert len(draft) <= max_k
        accepted = 0
        for candidate, target in zip(draft, reference[offset:]):
            if candidate != target:
                break
            accepted += 1
        sampled = reference[offset : offset + accepted + 1]
        offset += len(sampled)
        result = ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[sampled],
            num_drafted_tokens_per_req=[len(draft)] if draft else None,
            num_verified_tokens_per_req=[len(draft)] if draft else None,
        )
        scheduler.update_from_output(scheduled, result)
        if draft:
            drafted_total += len(draft)
            accepted_total += accepted
            verify_rounds += 1
            peak_width = max(peak_width, len(draft))
    assert list(request.output_token_ids) == reference
    assert request.spec_decode_metrics is not None
    metrics = request.spec_decode_metrics.to_dict()
    assert metrics["num_draft_tokens"] == drafted_total
    assert metrics["num_accepted_draft_tokens"] == accepted_total
    assert metrics["num_verified_draft_tokens"] == drafted_total
    assert metrics["num_spec_steps"] == verify_rounds
    assert accepted_total < drafted_total
    assert verify_rounds > 0
    if max_k == 15:
        assert peak_width == 15
    else:
        assert peak_width > 32
    assert not scheduler.scheduler_draft_proposer.requests
    print(
        f"{max_k=} {verify_rounds=} {drafted_total=} {accepted_total=} "
        f"accepted_per_round={accepted_total / verify_rounds:.2f} {peak_width=}"
    )
    scheduler.shutdown()


def test_scheduler_drafts_are_staged_by_request_slot():
    buffer = torch.full((4, 5), 99, dtype=torch.int64)
    stage_scheduler_drafts(buffer, torch.tensor([2, 0]), ["a", "b"], {"a": [7, 8, 9]})
    assert buffer.tolist() == [
        [-1, -1, -1, -1, -1],
        [99, 99, 99, 99, 99],
        [7, 8, 9, -1, -1],
        [99, 99, 99, 99, 99],
    ]

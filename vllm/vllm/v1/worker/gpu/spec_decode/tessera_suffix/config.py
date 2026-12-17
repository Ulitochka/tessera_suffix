# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class TesseraSuffixSpeculatorConfig(SpeculatorConfig):
    base_method = "tessera_suffix"
    scheduler_proposer_class = (
        "vllm.v1.worker.gpu.spec_decode.tessera_suffix.proposer.TesseraSuffixProposer"
    )
    supported_options = frozenset({"speculator_options"})

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        super().configure(spec)
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = 128

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        options = spec.speculator_options or {}
        library = options.get("library")
        if (
            not isinstance(library, str)
            or not Path(library).is_absolute()
            or options.keys() != {"library"}
        ):
            raise ValueError(
                "tessera_suffix requires speculator_options.library "
                "with an absolute path to the Tessera shared library."
            )
        if spec.enable_adaptive_verification:
            raise ValueError("tessera_suffix selects its own verification widths.")
        if spec.rejection_sample_method != "standard":
            raise ValueError("tessera_suffix requires standard token verification.")

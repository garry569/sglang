"""CPU guards for the M3.1 NVFP4 DeepEP low-latency CuteDSL path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

# Import quantization before the MoE runners; the reverse is a circular import.
# isort: off
from sglang.srt.layers.quantization import minimax_m3_nvfp4
from sglang.srt.layers.moe.moe_runner import flashinfer_cutedsl

# isort: on
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    pre_permute_deepep_ll_to_deep_gemm,
)
from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestMiniMaxM3Nvfp4CuteDslGuards(CustomTestCase):
    def test_scheme_rejects_cutedsl_without_deepep(self):
        with (
            mock.patch.object(
                minimax_m3_nvfp4,
                "get_platform",
                return_value=SimpleNamespace(
                    is_blackwell=True, is_hip=False, is_gfx95=False
                ),
            ),
            mock.patch.object(
                minimax_m3_nvfp4,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.FLASHINFER_CUTEDSL,
            ),
            mock.patch.object(
                minimax_m3_nvfp4,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "deepep"):
                minimax_m3_nvfp4.MiniMaxM3Nvfp4MoE()

    def test_masked_runner_rejects_gemm1_clamp_without_per_token_scale(self):
        dispatch = DeepEPLLDispatchOutput(
            hidden_states=torch.empty((1, 1, 1), dtype=torch.uint8),
            hidden_states_scale=None,
            topk_ids=torch.empty((1, 1), dtype=torch.int64),
            topk_weights=torch.empty((1, 1), dtype=torch.float32),
            masked_m=torch.empty((1,), dtype=torch.int32),
            expected_m=1,
        )
        cfg = MoeRunnerConfig(gemm1_clamp_limit=7.0, gemm1_alpha=1.702, gemm1_beta=1.0)
        with self.assertRaisesRegex(AssertionError, "gemm1_clamp_limit"):
            flashinfer_cutedsl.fused_experts_deepep_to_flashinfer_cutedsl_fp4(
                dispatch, SimpleNamespace(), cfg
            )

    def test_deep_gemm_ll_pre_permute_reads_fields_by_name(self):
        """The trailing per_token_scale field must not break positional readers."""
        dispatch = DeepEPLLDispatchOutput(
            hidden_states=torch.zeros((2, 4, 8), dtype=torch.float8_e4m3fn),
            hidden_states_scale=torch.ones((2, 4, 1), dtype=torch.float32),
            topk_ids=torch.zeros((3, 2), dtype=torch.int64),
            topk_weights=torch.ones((3, 2), dtype=torch.float32),
            masked_m=torch.tensor([2, 1], dtype=torch.int32),
            expected_m=2,
        )
        state = {}
        runner_input = pre_permute_deepep_ll_to_deep_gemm(
            dispatch, SimpleNamespace(), MoeRunnerConfig(), state
        )
        self.assertEqual(runner_input.expected_m, 2)
        self.assertIs(runner_input.masked_m, dispatch.masked_m)
        self.assertIs(state["topk_ids"], dispatch.topk_ids)


if __name__ == "__main__":
    unittest.main()

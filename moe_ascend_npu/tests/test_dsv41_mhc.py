"""Real SGLang HcState boundaries with checkpoint parameters on one 910B.

Run with MOE_DSV41_910B=1 MOE_DSV41_TEST_NPU=1 and the kernel .venv Python.
"""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


@unittest.skipUnless(
    os.environ.get("MOE_DSV41_TEST_NPU") == "1",
    "requires the offline kernels and one mapped 910B",
)
class SGLangMHC(unittest.TestCase):
    def test_checkpoint_state_machine_and_graph(self):
        import torch_npu  # noqa: F401
        from moe_ascend_npu.patches.dsv41_mhc import apply, cache_norm_weight, operator
        from safetensors import safe_open

        apply()
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models import deepseek_v4_mhc as mhc

        from deepseek_v4_1_kernels.tests.references.mhc import (
            check_bf16,
            check_coeff,
            check_combine,
            combine_reference,
            post_reference,
            stats_reference,
        )

        torch.npu.set_device(0)
        torch.set_num_threads(1)
        directory = Path(
            os.environ.get("MOE_DSV41_MODEL", "/mnt/models/DeepSeek-V4.1-Flash-1017")
        )
        index = json.loads((directory / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

        def tensor(key):
            with safe_open(
                directory / index[key], framework="pt", device="cpu"
            ) as source:
                return source.get_tensor(key)

        cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
        cpu = []
        hcs = []
        for name, norm_name in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
            fn, scale, base = [
                tensor("layers.0.hc_" + name + "_" + suffix)
                for suffix in ("fn", "scale", "base")
            ]
            weight = tensor("layers.0." + norm_name + ".weight")
            with torch.device("npu:0"):
                norm = RMSNorm(5120, eps=1e-20, weight_dtype=torch.bfloat16)
            norm.weight.data.copy_(weight)
            cache_norm_weight(norm)
            self.assertEqual(norm._dsv41_mhc_norm_fp32.dtype, torch.float32)
            hcs.append(mhc.HcSubLayer(cfg, fn.npu(), scale.npu(), base.npu(), norm))
            cpu.append((fn, scale, base, weight))
        final_weight = tensor("norm.weight")
        with torch.device("npu:0"):
            head_norm = RMSNorm(5120, eps=1e-20, weight_dtype=torch.bfloat16)
        head_norm.weight.data.copy_(final_weight)
        boundary = mhc.make_boundary(hcs[1].norm, accepts_mxfp8=True, hc=hcs[1])
        self.assertFalse(boundary.accepts_mxfp8)
        self.assertTrue(boundary.norm_fusable)

        def pipeline(residual):
            state = mhc.HcState(residual)
            attn_in = mhc.combine(hcs[0], state)
            state = mhc.run_attn_post(
                hcs[0],
                attn_in * 0.25,
                residual,
                stats_stream=None,
                next=boundary,
                world_size=1,
            )
            self.assertEqual(
                isinstance(state.input, mhc.HcNormed), residual.shape[0] >= 16
            )
            attn_residual, attn_pre = state.residual, state.pre
            moe_in = mhc.combine(hcs[1], state)
            state = mhc.run_moe_post(
                hcs[1],
                moe_in * 0.5,
                attn_residual,
                stats_stream=None,
                next=None,
                world_size=1,
            )
            # This is the actual DeepseekV4Model.forward head sequence, including
            # the upstream FP32 flat input to its local hc_combine import.
            head = head_norm(
                kernels.hc_combine(
                    state.residual.flatten(1).float(), state.pre, 4, torch.bfloat16
                )
            )
            return (
                attn_in,
                attn_residual,
                attn_pre,
                moe_in,
                state.residual,
                state.pre,
                head,
            )

        def verify(residual, actual):
            r = residual.cpu()
            ai, ar, ap, mi, mr, mp, head = actual
            coeff_a = stats_reference(r, *cpu[0][:3])
            check_bf16(ai, combine_reference(r, None, cpu[0][3]))
            check_coeff((ap,), (coeff_a.pre,))
            check_bf16(
                ar,
                post_reference((ai.cpu() * 0.25), r, coeff_a.post, coeff_a.comb),
                fp32=post_reference(
                    (ai.cpu() * 0.25),
                    r,
                    coeff_a.post.float(),
                    coeff_a.comb.float(),
                    torch.float32,
                ),
            )
            # Use the shared independent FP64/serial-FP32 collapse contract,
            # including its unchanged aggregate check against FP32 einsum.
            # Near BF16 midpoints the einsum reduction order alone is insufficient.
            check_combine(mi, ar.cpu(), ap.cpu(), cpu[1][3])
            if r.shape[0] >= 16:
                separate = operator().combine(ar, ap, cpu[1][3].float().npu())
                torch.testing.assert_close(mi.cpu(), separate.cpu(), rtol=0, atol=0)
            coeff_m = stats_reference(ar.cpu(), *cpu[1][:3])
            check_coeff((mp,), (coeff_m.pre,))
            check_bf16(
                mr,
                post_reference((mi.cpu() * 0.5), ar.cpu(), coeff_m.post, coeff_m.comb),
                fp32=post_reference(
                    (mi.cpu() * 0.5),
                    ar.cpu(),
                    coeff_m.post.float(),
                    coeff_m.comb.float(),
                    torch.float32,
                ),
            )
            expected = combine_reference(mr.cpu(), mp.cpu(), final_weight)
            # Four-way cancellation can put different legal FP32 reduction
            # orders on opposite sides of the intermediate BF16 midpoint.
            # Check the explicit left-to-right FP32 oracle as well as FP64;
            # the shared checker still limits aggregate error to BOTH oracles.
            r32, p32 = mr.cpu().float(), mp.cpu().float()
            mixed = r32[:, 0] * p32[:, 0, None]
            for stream_index in range(1, 4):
                mixed = mixed + r32[:, stream_index] * p32[:, stream_index, None]
            mixed = mixed.bfloat16().float()
            sequential = (
                mixed
                * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-20)
                * final_weight.float()
            ).bfloat16()
            check_bf16(head, expected, fp32=sequential)
            check_bf16(
                operator().head(mr, mp, final_weight.float().npu()),
                expected,
                fp32=sequential,
            )

        rng = torch.Generator().manual_seed(41410)
        for tokens in (1, 6, 8, 9, 10, 11, 15, 16, 33, 129):
            with self.subTest(tokens=tokens):
                residual = torch.randn(tokens, 4, 5120, generator=rng).bfloat16().npu()
                op = operator()
                with patch.object(op, "stats_post", wraps=op.stats_post) as fused:
                    actual = pipeline(residual)
                    self.assertEqual(fused.call_count, 2 if tokens <= 10 else 0)
                verify(residual, actual)
                if tokens in (1, 8):
                    coefficients = op.stats(
                        residual, hcs[0].fn, hcs[0].scale, hcs[0].base
                    )
                    y = residual[:, 0].clone()
                    expected = op.post(
                        y, residual, coefficients.post, coefficients.comb
                    )
                    with (
                        patch.object(
                            op,
                            "stats",
                            side_effect=AssertionError(
                                "precomputed triplet recomputed"
                            ),
                        ),
                        patch.object(
                            op,
                            "stats_post",
                            side_effect=AssertionError("precomputed triplet ignored"),
                        ),
                    ):
                        for runner in (mhc.run_attn_post, mhc.run_moe_post):
                            state = runner(
                                hcs[0],
                                y,
                                residual,
                                stats_stream=None,
                                next=None,
                                world_size=1,
                                precomputed=coefficients,
                            )
                            self.assertIs(state.pre, coefficients.pre)
                            torch.testing.assert_close(
                                state.residual, expected, rtol=0, atol=0
                            )
                # Include the actual NPU initial stream broadcast as well.
                broadcast = kernels.hc_broadcast(residual[:, 0].contiguous(), 4)
                torch.testing.assert_close(
                    broadcast.cpu(),
                    residual[:, 0].cpu()[:, None].expand(-1, 4, -1),
                    rtol=0,
                    atol=0,
                )
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    pipeline(residual)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    result = pipeline(residual)
                for factor in (0.5, 0.25):
                    residual.mul_(factor)
                    torch.npu.synchronize()
                    graph.replay()
                    torch.npu.synchronize()
                    verify(residual, result)


if __name__ == "__main__":
    unittest.main()

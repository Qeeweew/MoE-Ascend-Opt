"""Actual SGLang Q/K prepare, compressor projection and wo_a on one 910B.

Set MOE_DSV41_910B=1 MOE_DSV41_TEST_NPU=1 and use the kernel .venv Python.
"""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


def rope_reference(x, cos, sin):
    result = x.clone()
    tail = x[..., -64:].float().reshape(x.shape[0], -1, 32, 2)
    cos, sin = (
        cos.reshape(x.shape[0], 32)[:, None],
        sin.reshape(x.shape[0], 32)[:, None],
    )
    result[..., -64::2] = (
        (tail[..., 0] * cos - tail[..., 1] * sin)
        .reshape(result[..., -64::2].shape)
        .bfloat16()
    )
    result[..., -63::2] = (
        (tail[..., 1] * cos + tail[..., 0] * sin)
        .reshape(result[..., -63::2].shape)
        .bfloat16()
    )
    return result


@unittest.skipUnless(
    os.environ.get("MOE_DSV41_TEST_NPU") == "1",
    "requires prebuilt operators and one mapped 910B",
)
class ProjectionNPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from moe_ascend_npu.patches.dsv41_projection import apply
        from moe_ascend_npu.patches.dsv41_weights import apply as weights_apply
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        torch.set_num_threads(1)
        torch.npu.set_device(0)
        weights_apply()
        apply()
        cls.directory = Path(
            os.environ.get("MOE_DSV41_MODEL", "/mnt/models/DeepSeek-V4.1-Flash-1017")
        )
        cls.index = json.loads(
            (cls.directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        args = ServerArgs(
            model_path=str(cls.directory),
            device="npu",
            dtype="bfloat16",
            language_model_only=True,
        )
        publish(args, role="scheduler")
        cls.config = ModelConfig.from_server_args(args).hf_config
        # Numerical tests use positions below 256; avoid allocating the real
        # million-position frequency table for this layer-only test.
        cls.config.max_position_embeddings = 256

    @classmethod
    def checkpoint(cls, name):
        from safetensors import safe_open

        with safe_open(
            cls.directory / cls.index[name], framework="pt", device="cpu"
        ) as source:
            return source.get_tensor(name)

    def test_c2_source_projection(self):
        from moe_ascend_npu.patches.dsv41_projection import prepare_compressor
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor

        with torch.device("npu:0"):
            source = DeepseekV41Compressor(5120, 512, 2, 1e-20, fused_compress=False)
        weights = [
            self.checkpoint("layers.2.attn.compressor." + key + ".weight")
            for key in ("wkv", "wgate")
        ]
        for key, value in zip(("wkv", "wgate"), weights):
            getattr(source, key).weight.data.copy_(value)
        prepare_compressor(source)
        pointers = [
            source._dsv41_packed_wkv.data_ptr(),
            source._dsv41_packed_wgate.data_ptr(),
        ]
        for tokens in (1, 6, 33):
            x = (torch.randn(tokens, 5120) * 0.1).bfloat16().npu()
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                source.project(x)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                out = source.project(x)
            for factor in (1.0, 0.5):
                x.mul_(factor)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                for actual, weight in zip(out, weights):
                    expected = x.cpu().double() @ weight.double().T
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(
                        actual.cpu().double(), expected, rtol=2e-4, atol=2e-5
                    )
            self.assertEqual(
                pointers,
                [
                    source._dsv41_packed_wkv.data_ptr(),
                    source._dsv41_packed_wgate.data_ptr(),
                ],
            )

    def test_shared_rope_graph_inputs(self):
        from moe_ascend_npu.patches.dsv41_projection import cached_rope, prime_rope
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
        from sglang.srt.models.deepseek_v4 import MQALayer

        angle = (
            torch.arange(4096).float()[:, None]
            * torch.linspace(0.001, 0.03, 32)[None, :]
        )
        frequencies = torch.complex(angle.cos(), angle.sin()).npu()
        layer = SimpleNamespace(is_dsv41=True, freqs_cis=frequencies)
        for rows in (1, 6, 33, 128, 1024):
            positions = torch.arange(rows, dtype=torch.int64, device="npu")
            x = torch.randn(rows, 2, 512, dtype=torch.bfloat16, device="npu")
            fb = SimpleNamespace()

            def run(fb=fb, positions=positions, x=x):
                prime_rope((layer, layer), fb, positions)
                self.assertIs(
                    cached_rope(frequencies, positions, fb),
                    fb._dsv41_rope_memo[id(frequencies)][1],
                )
                outputs = []
                for inverse in (False, True):
                    cosine, sine = MQALayer._get_npu_rope_position_cache(
                        layer, fb, positions, torch.bfloat16, inverse=inverse
                    )
                    again = MQALayer._get_npu_rope_position_cache(
                        layer, fb, positions, torch.bfloat16, inverse=inverse
                    )
                    self.assertIs(cosine, again[0])
                    self.assertIs(sine, again[1])
                    y = x.clone()
                    Dsv4NpuRoPE.apply_rotary_mul_inplace(
                        y, None, cosine, sine, qk_nope_dim=448
                    )
                    outputs.append(y)
                return outputs

            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                run()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                outputs = run()
            for _ in range(3):
                x.mul_(0.75)
                positions.add_(17)
                graph.replay()
                torch.npu.synchronize()
                frequency = frequencies.cpu()[positions.cpu()]
                for inverse, output in zip((False, True), outputs):
                    expected = rope_reference(
                        x.cpu(),
                        frequency.real,
                        -frequency.imag if inverse else frequency.imag,
                    )
                    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    def test_actual_mqa_qkv_and_inverse_wo_a(self):
        from moe_ascend_npu.patches.dsv41_weights import prepare_weights
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.deepseek_v4 import MQALayer, _apply_wo_a_bf16_matmul
        from sglang.srt.runtime_context import get_parallel

        quant = Fp8Config(
            True, "dynamic", weight_block_size=[32, 32], scale_fmt="ue8m0"
        )
        quant._moe_dsv41_bf16_dense = True
        with get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            tp_group=None,
            attn_tp_group=None,
        ), torch.device("npu:0"), set_default_torch_dtype(torch.bfloat16):
            layer = MQALayer(self.config, 0, quant_config=quant)
        self.assertFalse(layer.q_head_norm)
        for name in (
            "wq_b",
            "wo_a",
            "wo_b",
            "wqkv_a" if layer.fuse_wqa_wkv else "wq_a",
        ):
            self.assertEqual(getattr(layer, name).weight.dtype, torch.bfloat16)
        for key in ("wq_a", "wq_b", "wkv", "wo_a"):
            prefix = "layers.0.attn." + key
            pair = [
                (prefix + suffix, self.checkpoint(prefix + suffix))
                for suffix in (".scale", ".weight")
            ]
            value = dict(prepare_weights(pair))[prefix + ".weight"]
            if layer.fuse_wqa_wkv and key in ("wq_a", "wkv"):
                target = (
                    layer.wqkv_a.weight[:1280]
                    if key == "wq_a"
                    else layer.wqkv_a.weight[1280:]
                )
                target.data.copy_(value)
            else:
                getattr(layer, key).weight.weight_loader(
                    getattr(layer, key).weight, value
                )
        for key in ("q_norm", "kv_norm"):
            getattr(layer, key).weight.data.copy_(
                self.checkpoint("layers.0.attn." + key + ".weight")
            )

        class Cache:
            def __init__(self, rows):
                self.values = torch.empty(rows, 512, device="npu", dtype=torch.bfloat16)

            def store_cache(self, *, layer_id, swa_k, forward_batch):
                self.values.copy_(swa_k)

        for tokens in (1, 6):
            x = (torch.randn(tokens, 5120) * 0.1).bfloat16().npu()
            positions = torch.arange(tokens, dtype=torch.int64, device="npu") + 3
            fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            cache = Cache(tokens)

            def verify(actual, x=x, tokens=tokens, fb=fb, positions=positions, cache=cache):
                # Independently compose the exact BF16 handoff points using
                # CPU FP32 projection/norm and FP32 adjacent-pair rotation.
                if layer.fuse_wqa_wkv:
                    qkv = torch.nn.functional.linear(
                        x.cpu().float(), layer.wqkv_a.weight.cpu().float()
                    ).bfloat16()
                    low, raw_k = qkv[:, :1280], qkv[:, 1280:]
                else:
                    low = torch.nn.functional.linear(
                        x.cpu().float(), layer.wq_a.weight.cpu().float()
                    ).bfloat16()
                    raw_k = torch.nn.functional.linear(
                        x.cpu().float(), layer.wkv.weight.cpu().float()
                    ).bfloat16()

                def norm(value, gamma):
                    return (
                        value.float()
                        * torch.rsqrt(
                            value.float().square().mean(-1, keepdim=True) + 1e-20
                        )
                        * gamma.cpu().float()
                    ).bfloat16()

                low = norm(low, layer.q_norm.weight)
                query = (
                    torch.nn.functional.linear(
                        low.float(), layer.wq_b.weight.cpu().float()
                    )
                    .bfloat16()
                    .view(tokens, 64, 512)
                )
                key = norm(raw_k, layer.kv_norm.weight)
                cos4, _sin4 = layer._get_npu_rope_position_cache(
                    fb, positions, torch.bfloat16
                )
                self.assertEqual(cos4.dtype, torch.float32)
                # Read the original complex FP32 frequencies independently;
                # do not inherit the old arch22 BF16 table truncation.
                frequency = layer.freqs_cis.cpu().index_select(0, positions.cpu())
                cos, sin = frequency.real.contiguous(), frequency.imag.contiguous()
                for result, expected in (
                    (actual, rope_reference(query, cos, sin)),
                    (cache.values, rope_reference(key, cos, sin)),
                ):
                    error = torch.linalg.vector_norm(
                        (result.cpu().float() - expected.float()).double()
                    ) / torch.linalg.vector_norm(expected.double()).clamp_min(1e-20)
                    self.assertLess(error.item(), 0.004)
                # Directed regression: q_head_norm=False must preserve each
                # head's projected scale instead of forcing RMS to one.
                raw_rms = query.float().square().mean(-1).sqrt()
                actual_rms = actual.cpu().float().square().mean(-1).sqrt()
                self.assertLess(
                    (actual_rms - raw_rms).abs().max().item(),
                    0.02 * raw_rms.max().item(),
                )

            q, kv = layer._forward_prepare(x, positions, fb, cache)
            self.assertIsNone(kv)
            verify(q)
            # The NPU multi-stream entry must not bypass the same V4.1 fix.
            torch.testing.assert_close(
                layer._forward_prepare_multi_stream_npu(x, positions, fb, cache),
                q,
                rtol=0,
                atol=0,
            )
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                layer._forward_prepare(x, positions, fb, cache)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                query, _ = layer._forward_prepare(x, positions, fb, cache)
            for factor in (0.5, 0.25):
                x.mul_(factor)
                positions.add_(7)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                verify(query)

            # Exercise the actual grouped BF16 wo_a helper after inverse RoPE.
            o = torch.randn(tokens, 64, 512, dtype=torch.bfloat16, device="npu")
            initial = o.cpu()
            cos4, sin4 = layer._get_npu_rope_position_cache(
                fb, positions, torch.bfloat16, inverse=True
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(o, None, cos4, sin4, qk_nope_dim=448)
            frequency = layer.freqs_cis.cpu().index_select(0, positions.cpu())
            expected_rotated = rope_reference(
                initial, frequency.real.contiguous(), -frequency.imag.contiguous()
            )
            torch.testing.assert_close(o.cpu(), expected_rotated, rtol=0, atol=0)
            weight = layer.wo_a.weight.view(8, 1024, 4096)
            grouped = o.view(tokens, 8, 4096)
            result = _apply_wo_a_bf16_matmul(
                grouped, weight, is_decode=True, fast_path=True
            )
            reference = torch.einsum(
                "tgd,grd->tgr", grouped.cpu().float(), weight.cpu().float()
            ).bfloat16()
            error = torch.linalg.vector_norm(
                (result.cpu().float() - reference.float()).double()
            ) / torch.linalg.vector_norm(reference.double())
            self.assertLess(error.item(), 5e-4)

            # Local TP2/TP4 groups use the same checkpoint group ordering.
            for groups in (4, 2):
                for start in range(0, 8, groups):
                    shard = grouped[:, start:start + groups].contiguous()
                    shard_weight = weight[start:start + groups]
                    actual = _apply_wo_a_bf16_matmul(shard, shard_weight)
                    expected = reference[:, start:start + groups]
                    relative = torch.linalg.vector_norm(
                        (actual.cpu().float() - expected.float()).double()
                    ) / torch.linalg.vector_norm(expected.double())
                    self.assertLess(relative.item(), 5e-4)

            def output_projection(fb=fb, positions=positions, o=o, tokens=tokens, weight=weight):
                cosine, sine = layer._get_npu_rope_position_cache(
                    fb, positions, torch.bfloat16, inverse=True
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    o, None, cosine, sine, qk_nope_dim=448
                )
                return _apply_wo_a_bf16_matmul(
                    o.view(tokens, 8, 4096), weight, is_decode=True, fast_path=True
                )

            with torch.npu.stream(stream):
                output_projection()
            stream.synchronize()
            output_graph = torch.npu.NPUGraph()
            with torch.npu.graph(output_graph, stream=stream):
                projected = output_projection()
            for factor in (0.5, 0.25):
                input_rows = (initial * factor).bfloat16()
                o.copy_(input_rows)
                positions.add_(1)
                torch.npu.synchronize()
                output_graph.replay()
                torch.npu.synchronize()
                layer._get_npu_rope_position_cache(
                    fb, positions, torch.bfloat16, inverse=True
                )
                frequency = layer.freqs_cis.cpu().index_select(0, positions.cpu())
                rotated = rope_reference(
                    input_rows,
                    frequency.real.contiguous(),
                    -frequency.imag.contiguous(),
                )
                expected = torch.einsum(
                    "tgd,grd->tgr",
                    rotated.view(tokens, 8, 4096).float(),
                    weight.cpu().float(),
                ).bfloat16()
                error = torch.linalg.vector_norm(
                    (projected.cpu().float() - expected.float()).double()
                ) / torch.linalg.vector_norm(expected.double())
                self.assertLess(error.item(), 5e-4)


if __name__ == "__main__":
    unittest.main()

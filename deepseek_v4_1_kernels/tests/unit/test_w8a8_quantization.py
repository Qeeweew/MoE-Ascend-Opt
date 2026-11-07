"""Unified AF binding and saturated signed INT8 quantization boundaries."""

import sys
from types import SimpleNamespace

import pytest
import torch

from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group, quantize_weight_group, w8a8_quant_rows
from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group


@pytest.mark.parametrize("group_size", [128, 256])
def test_quant_geometry_preserves_prefill_and_has_no_batch_limit(group_size):
    for m in (1, 6, 8, 9, 16, 17, 48, 65, 128, 4096, 131073):
        rows = w8a8_quant_rows(m, group_size)
        assert rows == (8 if m <= 8 else 16 if m <= 16 else 8192 // group_size)


@pytest.mark.parametrize("m,batches", [(1, 1), (6, 1), (9, 1), (17, 1), (512, 1), (6, 8), (128, 3)])
def test_prepared_uses_af_for_both_kernels(monkeypatch, m, batches):
    owner, events, compiled = object(), [], []

    class Entry:
        def __init__(self, name):
            self.name = name

        def compile(self, *, runtime, **parameters):
            assert runtime is owner
            compiled.append((self.name, parameters))
            return SimpleNamespace(runtime=owner,
                bind=lambda *args: lambda: events.append(self.name))

    monkeypatch.setitem(sys.modules, "deepseek_v4_1_kernels.ascendflow_ops.w8a8",
        SimpleNamespace(w8a8_group=Entry("gemm"), w8a8_batched=Entry("gemm"),
                        quantize_bf16_group=Entry("quant"), quantize_bf16_batched=Entry("quant")))
    op = W8A8Group(runtime=owner, group_size=256)
    shape = (m, batches, 256) if batches > 1 else (m, 256)
    x = torch.empty(shape, dtype=torch.bfloat16)
    w = torch.empty((batches * 128, 256), dtype=torch.int8)
    scales = torch.empty((1, batches * 128), dtype=torch.float16)
    first, second = op.bind(x, w, scales), op.bind(x, w, scales)
    for call in (first, second, first):
        assert call() is call.output
    assert events == ["quant", "gemm"] * 3
    assert compiled[0][1]["ROWS"] == w8a8_quant_rows(m)
    assert compiled[0][1].get("BATCHES", 1) == batches


@pytest.mark.parametrize("group_size", [128, 256])
def test_subnormal_scale_uses_full_signed_saturation(group_size):
    # The stored minimum scale rounds down: normalized magnitude is 189.
    # Saturation is asymmetric; changed-input references must requantize.
    x = torch.full((1, group_size), 1.1265277862548828e-5, dtype=torch.bfloat16)
    x[:, ::2].neg_()
    q, scale = quantize_group(x, group_size)
    assert scale.item() == 2**-24
    assert torch.equal(q[:, ::2], torch.full_like(q[:, ::2], -128))
    assert torch.equal(q[:, 1::2], torch.full_like(q[:, 1::2], 127))
    changed, _ = quantize_group(-x, group_size)
    assert changed[0, 0] == 127 and changed[0, 1] == -128
    weight, folded = quantize_weight_group(x, group_size)
    assert torch.equal(weight, q)
    assert torch.equal(folded, scale * (group_size // 2))

"""Prepared launch ordering and saturated signed INT8 quantization boundaries."""

import pytest
import torch
from deepseek_v4_1_kernels.ops.w8a8 import (
    quantize_weight_group,
    w8a8_quant_rows,
)
from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group


@pytest.mark.parametrize("group_size", [128, 256])
def test_quant_geometry_preserves_prefill_and_has_no_batch_limit(group_size):
    for m in (1, 6, 8, 9, 16, 17, 48, 65, 128, 4096, 131073):
        rows = w8a8_quant_rows(m, group_size)
        assert rows == (8 if m <= 8 else 16 if m <= 16 else 8192 // group_size)


def test_prepared_quantizes_before_gemm_and_preserves_output():
    from deepseek_v4_1_kernels.ops.w8a8 import PreparedW8A8

    events = []
    output = object()
    call = PreparedW8A8(
        None,
        None,
        None,
        output,
        lambda: events.append("quant"),
        lambda: events.append("gemm"),
    )
    for _ in range(3):
        assert call() is output
    assert events == ["quant", "gemm"] * 3


def test_binding_owns_eager_tensors_until_released(monkeypatch):
    """A long-lived layer must not pin its last prefill input and output."""
    import gc
    import weakref
    from types import SimpleNamespace

    import torch_npu
    from deepseek_v4_1_kernels.ops import w8a8
    from deepseek_v4_1_kernels.runtime import native

    events = []
    library = SimpleNamespace(
        prepare_w8a8_quantize=lambda *args: None,
        prepare_w8a8=lambda *args: None,
        w8a8_quantize=lambda *args: events.append("quant"),
        w8a8=lambda *args: events.append("gemm"),
    )
    monkeypatch.setattr(native, "load_library", lambda: library)
    monkeypatch.setattr(
        torch.npu, "get_device_properties",
        lambda device: SimpleNamespace(cube_core_num=20),
    )
    monkeypatch.setattr(
        torch.npu, "current_stream", lambda device: SimpleNamespace(npu_stream=1)
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda tensor: 2)
    monkeypatch.setattr(w8a8, "_WORKSPACES", {})
    operator = w8a8.W8A8Group(group_size=256)
    weight = torch.empty((128, 256), dtype=torch.int8)
    scales = torch.empty((1, 128), dtype=torch.float16)
    for rows in (6, 4096):
        x = torch.empty((rows, 256), dtype=torch.bfloat16)
        output = torch.empty((rows, 128), dtype=torch.bfloat16)
        call = operator.bind(x, weight, scales, out=output)
        refs = [weakref.ref(tensor) for tensor in (
            x, output, call.quantized_input, call.input_scales
        )]
        del x, output
        gc.collect()
        assert all(ref() is not None for ref in refs)
        call()
        del call
        gc.collect()
        assert all(ref() is None for ref in refs)
    assert events == ["quant", "gemm"] * 2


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

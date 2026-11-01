"""Group256 preserves per-row scales and covers the full signed INT8 range."""

import pytest
import torch
from deepseek_v4_1_kernels.ops.w8a8 import quantize_weight_group
from deepseek_v4_1_kernels.tests.references.w8a8 import (
    grouped_reference,
    quantize_group,
)


@pytest.mark.parametrize("group_size", [128, 256])
def test_scales_are_per_output_channel_along_k(group_size):
    weight = torch.ones((2, group_size), dtype=torch.bfloat16)
    weight[1].mul_(100)
    quant, scales = quantize_weight_group(weight, group_size)
    assert torch.equal(quant, torch.full_like(quant, 127))
    expected = torch.tensor([[1 / 127, 100 / 127]], dtype=torch.float16)
    assert torch.equal(scales, expected * (group_size // 2))


def test_group256_uses_one_scale_across_both_halves():
    x = torch.ones((1, 256), dtype=torch.bfloat16)
    x[:, 128:] = 100
    q128, s128 = quantize_group(x, 128)
    q256, s256 = quantize_group(x, 256)
    assert torch.equal(q128, torch.full_like(q128, 127))
    assert torch.equal(q256[:, :128], torch.ones((1, 128), dtype=torch.int8))
    assert torch.equal(q256[:, 128:], torch.full((1, 128), 127, dtype=torch.int8))
    assert s128.shape == (2, 1) and s256.shape == (1, 1)
    assert s128[1, 0] == s256[0, 0]


@pytest.mark.parametrize("group_size", [128, 256])
def test_fix_compensation_handles_negative_128_without_fp16_overflow(group_size):
    quant = torch.full((1, group_size), -128, dtype=torch.int8)
    activation_scale = torch.full((1, 1), 2 / group_size, dtype=torch.float16)
    weight_scale = torch.full((1, 1), group_size // 2, dtype=torch.float16)
    actual = grouped_reference(
        quant,
        quant,
        activation_scale,
        weight_scale,
        group_size=group_size,
        fix_partial=True,
    )
    assert actual.item() == 32768
    if group_size == 256:
        assert not torch.isfinite(torch.tensor(256 * 128**2 / 64, dtype=torch.float16))


@pytest.mark.parametrize("group_size", [128, 256])
def test_large_activation_scales_remain_unamplified(group_size):
    x = torch.full((1, group_size), 278528, dtype=torch.bfloat16)
    q, scale = quantize_group(x, group_size)
    assert torch.isfinite(scale).all()
    assert scale.item() == torch.tensor(278528 / 127).half().item()
    assert torch.equal(q, torch.full_like(q, 127))


def test_tiny_group_scale_keeps_fp16_minimum():
    x = torch.full((1, 256), 2**-30, dtype=torch.bfloat16)
    q, scale = quantize_group(x, 256)
    assert scale.item() == 2**-24
    assert torch.equal(q, torch.zeros_like(q))


def test_weight_scale_compensation_rejects_overflow():
    x = torch.full((1, 256), 278528, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="folded weight scales"):
        quantize_weight_group(x, 256)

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
    assert torch.equal(scales, expected)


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
    weight_scale = torch.ones((1, 1), dtype=torch.float16)
    actual = grouped_reference(
        quant,
        quant,
        activation_scale,
        weight_scale,
        group_size=group_size,
        fix_partial=True,
        fp16_coefficient=True,
    )
    assert actual.item() == 32768
    if group_size == 256:
        assert not torch.isfinite(torch.tensor(256 * 128**2 / 64, dtype=torch.float16))


@pytest.mark.parametrize("group_size", [128, 256])
def test_absorbing_fix_compensation_preserves_quantized_input_and_result(group_size):
    generator = torch.Generator().manual_seed(128)
    x = torch.randn((3, 2 * group_size), generator=generator, dtype=torch.bfloat16)
    w = torch.randint(
        -127, 128, (5, 2 * group_size), generator=generator, dtype=torch.int8
    )
    sw = torch.full((2, 5), 0.0009765625, dtype=torch.float16)
    multiplier = group_size / 2
    q, scales = quantize_group(x, group_size)
    absorbed_q, absorbed_scales = quantize_group(
        x, group_size, scale_multiplier=multiplier
    )
    assert torch.equal(q, absorbed_q)
    assert torch.equal(absorbed_scales, scales * multiplier)
    options = dict(group_size=group_size, fix_partial=True, fp16_coefficient=True)
    expected = grouped_reference(q, w, scales, sw, **options)
    actual = grouped_reference(
        absorbed_q,
        w,
        absorbed_scales,
        sw,
        activation_scale_multiplier=multiplier,
        **options,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_multiplier_does_not_change_tiny_group_quantization():
    x = torch.full((1, 256), 2**-30, dtype=torch.bfloat16)
    q, scale = quantize_group(x, 256)
    amplified_q, amplified_scale = quantize_group(x, 256, scale_multiplier=128)
    assert torch.equal(q, amplified_q)
    assert scale.item() == 2**-24 and amplified_scale.item() == 2**-17

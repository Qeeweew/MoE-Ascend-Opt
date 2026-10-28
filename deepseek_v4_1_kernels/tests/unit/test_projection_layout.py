"""Checkpoint views must not retain a second device weight copy."""

import pytest
import torch
from deepseek_v4_1_kernels.ops.projection import repack_wo_a


@pytest.mark.parametrize("flattened", [False, True])
def test_wo_a_checkpoint_view_preserves_storage(flattened):
    weight = torch.randn(8, 128, 256, dtype=torch.bfloat16)
    source = weight.flatten(0, 1) if flattened else weight
    viewed = repack_wo_a(source)
    assert viewed.shape == (8, 128, 256)
    assert viewed.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    source.fill_(2)
    assert torch.all(viewed == 2)


def test_wo_a_rejects_layout_that_would_require_a_copy():
    weight = torch.empty(8, 256, 128, dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        repack_wo_a(weight)

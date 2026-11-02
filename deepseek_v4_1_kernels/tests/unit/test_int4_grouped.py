"""Bandwidth accounting counts compressed group32 scales and tile rereads."""

import numpy as np
import pytest
from deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm import (
    route_counts,
    weight_traffic,
)


def test_weight_reads_include_scales_and_only_nonempty_m_tiles():
    # 64x128: one expert has 4096 code bytes + 512 FP16 scale bytes.
    # Empty, one/two/three tile experts produce four unique experts, seven visits.
    traffic = weight_traffic(np.array([0, 1, 16, 17, 33]), 64, 128, 16)
    assert traffic == dict(
        unique_code_bytes=16384,
        unique_scale_bytes=2048,
        unique_weight_bytes=18432,
        issued_code_bytes=28672,
        issued_scale_bytes=3584,
        issued_weight_bytes=32256,
        expert_tile_visits=7,
    )


def test_routes_cover_shared_and_disjoint_expert_cases():
    np.testing.assert_array_equal(route_counts(6, 6, 384)[:6], [6] * 6)
    np.testing.assert_array_equal(route_counts(6, 36, 384)[:36], [1] * 36)
    counts = route_counts(32, 20, 384)
    np.testing.assert_array_equal(counts[:20], [10] * 12 + [9] * 8)
    assert not counts[20:].any()
    with pytest.raises(ValueError):
        route_counts(1, 7, 384)

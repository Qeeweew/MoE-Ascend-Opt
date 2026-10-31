"""Prefill arena growth must fit one eager generation and preserve Graph storage."""

import weakref
from unittest.mock import patch

import pytest
import torch
from moe_ascend_npu.patches.dsv41_dp_buffers import RowBuffer
from moe_ascend_npu.patches.dsv41_npu_moe import ExpertScratch
from moe_ascend_npu.patches.dsv41_w8a8 import QuantScratch


def test_sorted_input_reuses_storage_for_down_output():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        buffers = arena.get(16)
    assert buffers[0].data_ptr() == buffers[-1].data_ptr()
    assert len({t.data_ptr() for t in arena.buffers}) == 4


def test_eager_growth_releases_previous_generation_before_allocation():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(16)
        old = [weakref.ref(t) for t in arena.buffers]
        allocate = torch.empty

        def bounded_allocate(shape, **kwargs):
            assert all(ref() is None for ref in old), "old eager arena is still live"
            assert shape[0] == 17, "growth reserves unused activation rows"
            return allocate(shape, **kwargs)

        with patch.object(torch, "empty", side_effect=bounded_allocate):
            result = arena.get(17)
    assert result[0].shape == (17, 8)
    assert arena.capacity == 17 and not arena.retired


def test_growth_preserves_graph_addresses_but_not_later_eager_generations():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(8)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        graph = arena.get(8)
        pointers = [t.data_ptr() for t in graph]
        graph[0].fill_(3)
        with pytest.raises(RuntimeError, match="before Graph capture"):
            arena.get(9)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(17)
        eager = [weakref.ref(t) for t in arena.buffers]
        arena.get(33)
    assert all(ref() is None for ref in eager)
    assert len(arena.retired) == 1
    assert [t.data_ptr() for t in graph] == pointers
    assert [t.data_ptr() for t in arena.retired[0]] == pointers
    assert torch.all(graph[0] == 3)


@pytest.mark.parametrize("kind", ["expert", "collective"])
def test_large_dp_arena_is_released_before_returning_to_single_request(kind):
    arena = (
        ExpertScratch(torch.device("cpu"), 8, 4)
        if kind == "expert"
        else RowBuffer(torch.device("cpu"), 8, torch.bfloat16)
    )
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(8)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        graph = arena.get(8)
    graph_value = graph[0] if kind == "expert" else graph
    graph_value.fill_(11)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(64)
        old = weakref.ref(arena.buffers[0] if kind == "expert" else arena.tensor)
        result = arena.get(16)
        value = result[0] if kind == "expert" else result
        assert old() is None
        assert value.shape == (16, 8)
        assert (arena.capacity if kind == "expert" else arena.tensor.shape[0]) == 16
    assert len(arena.retired) == 1
    assert torch.all(graph_value == 11)


def test_quantization_arena_releases_eager_generations_and_preserves_graph():
    arena = QuantScratch()
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(torch.empty(8, 256))
        old = [weakref.ref(arena.q), weakref.ref(arena.scale)]
        arena.get(torch.empty(9, 256))
        assert all(ref() is None for ref in old)
        assert arena.q.numel() == 9 * 256 and not arena.retired
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        graph = arena.get(torch.empty(9, 256))
        graph[0].fill_(7)
        with pytest.raises(RuntimeError, match="before Graph capture"):
            arena.get(torch.empty(10, 256))
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(torch.empty(10, 256))
        eager = [weakref.ref(arena.q), weakref.ref(arena.scale)]
        arena.get(torch.empty(11, 256))
    assert all(ref() is None for ref in eager)
    assert len(arena.retired) == 1
    assert graph[0].data_ptr() == arena.retired[0][0].data_ptr()
    assert torch.all(graph[0] == 7)


def test_collective_buffer_reuses_rows_and_preserves_captured_generations():
    arena = RowBuffer(torch.device("cpu"), 8, torch.bfloat16)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(8)
        first = arena.tensor.data_ptr()
        assert arena.get(3).data_ptr() == first
        old = weakref.ref(arena.tensor)
        arena.get(9)
        assert old() is None and not arena.retired
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        graph = arena.get(6)
        graph.fill_(11)
        with pytest.raises(RuntimeError, match="before Graph capture"):
            arena.get(10)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(10)
        eager = weakref.ref(arena.tensor)
        arena.get(11)
    assert eager() is None and len(arena.retired) == 1
    assert arena.retired[0].data_ptr() == graph.data_ptr()
    assert torch.all(graph == 11)


def test_mhc_prefill_state_uses_two_disjoint_buffers_and_restores_scope():
    from types import SimpleNamespace

    from moe_ascend_npu.patches.dsv41_mhc import output_buffer, reuse_prefill_outputs

    residual = torch.zeros((17, 4, 5120), dtype=torch.bfloat16)
    assert output_buffer(residual) is None

    pointers = set()
    with patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=-17)), \
         patch.object(torch.npu, "is_current_stream_capturing", return_value=False), \
         pytest.raises(ValueError, match="restore"), reuse_prefill_outputs(True):
        for _ in range(10):
            updated = output_buffer(residual)
            assert updated.data_ptr() != residual.data_ptr()
            updated.copy_(residual).add_(1)
            pointers.add(updated.data_ptr())
            residual = updated
        normalized = output_buffer(residual, normalized=True)
        assert normalized.shape == (17, 5120)
        assert normalized.data_ptr() not in pointers
        assert len(pointers) == 2
        assert torch.all(residual == 10)
        raise ValueError("restore")
    assert output_buffer(residual) is None


def test_projection_arena_follows_full_and_tail_metadata_lifetimes():
    from types import SimpleNamespace

    from moe_ascend_npu.patches.dsv41_mhc import (
        projection_output,
        reuse_prefill_outputs,
    )

    def metadata(rows):
        return SimpleNamespace(
            query=torch.empty(rows, 64, 512, dtype=torch.bfloat16),
            attention_out=torch.empty(rows, 64, 512, dtype=torch.bfloat16),
        )

    full, tail = metadata(17), metadata(7)
    backend = SimpleNamespace(forward_metadata=full)
    assert projection_output("wo_a", 17, 8192) is None
    with reuse_prefill_outputs(True, backend):
        a = projection_output("wo_a", 17, 8192)
        b = projection_output("wo_b", 17, 5120)
        assert a.data_ptr() == full.query.data_ptr()
        assert b.data_ptr() == full.attention_out.data_ptr()
        assert a.data_ptr() != b.data_ptr()
        # CED replaces metadata within the same serial forward scope.
        backend.forward_metadata = tail
        kv = projection_output("engram_kv", 7, 5 * 5120)
        assert kv.data_ptr() == tail.query.data_ptr()
        assert kv.data_ptr() != a.data_ptr()
        with pytest.raises(ValueError, match="attention rows"):
            projection_output("wo_b", 17, 5120)
        with pytest.raises(ValueError, match="attention rows"):
            projection_output("engram_kv", 7, 65536)
    assert projection_output("wo_b", 7, 5120) is None

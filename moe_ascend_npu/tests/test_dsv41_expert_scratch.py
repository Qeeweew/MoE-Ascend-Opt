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
        arena.bindings["layer"] = arena.buffers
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
        arena.graph_bindings["layer"] = graph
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
    assert arena.retired_bindings[0]["layer"] is graph
    assert not arena.bindings and not arena.graph_bindings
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


def test_prefill_fusion_scope_restores_state_without_output_pool():
    from moe_ascend_npu.patches.dsv41_mhc import (
        prefill_fusion_state,
        prefill_fusions,
        prefill_fusions_enabled,
    )

    assert not prefill_fusions_enabled()
    with pytest.raises(ValueError, match="restore"), prefill_fusions(True):
        first = prefill_fusion_state()
        first["aux"] = object()
        with prefill_fusions(True):
            assert prefill_fusion_state() is not first
            assert not prefill_fusion_state()
        assert prefill_fusion_state() is first
        raise ValueError("restore")
    assert prefill_fusion_state() is None


def test_w8a8_projection_outputs_are_independently_owned():
    from types import SimpleNamespace

    from moe_ascend_npu.patches.dsv41_w8a8 import W8A8LinearMethod

    method = SimpleNamespace(
        k=256, n=25600, apply_into=lambda layer, x, out, bias: out.fill_(7)
    )
    x = torch.zeros(6, 256, dtype=torch.bfloat16)
    output = W8A8LinearMethod.apply(method, object(), x)
    again = W8A8LinearMethod.apply(method, object(), x)
    again.fill_(9)
    assert output.shape == (6, 25600) and torch.all(output == 7)
    assert output.data_ptr() != again.data_ptr()

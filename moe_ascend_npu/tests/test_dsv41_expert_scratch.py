"""Prefill arena growth must fit one eager generation and preserve Graph storage."""

import weakref
from unittest.mock import patch

import pytest
import torch
from moe_ascend_npu.patches.dsv41_dp_buffers import RowBuffer
from moe_ascend_npu.patches.dsv41_npu_moe import ExpertScratch
from moe_ascend_npu.patches.dsv41_w8a8 import QuantScratch


@pytest.mark.parametrize("hidden,width", [(8, 4), (4, 8), (8, 3)])
def test_stage_reuse_preserves_projection_inputs_and_results(hidden, width):
    arena = ExpertScratch(torch.device("cpu"), hidden, width)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        x, inverse, gate_up, activated, values = arena.get(17, slots=102)
    assert inverse.shape == (102,)
    storages = {t.untyped_storage().data_ptr() for t in (x, gate_up, activated, values)}
    assert len(storages) == 1
    assert x.untyped_storage().nbytes() == 2 * 17 * (max(hidden, width) + 2 * width)
    assert all(t.is_contiguous() for t in (x, gate_up, activated, values))
    torch.manual_seed(19)
    original = torch.randn_like(x)
    up = torch.randn(2 * width, hidden).half()
    down = torch.randn(hidden, width).half()
    expected_gu = original @ up.T
    gate, linear = expected_gu.float().chunk(2, -1)
    expected_activation = (
        torch.nn.functional.silu(gate.clamp(max=10)) * linear.clamp(-10, 10)
    ).half()
    expected = expected_activation @ down.T
    x.copy_(original)
    torch.mm(x, up.T, out=gate_up)
    gate, linear = gate_up.float().chunk(2, -1)
    activated.copy_(
        (torch.nn.functional.silu(gate.clamp(max=10)) * linear.clamp(-10, 10)).half()
    )
    torch.mm(activated, down.T, out=values)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)


def test_legacy_layout_is_available_for_memory_comparison():
    arena = ExpertScratch(torch.device("cpu"), 8, 4, reuse=False)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        buffers = arena.get(16, slots=96)
    assert buffers[0].data_ptr() == buffers[-1].data_ptr()
    assert len({t.untyped_storage().data_ptr() for t in buffers}) == 4
    assert buffers[1].numel() == 96


def test_compact_rows_keep_full_inverse_and_handle_empty_local_rank():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        compact = arena.get(3, slots=102)
        compact[1][101] = 2
        assert compact[0].shape == (3, 8) and compact[1][101] == 2
        empty = arena.get(0, slots=102)
        assert empty[0].shape == (0, 8) and empty[1].shape == (102,)
        with pytest.raises(ValueError, match="slot"):
            arena.get(4, slots=3)
        with pytest.raises(ValueError, match="slot"):
            arena.get(-1)


def test_local_route_skew_does_not_resize_arena_until_global_budget_shrinks():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(100, slots=800)
        large = arena.buffers
        arena.bindings["layer"] = "warm binding"
        for local_rows in (1, 10, 0, 95):
            views = arena.get(local_rows, slots=800)
            assert views[0].shape[0] == local_rows and views[1].shape[0] == 800
            assert arena.buffers is large
            assert arena.capacity == 100 and arena.bindings["layer"] == "warm binding"
        arena.get(12, slots=100)
    assert (
        arena.buffers is not large
        and arena.capacity == 12
        and arena.slot_capacity == 100
    )
    assert not arena.bindings


def test_legacy_local_row_shrink_remains_available_for_ablation():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    arena.shrink_by_slots = False
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(100, slots=800)
        arena.get(10, slots=800)
    assert arena.capacity == 10


@pytest.mark.parametrize(
    "budget,capacity,skip",
    [(5, 0, True), (4, 30, True), (4, 29, False), (0, 30, False)],
)
def test_no_sync_uses_proven_global_bound_or_sufficient_arena(budget, capacity, skip):
    from types import SimpleNamespace
    from unittest.mock import MagicMock, Mock

    from moe_ascend_npu.patches import dsv41_npu_moe as moe

    method = moe.ResidentMXFP4Method()
    method.ep, method.first_expert, method.e, method.h, method.i = 8, 0, 48, 8, 4
    method.no_sync_tokens = budget
    metadata = MagicMock()
    metadata.__getitem__.return_value.item.return_value = 3
    plan = SimpleNamespace(
        ids=torch.zeros((5, 6), dtype=torch.int32), metadata=metadata
    )
    method.routes = SimpleNamespace(
        partition=Mock(return_value=plan), gather=Mock(), combine=Mock()
    )
    method.local_experts = Mock()
    arena = moe.ExpertScratch(torch.device("cpu"), 8, 4)
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        patch.object(
            torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)
        ),
        patch.object(moe, "expert_scratch", return_value=arena),
    ):
        if capacity:
            arena.get(capacity, slots=30)
        method.routed(torch.empty((5, 8), dtype=torch.bfloat16), plan, compact=True)
    assert metadata.__getitem__.return_value.item.call_count == (0 if skip else 1)
    assert method.routes.gather.call_args.kwargs["out"].shape[0] == (30 if skip else 3)


def test_inverse_growth_preserves_captured_generation():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(8, slots=48)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        graph = arena.get(8, slots=48)
        graph[1][-1] = 7
        with pytest.raises(RuntimeError, match="before Graph capture"):
            arena.get(8, slots=49)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(8, slots=96)
    assert len(arena.retired) == 1 and graph[1][-1] == 7


@pytest.mark.parametrize("local_rows", [0, 3, 30])
def test_resident_compaction_uses_local_rows_and_global_inverse(local_rows):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from moe_ascend_npu.patches import dsv41_npu_moe as moe

    method = moe.ResidentMXFP4Method()
    method.ep, method.first_expert, method.e, method.h, method.i = 8, 0, 48, 8, 4
    plan = SimpleNamespace(
        ids=torch.zeros((5, 6), dtype=torch.int32),
        metadata=torch.tensor([1, local_rows, 0, 1]),
    )
    method.routes = SimpleNamespace(
        partition=Mock(return_value=plan),
        gather=Mock(),
        combine=Mock(return_value="combined"),
    )
    method.local_experts = Mock()
    invoke = Mock()
    method.local_experts.bind.return_value = invoke
    arena = moe.ExpertScratch(torch.device("cpu"), 8, 4)
    x = torch.empty((5, 8), dtype=torch.bfloat16)
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        patch.object(
            torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)
        ),
        patch.object(moe, "expert_scratch", return_value=arena),
    ):
        assert method.routed(x, plan, compact=True) == "combined"
    assert arena.capacity == local_rows and arena.slot_capacity == 30
    if local_rows:
        assert method.routes.gather.call_args.kwargs["out"].shape == (local_rows, 8)
        assert method.routes.gather.call_args.kwargs["inverse"].shape == (30,)
        bounds = method.local_experts.bind.call_args.kwargs
        assert bounds["max_expert_rows"] == min(5, local_rows)
        assert bounds["mean_expert_rows"] == 30 / (48 * 8)
        assert bounds["tiling_rows"] == 30
        invoke.assert_called_once()
    else:
        method.routes.gather.assert_not_called()
        method.local_experts.bind.assert_not_called()


def test_resident_capture_never_reads_compact_count():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from moe_ascend_npu.patches import dsv41_npu_moe as moe

    method = moe.ResidentMXFP4Method()
    method.ep, method.first_expert, method.e, method.h, method.i = 8, 0, 48, 8, 4
    plan = SimpleNamespace(
        ids=torch.zeros((5, 6), dtype=torch.int32), metadata=torch.tensor([1, 3, 0, 1])
    )
    method.routes = SimpleNamespace(
        partition=Mock(return_value=plan),
        gather=Mock(),
        combine=Mock(return_value="combined"),
    )
    method.local_experts = Mock()
    arena = moe.ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(30)
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
        patch.object(
            torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)
        ),
        patch.object(moe, "expert_scratch", return_value=arena),
        patch.object(
            torch.Tensor, "item", side_effect=AssertionError("Graph readback")
        ),
    ):
        assert (
            method.routed(torch.empty((5, 8), dtype=torch.bfloat16), plan, compact=True)
            == "combined"
        )
    assert method.routes.gather.call_args.kwargs["out"].shape == (30, 8)
    assert arena.captured


@pytest.mark.parametrize(
    "mode,extend_peer,capturing,expected",
    [
        ("EXTEND", False, False, True),
        ("IDLE", True, False, True),
        ("DECODE", True, False, True),
        ("DECODE", False, False, False),
        ("TARGET_VERIFY", False, False, False),
        ("DRAFT_EXTEND_V2", False, False, False),
        ("EXTEND", True, True, False),
        ("DLLM_EXTEND", False, False, False),
    ],
)
def test_compaction_tracks_global_prefill_without_changing_graph_warmup(
    mode, extend_peer, capturing, expected
):
    from types import SimpleNamespace

    from moe_ascend_npu.patches.dsv41_npu_moe import compact_prefill
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    batch = SimpleNamespace(
        forward_mode=ForwardMode[mode], is_extend_in_batch=extend_peer
    )
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=capturing):
        assert compact_prefill(batch) is expected


def test_eager_growth_releases_previous_generation_before_allocation():
    arena = ExpertScratch(torch.device("cpu"), 8, 4)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
        arena.get(16)
        arena.bindings["layer"] = arena.buffers
        old = [weakref.ref(t) for t in arena.buffers]
        allocate = torch.empty

        def bounded_allocate(shape, **kwargs):
            assert all(ref() is None for ref in old), "old eager arena is still live"
            expected = 17 * (8 + 2 * 4) if kwargs["dtype"] == torch.float16 else 17
            assert shape == (expected,), "growth reserves unused activation rows"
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

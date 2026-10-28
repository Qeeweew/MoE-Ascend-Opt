"""Exercise SGLang's actual NPU runner/load_batch with live DSpark replay inputs.

The graph reads the real DecodeInputBuffers, populated by the real buffer
registry and base load_batch. Only the model computation and attention
metadata consumer are replaced by probes; numerical attention/verify coverage
lives in test_dsv41_attention.py --verify.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401


def main():
    os.environ["MOE_DSV41_910B"] = "1"
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    from moe_ascend_npu.patches.dsv41_graph import apply
    from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
        NPUGraphRunner,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.cuda_graph_buffer_registry import (
        build_decode_registry,
    )
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )
    from sglang.srt.model_executor.runner_utils.buffers import DecodeInputBuffers
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    server_args = ServerArgs(
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017",
        device="npu", dtype="bfloat16", kv_cache_dtype="bfloat16",
        page_size=128, max_running_requests=8, max_total_tokens=8192,
        context_length=1024, chunked_prefill_size=128, language_model_only=True,
    )
    publish(server_args, role="scheduler")
    apply()
    apply()  # Must not stack wrappers.
    width, max_bs, hidden = 6, 8, 8
    count = width * max_bs
    device = torch.device("npu:0")
    buffers = DecodeInputBuffers.create(
        device=device,
        max_bs=max_bs,
        max_num_token=count,
        hidden_size=hidden,
        next_token_logits_buffer=torch.empty(count, 6, device=device),
        dtype=torch.bfloat16,
        num_dp_ranks=1,
        pp_size=1,
        is_encoder_decoder=False,
        require_mlp_tp_gather=False,
        seq_len_fill_value=1,
        encoder_len_fill_value=0,
        num_tokens_per_req=width,
        cache_loc_dtype=torch.int32,
        enable_mamba_track=False,
    )
    registry = build_decode_registry(
        device=device,
        max_bs=max_bs,
        max_num_token=count,
        seq_len_fill_value=1,
        cache_loc_dtype=torch.int32,
        share_pool=False,
        source=buffers,
    )

    class MetadataProbe:
        calls = 0

        def init_forward_metadata_out_graph(self, fb):
            self.calls += 1
            self.view = fb

    attention = MetadataProbe()
    runner = NPUGraphRunner.__new__(NPUGraphRunner)
    runner.model_runner = SimpleNamespace(
        server_args=server_args,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", architectures=["DeepseekV4ForCausalLM"]
            )
        ),
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        is_draft_worker=False,
        lora_manager=None,
        hisparse_coordinator=None,
    )
    runner.buffers = buffers
    runner.buffer_registry = registry
    runner.attn_backend = attention
    runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
    runner.dllm_uses_input_embeds = False
    runner.ragged_verify_mode = False
    runner.require_mlp_tp_gather = False
    runner.require_attn_tp_gather = False
    runner.captured_req_width = width
    runner.capture_bs = [max_bs]
    runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
    runner.capture_hidden_mode = CaptureHiddenMode.NULL
    runner.seq_len_fill_value = 1
    runner.is_encoder_decoder = False
    runner.is_dllm = False
    runner.enable_two_batch_overlap = False
    runner.enable_pdmux = False
    runner._metadata_glue = None
    runner.record_nolora_graph = False
    runner.attention_graph_variants = None
    runner.num_dp_ranks = 1

    # Capture one B8/T48 graph, exactly the integration's padded verify bucket.
    # Its result exposes every live static input, including draft embeddings.
    def compute():
        return LogitsProcessorOutput(
            next_token_logits=torch.stack(
                (
                    buffers.input_ids.float(),
                    buffers.positions.float(),
                    buffers.req_pool_indices.repeat_interleave(width).float(),
                    buffers.seq_lens.repeat_interleave(width).float(),
                    buffers.out_cache_loc.float(),
                    buffers.input_embeds[:, 0].float(),
                ),
                dim=1,
            )
        )

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        compute()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = compute()

    class GraphProbe:
        fail = False

        def replay(self, key, fb):
            assert key.size == max_bs
            if self.fail:
                raise RuntimeError("injected replay failure")
            graph.replay()
            return captured

    runner.backend = GraphProbe()
    pointers = {
        name: getattr(buffers, name).data_ptr()
        for name in ("input_ids", "positions", "req_pool_indices", "seq_lens",
                     "seq_lens_cpu", "out_cache_loc", "input_embeds")
    }

    def make_batch(bs, turn, *, ready=True):
        n = bs * width
        req = ((torch.arange(bs) + 3 * turn) % 8 + 1).long()
        lengths = (torch.arange(bs) + 20 + 9 * turn).long()
        token = (torch.arange(n) + 10 + 11 * turn).long()
        positions = (torch.arange(n) + 100 + 7 * turn).long()
        cache = (torch.arange(n) + 128 + 64 * turn).int()
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=token.to(device),
            req_pool_indices=req.to(device),
            seq_lens=lengths.to(device),
            out_cache_loc=cache.to(device),
            seq_lens_sum=int(lengths.sum()),
            seq_lens_cpu=lengths,
            positions=positions.to(device),
            input_embeds=torch.full((n, hidden), turn, device=device,
                                    dtype=torch.bfloat16),
            capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_info=SimpleNamespace(live_seq_lens_cpu=lengths - width),
        )
        if ready:
            fb.mark_forward_metadata_ready()
        return fb

    records = []
    for turn, bs in enumerate((8, 7, 1, 6, 2, 5, 3, 4, 8), start=1):
        # Exercise target and draft-worker input copying through the same
        # actual base load_batch implementation.
        runner.model_runner.is_draft_worker = bool(turn % 2)
        fb = make_batch(bs, turn)
        plan = (fb.forward_metadata_planned_bs,
                fb.forward_metadata_planned_num_tokens,
                fb.forward_metadata_replan_equivalent)
        before = attention.calls
        result = runner.execute(fb)
        torch.npu.synchronize()
        n = bs * width
        expected = torch.stack((
            fb.input_ids.cpu().float(), fb.positions.cpu().float(),
            fb.req_pool_indices.cpu().repeat_interleave(width).float(),
            fb.seq_lens_cpu.repeat_interleave(width).float(),
            fb.out_cache_loc.cpu().float(),
            torch.full((n,), turn if runner.model_runner.is_draft_worker else
                       (turn - 1), dtype=torch.float32),
        ), dim=1)
        # A target doesn't consume input_embeds. Its buffer retains the prior
        # draft contents only in their previous live prefix, so compare the
        # five target inputs and check embeddings on draft iterations.
        columns = 6 if runner.model_runner.is_draft_worker else 5
        torch.testing.assert_close(result.next_token_logits.cpu()[:, :columns],
                                   expected[:, :columns], rtol=0, atol=0)
        assert result.next_token_logits.shape == (n, 6)
        assert attention.calls == before + 1
        assert runner.raw_bs == bs and runner.raw_num_token == n
        assert runner.bs == max_bs
        assert fb.forward_metadata_ready
        assert plan == (fb.forward_metadata_planned_bs,
                        fb.forward_metadata_planned_num_tokens,
                        fb.forward_metadata_replan_equivalent)
        torch.testing.assert_close(buffers.req_pool_indices[bs:].cpu(),
                                   torch.zeros(max_bs - bs, dtype=torch.int64))
        torch.testing.assert_close(buffers.seq_lens[bs:].cpu(),
                                   torch.ones(max_bs - bs, dtype=torch.int64))
        torch.testing.assert_close(buffers.seq_lens_cpu[bs:],
                                   torch.ones(max_bs - bs, dtype=torch.int64))
        torch.testing.assert_close(buffers.positions[n:].cpu(),
                                   torch.zeros(count - n, dtype=torch.int64))
        torch.testing.assert_close(buffers.out_cache_loc[n:].cpu(),
                                   torch.zeros(count - n, dtype=torch.int32))
        view = attention.view
        assert view.batch_size == max_bs and view.num_padding == max_bs - bs
        assert view.spec_info is fb.spec_info
        assert view.out_cache_loc is fb.out_cache_loc
        assert view.global_num_tokens_cpu is None
        torch.testing.assert_close(view.seq_lens_cpu[:bs], fb.seq_lens_cpu)
        assert all(getattr(buffers, name).data_ptr() == ptr
                   for name, ptr in pointers.items())
        records.append({"live_requests": bs, "live_tokens": n,
                        "padded_tokens": count, "draft": bool(turn % 2)})

    # Metadata-ready state must be restored when replay raises.
    failed = make_batch(3, 20)
    runner.backend.fail = True
    try:
        runner.execute(failed)
        raise AssertionError("expected replay failure")
    except RuntimeError as exc:
        assert str(exc) == "injected replay failure"
    finally:
        runner.backend.fail = False
    assert failed.forward_metadata_ready

    # With GPU-owned metadata, no CPU mirror is needed by load_batch either.
    gpu_only = make_batch(3, 23)
    gpu_only.seq_lens_cpu = gpu_only.seq_lens_sum = None
    result = runner.execute(gpu_only)
    torch.npu.synchronize()
    assert attention.view.seq_lens_cpu is None
    torch.testing.assert_close(result.next_token_logits[:, 3].cpu(),
                               gpu_only.seq_lens.cpu().repeat_interleave(width).float())

    # Already-unplanned batches retain their marker and use the usual path.
    unplanned = make_batch(4, 21, ready=False)
    runner.execute(unplanned)
    assert not unplanned.forward_metadata_ready

    # Unrelated model/algorithm combinations preserve upstream preplanned
    # behavior. Use identical dimensions to avoid its stale-shape limitation.
    for model_type, algorithm in (
        ("deepseek_v4", SpeculativeAlgorithm.DSPARK),
        ("deepseek_v41", SpeculativeAlgorithm.NONE),
    ):
        runner.model_runner.model_config.hf_config.model_type = model_type
        runner.model_runner.spec_algorithm = algorithm
        untouched = make_batch(4, 22)
        before = attention.calls
        runner.execute(untouched)
        assert attention.calls == before and untouched.forward_metadata_ready
    torch.npu.synchronize()
    # The asynchronous worker can return before shared reads finish. Exercise
    # the actual scheduler's NPU stream fence before request-state cleanup.
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import Scheduler

    assert envs.SGLANG_ENABLE_WAR_BARRIER.get()
    shared = torch.ones(512, device=device)
    forward_stream = torch.npu.Stream()
    schedule_stream = torch.npu.current_stream()
    forward_stream.wait_stream(schedule_stream)
    read_graph = torch.npu.NPUGraph()
    with torch.npu.graph(read_graph, stream=forward_stream):
        read = shared.clone()
    scheduler = SimpleNamespace(
        _war_barrier_enabled=True, schedule_stream=schedule_stream,
        forward_stream=forward_stream,
        model_worker=SimpleNamespace(last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)),
    )
    for turn in range(1, 6):
        with torch.npu.stream(forward_stream):
            shared.fill_(turn)
            read_graph.replay()
        Scheduler._apply_war_barrier(scheduler)
        shared.zero_()
        torch.npu.synchronize()
        torch.testing.assert_close(read.cpu(), torch.full((512,), float(turn)))
        assert not shared.cpu().any()

    from unittest.mock import patch
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
    from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend
    from sglang.srt.managers.overlap_utils import FutureMap, decide_needs_cpu_seq_lens

    assert not decide_needs_cpu_seq_lens((object.__new__(DSV41AttentionBackend),
                                        object.__new__(DSV41DraftBackend)))
    relay = object.__new__(FutureMap)
    relay.new_seq_lens_buf = torch.arange(9, device=device, dtype=torch.int64) + 100
    relay.needs_cpu_seq_lens = False
    relay.publish_ready = torch.npu.Event()
    relay.publish_ready.record()
    relay._publish_fresh = True
    next_batch = SimpleNamespace(spec_info=SimpleNamespace(future_indices=torch.tensor([1, 4, 7], device=device)),
                                 seq_lens_cpu=torch.zeros(3, dtype=torch.int64), seq_lens_sum=0)
    with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected length D2H")):
        relay.resolve_seq_lens_cpu(next_batch)
    assert next_batch.seq_lens_cpu is next_batch.seq_lens_sum is None
    torch.testing.assert_close(next_batch.seq_lens.cpu(), torch.tensor([101, 104, 107]))
    print(json.dumps({"status": "PASS", "graph_replays": records,
                      "marker_restored_on_exception": True,
                      "scheduler_war_fence": True,
                      "gpu_only_length_relay": True,
                      "unrelated_paths_preserved": True}))


if __name__ == "__main__":
    main()

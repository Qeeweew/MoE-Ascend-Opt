"""Eight NPUs: isolated draft attention TP1/2, MoE EP8 and stable Graph replay.

Synthetic, rank-dependent expert contributions have an exact independent
reference. No model weights are loaded and no profiler is used.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def worker(rank, directory, dp_size):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from moe_ascend_npu.patches.dsv41_dp_buffers import apply
    from moe_ascend_npu.patches.dsv41_mhc import prefill_fusions
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.layers.dp_attention import (
        DpPaddingMode,
        initialize_dp_attention,
    )
    from sglang.srt.layers.dp_attention import (
        _DpGatheredBufferWrapper as geometry,
    )
    from sglang.srt.layers.moe import post_experts_all_reduce
    from sglang.srt.models import deepseek_v4
    from sglang.srt.runtime_context import (
        SpawnRanks,
        get_forward,
        get_parallel,
        publish,
    )
    from sglang.srt.server_args import ServerArgs

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    args = ServerArgs(
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017",
        device="npu",
        dtype="bfloat16",
        tp_size=8,
        attn_dp_size=dp_size,
        ep_size=8,
        language_model_only=True,
        disable_shared_experts_fusion=True,
        moe_a2a_backend="none",
    )
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
    init_distributed_environment(
        world_size=8,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"file://{directory}/hccl",
        backend="hccl",
    )
    initialize_model_parallel(backend="hccl")
    initialize_dp_attention(args)
    geometry.set_metadata(5120, torch.bfloat16, device)
    apply()
    dp = get_parallel().attn_dp_rank
    tp_width = 8 // dp_size
    assert dp == rank // tp_width
    deferred = []

    class Experts:
        shared_experts = True
        _shared_expert_tp1 = True

        def _forward_shared_experts(self, local):
            # Padding is poisoned with NaN; this reference shared expert
            # produces zero there for both full rows and SP token halves.
            return torch.nan_to_num(local, nan=0) / 8

        def __call__(self, hidden, batch, **kwargs):
            deferred.append(get_forward().mlp_reduce_scatter)
            assert kwargs["skip_shared_experts"]
            assert not kwargs["return_moe_output"]
            # Every row omits one expert rank, catching lost or duplicated
            # contributions without relying on a uniform all-rank sum.
            rows = torch.arange(hidden.shape[0], device=device)
            contributes = (rows % 8 != rank) & global_live
            partial = torch.where(contributes[:, None], hidden, 0) * ((rank + 1) / 64)
            return post_experts_all_reduce(partial)

    layer = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"), mlp=Experts()
    )
    run = deepseek_v4.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    records = []

    # Bounded replay changes target query counts after scheduler DP planning.
    # TP8 must gather eight scalars before collapsing TP2 replicas into DP4.
    from moe_ascend_npu.patches.dsv41_prefill import apply as apply_prefill
    from moe_ascend_npu.patches.dsv41_prefill_parallel import (
        gather_dp_rows,
        late_layer_dp_counts,
        prepare_replay_dp,
    )

    with patch.dict(os.environ, MOE_DSV41_910B="1"):
        apply_prefill()
    loop_globals = (
        deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev.__globals__
    )
    assert loop_globals["late_layer_dp_counts"] is late_layer_dp_counts
    enter_late_layer_dp = loop_globals["enter_late_layer_dp"]
    exit_late_layer_dp = loop_globals["exit_late_layer_dp"]

    early, merged, late = (
        [257, 0, 4096, 129] * (dp_size // 4),
        [385, 0, 4224, 257] * (dp_size // 4),
        [140, 0, 1, 140] * (dp_size // 4),
    )
    logprobs = [1, 0, 1, 1] * (dp_size // 4)
    assert gather_dp_rows(merged[dp]) == merged
    gpu_early = torch.tensor(early, dtype=torch.int64, device=device)
    fb = SimpleNamespace(
        input_ids=torch.zeros(merged[dp], dtype=torch.int64, device=device),
        is_extend_in_batch=True,
        global_num_tokens_cpu=early,
        global_num_tokens_gpu=gpu_early.clone(),
        global_num_tokens_padded_cpu=early,
        global_num_tokens_for_logprob_cpu=logprobs,
        global_num_tokens_for_logprob_gpu=torch.tensor(logprobs, device=device),
        global_dp_buffer_len=sum(early),
        dp_padding_mode=DpPaddingMode.SUM_LEN,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
        global_num_token_non_padded=None,
        global_num_token_non_padded_cpu=merged[dp],
        num_token_non_padded=None,
    )
    prepare_replay_dp(
        fb, SimpleNamespace(token_to_kv_pool=SimpleNamespace(request_window=True))
    )
    assert fb.global_num_tokens_cpu == merged
    assert fb.global_num_tokens_gpu.tolist() == merged
    assert fb.global_num_tokens_for_logprob_cpu == logprobs
    assert late_layer_dp_counts(fb, late[dp]) == late
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    fb.forward_mode = ForwardMode.IDLE if dp % 4 == 1 else ForwardMode.EXTEND
    fb._dsv41_ced_empty_chunk = True
    late_layer_dp_counts(fb, late[dp])
    assert fb._dsv41_ced_skip_all
    fb.forward_mode = ForwardMode.TARGET_VERIFY if dp == 2 else fb.forward_mode
    late_layer_dp_counts(fb, late[dp])
    assert not fb._dsv41_ced_skip_all
    fb.forward_mode = ForwardMode.IDLE if dp % 4 == 1 else ForwardMode.EXTEND
    fb._dsv41_ced_empty_chunk = dp != 3
    late_layer_dp_counts(fb, late[dp])
    assert not fb._dsv41_ced_skip_all
    records.append(
        dict(empty_chunks_skip=True, verify_peer_veto=True, tail_peer_veto=True)
    )
    original = dict(vars(fb))
    staged = fb._dsv41_ced_dp_inputs
    saved = enter_late_layer_dp(fb, late)
    assert fb.global_num_tokens_gpu is staged[1]
    assert fb._dsv41_ced_saved_dp is saved
    assert geometry.get_global_dp_buffer_len() == sum(late)
    assert geometry.get_local_dp_buffer_len() == late[dp]
    exit_late_layer_dp(fb, saved)
    assert fb._dsv41_ced_saved_dp is None
    assert all(getattr(fb, key) is value for key, value in original.items())
    # Optional device row scalars use the same preuploaded views, including
    # an idle peer's zero bound. Exit restores the original tensor identities.
    fb.global_num_token_non_padded = torch.tensor(merged[dp], device=device)
    fb.num_token_non_padded = fb.global_num_token_non_padded
    late_layer_dp_counts(fb, late[dp])
    before = dict(vars(fb))
    saved = enter_late_layer_dp(fb, late)
    assert fb.num_token_non_padded is fb._dsv41_ced_dp_inputs[3]
    assert fb.num_token_non_padded.item() == late[dp]
    exit_late_layer_dp(fb, saved)
    assert all(getattr(fb, key) is value for key, value in before.items())
    original = before
    records.append(
        dict(encoder_replay_counts=True, ced_counts=True, attention_tp=tp_width)
    )
    saved = enter_late_layer_dp(fb, [140] * dp_size)
    assert fb.dp_padding_mode == DpPaddingMode.MAX_LEN
    assert geometry.get_global_dp_buffer_len() == 140 * dp_size
    assert geometry.get_local_dp_buffer_len() == 140
    exit_late_layer_dp(fb, saved)
    assert all(getattr(fb, key) is value for key, value in original.items())

    # Replica disagreement must fail on every rank before device collectives.
    if tp_width > 1:
        try:
            gather_dp_rows(rank)
        except RuntimeError as error:
            assert "within attention TP" in str(error)
        else:
            raise AssertionError("mismatched TP replicas were accepted")
    else:
        assert gather_dp_rows(rank) == list(range(8))

    # Instantiate the real draft projection. Its weights use attention TP,
    # while the model retains full TP8 for MoE. Independent DP requests must
    # never enter one another's attention sum, in eager or Graph replay.
    from copy import copy

    from moe_ascend_npu.patches.dsv41_draft import apply as apply_draft
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.models.deepseek_v4_dspark import DSparkAttention

    previous = os.environ.get("MOE_DSV41_910B")
    os.environ["MOE_DSV41_910B"] = "1"
    apply_draft()
    if previous is None:
        del os.environ["MOE_DSV41_910B"]
    else:
        os.environ["MOE_DSV41_910B"] = previous
    config = copy(ModelConfig.from_server_args(args).hf_text_config)
    # Small weights exercise the actual constructor and collective dispatch.
    config.hidden_size, config.num_attention_heads = 32, 4
    config.q_lora_rank, config.o_lora_rank, config.o_groups = 16, 16, 2
    config.head_dim, config.qk_rope_head_dim = 64, 32
    config.max_position_embeddings = 128
    attention = DSparkAttention(config, layer_id=0)
    projection = attention.wo_b
    projection.weight.data = torch.ones_like(
        projection.weight, dtype=torch.bfloat16, device=device
    )
    width = projection.input_size_per_partition
    projection_input = torch.full(
        (5, width), rank + 1, dtype=torch.bfloat16, device=device
    )
    expected_projection = torch.full(
        (5, 32),
        width * sum(range(dp * tp_width + 1, (dp + 1) * tp_width + 1)),
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        projection(projection_input)[0].cpu(), expected_projection, rtol=0, atol=0
    )
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        projection(projection_input)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        projection_output = projection(projection_input)[0]
    for changed_dp in (0, 2, 3):
        factor = 2 if dp == changed_dp else 1
        projection_input.fill_((rank + 1) * factor)
        graph.replay()
        torch.testing.assert_close(
            projection_output.cpu(), expected_projection * factor, rtol=0, atol=0
        )
    records.append(dict(draft_attention_tp=tp_width, independent_dp=True, graph=True))

    def configure(counts, mode, stride=None):
        nonlocal source, batch, local_live, global_live
        lengths = counts if stride is None else [stride] * dp_size
        n = lengths[dp]
        local_live = torch.arange(n, device=device) < counts[dp]
        global_live = torch.cat(
            [
                torch.arange(length, device=device) < live
                for length, live in zip(lengths, counts)
            ]
        )
        values = 2.0 ** (dp + torch.arange(n, device=device) % 4)
        source = values[:, None].expand(n, 5120).to(torch.bfloat16).contiguous()
        source[~local_live] = float("nan")
        gpu_lengths = torch.tensor(lengths, dtype=torch.int64, device=device)
        batch = SimpleNamespace(
            dp_padding_mode=mode,
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
            global_num_tokens_gpu=gpu_lengths,
        )
        geometry.set_dp_buffer_len(
            sum(lengths), n, stride is not None, lengths, gpu_lengths
        )
        start = sum(lengths[:dp])
        coefficient = (36 - ((start + torch.arange(n)) % 8 + 1) + 8) / 64
        expected = (2.0 ** (dp + torch.arange(n) % 4) * coefficient).bfloat16()
        expected[counts[dp] :] = 0
        return expected[:, None].expand(n, 5120)

    source = batch = local_live = global_live = None

    def invoke():
        with prefill_fusions(True):
            return run(layer, source, batch, input_ids=None, input_ids_global=None)

    # Odd lengths, idle DP ranks, single active DP, large compact prefill,
    # equal-size prefill, and the all-idle case.
    for counts in (
        [6] * dp_size,
        [0, 1, 7, 2] * (dp_size // 4),
        [17] + [0] * (dp_size - 1),
        [0] * (dp_size - 1) + [33],
        [8192] + [0] * (dp_size - 1),
        [2048] * dp_size,
        [0] * dp_size,
    ):
        expected = configure(counts, DpPaddingMode.SUM_LEN)
        for sp in (False, True):
            os.environ["MOE_DSV41_MOE_SP"] = str(int(sp))
            output = invoke()
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            if sum(counts):
                assert deferred[-1] is False, "preserve the bulk prefill path"
        records.append(
            dict(
                mode="SUM_LEN",
                counts=counts,
                old_and_new_exact=True,
                bulk_path_preserved=True,
            )
        )

    # Large equal-padded prefill uses the same SP path as decode; no payload
    # threshold or batch limit. Restore inputs because legacy TP2 gather
    # borrows input storage for its reduce-scatter.
    for rows in (2, 6, 16, 128, 140, 8192):
        expected = configure([rows] * dp_size, DpPaddingMode.MAX_LEN, stride=rows)
        for sp in (False, True):
            os.environ["MOE_DSV41_MOE_SP"] = str(int(sp))
            source.copy_((2.0 ** (dp + torch.arange(rows, device=device) % 4))[:, None])
            torch.testing.assert_close(invoke().cpu(), expected, rtol=0, atol=0)
            assert deferred[-1] == (sp if tp_width == 2 else True)
        records.append(
            dict(mode="MAX_LEN", rows=rows, eager=True, old_and_new_exact=True)
        )

    # Attention retains odd row counts. Only HCCL payloads may contain holes;
    # the exact row-dependent reference catches DP/shard reordering.
    for rows in (1, 3, 5, 7, 33, 129, 8193):
        expected = configure([rows] * dp_size, DpPaddingMode.MAX_LEN, stride=rows)
        os.environ["MOE_DSV41_MOE_SP"] = "1"
        output = invoke()
        assert output.shape == source.shape
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        assert deferred[-1]
        records.append(dict(mode="MAX_LEN", rows=rows, odd_rows=True, independent_reference=True))

    # Returned model outputs remain live across subsequent MoE calls.
    expected = configure([6] * dp_size, DpPaddingMode.MAX_LEN, stride=6)
    os.environ["MOE_DSV41_MOE_SP"] = "1"
    first = invoke()
    source.mul_(2)
    second = invoke()
    torch.testing.assert_close(first.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(second.cpu(), expected * 2, rtol=0, atol=0)
    assert first.data_ptr() != second.data_ptr()
    records.append(dict(mode="MAX_LEN", independent_model_outputs=True))

    # Replay changes real counts and poison padding, without changing the
    # captured collective sizes, addresses or host branch decisions.
    for rows in (1, 5, 6, 33):
        expected = configure([rows] * dp_size, DpPaddingMode.MAX_LEN, stride=rows)
        for sp in ((True,) if rows % tp_width else (False, True)):
            os.environ["MOE_DSV41_MOE_SP"] = str(int(sp))
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                invoke()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = invoke()
            pointer = output.data_ptr()
            for counts in (
                [rows] * dp_size,
                [0, 1, rows, rows // 2] * (dp_size // 4),
                [0] * dp_size,
                [rows] + [0] * (dp_size - 1),
            ):
                local_live.copy_(torch.arange(rows, device=device) < counts[dp])
                global_live.copy_(
                    torch.cat([torch.arange(rows, device=device) < count for count in counts])
                )
                source.copy_((2.0 ** (dp + torch.arange(rows, device=device) % 4))[:, None])
                source[~local_live] = float("nan")
                graph.replay()
                reference = expected.clone()
                reference[counts[dp] :] = 0
                torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
                assert output.data_ptr() == pointer
            records.append(
                dict(
                    mode="MAX_LEN", rows=rows, sp=sp,
                    graph=True, dynamic_counts=True, stable_address=True,
                )
            )

    (directory / f"rank-{rank}.json").write_text(json.dumps(records, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dp", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert len(physical) == len(set(physical)) == 8
    os.environ["SGLANG_DP_SHARED_EXPERT_LOCAL"] = "1"
    args.output.mkdir(parents=True, exist_ok=False)
    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args.output.resolve(), args.dp), nprocs=8, join=True)
    (args.output / "result.json").write_text(json.dumps(dict(status="passed")) + "\n")
    print(f"PASS: attention DP{args.dp}/TP{8 // args.dp}, EP8, independent reference, eager and Graph", flush=True)


if __name__ == "__main__":
    main()

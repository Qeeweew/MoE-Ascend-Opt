"""Eight NPUs: isolated draft attention TP2, MoE EP8 and stable Graph replay.

Synthetic, rank-dependent expert contributions have an exact independent
reference. No model weights are loaded and no profiler is used.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


def worker(rank, directory):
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
        attn_dp_size=4,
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
    assert dp == rank // 2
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
        (5, 32), width * (4 * dp + 3), dtype=torch.bfloat16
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
    records.append(dict(draft_attention_tp2=True, independent_dp=True, graph=True))

    def configure(counts, mode, stride=None):
        nonlocal source, batch, local_live, global_live
        lengths = counts if stride is None else [stride] * 4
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
        [6] * 4,
        [0, 1, 7, 2],
        [17, 0, 0, 0],
        [0, 0, 0, 33],
        [8192, 0, 0, 0],
        [2048, 2048, 2048, 2048],
        [0] * 4,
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
    for rows in (2, 6, 16, 128, 8192):
        expected = configure([rows] * 4, DpPaddingMode.MAX_LEN, stride=rows)
        for sp in (False, True):
            os.environ["MOE_DSV41_MOE_SP"] = str(int(sp))
            source.copy_((2.0 ** (dp + torch.arange(rows, device=device) % 4))[:, None])
            torch.testing.assert_close(invoke().cpu(), expected, rtol=0, atol=0)
            assert deferred[-1] == sp
        records.append(
            dict(mode="MAX_LEN", rows=rows, eager=True, old_and_new_exact=True)
        )

    # Returned model outputs remain live across subsequent MoE calls.
    expected = configure([6] * 4, DpPaddingMode.MAX_LEN, stride=6)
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
    expected = configure([6] * 4, DpPaddingMode.MAX_LEN, stride=6)
    for sp in (False, True):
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
        for counts in ([6] * 4, [0, 1, 6, 3], [0] * 4, [6, 0, 0, 0]):
            local_live.copy_(torch.arange(6, device=device) < counts[dp])
            global_live.copy_(
                torch.cat([torch.arange(6, device=device) < count for count in counts])
            )
            source.copy_((2.0 ** (dp + torch.arange(6, device=device) % 4))[:, None])
            source[~local_live] = float("nan")
            graph.replay()
            reference = expected.clone()
            reference[counts[dp] :] = 0
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
            assert output.data_ptr() == pointer
        records.append(
            dict(
                mode="MAX_LEN",
                sp=sp,
                graph=True,
                dynamic_counts=True,
                stable_address=True,
            )
        )

    (directory / f"rank-{rank}.json").write_text(json.dumps(records, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert len(physical) == len(set(physical)) == 8
    os.environ["SGLANG_DP_SHARED_EXPERT_LOCAL"] = "1"
    args.output.mkdir(parents=True, exist_ok=False)
    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args.output.resolve(),), nprocs=8, join=True)
    (args.output / "result.json").write_text(json.dumps(dict(status="passed")) + "\n")
    print("PASS: EP8 MoE-local SP, independent reference, eager and Graph", flush=True)


if __name__ == "__main__":
    main()

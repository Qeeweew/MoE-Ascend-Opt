"""Run the real decoder DP/MoE boundary with HCCL and synthetic expert sums."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


def worker(rank, directory, ep):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from moe_ascend_npu.patches.dsv41_dp_buffers import apply
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.layers.dp_attention import (
        DpPaddingMode,
        _DpGatheredBufferWrapper,
        initialize_dp_attention,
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
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017", device="npu",
        dtype="bfloat16", tp_size=8, attn_dp_size=8, ep_size=ep,
        language_model_only=True, disable_shared_experts_fusion=True,
        moe_a2a_backend="none",
    )
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
    init_distributed_environment(
        world_size=8, rank=rank, local_rank=rank,
        distributed_init_method=f"file://{directory}/hccl", backend="hccl",
    )
    initialize_model_parallel(backend="hccl")
    initialize_dp_attention(args)
    geometry = _DpGatheredBufferWrapper
    geometry.set_metadata(5120, torch.bfloat16, device)
    apply()
    # The upstream EP=DP predicate selects PyNCCL without the scoped patch.
    assert deepseek_v4.should_use_dp_reduce_scatterv() == (ep == 8)
    modes = []

    class Experts:
        def __call__(self, hidden, batch, **kwargs):
            assert not deepseek_v4.should_use_dp_reduce_scatterv()
            deferred = get_forward().mlp_reduce_scatter
            modes.append(deferred)
            value = hidden
            if batch.dp_padding_mode.is_max_len():
                valid = torch.arange(48, device=device) % 6 < batch.live_counts.repeat_interleave(6)
                value = torch.where(valid[:, None], hidden, 0)
            return post_experts_all_reduce(value * ((rank + 1) / 64))

    layer = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"), mlp=Experts())
    run_layer = deepseek_v4.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    source = torch.empty((6, 5120), dtype=torch.bfloat16, device=device)
    live = torch.full((8,), 6, dtype=torch.int64, device=device)
    padded = torch.full((8,), 6, dtype=torch.int64, device=device)
    batch = SimpleNamespace(
        dp_padding_mode=DpPaddingMode.MAX_LEN, dp_local_start_pos=None,
        dp_local_num_tokens=None, global_num_tokens_gpu=padded, live_counts=live,
    )
    geometry.set_dp_buffer_len(48, 6, True, [6] * 8, padded)

    def invoke():
        return run_layer(layer, source, batch, input_ids=None, input_ids_global=None)

    source.fill_((rank + 1) / 16)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        invoke()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = invoke()
    for counts in ([6] * 8, [0, 1, 2, 3, 4, 5, 6, 0], [0] * 8):
        source.fill_((rank + 1) / 16)
        source[counts[rank]:].fill_(float("nan"))
        live.copy_(torch.tensor(counts))
        graph.replay()
        expected = torch.zeros((6, 5120), dtype=torch.bfloat16)
        expected[:counts[rank]].fill_((rank + 1) / 16 * 36 / 64)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    assert all(modes), "MAX_LEN must complete exactly one HCCL reduce-scatter"
    records = [dict(mode="MAX_LEN", graph=True, dynamic_counts=True)]
    for counts in ([6] * 8, [0, 1, 2, 3, 4, 5, 6, 0]):
        n = counts[rank]
        local = torch.full((n, 5120), (rank + 1) / 16, dtype=torch.bfloat16, device=device)
        lengths = torch.tensor(counts, dtype=torch.int64, device=device)
        batch = SimpleNamespace(
            dp_padding_mode=DpPaddingMode.SUM_LEN, dp_local_start_pos=None,
            dp_local_num_tokens=None, global_num_tokens_gpu=lengths,
        )
        geometry.set_dp_buffer_len(sum(counts), n, False, counts, lengths)
        result = run_layer(layer, local, batch, input_ids=None, input_ids_global=None)
        expected = torch.full((n, 5120), (rank + 1) / 16 * 36 / 64, dtype=torch.bfloat16)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        assert modes[-1] is False, "SUM_LEN must complete its expert sum before slicing"
        records.append(dict(mode="SUM_LEN", counts=counts, graph=False))
    assert deepseek_v4.should_use_dp_reduce_scatterv() == (ep == 8)
    (directory / f"rank-{rank}.json").write_text(json.dumps(records) + "\n")
    dist.barrier()
    dist.destroy_process_group()
    assert get_parallel().moe_ep_size == ep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ep", type=int, choices=(1, 8), default=8)
    args = parser.parse_args()
    assert len(set(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))) == 8
    args.output.mkdir(parents=True, exist_ok=False)
    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args.output.resolve(), args.ep), nprocs=8, join=True)
    (args.output / "result.json").write_text(json.dumps(dict(status="passed", ep=args.ep)) + "\n")
    print("PASS: decoder DP/MoE HCCL boundary, SUM_LEN, MAX_LEN and Graph", flush=True)


if __name__ == "__main__":
    main()

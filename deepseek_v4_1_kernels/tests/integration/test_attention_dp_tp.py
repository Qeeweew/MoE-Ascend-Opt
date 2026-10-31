"""Eight-card attention TP reduction and unchanged TP8 MoE row communication."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


def worker(rank, dp, directory):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops import Router
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.layers.dp_attention import (
        DpPaddingMode,
        dp_gather_replicate,
        dp_reduce_scatter_tensor,
    )
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
    from sglang.srt.server_args import ServerArgs

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    args = ServerArgs(
        model_path="/mnt/models/DeepSeek-V4.1-Flash-1017",
        device="npu",
        dtype="bfloat16",
        tp_size=8,
        attn_dp_size=dp,
        language_model_only=True,
        disable_shared_experts_fusion=True,
    )
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
    init_distributed_environment(
        world_size=8,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"file://{directory}/init-{dp}",
        backend="hccl",
    )
    initialize_model_parallel(backend="hccl")
    parallel = get_parallel()
    assert parallel.moe_tp_size == 8 and parallel.moe_ep_size == 1
    width = 8 // dp
    device = torch.device("npu", rank)
    records = []
    for rows in (width, 64 // dp):
        source = torch.empty((rows, 5120), device=device, dtype=torch.bfloat16)
        local = torch.empty_like(source)
        gathered = torch.empty((dp * rows, 5120), device=device, dtype=torch.bfloat16)
        scattered = torch.empty_like(local)
        counts = torch.zeros(dp, dtype=torch.int64, device=device)
        logits = torch.zeros((dp * rows, 384), device=device)
        bias = torch.zeros(384, device=device)
        router = Router(device=device)
        fb = SimpleNamespace(dp_padding_mode=DpPaddingMode.MAX_LEN)

        def run():
            # Attention produces one partial per head shard; reduce exactly once.
            local.copy_(source)
            reduced = parallel.attn_tp_group.all_reduce(local)
            local.copy_(reduced)
            dp_gather_replicate(gathered, local, fb)
            routing = router.grouped(logits, bias, dp_counts=counts, dp_stride=rows)
            # Independent synthetic TP8 expert partials, with DP padding excluded.
            mask = torch.arange(
                dp * rows, device=device
            ) % rows < counts.repeat_interleave(rows)
            partial = torch.where(mask[:, None], gathered, 0) * ((rank + 1) / 64)
            dp_reduce_scatter_tensor(scattered, partial)
            return routing

        for iteration, host_counts in enumerate(
            ([rows] * dp, [1] + [0] * (dp - 1), [max(0, rows - d) for d in range(dp)])
        ):
            host = (
                torch.arange(rows, dtype=torch.float32)[:, None] / 32
                + torch.arange(5120, dtype=torch.float32)[None, :] % 8 / 64
                + parallel.attn_dp_rank / 16
                + iteration / 8
            ).bfloat16()
            source.copy_(host / width)
            counts.copy_(torch.tensor(host_counts))
            routing = run()
            expected = host * (36 / 64)
            expected[host_counts[parallel.attn_dp_rank] :] = 0
            torch.testing.assert_close(
                scattered.cpu(), expected, atol=0.008, rtol=0.015
            )
            assert routing.metadata.cpu()[1].item() == sum(host_counts) * 6
            if iteration == 0:
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    run()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    captured = run()
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(
                scattered.cpu(), expected, atol=0.008, rtol=0.015
            )
            assert captured.metadata.cpu()[1].item() == sum(host_counts) * 6
            records.append({"rows": rows, "counts": host_counts, "graph": True})
        del graph
    (directory / f"dp{dp}-rank{rank}.json").write_text(json.dumps(records))
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert len(set(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))) == 8
    args.output.mkdir(parents=True, exist_ok=False)
    import torch.multiprocessing as mp

    for dp in (4, 2):
        mp.spawn(worker, args=(dp, args.output.resolve()), nprocs=8, join=True)
    (args.output / "result.json").write_text(
        json.dumps({"status": "passed", "dp": [4, 2]})
    )


if __name__ == "__main__":
    main()

"""Two NPU processes read the same registered memfd, including Graph updates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def worker(rank, world, output):
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from moe_ascend_npu.patches.dsv41_engram import (
        _embedding_init,
        _finish_load,
        _load_rows,
    )
    from sglang.srt import runtime_context

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"file://{output}/gloo-init", rank=rank, world_size=world
    )
    rows = 65536

    class Group:
        rank_in_group = rank

        def broadcast_object(self, value, src=0):
            values = [value]
            dist.broadcast_object_list(values, src=src)
            return values[0]

        def barrier(self):
            dist.barrier()

    class Embedding(torch.nn.Module):
        pass

    Embedding._load_rows = _load_rows

    embedding = Embedding()
    parallel = SimpleNamespace(tp_size=world, tp_rank=rank, tp_group=Group())
    with patch.object(runtime_context, "get_parallel", return_value=parallel):
        _embedding_init(embedding, rows, 256, 1)
    codes, scales = embedding.host_table.codes, embedding.host_table.scales
    inodes = list(embedding.host_table.inodes)
    first, last = rows * rank // world, rows * (rank + 1) // world
    values = ((np.arange(first, last)[:, None] + np.arange(256)[None, :]) % 120).astype(
        np.uint8
    )
    source_codes = torch.zeros((rows, 256), dtype=torch.uint8)
    source_codes[first:last].copy_(torch.from_numpy(values))
    _load_rows(embedding, embedding.weight, source_codes.view(torch.float8_e4m3fn))
    _load_rows(
        embedding,
        embedding.scale,
        torch.full((rows, 8), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    )
    _finish_load(embedding, "integration-test")
    table = embedding.host_table.operator
    host_ids = [-1, 0, rows // 2 - 1, rows // 2, rows - 1, rows]
    ids = torch.tensor(host_ids, dtype=torch.int64, device=f"npu:{rank}")
    expected = torch.zeros((len(host_ids), 256), dtype=torch.bfloat16)
    for i, row in enumerate(host_ids):
        if 0 <= row < rows:
            expected[i] = (
                torch.from_numpy(((row + np.arange(256)) % 120).astype(np.uint8))
                .view(torch.float8_e4m3fn)
                .float()
                .bfloat16()
            )
    out = table.gather(ids)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        table.gather(ids, out=out)
    pointer = out.data_ptr()
    graph.replay()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    # Each process updates only its own shard; every NPU reads both shards.
    dist.barrier()
    codes.tensor[first].fill_(0x38)
    dist.barrier()
    host_ids = [rows * i // world for i in range(world)] * 3
    ids.copy_(torch.tensor(host_ids, dtype=torch.int64))
    graph.replay()
    torch.testing.assert_close(out.cpu(), torch.ones_like(expected), rtol=0, atol=0)
    assert out.data_ptr() == pointer
    status = {
        "rank": rank,
        "device": str(ids.device),
        "inodes": inodes,
        "shared_bytes": rows * 264,
        "model_loader": True,
        "eager": True,
        "graph": True,
        "remote_shard_update": True,
    }
    (output / f"rank-{rank}.json").write_text(json.dumps(status, indent=2) + "\n")
    del graph, out, table
    codes.close()
    scales.close()
    dist.destroy_process_group()


def main(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    selected = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    assert selected == ",".join(map(str, args.physical))
    assert len(args.physical) == 2
    try:
        for physical in args.physical:
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(physical)
            health_snapshot(physical, args.output / f"health-{physical}")
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = selected
    import torch.multiprocessing as mp

    mp.spawn(worker, args=(2, args.output.resolve()), nprocs=2, join=True)
    results = [
        json.loads((args.output / f"rank-{r}.json").read_text()) for r in range(2)
    ]
    assert results[0]["inodes"] == results[1]["inodes"]
    (args.output / "result.json").write_text(
        json.dumps({"status": "passed", "ranks": results}, indent=2) + "\n"
    )
    print(
        "PASS: shared memfd host lookup on two NPUs, eager and updated Graph",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

"""Real NPU stream/graph + optional HCCL model TP, against CPU quantized MoE.

python test_mxfp4_moe_npu.py --library /path/to/nanovllm_ext.so
torchrun --standalone --nproc-per-node=2 test_mxfp4_moe_npu.py --library /path/to/nanovllm_ext.so
"""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from test_mxfp4_moe import load_library, make_weights, make_engine, reference, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("NANOVLLM_TP_THREADS_PER_NODE", "2")
    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local)
    load_library(args.library)
    if world > 1:
        dist.init_process_group("hccl", rank=rank, world_size=world)
    weights = make_weights(e=7, h=128, i=256)
    engine = make_engine(weights, 128, 256, world, rank, nodes=(rank,), threads=2)
    rng = torch.Generator().manual_seed(987)
    managers = {}
    contexts = {}

    def queue(x, ids, routing, output):
        stream = int(torch.npu.current_stream().npu_stream)
        if stream not in managers:
            managers[stream] = torch.classes.nanovllm.NpuCallbackManager(stream, local)
        key = (stream, x.shape[0], x.dtype)
        if key not in contexts:
            code = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]
            contexts[key] = torch.classes.nanovllm.MXFP4MoEContext(engine, x.shape[0], 6, code)
        torch.ops.nanovllm.mxfp4_moe_npu_out(x, ids, routing, contexts[key], output)
        if world > 1:
            dist.all_reduce(output)

    for m in (1, 8, 33):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x_cpu = torch.randn(m, 128, generator=rng).to(dtype)
            ids_cpu = torch.randint(0, 7, (m, 6), dtype=torch.int32, generator=rng)
            route_cpu = torch.rand(m, 6, generator=rng)
            expected = reference(x_cpu.float(), ids_cpu, route_cpu, weights)
            x, ids, routing = x_cpu.npu(), ids_cpu.npu(), route_cpu.npu()
            output = torch.empty((m, 128), device="npu", dtype=torch.float32)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                for _ in range(2):
                    queue(x, ids, routing, output)
            stream.synchronize()
            compare(output.cpu(), expected, f"NPU eager TP={world} M={m} {dtype}")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                queue(x, ids, routing, output)
            for replay in range(3):
                x_cpu = torch.randn(m, 128, generator=rng).to(dtype)
                ids_cpu = torch.randint(0, 7, (m, 6), dtype=torch.int32, generator=rng)
                route_cpu = torch.rand(m, 6, generator=rng)
                if replay == 2:
                    ids_cpu[-1] = -1
                    route_cpu[-1] = float("nan")
                x.copy_(x_cpu); ids.copy_(ids_cpu); routing.copy_(route_cpu)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                compare(output.cpu(), reference(x_cpu.float(), ids_cpu, route_cpu, weights),
                        f"NPU graph TP={world} M={m} {dtype} replay={replay}")
            print(f"PASS NPU eager/graph (including TP sum), rank={rank}/{world}, M={m}, dtype={dtype}", flush=True)
    torch.npu.synchronize()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

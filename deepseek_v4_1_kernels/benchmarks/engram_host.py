"""Engram registered-host feasibility and latency benchmark.

Example (reserve a healthy physical device first)::
  ASCEND_RT_VISIBLE_DEVICES=2 python -m deepseek_v4_1_kernels.benchmarks.engram_host \
    --numa 4 --output /tmp/engram-numa4.jsonl

Event measurements are stream spans divided by launches, not individual device
task times. Use msprof for the latter. IDs are refreshed across a >2 GiB backing
between graph replays; the actual 188.8 GiB tables are not loaded here.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ops.engram import ROOT, EngramTable, HostBuffer
from deepseek_v4_1_kernels.tests.support.engram_cpu import cpu_function


def place_cpu(node):
    text = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    cpus = []
    for part in text.split(","):
        pair = part.split("-")
        cpus.extend(range(int(pair[0]), int(pair[-1]) + 1))
    # First touch by one physical core from the requested node. No process-wide
    # memory migration or modification of the caller's machine policy.
    os.sched_setaffinity(0, {cpus[0]})
    torch.set_num_threads(1)
    return cpus[0]


def page_nodes(buffer):
    lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    function = lib.numa_move_pages
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    function.restype = ctypes.c_int
    count = 64
    base = buffer.tensor.data_ptr()
    addresses = (ctypes.c_void_p * count)(
        *[base + (buffer.nbytes // count * i // 4096 * 4096) for i in range(count)]
    )
    nodes = (ctypes.c_int * count)()
    rc = function(0, count, addresses, None, nodes, 0)
    return {
        "rc": rc,
        "errno": ctypes.get_errno() if rc else 0,
        "nodes": {str(n): list(nodes).count(n) for n in set(nodes)},
    }


def make_ids(generator, launches, rows, vocab, pattern):
    if pattern == "random":
        return torch.randint(0, vocab, (launches, rows), generator=generator)
    start = torch.randint(0, vocab - rows, (launches, 1), generator=generator)
    return start + torch.arange(rows)


def gpu_case(table, tokens, pattern, rounds, launches, generator):
    rows = tokens * 24
    ids = make_ids(generator, launches, rows, table.vocab, pattern)
    device_ids = ids.npu()
    out = torch.empty((rows, 256), dtype=torch.bfloat16, device="npu")
    for _ in range(3):
        table.gather(device_ids[0], out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for j in range(launches):
            table.gather(device_ids[j], out)
    event_spans, wall_spans = [], []
    for _ in range(rounds):
        ids = make_ids(generator, launches, rows, table.vocab, pattern)
        device_ids.copy_(ids)
        torch.npu.synchronize()
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        started = time.perf_counter_ns()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        wall_spans.append((time.perf_counter_ns() - started) / 1000 / launches)
        event_spans.append(start.elapsed_time(end) * 1000 / launches)
    check = table.gather(
        torch.tensor([table.vocab - 1], device="npu", dtype=torch.int64)
    ).cpu()
    # Last row was deliberately made distinct to verify offsets beyond 2 GiB.
    assert torch.equal(check, torch.full_like(check, 1.125))
    return {
        "event_stream_span_us_per_gather": statistics.median(event_spans),
        "graph_submit_sync_wall_us_per_gather": statistics.median(wall_spans),
        "event_samples_us": event_spans,
    }


def cpu_case(
    function, codes, scales, tokens, pattern, rounds, generator, with_d2h=False
):
    rows = tokens * 24
    output = torch.empty((rows, 256), dtype=torch.bfloat16, pin_memory=True)
    destination = torch.empty_like(output, device="npu")
    id_destination = torch.empty((rows,), dtype=torch.int64, pin_memory=True)
    times = []
    for _ in range(rounds):
        ids = make_ids(generator, 1, rows, codes.shape[0], pattern)[0]
        device_ids = ids.npu() if with_d2h else None
        torch.npu.synchronize()
        started = time.perf_counter_ns()
        if with_d2h:
            id_destination.copy_(device_ids, non_blocking=True)
            torch.npu.synchronize()
            ids = id_destination
        function(
            codes.data_ptr(),
            scales.data_ptr(),
            ids.data_ptr(),
            output.data_ptr(),
            rows,
            codes.shape[0],
        )
        destination.copy_(output, non_blocking=True)
        torch.npu.synchronize()
        times.append((time.perf_counter_ns() - started) / 1000)
    assert torch.equal(destination.cpu(), torch.ones_like(output)) or torch.all(
        (destination.cpu() == 1) | (destination.cpu() == 1.125)
    )
    return {
        "request_wall_us": statistics.median(times),
        "samples_us": times,
        "ids_start_on": "npu" if with_d2h else "cpu",
    }


def main(args):
    cpu = place_cpu(args.numa)
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(417173 + args.numa)
    vocab = args.backing_mib * 1024 * 1024 // 256
    records = []

    def emit(record):
        records.append(record)
        print(json.dumps(record), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a") as output:
                output.write(json.dumps(record) + "\n")

    with (
        HostBuffer((vocab, 256), allocation=args.allocation) as codes,
        HostBuffer((vocab, 8), allocation=args.allocation) as scales,
    ):
        codes.tensor.fill_(56)
        scales.tensor.fill_(127)
        codes.tensor[-1].fill_(57)
        emit(
            {
                "type": "allocation",
                "allocation_kind": args.allocation,
                "numa_requested": args.numa,
                "cpu": cpu,
                "vocab": vocab,
                "codes_bytes": codes.nbytes,
                "scale_bytes": scales.nbytes,
                "codes_page_sample": page_nodes(codes),
                "scales_page_sample": page_nodes(scales),
                "host_pointer": hex(codes.tensor.data_ptr()),
                "device_pointer": hex(codes.device_pointer),
                "registration_flags": "0x10000002",
            }
        )
        host = EngramTable(codes, scales, library=args.library)
        hc = torch.full((vocab, 256), 56, dtype=torch.uint8, device="npu")
        hs = torch.full((vocab, 8), 127, dtype=torch.uint8, device="npu")
        hc[-1].fill_(57)
        hbm = EngramTable(hc, hs, library=args.library)
        function = cpu_function(Path(args.library).resolve().parent)
        # CPU decoder independently checked against a mixed-code/scales oracle
        # in test_engram; this baseline keeps full compressed table residency.
        for tokens in args.tokens:
            for pattern in ("random", "contiguous"):
                for backend, table in (("host_uva", host), ("hbm_control", hbm)):
                    emit(
                        {
                            "type": "gather",
                            "backend": backend,
                            "tokens": tokens,
                            "rows": tokens * 24,
                            "pattern": pattern,
                            "numa": args.numa,
                            "launches_per_graph": args.launches,
                            "rounds": args.rounds,
                            "compressed_payload_bytes": tokens * 24 * 264,
                            **gpu_case(
                                table,
                                tokens,
                                pattern,
                                args.rounds,
                                args.launches,
                                generator,
                            ),
                        }
                    )
                for d2h in (False, True):
                    emit(
                        {
                            "type": "gather",
                            "backend": "cpu_decode_h2d",
                            "tokens": tokens,
                            "rows": tokens * 24,
                            "pattern": pattern,
                            "numa": args.numa,
                            **cpu_case(
                                function,
                                codes.tensor,
                                scales.tensor,
                                tokens,
                                pattern,
                                args.rounds,
                                generator,
                                d2h,
                            ),
                        }
                    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--numa", type=int, default=4)
    parser.add_argument("--allocation", choices=["mmap", "acl"], default="mmap")
    parser.add_argument(
        "--backing-mib",
        type=int,
        default=2049,
        help="FP8 payload size, plus 1/32 scales",
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 128, 1024])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--launches", type=int, default=32)
    parser.add_argument(
        "--library", default=str(ROOT / "build/native/libdsv41_engram.so")
    )
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())

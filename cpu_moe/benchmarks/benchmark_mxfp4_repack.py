"""Time real-checkpoint expert repack separately from input I/O and inference.

Run old/new libraries in separate processes; duplicate Torch class registration
prevents loading two versions of the extension in one process.
"""

import argparse
import json
import os
import statistics
import struct
import time
from pathlib import Path

import torch
from cpu_moe.tests.test_mxfp4_moe import load_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017"))
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dump-first-expert", type=Path, help="Raw input for the native allocation/packing phase benchmark")
    args = parser.parse_args()
    assert args.experts > 0 and args.repeats > 0 and args.workers > 0
    os.environ["NANOVLLM_TP_THREADS_PER_NODE"] = str(args.workers)
    torch.set_num_threads(1)
    load_library(args.library)
    weight_map = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}

    def read(name):
        path = args.model / weight_map[name]
        if path not in headers:
            with path.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                headers[path] = (length + 8, json.loads(stream.read(length)))
        base, header = headers[path]
        item = header[name]
        assert item["dtype"] in ("I8", "U8", "F8_E8M0")
        lo, hi = item["data_offsets"]
        with path.open("rb") as stream:
            stream.seek(base + lo)
            data = bytearray(stream.read(hi - lo))
        assert len(data) == hi - lo
        return torch.frombuffer(data, dtype=torch.uint8).reshape(item["shape"])

    read_start = time.perf_counter()
    weights = []
    for expert in range(args.experts):
        tensors = []
        for proj in ("w1", "w3", "w2"):
            stem = f"layers.{args.layer}.ffn.experts.{expert}.{proj}"
            tensors.extend((read(stem + ".weight"), read(stem + ".scale")))
        weights.append(tensors)
    read_seconds = time.perf_counter() - read_start
    h, inter = weights[0][0].shape[1] * 2, weights[0][0].shape[0]
    if args.dump_first_expert:
        with args.dump_first_expert.open("wb") as stream:
            stream.write(struct.pack("<II", h, inter))
            for tensor in weights[0]:
                stream.write(tensor.numpy().tobytes())
    # Pool creation and NUMA binding are outside the measured load calls.
    engine = torch.classes.nanovllm.MXFP4MoE(args.experts, h, inter, 4, [0, 1, 2, 3], args.workers, 10., True)
    passes = []
    per_expert = []
    for repeat in range(args.repeats):
        times = []
        for expert, tensors in enumerate(weights):
            start = time.perf_counter()
            engine.load_expert(expert, *tensors)
            times.append(time.perf_counter() - start)
        passes.append(sum(times))
        per_expert.append(times)
        print(f"pass={repeat} experts={args.experts} repack_seconds={passes[-1]:.6f}", flush=True)
    input_bytes = sum(t.numel() * t.element_size() for tensors in weights for t in tensors)
    output_bytes = engine.packed_bytes()
    seconds = statistics.median(passes)
    report = {
        "library": str(args.library.resolve()), "layer": args.layer,
        "experts": args.experts, "hidden": h, "intermediate": inter,
        "numa_nodes": [0, 1, 2, 3], "workers_per_node": args.workers,
        "total_workers": args.workers * 4, "cpu_tp": 4,
        "input_read_seconds": read_seconds, "repack_pass_seconds": passes,
        "per_expert_seconds": per_expert, "median_repack_seconds": seconds,
        "median_expert_ms": seconds * 1000 / args.experts,
        "input_bytes": input_bytes, "packed_bytes": output_bytes,
        "input_plus_packed_GB_per_s": (input_bytes + output_bytes) / seconds / 1e9,
        "timing_includes": "allocation, compressed nibble repack, scale conversion, NUMA publication; reload includes old-buffer release",
        "timing_excludes": "checkpoint input I/O, thread-pool creation, quantization, routing, GEMM, CPU reduction, NPU transfer",
        "bandwidth_note": "logical input plus output bytes; not measured DRAM bandwidth (allocation zero fill and cache effects also exist)",
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

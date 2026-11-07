"""Matched Graph timing and msprof-op entry for full versus visible draft metadata."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ops.page_metadata import DraftPageMetadata
from deepseek_v4_1_kernels.tests.support.page_metadata import fixture, input_values


def graph_time(launch, iterations, rounds):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            launch()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch()
    results = []
    for _ in range(rounds):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            graph.replay()
        end.record()
        end.synchronize()
        results.append(start.elapsed_time(end) * 1000 / iterations)
    return {"median_us": statistics.median(results), "rounds_us": results}


def run(args):
    assert 0 <= args.prefix <= args.context - args.block
    batch, block = args.batch, args.block
    tokens, page_ids, _, requests, prefix, full_slots, outputs, _ = fixture(batch, block, args.context)
    values = input_values(batch, block, args.context, page_ids, 0)
    requests.copy_(torch.arange(1, batch + 1, dtype=torch.int64))
    prefix.fill_(args.prefix)
    full = torch.empty((batch, block), dtype=torch.int64)
    for b in range(batch):
        for k in range(block):
            position = args.prefix + k
            full[b, k] = int(page_ids[b + 1, position // 128]) * 128 + position % 128
    full_slots.copy_(full.flatten())
    mapping = values[3].npu()
    op = DraftPageMetadata(library=args.library)
    columns = torch.arange(0, args.context, 128, device="npu")

    def native():
        op(tokens, mapping, requests, prefix, full_slots, **outputs, block=block)

    def baseline():
        live = requests > 0
        outputs["cu"].copy_(torch.arange(batch + 1, device="npu", dtype=torch.int32) * block)
        outputs["lengths"].copy_((prefix + block).int() * live.int())
        outputs["routed_rows"].copy_((live.int().sum() * block).reshape(1))
        indices = requests[:, None] * tokens.shape[1] + columns[None, :]
        full = tokens.view(-1).index_select(0, indices.flatten()).view(batch, -1)
        pages = (mapping[full.long()] // 128).int()
        outputs["table"].copy_(torch.where(live[:, None], pages, 0))
        valid = (full_slots >= 0) & live.repeat_interleave(block)
        translated = mapping[full_slots.clamp_min(0)]
        outputs["slots"].copy_(torch.where(valid, translated, -1))

    if args.profile:
        # Capture-free isolated launches let msprof-op replay the exact kernel.
        launch = native if args.profile == "native" else baseline
        for _ in range(3):
            launch()
            torch.npu.synchronize()
        return
    result = {"physical_device": args.physical, "batch": batch, "block": block,
              "context": args.context, "prefix": args.prefix,
              "baseline": graph_time(baseline, args.iterations, args.rounds),
              "native": graph_time(native, args.iterations, args.rounds)}
    # Useful bytes exclude cache-line overfetch and the optional routed-row scan.
    first = max(0, args.prefix - 128) // 128
    end = (args.prefix + block + 127) // 128
    result["active_pages_per_request"] = end - first
    result["baseline_page_gather_elements"] = batch * len(columns)
    result["native_page_gather_elements"] = batch * (end - first)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--context", type=int, default=1048832)
    parser.add_argument("--prefix", type=int, default=16384)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile", choices=("native", "baseline"))
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    if args.matrix:
        results = []
        for batch, block, context, prefix in (
            (1, 5, 1048832, 16384), (8, 5, 1048832, 16384),
            (33, 5, 1048832, 16384), (8, 5, 1048832, 1048576),
            (1, 5, 16512, 16384), (8, 5, 16512, 16384),
            (33, 5, 16512, 16384), (8, 129, 16512, 16000),
            (8, 257, 16512, 16000), (8, 257, 1048832, 16384),
        ):
            args.batch, args.block, args.context, args.prefix = batch, block, context, prefix
            results.append(run(args))
        result = {"cases": results}
    else:
        result = run(args)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

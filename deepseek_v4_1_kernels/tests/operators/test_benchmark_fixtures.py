"""Independent fixture validation and stable-address Graph; no performance timing."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path


# These are concrete qualification workloads, not a production JIT variant list.
CASES = (
    ("ced", "vector:ced", dict(rows=6, width=5120, window=128, stage="metadata")),
    ("ced", "vector:ced", dict(rows=129, width=5120, window=128, stage="gather")),
    ("ced", "vector:ced", dict(rows=6, width=5120, window=128, stage="scatter")),
    ("fp8_weight", "vector:fp8_weight", dict(rows=35, width=259)),
    ("dspark_schedule", "vector:dspark_schedule", dict(rows=6, gamma=6, budget=18)),
    ("elementwise", "vector:elementwise", dict(rows=6, width=5120, stage="rms_norm")),
    ("elementwise", "vector:elementwise", dict(rows=129, width=1536, stage="swiglu")),
    ("elementwise", "vector:elementwise", dict(rows=6, width=1536, stage="packed_swiglu", dtype="f16")),
    ("quant_grouped_gemm", "quant_grouped_gemm:create", dict(k=288, n=5120, counts=[6]*6, format="mxfp4")),
    ("attention", "attention:create", dict(heads=16, tokens=6, mode="swa", length=256)),
    ("qli", "qli:create", dict(heads=32, depth=128, topk=512, row_counts=[6], lengths=[512])),
    ("projection", "dense:projection", dict(rows=6, k=512, n=128)),
    ("projection", "dense:projection", dict(rows=6, k=512, n=128, groups=2, grouped=True)),
    ("w8a8", "dense:w8a8", dict(rows=6, k=512, n=256, group_size=256)),
    ("router", "routing:router", dict(rows=6, experts=384)),
    ("router", "routing:router", dict(rows=6, experts=384, grouped=True, pipeline="local")),
    ("router", "routing:router", dict(rows=129, experts=384, grouped=True, pipeline="multi")),
    ("moe_routes", "routing:moe_routes", dict(rows=6, width=5120, stage="gather")),
    ("moe_routes", "routing:moe_routes", dict(rows=6, width=5120, stage="combine")),
    ("engram", "state:engram", dict(rows=6, width=1280, vocab=1024, residency="host")),
    ("engram", "state:engram", dict(rows=6, width=1280, vocab=1024, residency="hbm")),
    ("engram_ops", "state:engram_gate", dict(rows=6, width=5120, branches=4)),
    ("engram_ops", "state:engram_history", dict(counts=[6, 1], history_tokens=3, heads=8, layers=2, stage="hash")),
    ("engram_ops", "state:engram_history", dict(counts=[6, 1], history_tokens=3, heads=8, layers=2, stage="commit")),
    ("position_quant", "state:position_quant", dict(rows=6, heads=32, width=128, stage="rope")),
    ("position_quant", "state:position_quant", dict(rows=6, heads=32, width=128, stage="query")),
    ("position_quant", "state:position_quant", dict(rows=6, heads=1, width=128, stage="key")),
    ("page_metadata", "state:page_metadata", dict(batch=6, block=6, context=1024)),
    ("compressor", "compressor:create", dict(counts=[6, 1], width=512, ratio=2)),
    ("mhc", "mhc:create", dict(rows=6, width=5120, branches=4, stage="combine")),
    ("mhc", "mhc:create", dict(rows=6, width=5120, branches=4, stage="post")),
    ("grouped_gemm_metadata", "metadata:create", dict(counts=[6, 0, 17, 1])),
    ("mxfp4_weight", "weights:create", dict(k=288, n=128, panel_k=288, block_n=128)),
    ("mxfp4_prefill", "prefill:create", dict(hidden=256, intermediate=96)),
    ("mxfp4_prefill", "prefill:routes", dict(tokens=6, topk=6, hidden=5120, intermediate=2304, stage="gather")),
    ("mxfp4_prefill", "prefill:routes", dict(tokens=1, topk=6, hidden=256, intermediate=96, stage="activate")),
    ("mxfp4_prefill", "prefill:routes", dict(tokens=6, topk=6, hidden=5120, intermediate=2304, stage="scatter")),
    ("position_quant", "state:position_cache", dict(rows=6, width=128, stage="gather")),
    ("position_quant", "state:position_cache", dict(rows=6, width=512, stage="scatter_bf16")),
    ("position_quant", "state:position_cache", dict(rows=33, width=128, stage="scatter_index")),
    ("moe_routes", "routing:partition", dict(rows=6, experts=384, first=96, local_experts=96)),
    ("mhc", "mhc:projection_stats", dict(rows=6, width=5120, branches=4, stage="project")),
    ("mhc", "mhc:projection_stats", dict(rows=129, width=5120, branches=4, stage="project")),
    ("mhc", "mhc:projection_stats", dict(rows=6, width=5120, branches=4, stage="stats")),
    ("mhc", "mhc:projection_stats", dict(rows=129, width=5120, branches=4, stage="stats")),
    ("mhc", "mhc:create", dict(rows=6, width=5120, branches=4, stage="collapse")),
    ("mhc", "mhc:create", dict(rows=129, width=5120, branches=4, stage="mean")),
    ("mhc", "mhc:create", dict(rows=6, width=5120, branches=4, stage="post_combine")),
    ("mhc", "mhc:projection_stats", dict(rows=6, width=5120, branches=4, stage="stats_post")),

)


def run(args):
    if (os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
            or os.environ.get("ASCEND_DEVICE_ID") != "0"):
        raise ValueError("bind the physical NPU before importing Torch")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.runtime.native import load_library

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(6241)
    load_library()
    records = []
    cases = CASES
    if getattr(args, "suite_case", None):
        cases = (("suite", "suite:create", json.loads(args.suite_case.read_text())),)
    for component, factory, case in cases:
        if args.components and component not in args.components:
            continue
        module, name = factory.split(":")
        function = getattr(importlib.import_module("deepseek_v4_1_kernels.benchmarks.cases." + module), name)
        detail = case if component != "suite" else f"{len(case['cases'])} resident cases"
        print(f"RUN {component}/{factory}: {detail}", flush=True)
        workload = function(case)
        stream = torch.npu.Stream()
        # Retire fixture transfers before using the private validation stream.
        torch.npu.synchronize()
        for variant in workload.variants:
            pointers = [buffer.data_ptr() for buffer in variant.buffers]
            with torch.npu.stream(stream):
                if variant.restore:
                    variant.restore()
                for stage in variant.stages:
                    stage.invoke()
            stream.synchronize()
            variant.validate()
            with torch.npu.stream(stream):
                if variant.restore:
                    variant.restore()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for stage in variant.stages:
                    stage.invoke()
            stream.synchronize()
            for _ in range(3):
                with torch.npu.stream(stream):
                    if variant.restore:
                        variant.restore()
                    graph.replay()
                stream.synchronize()
                variant.validate()
                assert pointers == [buffer.data_ptr() for buffer in variant.buffers]
            del graph
        records.append(dict(component=component, factory=factory, case=case, status="passed"))
        (args.output / "checks.json").write_text(json.dumps(records, indent=2) + "\n")
        print(f"PASS {component}/{factory}", flush=True)
    if not records:
        raise ValueError("no fixture selected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-case", type=Path, help="validate an explicit composed suite and interleaved Graph")
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", nargs="+")
    run(parser.parse_args())

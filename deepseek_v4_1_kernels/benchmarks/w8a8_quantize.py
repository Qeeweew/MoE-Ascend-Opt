"""Matched old/new AF quantization with aligned buffers and optional cold inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--baseline-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--m", type=int, nargs="+", default=[1, 6, 12, 48, 512, 2048, 4096])
    parser.add_argument("--k", type=int, nargs="+", default=[1280, 2304, 4096, 5120, 8192, 15360])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--calls", type=int, default=64)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--profile", choices=["baseline", "optimized"])
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical) or os.environ.get("ASCEND_DEVICE_ID") != "0":
        raise ValueError("bind the selected physical NPU to logical zero")
    if min(args.m + args.batches + [args.calls, args.samples]) < 1:
        raise ValueError("positive dimensions and repetitions required")
    if args.cold:
        args.calls = 1
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import load_kernel
    from deepseek_v4_1_kernels.ascendflow_ops.w8a8 import quantize_bf16_group, quantize_bf16_batched
    from deepseek_v4_1_kernels.ops.w8a8 import w8a8_quant_rows
    from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(256)
    baselines = json.loads(args.baseline_map.read_text())
    eviction = torch.empty(512*1024**2, dtype=torch.uint8, device="npu:0") if args.cold else None
    records = []
    for batches in args.batches:
        for k in args.k:
            if batches > 1 and k != 4096:
                continue  # Production batched wo_a shape.
            baseline = baselines[f"{batches}:{k}"]
            assert hashlib.sha256(Path(baseline["library"]).read_bytes()).hexdigest() == baseline["sha256"]
            for m in args.m:
                entry = quantize_bf16_batched if batches > 1 else quantize_bf16_group
                rows = w8a8_quant_rows(m)
                kernel = entry.compile(K=k, GROUP_SIZE=256, ROWS=rows,
                                       **({"BATCHES": batches} if batches > 1 else {}))
                old = load_kernel(baseline["library"], baseline["name"], runtime=kernel.runtime)
                shape = (m, batches, k) if batches > 1 else (m, k)
                cpu = torch.randn(shape, dtype=torch.bfloat16)
                x = cpu.npu()
                qshape = (batches, m, k) if batches > 1 else (m, k)
                sshape = (batches, k//256, m) if batches > 1 else (k//256, m)
                qguard = torch.full((m*batches*k+1024,), -77, dtype=torch.int8, device=x.device)
                sguard = torch.full((m*batches*k//256+512,), -77, dtype=torch.float16, device=x.device)
                q, scale = qguard[512:-512].view(qshape), sguard[256:-256].view(sshape)
                calls = {"baseline": old.bind(x, q, scale), "optimized": kernel.bind(x, q, scale)}
                methods = [args.profile] if args.profile else list(calls)
                qr, sr = quantize_group(cpu.reshape(m*batches, k), 256)
                if batches > 1:
                    qr = qr.view(m, batches, k).permute(1, 0, 2).contiguous()
                    sr = sr.view(k//256, m, batches).permute(2, 0, 1).contiguous()
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                graphs = {}
                for name in methods:
                    invoke = calls[name]
                    with torch.npu.stream(stream):
                        invoke()
                    stream.synchronize()
                    torch.testing.assert_close(q.cpu(), qr, atol=0, rtol=0)
                    torch.testing.assert_close(scale.cpu(), sr, atol=0, rtol=0)
                    if args.profile:
                        with torch.npu.stream(stream):
                            invoke()
                        stream.synchronize()
                        continue
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        for _ in range(args.calls):
                            invoke()
                    graphs[name] = graph
                    for _ in range(4):
                        with torch.npu.stream(stream):
                            graph.replay()
                    stream.synchronize()
                times = {name: [] for name in methods}
                if not args.profile:
                    for sample in range(args.samples):
                        for name in methods[::-1] if sample % 2 else methods:
                            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                            with torch.npu.stream(stream):
                                if eviction is not None:
                                    eviction.zero_()
                                start.record()
                                graphs[name].replay()
                                end.record()
                            end.synchronize()
                            times[name].append(start.elapsed_time(end)*1000/args.calls)
                assert bool((qguard[:512] == -77).all() & (qguard[-512:] == -77).all())
                assert bool((sguard[:256] == -77).all() & (sguard[-256:] == -77).all())
                record = dict(m=m, k=k, batches=batches, rows=rows,
                    baseline_library=baseline["library"], optimized_library=str(kernel.library._name),
                    minimum_bytes=m*batches*(3*k+k//128),
                    useful_arithmetic_ops=m*batches*(k//256)*(4*256+1),
                    baseline_padded_rows=((m+31)//32)*32,
                    optimized_padded_rows=((m+rows-1)//rows)*rows,
                    exact=True, canary=True,
                    methods={name: dict(median_us=statistics.median(values), samples_us=values)
                             for name, values in times.items() if values})
                if not args.profile:
                    record["latency_change_pct"] = (record["methods"]["optimized"]["median_us"] /
                        record["methods"]["baseline"]["median_us"]-1)*100
                records.append(record)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(status="running", physical=args.physical,
                    cache="512 MiB eviction then one-call Graph" if args.cold else "resident input, multi-node Graph",
                    calls=args.calls, samples=args.samples,
                    workload="BF16 to saturated INT8 and raw FP16 scales; GEMM/transfers/eviction excluded",
                    results=records), indent=2)+"\n")
                print({k:v for k,v in record.items() if k not in ("methods", "baseline_library", "optimized_library")}, flush=True)
    report = json.loads(args.output.read_text())
    report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()

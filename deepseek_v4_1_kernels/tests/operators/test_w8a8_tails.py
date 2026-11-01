"""JIT W8A8: incomplete K panels, row tails, batches, and Graph updates."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical):
        raise ValueError("bind exactly the physical NPU before launching Python")
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    if f"No running processes found in NPU {args.physical}" not in health:
        raise RuntimeError("selected physical NPU is busy")

    import torch
    import torch_npu
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group, fold_weight_scales_
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    torch.set_num_threads(4)
    torch.manual_seed(1031)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    # Both layouts, group sizes, row/column tile boundaries.
    for g in (128, 256):
        for m in (1, 6, 33, 65, 127, 128, 129, 257, 2049):
            cases.append(
                (
                    m,
                    1,
                    256,
                    5 * g,
                    g,
                    "NZ" if m % 2 else "linear",
                )
            )
    for m in (128, 129, 257):
        for groups in (1, 3, 9):
            cases.append((m, 1, 128, groups * 256, 256, "NZ"))
    batched_start = len(cases)
    for batches in (1, 3, 8, 21):
        for m in (6, 128, 129):
            cases.append((m, batches, 256, 1280, 256, "linear"))
    cases += [
        (128, 3, 128, 1280, 256, "NZ"),
        (2048, 8, 256, 1280, 256, "linear"),
    ]
    batched_end = len(cases)
    cases += [
        (32769, 1, 128, 256, 256, "NZ"),
        (4096, 1, 4096, 1280, 256, "NZ"),
        (4096, 1, 4096, 2304, 256, "linear"),
    ]
    records = []
    with TorchRuntime() as runtime:
        for index, (m, b, n, k, g, layout) in enumerate(cases):
            batched = batched_start <= index < batched_end
            shape = (m, b, k) if batched else (m, k)
            ac = torch.randn(shape, dtype=torch.bfloat16)
            wc = torch.randint(-128, 128, (b * n, k), dtype=torch.int8)
            swc = (torch.rand((k // g, b * n)) * 0.002 + 0.0001).half()
            fold_weight_scales_(swc, g)
            x, w, sw = ac.npu(), wc.npu(), swc.npu()
            if layout == "NZ":
                w = torch_npu.npu_format_cast(w, 29)
            guard = torch.full(
                (m * b * n + 64,), -77, dtype=torch.bfloat16, device=x.device
            )
            output = guard[32:-32].view((m, b, n) if batched else (m, n))
            op = W8A8Group(
                runtime=runtime,
                group_size=g,
                weight_layout=layout,
            )
            bound = op.bind(x, w, sw, out=output)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                bound()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                bound()
            rows = torch.linspace(0, m - 1, min(m, 9)).long().unique()
            columns = torch.linspace(0, n - 1, min(n, 19)).long().unique()
            for changed in (False, True):
                if changed:
                    ac.neg_()
                    wc.neg_()  # -128 remains -128 under signed-INT8 negation.
                    swc.mul_(1.125)
                    with torch.npu.stream(stream):
                        x.copy_(ac)
                        if layout == "NZ":
                            w.copy_(torch_npu.npu_format_cast(wc.npu(), 29))
                        else:
                            w.copy_(wc)
                        sw.copy_(swc)
                with torch.npu.stream(stream):
                    graph.replay()
                stream.synchronize()
                sample = ac[rows].reshape(len(rows) * b, k)
                qr, sr = quantize_group(sample, g)
                qr = qr.view(len(rows), b, k).permute(1, 0, 2).contiguous()
                sr = sr.view(k // g, len(rows), b).permute(2, 0, 1).contiguous()
                q = (
                    bound.quantized_input
                    if batched
                    else bound.quantized_input.unsqueeze(0)
                )
                scales = (
                    bound.input_scales if batched else bound.input_scales.unsqueeze(0)
                )
                torch.testing.assert_close(q[:, rows.npu()].cpu(), qr, rtol=0, atol=0)
                torch.testing.assert_close(
                    scales[:, :, rows.npu()].cpu(), sr, rtol=0, atol=0
                )
                actual = output if batched else output.unsqueeze(1)
                for batch in range(b):
                    ref = grouped_reference(
                        qr[batch],
                        wc[batch * n + columns],
                        sr[batch],
                        swc[:, batch * n + columns],
                        group_size=g,
                        fix_partial=True,
                        fp16_coefficient=True,
                    )
                    got = actual[rows.npu(), batch][:, columns.npu()].cpu()
                    torch.testing.assert_close(
                        got.float(),
                        ref.float(),
                        rtol=0.008,
                        atol=max(1e-20, ref.float().abs().max().item() * 1e-6),
                    )
                assert torch.equal(guard[:32], torch.full_like(guard[:32], -77))
                assert torch.equal(guard[-32:], torch.full_like(guard[-32:], -77))
            record = dict(
                M=m,
                B=b,
                N=n,
                K=k,
                group_size=g,
                layout=layout,
                batched=batched,
                independent_reference=True,
                canaries=True,
                changed_inputs_weights_scales_graph=True,
                nondefault_stream=True,
            )
            records.append(record)
            args.output.write_text(json.dumps(records, indent=2) + "\n")
            print(record, flush=True)
            del graph, bound, output, guard, x, w, sw, op
        # Exact fixtures distinguish FP32 cross-group accumulation from FP16,
        # and exercise (-128)*(-128) without overflowing the FP16 FIX bridge.
        for g in (128, 256):
            for kind in (
                "fp32_accumulation",
                "int8_minimum",
                "small_scale_product",
                "large_activation_scale",
            ):
                m, n = 128, 128
                k = 8192 if kind == "fp32_accumulation" else g
                x = torch.zeros((m, k), dtype=torch.bfloat16, device="npu")
                qc = torch.zeros((m, k), dtype=torch.int8)
                wc = torch.zeros((n, k), dtype=torch.int8)
                if kind == "fp32_accumulation":
                    qc[:, :g] = 64 if g == 128 else 32
                    qc[:, g::g] = 1
                    wc[:, :g] = 8
                    wc[:, g::g] = 8 if g == 128 else 16
                    expected = 1032 if g == 128 else 516
                else:
                    qc.fill_(-128 if kind == "int8_minimum" else 1)
                    wc.fill_(-128 if kind == "int8_minimum" else 1)
                    expected = {
                        "int8_minimum": 32768,
                        "small_scale_product": 2**-23,
                        "large_activation_scale": g * 2,
                    }[kind]
                w = torch_npu.npu_format_cast(wc.npu(), 29)
                sw = torch.full((k // g, n), g // 2, dtype=torch.float16, device="npu")
                guard = torch.full(
                    (m * n + 64,), -77, dtype=torch.bfloat16, device="npu"
                )
                output = guard[32:-32].view(m, n)
                op = W8A8Group(
                    runtime=runtime,
                    group_size=g,
                    weight_layout="NZ",
                )
                bound = op.bind(x, w, sw, out=output)
                bound.quantized_input.copy_(qc)
                bound.input_scales.fill_(
                    {
                        "small_scale_product": 2**-12,
                        "large_activation_scale": 2048,
                    }.get(kind, 2 / g)
                )
                sw.fill_(
                    {
                        "small_scale_product": 2**-12,
                        "large_activation_scale": (g // 2) * 2**-10,
                    }.get(kind, g // 2)
                )
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    bound.gemm()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    bound.gemm()
                for changed in (False, True):
                    with torch.npu.stream(stream):
                        if changed:
                            if kind != "int8_minimum":
                                bound.quantized_input.neg_()
                                expected = -expected
                            else:
                                w.fill_(64)
                                expected = -16384
                        graph.replay()
                    stream.synchronize()
                    assert torch.all(output == expected).item(), (g, kind, expected)
                    assert torch.equal(guard[:32], torch.full_like(guard[:32], -77))
                    assert torch.equal(guard[-32:], torch.full_like(guard[-32:], -77))
                record = dict(
                    case=kind,
                    M=m,
                    N=n,
                    K=k,
                    group_size=g,
                    exact=True,
                    nondefault_stream=True,
                    changed_graph=True,
                    canaries=True,
                )
                records.append(record)
                args.output.write_text(json.dumps(records, indent=2) + "\n")
                print(record, flush=True)
                del graph, bound, output, guard, x, w, sw, op
    print(f"PASSED {len(records)} W8A8 cases", flush=True)


if __name__ == "__main__":
    main()

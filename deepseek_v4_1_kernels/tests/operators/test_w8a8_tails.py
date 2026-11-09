"""Ascend C W8A8: incomplete K panels, row tails, batches, and Graph updates."""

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
    # N128/G128 permits eight packed groups. Cover a complete P8 panel and
    # a three-group tail, including short-row padding and another row tile.
    cases += [(6, 1, 128, 11 * 128, 128, "linear"), (33, 1, 128, 11 * 128, 128, "NZ")]
    batched_start = len(cases)
    for batches in (1, 3, 8, 21):
        for m in (6, 128, 129):
            cases.append((m, batches, 256, 1280, 256, "linear"))
    cases += [
        (128, 3, 128, 1280, 256, "NZ"),
        (2048, 8, 256, 1280, 256, "linear"),
        # A one-group panel uses the split dataflow's fixed two-group UB
        # capacity. Its GM bridge still has the requested one-group stride.
        (6, 3, 256, 768, 256, "linear"),
        (33, 3, 256, 768, 256, "NZ"),
        # Multiple-wave split PACK1 with the same fixed two-group UB arena;
        # the one-wave B3 cases above exercise ordinary PACK1 selection.
        (6, 21, 256, 768, 256, "linear"),
        (33, 9, 256, 768, 256, "NZ"),
    ]
    # Macro dataflow is shared by G128/G256 and ordinary/batched matrices.
    # These dimensions provide an occupied wave while retaining runtime K tails.
    cases += [
        (256, 4, 1024, 1280, 256, "linear"),
        (256, 8, 1024, 2304, 256, "NZ"),
        (256, 8, 1024, 1280, 128, "linear"),
        # Two equally busy worker waves, with runtime batched routing.
        (6, 8, 1024, 4096, 256, "linear"),
        # Force small row tiles across multiple rows, both with batch
        # ownership and with more batches than physical Cube workers.
        (33, 8, 1024, 1280, 256, "linear"),
        (33, 21, 256, 1280, 256, "linear"),
    ]
    batched_end = len(cases)
    cases += [
        (6, 1, 8192, 8192, 256, "NZ"),
        (32769, 1, 128, 256, 256, "NZ"),
        (4096, 1, 4096, 1280, 256, "NZ"),
        (4096, 1, 4096, 2304, 256, "linear"),
        (256, 1, 5120, 1280, 128, "NZ"),
        (256, 1, 5120, 2304, 128, "linear"),
    ]
    records = []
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
            group_size=g,
            weight_layout=layout,
        )
        bound = op.bind(x, w, sw, out=output)
        if g == 256 and b in (3, 9, 21) and n == 256 and k == 768:
            from deepseek_v4_1_kernels.runtime.native import load_library

            native = load_library()
            cores = torch.npu.get_device_properties(0).cube_core_num
            split_workspace = torch.empty(
                cores * 2 * 16 * 256, dtype=torch.float16, device="npu"
            )

            def split_one_group():
                native.w8a8(
                    bound.quantized_input,
                    w,
                    bound.input_scales,
                    sw,
                    output,
                    split_workspace,
                    g,
                    16,
                    256,
                    1,
                    False,
                )

            native.prepare_w8a8(
                bound.quantized_input,
                w,
                bound.input_scales,
                sw,
                output,
                split_workspace,
                g,
                16,
                256,
                1,
                False,
            )
            bound.gemm = split_one_group
        if g == 256 and m == 33 and b in (8, 21):
            from deepseek_v4_1_kernels.runtime.native import load_library

            native = load_library()
            cores = torch.npu.get_device_properties(0).cube_core_num
            split_workspace = torch.empty(
                cores * 2 * 2 * 16 * 256, dtype=torch.float16, device="npu"
            )

            def split_gemm():
                native.w8a8(
                    bound.quantized_input,
                    w,
                    bound.input_scales,
                    sw,
                    output,
                    split_workspace,
                    g,
                    16,
                    256,
                    2,
                    False,
                )

            native.prepare_w8a8(
                bound.quantized_input,
                w,
                bound.input_scales,
                sw,
                output,
                split_workspace,
                g,
                16,
                256,
                2,
                False,
            )
            bound.gemm = split_gemm
        # G128 macro remains a qualified native contract; the default
        # selector retains its faster packed blocked implementation.
        if g == 128 and m == 256 and (b > 1 or layout == "NZ"):
            from deepseek_v4_1_kernels.runtime.native import load_library

            native = load_library()
            cores = torch.npu.get_device_properties(0).cube_core_num
            macro_workspace = torch.empty(
                cores * 4 * 4 * 128 * 128, dtype=torch.float16, device="npu"
            )

            def macro_gemm():
                native.w8a8(
                    bound.quantized_input,
                    w,
                    bound.input_scales,
                    sw,
                    output,
                    macro_workspace,
                    g,
                    128,
                    128,
                    1,
                    True,
                )

            native.prepare_w8a8(
                bound.quantized_input,
                w,
                bound.input_scales,
                sw,
                output,
                macro_workspace,
                g,
                128,
                128,
                1,
                True,
            )
            bound.gemm = macro_gemm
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
    # A runtime tile can exceed the rounded valid rows. DataCopyPad's
    # right padding is bounded to one 32-byte block, so M6/BM32..64 must
    # use the per-group scale import rather than padding to BM in one DMA.
    from deepseek_v4_1_kernels.runtime.native import load_library

    native = load_library()
    m, n, k, g = 6, 256, 1280, 256
    ac = torch.randn((m, k), dtype=torch.bfloat16)
    wc = torch.randint(-128, 128, (n, k), dtype=torch.int8)
    swc = torch.full((k // g, n), 0.001, dtype=torch.float16)
    qr, sr = quantize_group(ac, g)
    q, scales, w, sw = qr.npu(), sr.npu(), wc.npu(), swc.npu()
    ref = grouped_reference(
        qr, wc, sr, swc, group_size=g, fix_partial=True, fp16_coefficient=True
    )
    cores = torch.npu.get_device_properties(0).cube_core_num
    for bm in (32, 48, 64):
        guard = torch.full((m * n + 64,), -77, dtype=torch.bfloat16, device="npu")
        output = guard[32:-32].view(m, n)
        workspace = torch.empty(
            cores * 2 * bm * 256, dtype=torch.float16, device="npu"
        )

        def run():
            native.w8a8(q, w, scales, sw, output, workspace, g, bm, 256, 1, False)

        native.prepare_w8a8(
            q, w, scales, sw, output, workspace, g, bm, 256, 1, False
        )
        run()
        torch.npu.synchronize()
        torch.testing.assert_close(
            output.cpu().float(), ref.float(), rtol=0.008, atol=1e-5
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        for sign in (-1, 1):
            q.copy_(qr * sign)
            output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            changed = grouped_reference(
                qr * sign,
                wc,
                sr,
                swc,
                group_size=g,
                fix_partial=True,
                fp16_coefficient=True,
            )
            torch.testing.assert_close(
                output.cpu().float(), changed.float(), rtol=0.008, atol=1e-5
            )
            assert (guard[:32] == -77).all() and (guard[-32:] == -77).all()
        record = dict(
            case="padded_custom_tile",
            M=m,
            BM=bm,
            N=n,
            K=k,
            independent_reference=True,
            changed_graph=True,
            canaries=True,
        )
        records.append(record)
        print(record, flush=True)
    # The shared device layout must also reject L1-valid but UB-invalid
    # public tilings before any device launch.
    workspace = torch.empty(
        cores * 2 * 6 * 64 * 256, dtype=torch.float16, device="npu"
    )
    scale128 = torch.ones((k // 128, m), dtype=torch.float16, device="npu")
    weight_scale128 = torch.ones((k // 128, n), dtype=torch.float16, device="npu")
    try:
        native.prepare_w8a8(
            q,
            w,
            scale128,
            weight_scale128,
            output,
            workspace,
            128,
            64,
            256,
            6,
            False,
        )
    except ValueError as error:
        assert "UB bytes" in str(error)
    else:
        raise AssertionError("oversized runtime tiling was accepted")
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
    # The G256 P4 double-A/double-B entry reaches the end of physical L1.
    # Interleave it with G128 on one explicit stream to check register/flag
    # initialization, the full local arena, and changed Graph inputs together.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    interleaved = []
    m, n, k = 128, 128, 2304
    with torch.npu.stream(stream):
        poison_a = torch.full((256, 256), 3.5, dtype=torch.bfloat16, device="npu")
        poison_b = torch.full_like(poison_a, -0.75)
        poison_out = torch.empty_like(poison_a)
        torch.mm(poison_a, poison_b, out=poison_out)
    stream.synchronize()
    poison_graph = torch.npu.NPUGraph()
    with torch.npu.graph(poison_graph, stream=stream):
        torch.mm(poison_a, poison_b, out=poison_out)
    for g in (128, 256):
        ac = torch.randn((m, k), dtype=torch.bfloat16)
        wc = torch.randint(-128, 128, (n, k), dtype=torch.int8)
        swc = (torch.rand((k // g, n)) * 0.002 + 0.0001).half()
        fold_weight_scales_(swc, g)
        with torch.npu.stream(stream):
            x, w, sw = ac.npu(), torch_npu.npu_format_cast(wc.npu(), 29), swc.npu()
            guard = torch.full((m * n + 64,), -77, dtype=torch.bfloat16, device="npu")
            output = guard[32:-32].view(m, n)
            bound = W8A8Group(group_size=g, weight_layout="NZ").bind(
                x, w, sw, out=output
            )
            bound()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            bound()
        interleaved.append((g, ac, wc, swc, x, sw, guard, output, bound, graph))
    for round_index in range(4):
        for g, ac, wc, swc, x, sw, guard, output, bound, graph in (
            interleaved if round_index % 2 == 0 else reversed(interleaved)
        ):
            sign, factor = (-1 if round_index % 2 else 1), 1 + round_index / 8
            with torch.npu.stream(stream):
                poison_graph.replay()
                x.copy_(ac * sign)
                sw.copy_(swc * factor)
                output.fill_(float("nan"))
                graph.replay()
            stream.synchronize()
            qr, sr = quantize_group(ac * sign, g)
            ref = grouped_reference(
                qr,
                wc,
                sr,
                (swc * factor).half(),
                group_size=g,
                fix_partial=True,
                fp16_coefficient=True,
            )
            torch.testing.assert_close(bound.quantized_input.cpu(), qr, rtol=0, atol=0)
            torch.testing.assert_close(bound.input_scales.cpu(), sr, rtol=0, atol=0)
            torch.testing.assert_close(
                output.cpu().float(), ref.float(), rtol=0.008, atol=1e-5
            )
            assert (guard[:32] == -77).all() and (guard[-32:] == -77).all()
            assert (poison_out == -672).all()
    for g, *_ in interleaved:
        record = dict(
            case="interleaved_format_graph",
            M=m,
            N=n,
            K=k,
            group_size=g,
            complete_reference=True,
            changed_graph_rounds=4,
            canaries=True,
            physical_l1_boundary=g == 256,
            torch_mm_interleaved=True,
            nondefault_stream=True,
        )
        records.append(record)
        print(record, flush=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"PASSED {len(records)} W8A8 cases", flush=True)


if __name__ == "__main__":
    main()

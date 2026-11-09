"""Ascend C W8A8 quantization: complete outputs, signed saturation and changing Graph inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def qualify_prepared(torch, records):
    import torch_npu
    from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group, fold_weight_scales_
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    torch.npu.config.allow_internal_format = True
    for m, batches in (
        (1, 1),
        (6, 1),
        (16, 1),
        (17, 1),
        (48, 1),
        (128, 1),
        (6, 8),
        (48, 8),
    ):
        k, n = (4096 if batches > 1 else 1280), 256
        shape = (m, batches, k) if batches > 1 else (m, k)
        cpu = torch.randn(shape, dtype=torch.bfloat16)
        # Include a group that really emits -128, then change its sign at replay.
        cpu.reshape(-1, 256)[0].fill_(1.1265277862548828e-5)
        cpu.reshape(-1, 256)[0, ::2].neg_()
        wc = torch.randint(-128, 128, (batches * n, k), dtype=torch.int8)
        swc = (torch.rand(k // 256, batches * n) * 0.001 + 0.0001).half()
        fold_weight_scales_(swc, 256)
        x, w, sw = cpu.npu(), torch_npu.npu_format_cast(wc.npu(), 29), swc.npu()
        bound = W8A8Group(group_size=256, weight_layout="NZ").bind(x, w, sw)
        pointers = [
            t.data_ptr()
            for t in (bound.quantized_input, bound.input_scales, bound.output)
        ]
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def check():
            qr, sr = quantize_group(cpu.reshape(m * batches, k), 256)
            if batches > 1:
                qr = qr.view(m, batches, k).permute(1, 0, 2).contiguous()
                sr = sr.view(k // 256, m, batches).permute(2, 0, 1).contiguous()
            torch.testing.assert_close(bound.quantized_input.cpu(), qr, atol=0, rtol=0)
            torch.testing.assert_close(bound.input_scales.cpu(), sr, atol=0, rtol=0)
            result = bound.output.cpu()
            cols = torch.tensor([0, 1, 127, 255])
            for batch in range(batches):
                indices = batch * n + cols
                expected = grouped_reference(
                    qr[batch] if batches > 1 else qr,
                    wc[indices],
                    sr[batch] if batches > 1 else sr,
                    swc[:, indices],
                    group_size=256,
                    fix_partial=True,
                    fp16_coefficient=True,
                )
                actual = result[:, batch] if batches > 1 else result
                torch.testing.assert_close(
                    actual[:, cols].float(), expected.float(), atol=0.005, rtol=0.01
                )
            assert pointers == [
                t.data_ptr()
                for t in (bound.quantized_input, bound.input_scales, bound.output)
            ]

        with torch.npu.stream(stream):
            bound()
        stream.synchronize()
        check()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            bound()
        cpu.neg_()
        swc.mul_(1.125)
        with torch.npu.stream(stream):
            x.neg_()
            sw.mul_(1.125)
            graph.replay()
        stream.synchronize()
        check()
        records.append(
            dict(
                kind="prepared",
                m=m,
                batches=batches,
                k=k,
                signed_saturation=True,
                exact_quantization=True,
                changed_graph=True,
            )
        )
        print(records[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--prepared-only", action="store_true")
    parser.add_argument("--boundaries-only", action="store_true",
                        help="run directed saturation/scale/tie witnesses without the geometry sweep")
    args = parser.parse_args()
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError("bind the selected physical NPU to logical zero")
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.w8a8 import quantize_bf16_group, w8a8_quant_rows
    from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(257)
    if args.prepared_only:
        records = []
        qualify_prepared(torch, records)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                dict(status="passed", physical=args.physical, records=records), indent=2
            )
            + "\n"
        )
        return
    rows = [1, 6, 9, 16, 17, 48, 65, 512] + ([2048, 4096, 8192] if args.full else [])
    cases = [
        (m, k, 1, 256, "random")
        for k in (1280, 2304, 4096, 5120, 8192, 15360)
        for m in rows
    ]
    cases += [(m, 4096, 8, 256, "random") for m in rows]
    cases += [
        (m, k, b, 256, "random")
        for b in (3, 41, 65)
        for m in (17, 65)
        for k in (256, 1280)
    ]
    cases += [
        (m, 5 * g, 1, g, kind)
        for g in (128, 256)
        for m in (1, 9, 65)
        for kind in ("edge", "ties")
    ]
    if args.boundaries_only:
        cases = [case for case in cases if case[-1] in ("edge", "ties")]
    records = []
    for m, k, batches, group_size, kind in cases:
        shape = (m, batches, k) if batches > 1 else (m, k)
        cpu = torch.randn(shape, dtype=torch.bfloat16)
        if kind == "edge":
            units = torch.tensor(
                [
                    0.49,
                    0.75,
                    1.0,
                    1.1,
                    1.25,
                    1.49,
                    1.501,
                    1.75,
                    2.0,
                    2.49,
                    2.51,
                    7.49,
                    127.49,
                    1024.0,
                    8192.0,
                ]
            )
            maxima = units[torch.arange(m * (k // group_size)) % len(units)].reshape(
                m, k // group_size, 1
            ) * (127 * 2.0**-24)
            cpu = maxima.expand(m, k // group_size, group_size).clone().reshape(m, k)
            cpu[:, ::2].neg_()
            cpu = cpu.bfloat16()
        elif kind == "ties":
            values = torch.tensor(
                [
                    127.0,
                    -127.0,
                    0.5,
                    -0.5,
                    1.5,
                    -1.5,
                    2.5,
                    -2.5,
                    3.5,
                    -3.5,
                    126.5,
                    -126.5,
                ]
            )
            cpu = values[torch.arange(m * k) % len(values)].reshape(m, k).bfloat16()
        x = cpu.npu()
        qshape = (batches, m, k) if batches > 1 else (m, k)
        sshape = (batches, k // group_size, m) if batches > 1 else (k // group_size, m)
        qguard = torch.full(
            (m * batches * k + 1024,), -77, dtype=torch.int8, device=x.device
        )
        sguard = torch.full(
            (m * batches * k // group_size + 512,),
            -77,
            dtype=torch.float16,
            device=x.device,
        )
        q, scale = qguard[512:-512].view(qshape), sguard[256:-256].view(sshape)

        def invoke():
            quantize_bf16_group(x, q, scale, GROUP_SIZE=group_size)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        pointers = (x.data_ptr(), q.data_ptr(), scale.data_ptr())

        def check(source):
            qr, sr = quantize_group(source.reshape(m * batches, k), group_size)
            if batches > 1:
                qr = qr.view(m, batches, k).permute(1, 0, 2).contiguous()
                sr = sr.view(k // group_size, m, batches).permute(2, 0, 1).contiguous()
            torch.testing.assert_close(q.cpu(), qr, atol=0, rtol=0)
            torch.testing.assert_close(scale.cpu(), sr, atol=0, rtol=0)
            assert bool((qguard[:512] == -77).all() & (qguard[-512:] == -77).all())
            assert bool((sguard[:256] == -77).all() & (sguard[-256:] == -77).all())
            assert pointers == (x.data_ptr(), q.data_ptr(), scale.data_ptr())

        with torch.npu.stream(stream):
            invoke()
        stream.synchronize()
        check(cpu)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            invoke()
        for sign in (-1, 1):
            with torch.npu.stream(stream):
                x.copy_(cpu * sign)
                graph.replay()
            stream.synchronize()
            check(cpu * sign)
        repeated = m == 6 and batches == 8 and k == 4096
        if repeated:
            # Slot0 scale corruption previously appeared only when later
            # generations and subsequent launches overlapped. Keep every
            # q/scale element checked, with different valid data each round.
            for sign in (-1, 1):
                with torch.npu.stream(stream):
                    x.copy_(cpu * sign)
                    for _ in range(4):
                        invoke()
                stream.synchronize()
                check(cpu * sign)
            repeated_graph = torch.npu.NPUGraph()
            with torch.npu.graph(repeated_graph, stream=stream):
                for _ in range(20):
                    invoke()
            for round_index in range(32):
                sign = -1 if round_index % 2 else 1
                with torch.npu.stream(stream):
                    x.copy_(cpu * sign)
                    q.fill_(-77)
                    scale.fill_(-77)
                    repeated_graph.replay()
                stream.synchronize()
                check(cpu * sign)
        records.append(
            dict(
                m=m,
                k=k,
                batches=batches,
                group_size=group_size,
                kind=kind,
                rows=w8a8_quant_rows(m, group_size),
                exact=True,
                graph_updates=2,
                canary=True,
                back_to_back_calls=4 if repeated else 0,
                graph_calls_per_replay=20 if repeated else 1,
                stress_rounds=32 if repeated else 0,
            )
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                dict(status="running", physical=args.physical, records=records),
                indent=2,
            )
            + "\n"
        )
        print(records[-1], flush=True)
    # Prepared/GEMM qualification has a separate entry so a running quant-only
    # matrix does not unexpectedly add compilation or device work.
    args.output.write_text(
        json.dumps(
            dict(status="passed", physical=args.physical, records=records), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Independent W8A8 numerical, FP32 accumulation, canary and Graph qualification."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch
import torch_npu


def qualify_batched(args):
    from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group
    from deepseek_v4_1_kernels.tests.references.w8a8 import grouped_reference, quantize_group

    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(4)
    torch.manual_seed(256)
    m, b, n, k = args.m, args.batches, args.n, args.k
    ac = torch.randn(m, b, k, dtype=torch.bfloat16)
    wc = torch.randint(-127, 128, (b * n, k), dtype=torch.int8)
    swc = (torch.rand(k // 256, b * n) * .001 + .0001).half()
    x, w, sw = ac.npu(), wc.npu(), swc.npu()
    if args.layout == "NZ":
        w = torch_npu.npu_format_cast(w, 29)
    backing = torch.full((m * b * n + 32,), -77, dtype=torch.bfloat16, device=x.device)
    out = backing[:m * b * n].view(m, b, n)
    op = W8A8Group(group_size=256, weight_layout=args.layout, activation_scale_multiplier=128)
    call = op.bind(x, w, sw, out=out)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        call()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        call()
    for changed in (False, True):
        if changed:
            ac.neg_()
            swc.mul_(1.125)
            x.copy_(ac)
            sw.copy_(swc)
            torch.npu.synchronize()
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        qref, sref = quantize_group(ac.reshape(m * b, k), 256, scale_multiplier=128)
        qref = qref.view(m, b, k).permute(1, 0, 2).contiguous()
        sref = sref.view(k // 256, m, b).permute(2, 0, 1).contiguous()
        torch.testing.assert_close(call.quantized_input.cpu(), qref, rtol=0, atol=0)
        torch.testing.assert_close(call.input_scales.cpu(), sref, rtol=0, atol=0)
        for batch in range(b):
            expected = grouped_reference(
                qref[batch], wc[batch * n:(batch + 1) * n], sref[batch],
                swc[:, batch * n:(batch + 1) * n], fix_partial=True,
                fp16_coefficient=True, group_size=256, activation_scale_multiplier=128,
            )
            torch.testing.assert_close(out[:, batch].cpu().float(), expected.float(),
                                       rtol=.01, atol=.005)
        assert torch.equal(backing[-32:], torch.full_like(backing[-32:], -77))
    result = dict(status="passed", shape=[m, b, n, k], layout=args.layout,
                  quantization=True, independent_reference=True, changed_graph=True, canary=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path)
    p.add_argument("--batches", type=int, help="qualify the JIT batched G256 entry")
    p.add_argument("--m", type=int, default=6)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--k", type=int, default=4096)
    p.add_argument("--layout", choices=("linear", "NZ"), default="linear")
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/w8a8/qualification.json"))
    a = p.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(a.physical):
        raise ValueError("bind exactly the physical NPU before launching Python")
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    if (
        health.count("OK") < 8
        or f"No running processes found in NPU {a.physical}" not in health
    ):
        raise RuntimeError("all cards must be healthy and target card idle")
    if a.batches is not None:
        qualify_batched(a)
        return
    if a.directory is None:
        p.error("--directory is required for offline ordinary GEMM qualification")
    from ascendflow import TorchRuntime, load_kernel
    from deepseek_v4_1_kernels.ops.w8a8 import PreparedW8A8
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(4)
    torch.manual_seed(128)
    runtime = TorchRuntime(device=0)
    mm = load_kernel(a.directory / "gemm/w8a8_group.so", "w8a8_group", runtime=runtime)
    specs = {x["name"]: x for x in mm.metadata["tensors"]}
    _, k = specs["A"]["shape"]
    m = json.loads((a.directory / "identity.json").read_text())["m"]
    n = specs["W"]["shape"][0]
    group_size = k // specs["AS"]["shape"][0]
    layout = specs["W"]["layout"]
    parameters = json.loads((a.directory / "identity.json").read_text())["parameters"]
    scale_multiplier = parameters["ACTIVATION_SCALE_MULTIPLIER"]
    quantize = load_kernel(
        a.directory / "quantize/quantize_bf16_group.so",
        "quantize_bf16_group",
        runtime=runtime,
    )
    wc = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    w = wc.npu()
    if layout == "NZ":
        w = torch_npu.npu_format_cast(w, 29)
        assert torch_npu.get_npu_format(w) == 29
    sw = torch.empty((k // group_size, n), dtype=torch.float16, device="npu:0")
    activation = torch.empty((m, k), dtype=torch.bfloat16, device="npu:0")
    backing = torch.full((m * n + 32,), -77.0, dtype=torch.bfloat16, device="npu:0")
    out = backing[: m * n].view(m, n)
    q = torch.empty((m, k), dtype=torch.int8, device=activation.device)
    scale = torch.empty(
        (k // group_size, m), dtype=torch.float16, device=activation.device
    )
    bound = PreparedW8A8(
        activation,
        q,
        scale,
        out,
        quantize.bind(activation, q, scale),
        mm.bind(q, w, scale, sw, out),
    )
    rows = torch.linspace(0, m - 1, min(m, 8)).long().unique()
    cols = torch.linspace(0, n - 1, min(n, 17)).long().unique()
    records = []
    stream = torch.npu.Stream()
    for case in (
        "normal",
        "zeros",
        "tiny",
        "minimum_weight_scale",
        "unit_weight_scale",
    ):
        ac = torch.randn(m, k, dtype=torch.bfloat16)
        swc = (torch.rand(k // group_size, n) * 0.001 + 0.0001).half()
        if case == "zeros":
            ac.zero_()
        if case == "tiny":
            ac.mul_(1e-7)
        if case == "minimum_weight_scale":
            swc.fill_(2**-24)
        if case == "unit_weight_scale":
            swc.fill_(1.0)
        with torch.npu.stream(stream):
            activation.copy_(ac)
            sw.copy_(swc)
            bound()
        stream.synchronize()
        qr, sr = quantize_group(ac[rows], group_size, scale_multiplier=scale_multiplier)
        torch.testing.assert_close(
            bound.quantized_input[rows.npu()].cpu(), qr, rtol=0, atol=0
        )
        torch.testing.assert_close(
            bound.input_scales[:, rows.npu()].cpu(), sr, rtol=0, atol=0
        )
        ref = grouped_reference(
            qr,
            wc[cols],
            sr,
            swc[:, cols],
            fix_partial=True,
            fp16_coefficient=True,
            group_size=group_size,
            activation_scale_multiplier=scale_multiplier,
        )
        actual = out[rows.npu()][:, cols.npu()].cpu()
        torch.testing.assert_close(
            actual.float(),
            ref.float(),
            rtol=0.008,
            atol=max(1e-20, float(ref.float().abs().max()) * 1e-6),
        )
        assert torch.isfinite(out).all().item()
        assert torch.equal(
            backing[-32:].cpu(), torch.full((32,), -77.0, dtype=torch.bfloat16)
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            bound()
        with torch.npu.stream(stream):
            activation.neg_()
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(
            out[rows.npu()][:, cols.npu()].cpu().float(),
            (-ref).float(),
            rtol=0.008,
            atol=max(1e-20, float(ref.float().abs().max()) * 1e-6),
        )
        record = dict(
            case=case,
            m=m,
            n=n,
            k=k,
            layout=layout,
            group_size=group_size,
            activation_scale_multiplier=scale_multiplier,
            bridge_slots=parameters["BRIDGE_SLOTS"],
            implementation=parameters["IMPLEMENTATION"],
            quantization_exact=True,
            nondefault_stream=True,
            updated_graph=True,
            canary=True,
        )
        records.append(record)
        print(record, flush=True)
    if k == 8192:
        # FP16 loses each small addition at the leading accumulator size.
        # Group128: 1024 + 63*0.125 -> BF16 1032.
        # Group256:  512 + 31*0.125 -> BF16 516.
        leading = 64 if group_size == 128 else 32
        small_weight = 8 if group_size == 128 else 16
        expected = 1032 if group_size == 128 else 516
        half_failure = 1024 if group_size == 128 else 512
        qc = torch.zeros((m, k), dtype=torch.int8)
        qc[:, :group_size] = leading
        qc[:, group_size::group_size] = 1
        special_w = torch.zeros((n, k), dtype=torch.int8)
        special_w[:, :group_size] = 8
        special_w[:, group_size::group_size] = small_weight
        special_w = special_w.npu()
        if layout == "NZ":
            special_w = torch_npu.npu_format_cast(special_w, 29)
            assert torch_npu.get_npu_format(special_w) == 29
        bound.quantized_input.copy_(qc)
        bound.input_scales.fill_(2 / group_size * scale_multiplier)
        sw.fill_(1)
        exact = mm.bind(bound.quantized_input, special_w, bound.input_scales, sw, out)
        exact()
        torch.npu.synchronize()
        assert torch.all(out == expected).item(), (
            f"FP32 accumulation must give exact BF16 {expected}"
        )
        assert torch.equal(
            backing[-32:].cpu(), torch.full((32,), -77.0, dtype=torch.bfloat16)
        )
        record = dict(
            case="fp32_accumulator",
            exact_bf16=expected,
            fp16_failure_value=half_failure,
        )
        records.append(record)
        print(record, flush=True)
    # Full signed INT8 includes -128; group256 needs FIX 2^-7 here.
    bound.quantized_input.fill_(-128)
    bound.input_scales.fill_(2 / group_size * scale_multiplier)
    w.fill_(-128)
    sw.fill_(1)
    signed = mm.bind(bound.quantized_input, w, bound.input_scales, sw, out)
    signed()
    torch.npu.synchronize()
    expected_signed = k * 16384 * (2 / group_size)
    assert torch.all(out == expected_signed).item()
    assert torch.equal(
        backing[-32:].cpu(), torch.full((32,), -77.0, dtype=torch.bfloat16)
    )
    record = dict(
        case="signed_int8_extreme", exact_bf16=expected_signed, fix_scale=2 / group_size
    )
    records.append(record)
    print(record, flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

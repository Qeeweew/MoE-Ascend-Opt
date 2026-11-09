"""Prepared native entries run without AscendFlow or device compilation."""

from __future__ import annotations

import argparse
import importlib.abc
import json
import subprocess
import sys
from pathlib import Path


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"ascendflow", "xdsl", "z3"}:
            raise AssertionError(f"runtime imported a compiler dependency: {fullname}")


def _audit(event, arguments):
    if event == "subprocess.Popen":
        executable, argv, *_ = arguments
        names = [Path(str(executable)).name, *(Path(str(x)).name for x in (argv or ()))]
        if any(
            x in {"cmake", "ninja", "bisheng", "ccec", "g++", "clang++"} for x in names
        ):
            raise AssertionError(f"runtime attempted compilation: {names}")


def run(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    sys.meta_path.insert(0, NoCompiler())
    sys.addaudithook(_audit)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops import (
        MHC,
        ClippedSwiGLU,
        DenseProjection,
        DraftAttention,
        RMSNorm,
        SparseAttention,
        W8A8Group,
        WindowAttention,
    )
    from deepseek_v4_1_kernels.paths import native_library_path
    from deepseek_v4_1_kernels.tests.references.attention import (
        attention_data,
        attention_oracle,
    )
    from deepseek_v4_1_kernels.tests.references.draft import (
        oracle_attention,
        oracle_window,
    )
    from deepseek_v4_1_kernels.tests.references.mhc import (
        check_coeff,
        data,
        stats_reference,
    )
    from deepseek_v4_1_kernels.tests.references.projection import bf16_dot_envelope
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(71107)
    records = []

    def exercise(name, cpu, prepare, check):
        family = {
            "RMSNorm": "elementwise",
            "SwiGLU": "elementwise",
            "Projection": "projection",
            "W8A8": "w8a8",
            "mHC": "mhc",
        }.get(name.split("/")[0], "attention")
        if args.only not in ("all", family):
            return
        device = [t.npu() for t in cpu]
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            invoke, outputs = prepare(device)
            invoke()
        stream.synchronize()
        check(outputs, cpu)
        pointers = [x.data_ptr() for x in (*device, *outputs)]
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            invoke()
        for generation in range(2):
            # Change the leading data tensor, preserving integer page/routing metadata.
            cpu[0] = (
                cpu[0].float() * (0.75 + generation * 0.125)
                + torch.randn_like(cpu[0].float()) * 0.125
            ).to(cpu[0].dtype)
            with torch.npu.stream(stream):
                device[0].copy_(cpu[0])
                graph.replay()
            stream.synchronize()
            check(outputs, cpu)
            assert pointers == [x.data_ptr() for x in (*device, *outputs)]
        records.append(dict(case=name, changed_input_replays=2, stable_addresses=True))
        print("PASS", name, flush=True)

    for m in (6, 129):

        def norm_prepare(tensors):
            x, gamma = tensors
            out = torch.empty_like(x)
            return RMSNorm(dimension=256).bind(x, gamma, out=out), (out,)

        def norm_check(outputs, tensors):
            x, gamma = tensors
            expected = (
                x.float()
                * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20)
                * gamma.float()
            ).bfloat16()
            torch.testing.assert_close(
                outputs[0].cpu().float(), expected.float(), atol=1e-4, rtol=0.008
            )

        exercise(
            f"RMSNorm/M{m}",
            [torch.randn(m, 256).bfloat16(), torch.randn(256).bfloat16()],
            norm_prepare,
            norm_check,
        )

        def swiglu_prepare(tensors):
            out = torch.empty_like(tensors[0])
            return ClippedSwiGLU(dimension=128).bind(*tensors, out=out), (out,)

        def swiglu_check(outputs, tensors):
            gate, up = tensors
            expected = (
                torch.nn.functional.silu(gate.float().clamp(max=10))
                * up.float().clamp(-10, 10)
            ).bfloat16()
            torch.testing.assert_close(
                outputs[0].cpu().float(), expected.float(), atol=1e-4, rtol=0.008
            )

        exercise(
            f"SwiGLU/M{m}",
            [torch.randn(m, 128).bfloat16(), torch.randn(m, 128).bfloat16()],
            swiglu_prepare,
            swiglu_check,
        )

        def projection_prepare(tensors):
            out = tensors[0].new_empty((m, 128))
            return DenseProjection(k=256, columns=128).bind(*tensors, out=out), (out,)

        exercise(
            f"Projection/M{m}",
            [torch.randn(m, 256).bfloat16(), torch.randn(1, 256, 128).bfloat16()],
            projection_prepare,
            lambda outputs, tensors: bf16_dot_envelope(
                outputs[0], tensors[0], tensors[1][0].T, "precompiled"
            ),
        )

        def quant_prepare(tensors):
            x, w, scales = tensors
            prepared = W8A8Group(group_size=256).bind(x, w, scales)
            return prepared, (
                prepared.output,
                prepared.quantized_input,
                prepared.input_scales,
            )

        def quant_check(outputs, tensors):
            x, w, scales = tensors
            q, sa = quantize_group(x, 256)
            torch.testing.assert_close(outputs[1].cpu(), q, rtol=0, atol=0)
            torch.testing.assert_close(outputs[2].cpu(), sa, rtol=0, atol=0)
            expected = grouped_reference(
                q,
                w,
                sa,
                scales,
                fix_partial=True,
                fp16_coefficient=True,
                group_size=256,
            )
            torch.testing.assert_close(
                outputs[0].cpu().float(), expected.float(), rtol=0.008, atol=0.001
            )

        exercise(
            f"W8A8/M{m}",
            [
                torch.randn(m, 256).bfloat16(),
                torch.randint(-128, 128, (128, 256), dtype=torch.int8),
                torch.full((1, 128), 0.125, dtype=torch.float16),
            ],
            quant_prepare,
            quant_check,
        )

        def mhc_prepare(tensors):
            residual, fn, scale, base = tensors
            op = MHC()
            op.prepare(residual)
            workspace = op.workspace(residual)

            def invoke():
                op.stats(residual, fn, scale, base, workspace=workspace)

            return invoke, tuple(workspace.triplet)

        generator = torch.Generator().manual_seed(119 + m)
        tensors = list(data(m, generator)[:4])
        exercise(
            f"mHC/M{m}",
            tensors,
            mhc_prepare,
            lambda outputs, tensors: check_coeff(outputs, stats_reference(*tensors)),
        )

    for mode in ("swa", "c1", "c2"):

        def attention_prepare(tensors):
            op = (
                WindowAttention(heads=16)
                if mode == "swa"
                else SparseAttention(ratio=1 if mode == "c1" else 2, heads=16)
            )
            out = torch.empty_like(tensors[0])
            return op.bind(*tensors, out=out), (out,)

        exercise(
            mode,
            attention_data(mode, 1, 6, 256, "full", [6], heads=16),
            attention_prepare,
            lambda outputs, tensors: torch.testing.assert_close(
                outputs[0].cpu().float(),
                attention_oracle(mode, tensors).float(),
                atol=0.005,
                rtol=0.02,
            ),
        )

    def draft_prepare(tensors):
        op = DraftAttention(heads=32, capacity=256)
        out = torch.empty_like(tensors[0])
        return op.bind(*tensors, out=out), (out,)

    def draft_check(outputs, tensors):
        q, kv, table, cu, lengths, sinks = tensors
        window, visible = oracle_window(kv, table, cu, lengths, 256)
        expected = oracle_attention(q, window, cu, visible, sinks)
        torch.testing.assert_close(
            outputs[0].cpu().float(), expected.float(), atol=0.005, rtol=0.02
        )

    exercise(
        "draft",
        [
            torch.randn(6, 32, 512).bfloat16(),
            (torch.randn(4, 128, 1, 512) * 0.2).bfloat16(),
            torch.tensor([[2, 0, 3, 1]], dtype=torch.int32),
            torch.tensor([0, 6], dtype=torch.int32),
            torch.tensor([129], dtype=torch.int32),
            torch.randn(32),
        ],
        draft_prepare,
        draft_check,
    )

    assert not any(
        name.split(".")[0] in {"ascendflow", "xdsl", "z3"} for name in sys.modules
    )
    report = dict(
        status="passed",
        health=health,
        library=str(native_library_path()),
        ascendflow_imports="forbidden",
        python_compiler_processes="forbidden",
        native_compilation_trace="not collected; use --trace-commands",
        cases=records,
    )
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--trace-commands", action="store_true",
        help="verify Python and C++ compiler invocations with strace (after precompilation)",
    )
    parser.add_argument(
        "--only",
        choices=("all", "elementwise", "projection", "w8a8", "mhc", "attention"),
        default="all",
    )
    args = parser.parse_args()
    if args.trace_commands:
        from deepseek_v4_1_kernels.tests.support.compiler_trace import (
            check_compiler_trace,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        trace = args.output.with_name(args.output.name + ".execve.log")
        subprocess.run(
            ["strace", "-f", "-qq", "-s", "65535", "-e", "trace=execve", "-o", str(trace),
             sys.executable, "-m", "deepseek_v4_1_kernels.tests.integration.test_native_precompiled",
             "--physical", str(args.physical), "--output", str(args.output),
             "--only", args.only], check=True,
        )
        evidence = check_compiler_trace(trace)
        report = args.output / "result.json"
        result = json.loads(report.read_text())
        result["native_compilation_trace"] = evidence
        report.write_text(json.dumps(result, indent=2) + "\n")
    else:
        run(args)

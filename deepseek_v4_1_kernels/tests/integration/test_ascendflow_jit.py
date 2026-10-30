"""Actual public JIT, immutable cache, prepared launch and updated Graph inputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cache-only", action="store_true")
    args = p.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical):
        raise ValueError("bind exactly the selected physical NPU")
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    if (
        health.count("OK") < 8
        or f"No running processes found in NPU {args.physical}" not in health
    ):
        raise RuntimeError("all cards must be healthy and selected card idle")
    os.environ["ASCENDFLOW_CACHE_DIR"] = str(args.cache.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".health.txt").write_text(health)

    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.ops import (
        ClippedSwiGLU,
        DenseProjection,
        DraftWindow,
        MXFP4GroupedGemm,
        MXFP4LocalExperts,
        MXFP4SwiGLU,
        RMSNorm,
        W8A8Group,
        WindowAttention,
        WoAProjection,
    )
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
        fixture,
        grouped,
        weight,
    )
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    if args.cache_only:
        import ascendflow.build

        def forbidden(*args, **kwargs):
            raise AssertionError("disk-cache qualification must not compile")

        ascendflow.build.build_module = forbidden
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(31)
    records = []
    libraries = set()
    with TorchRuntime(device=0) as owner:

        def check(name, invoke, source, output, reference, *, rtol=0.01, atol=0.003):
            # Consumer stream readiness is explicit, not supplied by the runtime.
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                invoke()
            stream.synchronize()
            expected = reference(source.cpu())
            torch.testing.assert_close(
                output.cpu().float(), expected.float(), rtol=rtol, atol=atol
            )
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                invoke()
            with torch.npu.stream(stream):
                source.neg_()
                graph.replay()
            stream.synchronize()
            torch.testing.assert_close(
                output.cpu().float(),
                reference(source.cpu()).float(),
                rtol=rtol,
                atol=atol,
            )
            records.append(
                dict(
                    operator=name,
                    eager=True,
                    nondefault_stream=True,
                    updated_graph=True,
                )
            )
            args.output.write_text(json.dumps(records, indent=2) + "\n")
            print(records[-1], flush=True)

        x = torch.randn(6, 64, dtype=torch.bfloat16).npu()
        w = torch.randn(64, dtype=torch.bfloat16).npu()
        out = torch.empty_like(x)
        op = RMSNorm(owner, dimension=64)
        libraries.add(op.kernel.library._name)
        wc = w.cpu().float()
        check(
            "rms_norm",
            op.bind(x, w, out=out),
            x,
            out,
            lambda v: (
                v.float()
                * torch.rsqrt(v.float().square().mean(-1, keepdim=True) + 1e-20)
                * wc
            ).bfloat16(),
        )

        gate, up = (
            torch.randn(6, 64, dtype=torch.bfloat16).npu(),
            torch.randn(6, 64, dtype=torch.bfloat16).npu(),
        )
        op = ClippedSwiGLU(owner, dimension=64)
        libraries.add(op.kernel.library._name)
        uc = up.cpu().float().clamp(-10, 10)
        check(
            "clipped_swiglu",
            op.bind(gate, up, out=out),
            gate,
            out,
            lambda v: (
                torch.nn.functional.silu(v.float().clamp(max=10)) * uc
            ).bfloat16(),
        )

        x = torch.randn(6, 64, dtype=torch.bfloat16).npu()
        w = torch.randn(1, 64, 128, dtype=torch.bfloat16).npu()
        out = torch.empty(6, 128, dtype=torch.bfloat16, device="npu:0")
        op = DenseProjection(owner, k=64, columns=128)
        libraries.add(op.kernel.library._name)
        wc = w.cpu()[0].double()
        check(
            "dense_projection",
            op.bind(x, w, out=out),
            x,
            out,
            lambda v: (v.double() @ wc).bfloat16(),
            atol=0.03,
        )

        x = torch.randn(6, 2, 256, dtype=torch.bfloat16).npu()
        w = torch.randn(2, 256, 256, dtype=torch.bfloat16).npu()
        out = torch.empty_like(x)
        op = WoAProjection(owner, k=256, groups=2, rank=256)
        libraries.add(op.kernel.library._name)
        wc = w.cpu().double()
        check(
            "wo_a_projection",
            op.bind(x, w, out=out),
            x,
            out,
            lambda v: torch.einsum("mgk,grk->mgr", v.double(), wc).bfloat16(),
            atol=0.03,
        )

        gate_up = torch.randn(6, 128, dtype=torch.float16).npu()
        out = torch.empty(6, 64, dtype=torch.float16, device="npu:0")
        op = MXFP4SwiGLU(owner, logical_d=64, limit=7.0)
        libraries.add(op.kernel.library._name)
        check(
            "mxfp4_swiglu",
            op.bind(gate_up, out=out),
            gate_up,
            out,
            lambda v: (
                torch.nn.functional.silu(v[:, :64].float().clamp(max=7))
                * v[:, 64:].float().clamp(-7, 7)
            ).half(),
        )

        x = torch.randn(6, 512, dtype=torch.bfloat16).npu()
        w = torch.randint(-127, 128, (256, 512), dtype=torch.int8).npu()
        sw = torch.full((2, 256), 0.001, dtype=torch.float16, device="npu:0")
        op = W8A8Group(runtime=owner, group_size=256, activation_scale_multiplier=128)
        bound = op.bind(x, w, sw)
        libraries.update([op.quantize.library._name, op.gemm.library._name])
        wc, swc = w.cpu(), sw.cpu()

        def reference(v):
            q, s = quantize_group(v, 256, scale_multiplier=128)
            return grouped_reference(
                q,
                wc,
                s,
                swc,
                fix_partial=True,
                fp16_coefficient=True,
                group_size=256,
                activation_scale_multiplier=128,
            )

        check("w8a8_group", bound, x, bound.output, reference)

        codes, scales = fixture(3, 128, 256)
        packed, s2 = pack_experts(zip(codes, scales), n=128, k=256, count=3)
        packed, s2 = torch.from_numpy(packed).npu(), torch.from_numpy(s2).npu()
        ends = np.array([1, 1, 6], dtype=np.int64)
        gl = torch.from_numpy(ends).npu()
        x = torch.randn(6, 256, dtype=torch.float16).npu()
        out = torch.empty(6, 128, dtype=torch.float16, device="npu:0")
        op = MXFP4GroupedGemm(owner, logical_k=256, logical_n=128, experts=3)
        libraries.add(op.kernel.library._name)
        ws = [weight(c, s, 256) for c, s in zip(codes, scales)]
        check(
            "mxfp4_grouped_gemm",
            op.bind(x, packed, s2, gl, out=out),
            x,
            out,
            lambda v: torch.from_numpy(grouped(v.numpy(), ws, ends)),
            rtol=0.003,
            atol=0.003,
        )

        # The complete prepared MoE chain launches two GEMMs and one activation.
        down_codes, down_scales = fixture(3, 256, 64, seed=41)
        dp, ds = pack_experts(zip(down_codes, down_scales), n=256, k=64, count=3)
        down_weight = (torch.from_numpy(dp).npu(), torch.from_numpy(ds).npu())
        down = MXFP4GroupedGemm(owner, logical_k=64, logical_n=256, experts=3)
        meta_up = MXFP4GroupedGemm(
            owner, logical_k=256, logical_n=128, experts=3, metadata=True
        )
        meta_down = MXFP4GroupedGemm(
            owner, logical_k=64, logical_n=256, experts=3, metadata=True
        )
        metadata = torch.tensor(
            [2, 6, 0, 1, 0, 0, 1, 0, 2, 1, 5, 0, 0, 0, 0, 0],
            dtype=torch.int64,
            device="npu:0",
        )
        local = MXFP4LocalExperts(
            meta_up, meta_down, (packed, s2), down_weight, limit=7.0
        )
        libraries.update(
            [
                down.kernel.library._name,
                meta_up.kernel.library._name,
                meta_down.kernel.library._name,
                local.activation_op.kernel.library._name,
            ]
        )
        gu = x.new_empty((6, 128))
        activation = x.new_empty((6, 64))
        result = x.new_empty((6, 256))
        dw = [weight(c, s, 64) for c, s in zip(down_codes, down_scales)]
        invoke = local.bind(x, metadata, gate_up=gu, activation=activation, out=result)

        def local_reference(v):
            gu_cpu = torch.from_numpy(grouped(v.numpy(), ws, ends)).float()
            active = (
                (
                    torch.nn.functional.silu(gu_cpu[:, :64].clamp(max=7))
                    * gu_cpu[:, 64:].clamp(-7, 7)
                )
                .half()
                .numpy()
            )
            return torch.from_numpy(grouped(active, dw, ends))

        check(
            "mxfp4_local_experts",
            invoke,
            x,
            result,
            local_reference,
            rtol=0.003,
            atol=0.03,
        )
        import csv
        from collections import Counter

        from torch_npu.profiler import (
            ProfilerActivity,
            profile,
            tensorboard_trace_handler,
        )

        profile_dir = args.output.parent / (args.output.stem + "-moe-profile")
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(str(profile_dir)),
        ):
            invoke()
            torch.npu.synchronize()
        with next(profile_dir.rglob("kernel_details.csv")).open() as stream:
            names = Counter(row["Name"] for row in csv.DictReader(stream))
        assert sum(v for k, v in names.items() if "mxfp4_grouped_gemm" in k) == 2, names
        assert sum(v for k, v in names.items() if "mxfp4_swiglu" in k) == 1, names
        records.append(dict(operator="prepared_moe_launches", gemm=2, activation=1))

        q = torch.randn(1, 64, 512, dtype=torch.bfloat16).npu()
        kv = torch.randn(1, 128, 1, 512, dtype=torch.bfloat16).npu()
        table = torch.tensor([[0]], dtype=torch.int32, device="npu:0")
        cu = torch.tensor([0, 1], dtype=torch.int32, device="npu:0")
        lengths = torch.tensor([3], dtype=torch.int32, device="npu:0")
        window_lengths = torch.tensor([[3]], dtype=torch.int32, device="npu:0")
        sinks = torch.zeros(64, dtype=torch.float32, device="npu:0")
        out = torch.empty_like(q)
        op = WindowAttention(owner, batch=1, tokens=1)
        libraries.add(op.kernel.library._name)
        invoke = op.bind(q, kv, table, cu, lengths, sinks, window_lengths, out=out)
        kc = kv.cpu()[0, :3, 0].float()

        def attention(v):
            score = v[0].float() @ kc.T * (512**-0.5)
            # BF16 probabilities are the Cube handoff, including the sink denominator.
            maximum = torch.maximum(
                score.max(-1, keepdim=True).values, torch.zeros(64, 1)
            )
            prob = (score - maximum).exp()
            denominator = prob.sum(-1, keepdim=True) + (-maximum).exp()
            return (prob.bfloat16().float() @ kc / denominator).bfloat16().unsqueeze(0)

        check("swa_mla", invoke, q, out, attention, rtol=0.02, atol=0.01)

        gather = DraftWindow(owner, batch=1, capacity=128)
        libraries.add(gather.kernel.library._name)
        gathered, visible = gather.gather(kv, table, cu, lengths)
        torch.npu.synchronize()
        torch.testing.assert_close(
            gathered[0, :3].cpu(), kv[0, :3, 0].cpu(), rtol=0, atol=0
        )
        assert visible[0, 0].item() == 3 and not visible[0, 1:].any().item()
        records.append(dict(operator="draft_window", eager=True))

        # Reject compilation inside capture, before creating a new artifact.
        from ascendflow.diagnostics import CompileError
        from deepseek_v4_1_kernels.ascendflow_ops.elementwise import rms_norm

        before = set(args.cache.rglob("ready.json"))
        rejected = False
        bound()
        torch.npu.synchronize()
        with torch.npu.graph(torch.npu.NPUGraph()):
            bound()
            try:
                rms_norm.compile(runtime=owner, D=128)
            except CompileError as error:
                rejected = "compile and warm" in str(error)
        assert rejected and set(args.cache.rglob("ready.json")) == before
        records.append(dict(operator="capture_cache_miss", rejected=True))
    args.output.write_text(
        json.dumps(
            dict(
                cases=records, libraries=sorted(libraries), cache_only=args.cache_only
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

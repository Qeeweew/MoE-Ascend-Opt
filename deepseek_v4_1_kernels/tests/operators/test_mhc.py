"""Independent FP64/FP32 references, V4.1 lagged pre and 910B Graph replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.ops.mhc import MHC, Triplet, Workspace
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.mhc import (
    check_bf16,
    check_coeff,
    combine_reference,
    data,
    post_reference,
    stats_reference,
)


def guarded(shape, dtype):
    storage = torch.full((shape[0] + 2, *shape[1:]), -127.0, dtype=dtype, device="npu")
    return storage[1:-1], storage


def check_guards(storages):
    for storage in storages:
        assert torch.all(storage[[0, -1]].cpu() == -127)


def run(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(41417)
    count, largest_relative = 0, 0.0
    with TorchRuntime() as runtime:
        op = MHC(runtime, args.artifacts, native_library=args.native_library)
        for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 33, 257):
            print(f"mHC M={m}", flush=True)
            cpu = data(m, generator)
            r, fn, scale, base, previous, weight, x = cpu
            nr, nf, ns, nb, np, nw, nx = [value.npu() for value in cpu]
            partial, partial_storage = guarded((m, 40, 32), torch.float32)
            pre, pre_storage = guarded((m, 4), torch.float32)
            post, post_storage = guarded((m, 4), torch.float32)
            comb, comb_storage = guarded((m, 4, 4), torch.float32)
            out, out_storage = guarded((m, 5120), torch.bfloat16)
            updated, updated_storage = guarded((m, 4, 5120), torch.bfloat16)
            workspace = Workspace(partial, Triplet(pre, post, comb))
            result = op.pre(nr, nf, ns, nb, nw, np, workspace=workspace, out=out)
            oracle = stats_reference(r, fn, scale, base)
            check_coeff(result.triplet, oracle)
            oracle32 = stats_reference(r, fn, scale, base, torch.float32)
            check_coeff(result.triplet, oracle32)
            largest_relative = max(
                largest_relative,
                check_bf16(
                    result.input,
                    combine_reference(r, previous, weight),
                    fp32=combine_reference(r, previous, weight, torch.float32),
                ),
            )
            count += 2
            initial = op.combine(nr, None, nw)
            largest_relative = max(
                largest_relative,
                check_bf16(
                    initial,
                    combine_reference(r, None, weight),
                    fp32=combine_reference(r, None, weight, torch.float32),
                ),
            )
            count += 1
            op.post(nx, nr, post, comb, out=updated)
            largest_relative = max(
                largest_relative,
                check_bf16(
                    updated,
                    post_reference(x, r, oracle.post, oracle.comb),
                    fp32=post_reference(x, r, post.cpu(), comb.cpu(), torch.float32),
                ),
            )
            count += 1
            actual_head = op.head(updated, pre, nw)
            # Feed the actual BF16 post handoff into an independent head oracle.
            largest_relative = max(
                largest_relative,
                check_bf16(
                    actual_head,
                    combine_reference(updated.cpu(), pre.cpu(), weight),
                    fp32=combine_reference(
                        updated.cpu(), pre.cpu(), weight, torch.float32
                    ),
                ),
            )
            count += 1
            check_guards(
                (
                    partial_storage,
                    pre_storage,
                    post_storage,
                    comb_storage,
                    out_storage,
                    updated_storage,
                )
            )
            if m:
                partial_cpu = partial.cpu()
                projected = torch.einsum(
                    "mpk,cpk->mpc",
                    r.double().reshape(m, 40, 512),
                    fn.double().reshape(24, 40, 512),
                )
                torch.testing.assert_close(
                    partial_cpu[:, :, :24].double(), projected, rtol=2e-4, atol=3e-6
                )
                torch.testing.assert_close(
                    partial_cpu[:, :, 24].double(),
                    r.double().reshape(m, 40, 512).square().sum(-1),
                    rtol=2e-6,
                    atol=1e-5,
                )
                assert torch.count_nonzero(partial_cpu[:, :, 25:]) == 0
                count += 1
        # Directed zero/tiny/large residuals and saturated sigmoid/softmax.
        for amplitude, saturated in (
            (0.0, False),
            (1e-8, False),
            (1e4, False),
            (1.0, True),
        ):
            r, fn, scale, base, previous, weight, x = data(6, generator, amplitude)
            if saturated:
                base[:8] = torch.tensor(
                    [-1000.0, 1000.0, -80.0, 80.0, -1000.0, 1000.0, -80.0, 80.0]
                )
                base[8:] = torch.tensor([1000.0, -1000.0, -1000.0, -1000.0] * 4)
            nr, nf, ns, nb, np, nw, nx = [
                v.npu() for v in (r, fn, scale, base, previous, weight, x)
            ]
            result = op.pre(nr, nf, ns, nb, nw, np)
            oracle = stats_reference(r, fn, scale, base)
            oracle32 = stats_reference(r, fn, scale, base, torch.float32)
            check_coeff(result.triplet, oracle)
            check_bf16(
                result.input,
                combine_reference(r, previous, weight),
                fp32=combine_reference(r, previous, weight, torch.float32),
            )
            updated = op.post(nx, nr, result.triplet.post, result.triplet.comb)
            check_bf16(
                updated,
                post_reference(x, r, oracle.post, oracle.comb),
                max(1.0, amplitude),
                fp32=post_reference(
                    x,
                    r,
                    result.triplet.post.cpu(),
                    result.triplet.comb.cpu(),
                    torch.float32,
                ),
            )
            count += 1
        # V4.1 lag: current pre must not replace the preceding connection's pre.
        r, fn, scale, base, previous, weight, x = data(1, generator)
        previous.zero_()
        previous[:, 0] = 1
        result = op.pre(
            r.npu(),
            torch.zeros_like(fn).npu(),
            torch.zeros_like(scale).npu(),
            torch.zeros_like(base).npu(),
            weight.npu(),
            previous.npu(),
        )
        check_bf16(result.input, combine_reference(r, previous, weight))
        assert not torch.equal(
            result.input.cpu(),
            combine_reference(r, torch.full_like(previous, 0.500001), weight),
        )
        count += 1
        # Nondefault stream; Graph updates fn, scale/base, previous_pre, x/R.
        cpu = data(6, generator)
        nr, nf, ns, nb, np, nw, nx = inputs = [value.npu() for value in cpu]
        workspace = op.workspace(nr)
        output = torch.empty((6, 5120), dtype=torch.bfloat16, device="npu")
        updated = torch.empty_like(nr)
        head = torch.empty_like(output)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def chain():
            result = op.pre(nr, nf, ns, nb, nw, np, workspace=workspace, out=output)
            op.post(nx, nr, result.triplet.post, result.triplet.comb, out=updated)
            op.head(updated, result.triplet.pre, nw, out=head)

        with torch.npu.stream(stream):
            for _ in range(3):
                chain()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            chain()
        addresses = [
            v.data_ptr()
            for v in (
                *inputs,
                workspace.partial,
                *workspace.triplet,
                output,
                updated,
                head,
            )
        ]
        for _ in range(3):
            cpu = data(6, generator)
            with torch.npu.stream(stream):
                for target, source in zip(inputs, cpu):
                    target.copy_(source)
            graph.replay()
            stream.synchronize()
            r, fn, scale, base, previous, weight, x = cpu
            oracle = stats_reference(r, fn, scale, base)
            oracle32 = stats_reference(r, fn, scale, base, torch.float32)
            check_coeff(workspace.triplet, oracle)
            check_bf16(
                output,
                combine_reference(r, previous, weight),
                fp32=combine_reference(r, previous, weight, torch.float32),
            )
            check_bf16(
                updated,
                post_reference(x, r, oracle.post, oracle.comb),
                fp32=post_reference(
                    x,
                    r,
                    workspace.triplet.post.cpu(),
                    workspace.triplet.comb.cpu(),
                    torch.float32,
                ),
            )
            check_bf16(
                head,
                combine_reference(updated.cpu(), workspace.triplet.pre.cpu(), weight),
                fp32=combine_reference(
                    updated.cpu(), workspace.triplet.pre.cpu(), weight, torch.float32
                ),
            )
            assert addresses == [
                v.data_ptr()
                for v in (
                    *inputs,
                    workspace.partial,
                    *workspace.triplet,
                    output,
                    updated,
                    head,
                )
            ]
            count += 1
        del graph

        # Explicitly reject forbidden output/workspace aliases and dtype errors.
        def rejects(call):
            try:
                call()
            except (ValueError, RuntimeError):
                return
            raise AssertionError("invalid alias/dtype was accepted")

        rejects(
            lambda: op.post(
                nx, nr, workspace.triplet.post, workspace.triplet.comb, out=nr
            )
        )
        nr1 = nr[:1].contiguous()
        rejects(lambda: op.combine(nr1, np[:1].contiguous(), nw, out=nr1[:, 0]))
        bad = Workspace(
            workspace.partial[:1],
            Triplet(
                nb[:4].view(1, 4),
                workspace.triplet.post[:1],
                workspace.triplet.comb[:1],
            ),
        )
        rejects(lambda: op.stats(nr1, nf, ns, nb, workspace=bad))
        rejects(lambda: op.stats(nr, nf.bfloat16(), ns, nb))
        rejects(lambda: op.head(nr, None, nw))
        count += 5
    print(f"PASS {count} mHC cases; largest BF16 relative L2={largest_relative:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/af")
    parser.add_argument(
        "--native-library", type=Path, default=ROOT / "build/native/libdsv41_mhc.so"
    )
    run(parser.parse_args())

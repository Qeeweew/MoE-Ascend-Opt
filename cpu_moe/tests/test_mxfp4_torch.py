"""Build and check the experimental Torch entry point without NPU dependencies.

python cpu_moe/tests/test_mxfp4_torch.py
"""
import argparse
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="test an already built nanovllm_ext shared library")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.library:
        import torch_npu  # noqa: F401 -- resolve the full extension's NPU symbols
        torch.ops.load_library(str(args.library.resolve()))
    else:
        load(
            name="mxfp4_gemm_cpu_test",
            sources=[str(root / "src/core/mxfp4_gemm.cpp"),
                     str(root / "src/bindings/mxfp4_torch.cpp")],
            extra_include_paths=[str(root / "src/core")],
            extra_cflags=["-O3", "-std=c++17", "-march=armv8.2-a+dotprod"],
            is_python_module=False,
        )
    torch.set_num_threads(1)
    torch.manual_seed(20261026)
    lut = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float64)
    for n, k in [(1, 32), (9, 96), (23, 2304), (64, 5120)]:
        w = torch.randint(256, (n, k // 2), dtype=torch.uint8)
        s = torch.randint(113, 133, (n, k // 32), dtype=torch.uint8)
        codes = torch.stack((w & 15, w >> 4), -1).flatten(1)
        dequant = (lut[codes.long()].reshape(n, k // 32, 32)
                   * torch.exp2(s.double() - 128).unsqueeze(-1)).flatten(1)
        # Check both signed checkpoint bytes and unsigned byte views.
        for weight_bytes in (w, w.view(torch.int8)):
            op = torch.classes.nanovllm.MXFP4Gemm(weight_bytes, s)
            for m in (0, 1, 2, 3, 4, 7, 8, 9, 17, 65):
                # Noncontiguous input exercises the wrapper's explicit copy.
                a = torch.randn(k, m).T
                blocks = a.contiguous().reshape(m, k // 32, 32)
                scale = blocks.abs().amax(-1, keepdim=True) / 127
                inv = torch.where(scale != 0, 1 / scale, 0)
                q = torch.round(blocks * inv).clamp(-127, 127)
                terms = torch.einsum("mgk,ngk->mng", q.double() * scale.double(), dequant.reshape(n, k // 32, 32))
                reference = terms.sum(-1)
                actual = op.forward(a)
                # FP32 group accumulation can cancel almost completely. Bound
                # absolute error by block magnitudes instead of output-relative
                # error, which is unstable at those cancellation points.
                tolerance = 2e-6 * terms.abs().sum(-1) + 4 * torch.finfo(torch.float32).tiny
                assert torch.isfinite(actual).all()
                assert ((actual.double() - reference).abs() <= tolerance).all(), (m, n, k)
    bad_w = torch.zeros((8, 16), dtype=torch.uint8)
    for bad_s in (torch.full((8, 1), 255, dtype=torch.uint8), torch.ones((8, 2), dtype=torch.uint8)):
        try:
            torch.classes.nanovllm.MXFP4Gemm(bad_w, bad_s)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("invalid scale input accepted")
    print("PASS Torch MXFP4Gemm: 80 shapes/dtypes, noncontiguous inputs, empty M, rejected invalid scales")


if __name__ == "__main__":
    main()

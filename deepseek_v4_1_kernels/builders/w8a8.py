"""Explicit immutable AscendFlow builds for group128/256 W8A8."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from deepseek_v4_1_kernels.ops.w8a8 import w8a8_policy
from deepseek_v4_1_kernels.paths import ROOT


def build_w8a8(output, *, m, n, k, **policy):
    from ascendflow.build import build_file

    gemm_parameters = w8a8_policy(m=m, n=n, k=k, **policy)
    gemm_parameters.pop("M")
    implementation = gemm_parameters["IMPLEMENTATION"]
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new immutable output directory")
    source = quant_source = ROOT / "ascendflow_ops/w8a8.py"
    group_size = gemm_parameters["GROUP_SIZE"]
    quant_rows = 8192 // group_size
    source_identity = hashlib.sha256(source.read_bytes()).hexdigest()
    build_file(
        quant_source,
        output / "quantize",
        entry="quantize_bf16_group",
        parameters=dict(
            K=k,
            ROWS=quant_rows,
            GROUP_SIZE=group_size,
            ACTIVATION_SCALE_MULTIPLIER=gemm_parameters["ACTIVATION_SCALE_MULTIPLIER"],
        ),
        shared=True,
        timeout_s=300,
    )
    build_file(
        source,
        output / "gemm",
        entry="w8a8_group",
        parameters=gemm_parameters,
        shared=True,
        timeout_s=300,
    )
    (output / "identity.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                source_sha256=source_identity,
                quantize_source=str(quant_source),
                quantize_source_sha256=hashlib.sha256(
                    quant_source.read_bytes()
                ).hexdigest(),
                implementation=implementation,
                m=m,
                group_size=group_size,
                parameters=gemm_parameters,
                libraries={
                    str(p.relative_to(output)): hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest()
                    for p in output.rglob("*.so")
                },
            ),
            indent=2,
        )
        + "\n"
    )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    for axis in ("m", "n", "k"):
        p.add_argument("--" + axis, type=int, required=True)
    p.add_argument("--weight-layout", choices=("linear", "NZ"), default="linear")
    p.add_argument("--group-size", type=int, choices=[128, 256], default=128)
    p.add_argument(
        "--activation-scale-multiplier",
        type=float,
        default=1.0,
        help="multiply stored A scales after quantization; G/2 absorbs FIX compensation",
    )
    a = p.parse_args()
    build_w8a8(
        a.output,
        m=a.m,
        n=a.n,
        k=a.k,
        weight_layout=a.weight_layout,
        group_size=a.group_size,
        activation_scale_multiplier=a.activation_scale_multiplier,
    )


if __name__ == "__main__":
    main()

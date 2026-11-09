"""Build the W8A8 host extension and record one shape's launch policy.

Device entries are prepared separately by bind() or explicit precompilation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepseek_v4_1_kernels.ops.w8a8 import w8a8_policy, w8a8_quant_rows


def build_w8a8(output, *, m, n, k, **policy):
    from deepseek_v4_1_kernels.builders.native import build_native

    parameters = w8a8_policy(m=m, n=n, k=k, **policy)
    parameters.pop("M")
    output = build_native(output, components=["w8a8"])
    (output / "identity.json").write_text(
        json.dumps(
            dict(
                implementation=parameters["IMPLEMENTATION"],
                m=m,
                group_size=parameters["GROUP_SIZE"],
                parameters=parameters,
                quant_rows=w8a8_quant_rows(m, parameters["GROUP_SIZE"]),
                native_manifest="manifest.json",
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
    a = p.parse_args()
    build_w8a8(
        a.output,
        m=a.m,
        n=a.n,
        k=a.k,
        weight_layout=a.weight_layout,
        group_size=a.group_size,
    )


if __name__ == "__main__":
    main()

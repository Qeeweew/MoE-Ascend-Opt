"""Explicit offline AscendFlow builds and precompiled current-stream Torch calls.

Importing this module does not compile, import Torch, or initialize a device.
No kernel falls back to Torch or another attention mode.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deepseek_v4_1_kernels.config import V41, specialization
from deepseek_v4_1_kernels.paths import ROOT

COMPILER = ROOT.parent / "AscendFlow"

OPERATORS = {
    "rms_norm": ("elementwise.py", "rms_norm"),
    "clipped_swiglu": ("elementwise.py", "clipped_swiglu"),
    "clipped_swiglu_packed": ("elementwise.py", "clipped_swiglu_packed"),
    "clipped_swiglu_packed_prefix": ("elementwise.py", "clipped_swiglu_packed_prefix"),
    "swa": ("swa.py", "swa_mla"),
    "draft_swa": ("swa.py", "draft_swa"),
    "mhc_project": ("mhc_project.py", "mhc_project"),
    "mhc_project_vector": ("mhc_project.py", "mhc_project_vector"),
    "mhc_reduce_stats": ("mhc.py", "mhc_reduce_stats"),
    "mhc_reduce_stats_batched": ("mhc_batched.py", "mhc_reduce_stats_batched"),
    "mhc_stats_post": ("mhc.py", "mhc_stats_post"),
    "mhc_combine_norm": ("mhc.py", "mhc_combine_norm"),
    "mhc_post": ("mhc.py", "mhc_post"),
    "mhc_post_combine_norm": ("mhc.py", "mhc_post_combine_norm"),
    "mhc_collapse": ("mhc.py", "mhc_collapse"),
    "dense_projection": ("projection.py", "dense_projection"),
    "wo_a_projection": ("projection.py", "wo_a_projection"),
    "mxfp4_gemm": ("mxfp4.py", "mxfp4_gemm"),
    "int4_gemm": ("int4.py", "int4_gemm"),
    "int4_grouped_gemm": ("int4.py", "int4_grouped_gemm"),
    "mxfp4_grouped_gemm": ("mxfp4.py", "mxfp4_grouped_gemm"),
    "c1": ("sparse_attention.py", "sparse_mla"),
    "c2": ("sparse_attention.py", "sparse_mla"),
    "w8a8_quantize": ("w8a8.py", "quantize_bf16_group"),
    "w8a8_gemm": ("w8a8.py", "w8a8_group"),
}


def operator_source(name):
    """Resolve an explicit offline build name to its local DSL definition."""
    filename, entry = OPERATORS[name]
    return ROOT / "ascendflow_ops" / filename, entry


def build_operator(name, output, *, force=False, **parameters):
    """Build one specialization under AscendFlow's 300 s process-group limit.

    Attention request/token counts, page-table and physical pool capacities are
    runtime dimensions inferred from input tensors.
    elementwise, mHC and projections use dynamic M. Attention sources and helpers
    live under this package's ascendflow_ops directory.
    Explicit builds require this repository's AscendFlow worktree, xdsl and CANN.
    Loading an artifact needs only ascendflow's runtime and Torch/Torch-NPU.
    """
    from deepseek_v4_1_kernels.builders.cache import cached_build

    parameters = {**specialization(name), **parameters}
    source, entry = operator_source(name)
    if name in {"c1", "c2"}:
        ratio = 1 if name == "c1" else 2
        if "RATIO" in parameters and parameters["RATIO"] != ratio:
            raise ValueError("attention name and RATIO disagree")
        parameters["RATIO"] = ratio
        if str(parameters.get("DTYPE", "bf16")) != "bf16":
            raise ValueError("V4.1 attention cache and compute storage must use BF16")
        parameters["DTYPE"] = "bf16"

    # Capture local operator policy only during the explicit bounded build.
    def compile_one(directory):
        import ascendflow
        from ascendflow.build import build_file

        if Path(ascendflow.__file__).resolve().parent != (COMPILER / "src").resolve():
            raise RuntimeError(
                "builds require the editable AscendFlow worktree; see docs/build.md"
            )
        build_file(
            source,
            directory,
            entry=entry,
            parameters=parameters,
            shared=True,
            timeout_s=300,
        )

    return cached_build(
        name, source, entry, output, parameters, compile_one, force=force
    )


NAMES = (
    "rms_norm",
    "clipped_swiglu",
    "swa",
    "c1",
    "c2",
    "draft_swa",
    "mhc_project",
    "mhc_project_vector",
    "mhc_reduce_stats",
    "mhc_reduce_stats_batched",
    "mhc_stats_post",
    "mhc_combine_norm",
    "mhc_post",
    "mhc_post_combine_norm",
    "mhc_collapse",
    "dense_projection",
    "wo_a_projection",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--output", type=Path, default=ROOT / "build/af")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument("--window-capacity", type=int, default=256)
    parser.add_argument("--k", type=int, default=V41.hidden)
    parser.add_argument("--columns", type=int, default=V41.intermediate)
    parser.add_argument("--out-dtype", choices=("bf16", "f32"), default="bf16")
    parser.add_argument("--wo-k", type=int, default=V41.wo_k)
    parser.add_argument("--wo-rank", type=int, default=V41.wo_rank)
    parser.add_argument("--wo-groups", type=int, default=V41.wo_groups)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--one", choices=NAMES, help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if (
        min(
            args.jobs,
            args.batch,
            args.tokens,
        )
        < 1
    ):
        parser.error("jobs, batch and tokens must be positive")
    if args.window_capacity < 128 or args.window_capacity % 128:
        parser.error("window-capacity must be a positive multiple of 128")
    if min(args.k, args.columns, args.wo_k, args.wo_rank, args.wo_groups) < 1:
        parser.error("projection dimensions must be positive")
    if args.one:
        parameters = {}
        if args.one == "draft_swa":
            parameters = {"S": args.window_capacity}
        elif args.one == "dense_projection":
            parameters = {
                "K": args.k,
                "COLUMNS": args.columns,
                "OUT_DTYPE": args.out_dtype,
            }
        elif args.one == "wo_a_projection":
            parameters = {
                "K": args.wo_k,
                "RANK": args.wo_rank,
                "GROUP_COUNT": args.wo_groups,
            }
        build_operator(args.one, args.output / args.one, force=args.force, **parameters)
        return

    # Separate Python processes avoid sharing temporary sys.path changes or
    # forking a compiler worker from a thread in a framework process.
    started = time.monotonic()

    def compile_name(name):
        command = [
            sys.executable,
            "-m",
            "deepseek_v4_1_kernels.build",
            "--backend",
            "ascendflow",
            *argv,
            "--one",
            name,
        ]
        subprocess.run(command, cwd=ROOT.parent, check=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [
            executor.submit(compile_name, name)
            for name in dict.fromkeys(args.operators)
        ]
        failures = []
        for future in futures:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001 - wait for every operator process
                failures.append(str(error))
        if failures:
            raise RuntimeError("\n".join(failures))
    print(f"AscendFlow build wall time: {time.monotonic() - started:.3f}s", flush=True)


if __name__ == "__main__":
    main()

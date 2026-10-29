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
LOCAL_OPERATORS = {
    "rms_norm": ("elementwise.py", "rms_norm"),
    "clipped_swiglu": ("elementwise.py", "clipped_swiglu"),
    "mxfp4_swiglu": ("elementwise.py", "mxfp4_swiglu"),
    "swa": ("swa.py", "swa_mla"),
    "draft_swa": ("swa.py", "draft_swa"),
    "draft_window": ("draft_window.py", "draft_window"),
    "mhc_project": ("mhc_project.py", "mhc_project"),
    "mhc_combine_norm": ("mhc.py", "mhc_combine_norm"),
    "mhc_post": ("mhc.py", "mhc_post"),
    "mhc_collapse": ("mhc.py", "mhc_collapse"),
    "dense_projection": ("projection.py", "dense_projection"),
    "wo_a_projection": ("projection.py", "wo_a_projection"),
    "mxfp4_gemm": ("mxfp4.py", "mxfp4_gemm"),
    "mxfp4_grouped_gemm": ("mxfp4.py", "mxfp4_grouped_gemm"),
    "mxfp4_grouped_gemm_metadata": ("mxfp4.py", "mxfp4_grouped_gemm_metadata"),
}


def build_operator(name, output, *, force=False, **parameters):
    """Build one specialization under AscendFlow's 300 s process-group limit.

    Attention specializes B/T; page-table and physical pool capacities are runtime
    dimensions inferred from input tensors. Legacy capacity arguments
    are accepted and discarded before computing the artifact cache key.
    elementwise, mHC and projections use dynamic M. Attention sources and helpers
    live under this package's ascendflow_ops directory.
    Explicit builds require this repository's AscendFlow worktree, xdsl and CANN.
    Loading an artifact needs only ascendflow's runtime and Torch/Torch-NPU.
    """
    from deepseek_v4_1_kernels.builders.cache import cached_build

    parameters = {**specialization(name), **parameters}
    if name in {"swa", "c1", "c2"}:
        for capacity in (
            "MAX_SEQ",
            "TABLE_PAGES",
            "ORI_TABLE_PAGES",
            "CMP_TABLE_PAGES",
        ):
            parameters.pop(capacity, None)
    if name == "swa":
        parameters.pop("BLOCKS", None)
    elif name in {"c1", "c2"}:
        parameters.pop("ORI_BLOCKS", None)
        parameters.pop("CMP_BLOCKS", None)
    elif name == "draft_window":
        parameters.pop("PAGES", None)
        parameters.pop("COLUMNS", None)
    if name in LOCAL_OPERATORS:
        filename, entry = LOCAL_OPERATORS[name]
        source = ROOT / "ascendflow_ops" / filename
    elif name in {"c1", "c2"}:
        source, entry = ROOT / "ascendflow_ops/sparse_attention.py", "sparse_mla"
        ratio = 1 if name == "c1" else 2
        if "RATIO" in parameters and parameters["RATIO"] != ratio:
            raise ValueError("attention name and RATIO disagree")
        parameters["RATIO"] = ratio
        if str(parameters.get("DTYPE", "bf16")) != "bf16":
            raise ValueError("V4.1 attention cache and compute storage must use BF16")
        parameters["DTYPE"] = "bf16"
        parameters.setdefault("T", 6)
        parameters.setdefault("B", 1)
    else:
        raise ValueError(f"unknown AscendFlow operator: {name}")

    # Capture local operator policy only during the explicit bounded build.
    def compile_one(directory):
        import ascendflow
        from ascendflow.build import build_file

        if Path(ascendflow.__file__).resolve().parent != (COMPILER / "src").resolve():
            raise RuntimeError(
                "builds require the editable AscendFlow worktree; see docs/build.md"
            )
        # Projection still imports the compiler example's grouped-GEMM helper.
        # Attention has no dependency on that example search path.
        path = sys.path[:]
        try:
            if source.name == "projection.py":
                sys.path.insert(0, str(COMPILER))
            build_file(
                source,
                directory,
                entry=entry,
                parameters=parameters,
                shared=True,
                timeout_s=300,
            )
        finally:
            sys.path[:] = path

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
    "draft_window",
    "mhc_project",
    "mhc_combine_norm",
    "mhc_post",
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
    parser.add_argument(
        "--max-seq",
        type=int,
        default=V41.wo_k,
        help="legacy option; attention capacity is runtime",
    )
    parser.add_argument("--original-blocks", type=int, default=32)
    parser.add_argument("--compressed-blocks", type=int, default=32)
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
            args.original_blocks,
            args.compressed_blocks,
        )
        < 1
    ):
        parser.error("jobs, batch, tokens and block capacities must be positive")
    if args.window_capacity < 128 or args.window_capacity % 128:
        parser.error("window-capacity must be a positive multiple of 128")
    if min(args.k, args.columns, args.wo_k, args.wo_rank, args.wo_groups) < 1:
        parser.error("projection dimensions must be positive")
    if args.one:
        parameters = {}
        if args.one in ("swa", "c1", "c2"):
            parameters = {"B": args.batch, "T": args.tokens}
            parameters.update(
                {"BLOCKS": args.original_blocks}
                if args.one == "swa"
                else {
                    "ORI_BLOCKS": args.original_blocks,
                    "CMP_BLOCKS": args.compressed_blocks,
                }
            )
        elif args.one == "draft_swa":
            parameters = {"B": args.batch, "T": args.tokens, "S": args.window_capacity}
        elif args.one == "draft_window":
            parameters = {
                "B": args.batch,
                "S": args.window_capacity,
                "PAGES": args.original_blocks,
                "COLUMNS": args.max_seq // 128,
            }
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

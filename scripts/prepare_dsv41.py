"""Explicitly build V4.1 target/draft attention before starting SGLang.

Run with the independent compiler venv. Request/token counts and physical cache
capacities are runtime dimensions; no query buckets are built.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from ascendflow.runtime.torch import read_metadata

from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.config import V41


def build(task):
    name, destination, parameters = task
    record = build_operator(name, destination, **parameters)
    return f"{name}: {parameters} {record['library']}"


def check_artifact(task):
    name, destination, _ = task
    entry = {"swa": "swa_mla", "c1": "sparse_mla", "c2": "sparse_mla"}.get(name, name)
    library = (destination / f"{entry}.so").resolve(strict=True)
    metadata = read_metadata(library, entry)
    required = {
        "swa": {"B", "T", "CU", "TABLE_PAGES"},
        "c1": {"B", "T", "CU", "ORI_TABLE_PAGES", "CMP_TABLE_PAGES"},
        "c2": {"B", "T", "CU", "ORI_TABLE_PAGES", "CMP_TABLE_PAGES"},
        "draft_swa": {"B", "T", "CU", "COLUMNS"},
    }.get(name, set())
    dynamic = {p["name"] for p in metadata["parameters"]}
    if not required.issubset(dynamic):
        raise ValueError(
            f"{library}: rebuild with runtime page-table dimensions {sorted(required)}"
        )
    if name == "wo_a_projection":
        weight = next(t for t in metadata["tensors"] if t["name"] == "W")
        if weight["shape"] != [8, 1024, 4096]:
            raise ValueError(f"{library}: rebuild checkpoint-layout wo_a")
    return library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--draft-output", type=Path, help="default: sibling sglang_draft directory"
    )
    parser.add_argument("--draft-block-size", type=int, default=5)
    parser.add_argument(
        "--projection-output",
        type=Path,
        help="default: sibling af/compressor_projection directory",
    )
    parser.add_argument(
        "--wo-a-output", type=Path, help="default: sibling af/wo_a_projection directory"
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate compiled ABIs without compiling or initializing an NPU",
    )
    args = parser.parse_args()
    if min(args.jobs, args.draft_block_size) < 1:
        parser.error("positive geometry required")
    draft_root = args.draft_output or args.output.parent / "sglang_draft"
    projection_root = (
        args.projection_output or args.output.parent / "af/compressor_projection"
    )
    wo_a_root = args.wo_a_output or args.output.parent / "af/wo_a_projection"
    window = ((128 + args.draft_block_size + 127) // 128) * 128
    tasks = [("swa", args.output / "swa", {})]
    tasks += [(name, args.output / (name + ("_single" if reuse else "")),
               {"WINDOW_RING": reuse}) for name in ("c1", "c2") for reuse in (False, True)]
    tasks += [("draft_swa", draft_root, {"S": window})]

    tasks += [
        (
            "dense_projection",
            projection_root,
            {"K": V41.hidden, "COLUMNS": V41.head_dim, "OUT_DTYPE": "f32"},
        )
    ]

    tasks.append(
        (
            "wo_a_projection",
            wo_a_root,
            {"GROUP_COUNT": V41.wo_groups, "K": V41.wo_k, "RANK": V41.wo_rank},
        )
    )

    if args.check_only:
        for task in tasks:
            check_artifact(task)
        return

    # The builder temporarily adjusts sys.path. Isolate each compiler process
    # rather than sharing that state between build threads.
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=get_context("spawn")
    ) as executor:
        for result in executor.map(build, tasks):
            print(result, flush=True)


if __name__ == "__main__":
    main()

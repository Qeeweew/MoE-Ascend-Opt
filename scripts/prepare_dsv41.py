"""Explicitly build V4.1 target/draft attention before starting SGLang.

Run with the independent compiler venv. Physical cache capacities are runtime
dimensions; bucket artifacts depend only on query geometry.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from deepseek_v4_1_kernels.builders.ascendflow import build_operator


def ced_token_buckets(batch, chunk=8192):
    """Deployment geometry only; no fixed request limit in the operator ABI."""
    capacity = min(batch * 128, chunk)
    buckets, rows = {capacity}, 128
    while rows <= capacity:
        buckets.add(rows)
        rows *= 2
    return sorted(buckets)


def build(task):
    name, destination, parameters = task
    record = build_operator(name, destination, **parameters)
    return f"{name}: {parameters} {record['library']}"


def check_artifact(task):
    name, destination, _ = task
    entry = {"swa": "swa_mla", "c1": "sparse_mla", "c2": "sparse_mla"}.get(name, name)
    library = (destination / f"{entry}.so").resolve(strict=True)
    loaded = ctypes.CDLL(str(library))
    query = getattr(loaded, f"kernel_metadata_{entry}")
    query.restype = ctypes.c_char_p
    metadata = json.loads(query())
    required = {"swa": {"TABLE_PAGES"}, "c1": {"ORI_TABLE_PAGES", "CMP_TABLE_PAGES"},
                "c2": {"ORI_TABLE_PAGES", "CMP_TABLE_PAGES"}, "draft_window": {"COLUMNS"}}.get(name, set())
    dynamic = {p["name"] for p in metadata["parameters"]}
    if not required.issubset(dynamic):
        raise ValueError(f"{library}: rebuild with runtime page-table dimensions {sorted(required)}")
    return library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        help="target buckets; default: verify buckets plus 128 and chunked-prefill-size",
    )
    parser.add_argument(
        "--draft-output", type=Path, help="default: sibling sglang_draft directory"
    )
    parser.add_argument("--draft-block-size", type=int, default=5)
    parser.add_argument(
        "--projection-output",
        type=Path,
        help="default: sibling af/compressor_projection directory",
    )
    parser.add_argument("--max-seq", type=int, help="legacy option, ignored: context capacity is runtime")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--enable-decoder-swa-bounded-replay", action="store_true",
                        help="also build/check bounded late-layer query buckets")
    parser.add_argument("--enable-encoder-swa-bounded-replay", action="store_true",
                        help="reserved until request-window attention ABI is integrated")
    parser.add_argument("--check-only", action="store_true", help="validate compiled ABIs without compiling or initializing an NPU")
    args = parser.parse_args()
    if args.enable_encoder_swa_bounded_replay:
        parser.error("910B request-window attention ABI is not integrated yet (M2/M3)")
    if args.tokens is None:
        args.tokens = [
            (args.draft_block_size + 1) * b for b in range(1, args.batch + 1)
        ] + [128, args.chunked_prefill_size]
    args.tokens = sorted(set(args.tokens))
    if (
        min(args.batch, args.jobs, args.draft_block_size, args.chunked_prefill_size, *args.tokens) < 1
    ):
        parser.error("positive geometry required")
    if args.enable_decoder_swa_bounded_replay:
        args.tokens = sorted(set(args.tokens) | set(ced_token_buckets(args.batch, args.chunked_prefill_size)))
    draft_root = args.draft_output or args.output.parent / "sglang_draft"
    projection_root = (
        args.projection_output or args.output.parent / "af/compressor_projection"
    )
    window = ((128 + args.draft_block_size + 127) // 128) * 128
    tasks = [
        (
            name,
            args.output / f"b{args.batch}_t{t}" / name,
            {"B": args.batch, "T": t},
        )
        for t in args.tokens
        for name in ("swa", "c1", "c2")
    ]
    tasks += [("draft_window", draft_root / "window", {"B": args.batch, "S": window})]
    tasks += [
        (
            "draft_swa",
            draft_root / f"t{args.draft_block_size * b}",
            {"B": args.batch, "T": args.draft_block_size * b, "S": window},
        )
        for b in range(1, args.batch + 1)
    ]

    tasks += [
        (
            "dense_projection",
            projection_root / "dense_projection",
            {"K": 5120, "COLUMNS": 512, "OUT_DTYPE": "f32"},
        )
    ]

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

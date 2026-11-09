"""Build native V4.1 host components and verify immutable source publications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepseek_v4_1_kernels.builders.common import _hash
from deepseek_v4_1_kernels.builders.native import COMPONENTS, LIBRARY, build_native
from deepseek_v4_1_kernels.paths import ROOT


def check_artifact(directory, components):
    """Check the published immutable library without Torch or NPU initialization."""
    directory = directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    library = (directory / LIBRARY).resolve(strict=True)
    if (
        str(library) != manifest["library"]
        or _hash(library) != manifest["library_sha256"]
    ):
        raise ValueError(
            "native publication identity changed; rebuild before deployment"
        )
    missing = set(components) - set(manifest["components"])
    if missing:
        raise ValueError(f"native library is missing components: {sorted(missing)}")
    for relative, digest in manifest["sources"].items():
        source = ROOT / relative
        if not source.is_file() or _hash(source) != digest:
            raise ValueError(f"native source changed since publication: {source}")
    return library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/native")
    parser.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=COMPONENTS
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        print(check_artifact(args.output, args.components), flush=True)
    else:
        build_native(args.output, components=args.components, jobs=args.jobs)


if __name__ == "__main__":
    main()

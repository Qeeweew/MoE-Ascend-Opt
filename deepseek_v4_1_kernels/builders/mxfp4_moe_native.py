"""Independent, device-free CMake build of the experimental native MXFP4 MoE.

Every source revision builds in a distinct directory. Successful shared
libraries are published by content hash and are never overwritten.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from deepseek_v4_1_kernels.builders.common import _hash, _write_json, run
from deepseek_v4_1_kernels.paths import CANN, ROOT

LIBRARY = "libdsv41_native_mxfp4.so"
SOURCE = ROOT / "native/mxfp4_moe"
FEATURES = ("wide_panel", "auto_bn256")


def build(output=None, *, catlass=None, jobs=2, features=()):
    output = Path(output or ROOT / "build/native_mxfp4_moe").resolve()
    catlass = Path(catlass or ROOT.parent / "reference/catlass").resolve()
    if jobs < 1 or not (catlass / "include/catlass/catlass.hpp").exists():
        raise ValueError("jobs >= 1 and a Catlass source checkout required")
    features = sorted(set(features))
    if set(features) - set(FEATURES):
        raise ValueError(f"features must be selected from {FEATURES}")
    if "auto_bn256" in features and "wide_panel" not in features:
        raise ValueError("auto_bn256 requires wide_panel")
    sources = {
        str(p.relative_to(SOURCE)): _hash(p)
        for p in sorted(SOURCE.rglob("*"))
        if p.is_file() and p.suffix in {".h", ".cpp", ".asc", ".txt"}
    }
    revision = subprocess.check_output(
        ["git", "-C", str(catlass), "rev-parse", "HEAD"], text=True
    ).strip()
    identity = {
        "sources": sources,
        "catlass": str(catlass),
        "catlass_revision": revision,
        "cann": str(CANN),
        "features": features,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        workspace = output / "cmake" / key
        workspace.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        run(
            [
                "cmake",
                "-S",
                str(SOURCE),
                "-B",
                str(workspace),
                f"-DCANN_ROOT={CANN}",
                f"-DCATLASS_ROOT={catlass}",
                "-DCMAKE_BUILD_TYPE=Release",
                *[
                    f"-DDSV41_NATIVE_{feature.upper()}={'ON' if feature in features else 'OFF'}"
                    for feature in FEATURES
                ],
            ],
            workspace / "configure.log",
            started + 600,
        )
        run(
            ["cmake", "--build", str(workspace), "--parallel", str(jobs)],
            workspace / "build.log",
            time.monotonic() + 1200,
        )
        for name, digest in sources.items():
            if _hash(SOURCE / name) != digest:
                raise RuntimeError(
                    "native sources changed during compilation; rerun before publication"
                )
        binary = workspace / LIBRARY
        digest = _hash(binary)
        target = output / "versions" / digest / LIBRARY
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if _hash(target) != digest:
                raise RuntimeError(f"immutable binary has been modified: {target}")
        else:
            temporary = target.with_name(f".{LIBRARY}.{os.getpid()}.tmp")
            shutil.copy2(binary, temporary)
            temporary.replace(target)
        _write_json(
            output / "manifest.json",
            dict(
                identity,
                library=str(target),
                library_sha256=digest,
                seconds=time.monotonic() - started,
                format=1,
            ),
        )
    print(target, flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--catlass", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--features", nargs="*", choices=FEATURES, default=[])
    args = parser.parse_args()
    build(args.output, catlass=args.catlass, jobs=args.jobs, features=args.features)


if __name__ == "__main__":
    main()

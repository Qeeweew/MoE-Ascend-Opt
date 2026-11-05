"""CMake builds one Torch-NPU extension; publish immutable binaries atomically."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path

from deepseek_v4_1_kernels.builders.common import (
    MAX_BUILD_SECONDS,
    _hash,
    _write_json,
    run,
)
from deepseek_v4_1_kernels.paths import CANN, ROOT

LIBRARY = "libdsv41_kernels.so"
COMPONENTS = (
    "engram",
    "qli",
    "engram_ops",
    "position_quant",
    "compressor",
    "router",
    "ced",
    "fp8_weight",
    "dspark_schedule",
    "mxfp4_prefill",
    "moe_routes",
    "mxfp4_weight",
    "grouped_gemm_metadata",
    "quant_grouped_gemm",
)


def _sources():
    paths = [ROOT / "CMakeLists.txt"]
    paths.extend(p for p in (ROOT / "native").rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): _hash(p) for p in sorted(paths)}


def build_native(
    output=ROOT / "build/native", *, components=None, jobs=2, force=False,
    mxfp4_fp16_scales=False,
):
    """CMake owns dependency tracking, incremental compilation and linking.

    A subset updates the previously selected components. Publication happens
    only after a successful build with unchanged sources; existing processes
    keep their loaded version until restart (Torch registrations are global).
    """
    names = tuple(dict.fromkeys(COMPONENTS if components is None else components))
    if not names or any(name not in COMPONENTS for name in names) or jobs < 1:
        raise ValueError(f"choose components from {COMPONENTS}, jobs >= 1")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    with (output / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        renamed = {
            "mxfp4_routes": "moe_routes",
            "mxfp4_metadata": "grouped_gemm_metadata",
        }
        retained = {renamed.get(name, name) for name in previous.get("components", ())}
        names = sorted(set(names) | (retained & set(COMPONENTS)))
        sources = _sources()
        workspace = output / "cmake"
        started = time.monotonic()
        run(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(workspace),
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DCANN_ROOT={CANN}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DDSV41_COMPONENTS=" + ";".join(names),
                f"-DDSV41_MXFP4_FP16_SCALES={'ON' if mxfp4_fp16_scales else 'OFF'}",
            ],
            output / "configure.log",
            started + MAX_BUILD_SECONDS,
        )
        command = ["cmake", "--build", str(workspace), "--parallel", str(jobs)]
        if force:
            command.append("--clean-first")
        # Each BM is a separate compiler target with three default weight/scale
        # combinations. Budget a bounded compiler interval per parallel wave.
        waves = (3 + jobs - 1) // jobs if "quant_grouped_gemm" in names else 1
        run(command, output / "build.log", time.monotonic() + MAX_BUILD_SECONDS * waves)
        if _sources() != sources:
            raise RuntimeError("sources changed during build; rerun before publishing")
        target = workspace / LIBRARY
        digest = _hash(target)
        immutable = output / "versions" / digest / LIBRARY
        immutable.parent.mkdir(parents=True, exist_ok=True)
        if immutable.exists():
            if _hash(immutable) != digest:
                raise RuntimeError(f"modified immutable extension: {immutable}")
        else:
            temporary = immutable.with_suffix(".tmp")
            shutil.copy2(target, temporary)
            temporary.replace(immutable)
        alias = output / LIBRARY
        temporary = alias.with_name(f".{LIBRARY}.{os.getpid()}.tmp")
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(os.path.relpath(immutable, output))
        temporary.replace(alias)
        _write_json(
            manifest,
            {
                "schema": 3,
                "library": str(immutable),
                "library_sha256": digest,
                "components": names,
                "features": {"mxfp4_fp16_scales": bool(mxfp4_fp16_scales)},
                "sources": sources,
                "seconds": time.monotonic() - started,
            },
        )
    print(f"Torch-NPU extension: {immutable}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/native")
    parser.add_argument("--components", nargs="+", choices=COMPONENTS)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--enable-mxfp4-fp16-scales", action="store_true",
        help="compile optional MXFP4 FP16-scale reference kernels",
    )
    args = parser.parse_args(argv)
    build_native(
        args.output, components=args.components, jobs=args.jobs, force=args.force,
        mxfp4_fp16_scales=args.enable_mxfp4_fp16_scales,
    )


if __name__ == "__main__":
    main()

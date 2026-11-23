"""Build the offload prefill component using SGLang's shared DeepJIT host code."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from sglang.srt.hardware_backend.npu.dsv41.kernels.builders.common import _hash, run
from sglang.srt.hardware_backend.npu.dsv41.kernels.paths import ROOT as SGLANG_KERNELS, deepjit_root

from moe_ascend_npu.offload.native import LIBRARY

ROOT = Path(__file__).resolve().parents[2]


def build(output, jobs=2):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = {"CMakeLists.txt": ROOT / "CMakeLists.txt"}
        files.update({str(p.relative_to(ROOT)): p for p in (ROOT / "native").rglob("*") if p.is_file()})
        for name in ("jit.h", "jit.cpp", "torch.h", "actual_entry.h", "arch2201.h"):
            files["native/common/" + name] = SGLANG_KERNELS / "native/common" / name
        sources = {name: _hash(p) for name, p in sorted(files.items())}
        vendor = deepjit_root()
        vendor_hashes = {str(p.relative_to(vendor)): _hash(p) for p in sorted(vendor.rglob("*")) if p.is_file()}
        signature = hashlib.sha256(json.dumps([sources, vendor_hashes], sort_keys=True).encode()).hexdigest()
        snapshot = output / "sources" / signature
        if not snapshot.exists():
            snapshot.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=snapshot.parent) as temporary:
                staging = Path(temporary) / "source"
                for name, path in files.items():
                    target = staging / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                staging.rename(snapshot)
        workspace = output / "cmake" / signature
        deadline = time.monotonic() + 600
        run(["cmake", "-S", str(snapshot), "-B", str(workspace),
             "-DCMAKE_CXX_COMPILER=" + os.environ.get("CXX", "g++-13"),
             "-DPython3_EXECUTABLE=" + sys.executable, "-DDEEPJIT_ROOT=" + str(vendor)],
            output / "configure.log", deadline)
        run(["cmake", "--build", str(workspace), "-j", str(jobs)], output / "build.log", deadline)
        library = workspace / LIBRARY
        digest = _hash(library)
        publication = hashlib.sha256(f"{signature}:{digest}".encode()).hexdigest()
        release = output / "versions" / publication
        release.parent.mkdir(exist_ok=True)
        if not release.exists():
            with tempfile.TemporaryDirectory(dir=release.parent) as temporary:
                staging = Path(temporary) / "publication"
                staging.mkdir()
                shutil.copyfile(library, staging / LIBRARY)
                shutil.copytree(snapshot, staging / "source")
                manifest = {"signature": signature, "library_sha256": digest,
                            "snapshot": sources, "deepjit": vendor_hashes,
                            "sglang_kernels": str(SGLANG_KERNELS)}
                (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                staging.rename(release)
        temporary = output / f".{LIBRARY}.{os.getpid()}"
        temporary.symlink_to(release / LIBRARY)
        temporary.replace(output / LIBRARY)
        return release / LIBRARY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/prefill")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print(build(args.output, args.jobs), flush=True)


if __name__ == "__main__":
    main()

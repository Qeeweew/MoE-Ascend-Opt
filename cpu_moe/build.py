"""Build MXFP4 into a private workspace and publish an immutable extension."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "build/cpu")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        env = dict(os.environ, MAX_JOBS=str(args.jobs),
                   NANOVLLM_BUILD_NPU="0" if args.cpu_only else "1")
        workspace = output / "workspace" / ("cpu" if args.cpu_only else "npu")
        subprocess.run([sys.executable, "setup.py", "build_ext", "--build-lib",
                        str(workspace / "lib"), "--build-temp",
                        str(workspace / "temp")], cwd=root, env=env, check=True)
        library, = (workspace / "lib").glob("nanovllm_ext*.so")
        source_files = [root / "setup.py", root / "build.py", *sorted((root / "src").rglob("*"))]
        sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in source_files if p.suffix in (".h", ".cpp", ".py")}
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        signature = hashlib.sha256(json.dumps([sources, digest, args.cpu_only], sort_keys=True).encode()).hexdigest()
        release = output / "versions" / signature
        release.parent.mkdir(exist_ok=True)
        if not release.exists():
            with tempfile.TemporaryDirectory(dir=release.parent) as temporary:
                staging = Path(temporary) / "publication"
                staging.mkdir()
                shutil.copyfile(library, staging / library.name)
                (staging / "manifest.json").write_text(json.dumps({
                    "library": library.name, "sha256": digest, "sources": sources,
                    "with_npu": not args.cpu_only}, indent=2) + "\n")
                staging.rename(release)
        temporary = output / f".current.{os.getpid()}"
        temporary.symlink_to(release, target_is_directory=True)
        temporary.replace(output / "current")
        print(release / library.name, flush=True)


if __name__ == "__main__":
    main()

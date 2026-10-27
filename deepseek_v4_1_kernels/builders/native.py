"""Incremental, component-local builds; no framework imports or installation.

Published libraries live at immutable content-addressed paths. The convenient
libdsv41_*.so symlinks only select a version: runtimes should resolve them before
dlopen so rebuilding cannot replace a library already used by a graph.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deepseek_v4_1_kernels.paths import ROOT

CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0"))
COMPONENTS = {
    "engram": "engram.asc",
    "qli": "qli.asc",
    "schedule": "qli_schedule.cpp",
    "engram_ops": "engram_ops.asc",
    "position_quant": "position_quant.asc",
    "compressor": "compressor.asc",
    "mhc": "mhc.asc",
    "draft_window": "draft_window.asc",
    "router": "router.asc",
    "ced": "ced.asc",
    "fp8_weight": "fp8_weight.asc",
    "dspark_schedule": "dspark_schedule.asc",
    "mxfp4_prefill": "mxfp4_prefill.asc",
}
from deepseek_v4_1_kernels.builders.common import (
    MAX_BUILD_SECONDS,
    _hash,
    _write_json,
    run,
)


def _local_dependencies(source):
    """Follow project quoted includes, leaving the versioned SDK in its own key."""
    seen = set()
    pending = [source.resolve()]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for include in re.findall(
            r'^\s*#\s*include\s*"([^"\n]+)"', path.read_text(), re.MULTILINE
        ):
            for candidate in (path.parent / include, ROOT / "native" / include):
                if candidate.is_file():
                    pending.append(candidate.resolve())
                    break
    return {str(path.relative_to(ROOT)): _hash(path) for path in sorted(seen)}


def _recipe(name):
    source = ROOT / "native" / COMPONENTS[name]
    if source.suffix == ".cpp":
        compiler = Path(shutil.which("g++") or "g++").resolve()
        flags = ["-O2", "-std=c++17", "-fPIC", "-shared"]
        sdk = {}
    else:
        compiler = (CANN / "tools/bisheng_compiler/bin/bisheng").resolve()
        flags = [
            "-O2",
            "-fPIC",
            "-std=c++17",
            "--npu-arch=dav-2201",
            "-I" + str(CANN / "asc/include"),
            "-I" + str(CANN / "include"),
            "-I" + str(ROOT / "native"),
            "-shared",
        ]
        sdk = {
            str(p.resolve()): _hash(p)
            for p in sorted((CANN / "include/version").glob("*.h"))
        }
    stat = compiler.stat()
    inputs = {
        "schema": 1,
        "component": name,
        "flags": flags,
        "compiler": {
            "path": str(compiler),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "sdk_versions": sdk,
        "dependencies": _local_dependencies(source),
        "builder_sha256": _hash(Path(__file__)),
        "build_common_sha256": _hash(Path(__file__).with_name("common.py")),
    }
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return source, compiler, flags, inputs, key


def _build_component(name, output, force):
    source, compiler, flags, inputs, key = _recipe(name)
    directory = output / "cache" / name / key
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Locks belong to the build directory, never /tmp; different components
    # can compile concurrently without sharing mutable intermediate files.
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record_path = directory / "record.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        valid = (
            not force
            and record is not None
            and Path(record["library"]).is_file()
            and _hash(Path(record["library"])) == record["library_sha256"]
        )
        if valid:
            record = {
                **record,
                "cache_hit": True,
                "lookup_seconds": time.monotonic() - started,
            }
        else:
            with tempfile.TemporaryDirectory(
                prefix="compile-", dir=directory
            ) as temporary:
                target = Path(temporary) / f"libdsv41_{name}.so"
                command = [str(compiler), *flags, str(source), "-o", str(target)]
                log = output / f"{name}.log"
                run(command, log, time.monotonic() + MAX_BUILD_SECONDS)
                if _recipe(name)[-1] != key:
                    raise RuntimeError(
                        f"{name}: build inputs changed during compilation; rerun"
                    )
                digest = _hash(target)
                immutable = directory / digest / target.name
                immutable.parent.mkdir(exist_ok=True)
                if immutable.exists():
                    if _hash(immutable) != digest:
                        raise RuntimeError(
                            f"content-addressed artifact was modified: {immutable}"
                        )
                else:
                    target.replace(immutable)
                record = {
                    "name": name,
                    "input_key": key,
                    "inputs": inputs,
                    "command": command,
                    "library": str(immutable),
                    "library_sha256": digest,
                    "seconds": time.monotonic() - started,
                    "cache_hit": False,
                }
                _write_json(record_path, record)
        alias = output / f"libdsv41_{name}.so"
        link = alias.with_name(alias.name + f".{os.getpid()}.tmp")
        link.unlink(missing_ok=True)
        link.symlink_to(os.path.relpath(record["library"], output))
        link.replace(alias)
        manifests = output / "manifests"
        manifests.mkdir(exist_ok=True)
        _write_json(manifests / f"{name}.json", record)
        print(
            f"{'cached' if valid else 'built'} {name}: {record['library']}", flush=True
        )
        return record


def build_native(output=ROOT / "build/native", *, components=None, jobs=2, force=False):
    """Build requested components; return the directory containing stable aliases."""
    names = tuple(dict.fromkeys(components if components is not None else COMPONENTS))
    if not names or any(name not in COMPONENTS for name in names) or jobs < 1:
        raise ValueError(
            f"choose nonempty components from {tuple(COMPONENTS)}, jobs >= 1"
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=min(jobs, len(names))) as executor:
        # Consume every result so a failure cannot be reported as a successful build.
        results = [
            executor.submit(_build_component, name, output, force) for name in names
        ]
        errors = []
        for future in results:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001 - inspect every completed component before failing
                errors.append(error)
        if errors:
            raise RuntimeError("\n".join(str(error) for error in errors)) from errors[0]
    _write_json(
        output / "manifest.json",
        {
            "schema": 1,
            "components": {
                p.stem: json.loads(p.read_text())
                for p in sorted((output / "manifests").glob("*.json"))
            },
        },
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "build/native")
    parser.add_argument("--components", nargs="+", choices=tuple(COMPONENTS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    build_native(
        args.output, components=args.components, jobs=args.jobs, force=args.force
    )


if __name__ == "__main__":
    main()

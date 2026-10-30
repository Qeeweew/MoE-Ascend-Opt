"""Explicit offline artifact cache; never called by operator forward methods."""

from __future__ import annotations

import ast
import fcntl
import importlib.metadata
import json
import os
import tempfile
import time
from pathlib import Path

from deepseek_v4_1_kernels.builders.common import _hash, _write_json
from deepseek_v4_1_kernels.paths import CANN, ROOT

COMPILER = ROOT.parent / "AscendFlow"


def _dsl_dependencies(source):
    """Follow local Python helper imports without hashing unrelated operators."""
    seen, pending = set(), [Path(source).resolve()]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [
                    node.module,
                    *(node.module + "." + alias.name for alias in node.names),
                ]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            for module in modules:
                if module == "examples" or module.startswith("examples."):
                    raise ValueError(
                        "operator DSL helpers must be owned by this project, not compiler examples"
                    )
                if module.startswith("deepseek_v4_1_kernels."):
                    candidate = ROOT.joinpath(*module.split(".")[1:])
                else:
                    continue
                for resolved in (
                    candidate.with_suffix(".py"),
                    candidate / "__init__.py",
                ):
                    if resolved.is_file():
                        pending.append(resolved.resolve())
                        break
    return seen


def _inputs(source, entry, parameters):
    # Include the compiler implementation and imported DSL helpers, not only
    # the top-level operator. Changes to lowering/synchronization invalidate it.
    paths = _dsl_dependencies(source) | {
        Path(__file__).with_name("ascendflow.py"),
        Path(__file__).with_name("common.py"),
        Path(__file__),
    }
    paths.update(
        p
        for p in (COMPILER / "src").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    paths.add(COMPILER / "pyproject.toml")
    executable = (CANN / "tools/bisheng_compiler/bin/bisheng").resolve()
    stat = executable.stat()
    return {
        "schema": 1,
        "entry": entry,
        "parameters": parameters,
        "target": "dav-2201",
        "shared": True,
        "sources": {str(p): _hash(p) for p in sorted(paths)},
        "packages": {p: importlib.metadata.version(p) for p in ("xdsl", "z3-solver")},
        "compiler": {
            "path": str(executable),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "sdk_versions": {
            str(p): _hash(p) for p in sorted((CANN / "include/version").glob("*.h"))
        },
    }


def cached_build(name, source, entry, output, parameters, compile_one, *, force=False):
    """Run compile_one(new_directory), then publish a stable library symlink.

    Each build gets a permanently unique directory, so a forced rebuild cannot
    overwrite a library already loaded in a process or captured by a Graph.
    Failed build directories retain compiler diagnostics; the old alias stays.
    """
    import hashlib

    output = Path(output).resolve()
    inputs = _inputs(source, entry, parameters)
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    directory = output / "cache" / key
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "record.json"
        record = json.loads(path.read_text()) if path.exists() else None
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
            # Do not rename after compilation: compiler reports reference their
            # own final paths, and continue to do so when a newer build appears.
            target = Path(tempfile.mkdtemp(prefix="artifact-", dir=directory))
            compile_one(target)
            if _inputs(source, entry, parameters) != inputs:
                raise RuntimeError("AscendFlow inputs changed during build; rerun")
            library = target / f"{entry}.so"
            record = {
                "operator": name,
                "entry": entry,
                "parameters": parameters,
                "input_key": key,
                "inputs": inputs,
                "library": str(library),
                "library_sha256": _hash(library),
                "seconds": time.monotonic() - started,
                "cache_hit": False,
            }
            _write_json(path, record)
        alias = output / f"{entry}.so"
        link = output / f".{entry}.{os.getpid()}.tmp"
        link.unlink(missing_ok=True)
        link.symlink_to(os.path.relpath(record["library"], output))
        link.replace(alias)
        _write_json(output / "operator.json", record)
    print(f"{'cached' if valid else 'built'} {name}: {record['library']}", flush=True)
    return record

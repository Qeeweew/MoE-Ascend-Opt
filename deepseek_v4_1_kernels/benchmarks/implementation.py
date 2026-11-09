"""Test-only selection of a complete historical operator package, in a fresh process."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path


def harness_identity():
    package = Path(__file__).resolve().parents[1]
    files = sorted(path for directory in ("benchmarks", "tests/references", "tests/support")
                   for path in (package / directory).rglob("*.py"))
    return {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


def python_identity(root):
    if root is None:
        return None
    root = Path(root).resolve(strict=True)
    for directory in ("ops", "runtime"):
        if not (root / directory).is_dir():
            raise ValueError(f"implementation root requires {directory}")
    files = sorted(path for path in root.rglob("*.py")
                   if path.relative_to(root).parts[0] not in
                   {"tests", "benchmarks", ".venv", "build", "third_party"})
    return dict(root=str(root), files={str(path.relative_to(root)):
                hashlib.sha256(path.read_bytes()).hexdigest() for path in files})


def select(identity):
    """Keep the shared fixtures/references; use historical ops AND runtime/config."""
    if identity is None:
        return
    if python_identity(identity["root"]) != identity:
        raise ValueError("implementation Python sources changed after request")
    package = importlib.import_module("deepseek_v4_1_kernels")
    # Resolve shared references before changing the production package search path.
    for name in ("benchmarks", "tests", "tests.references", "tests.support"):
        shared = importlib.import_module("deepseek_v4_1_kernels." + name)
        shared.__path__ = list(shared.__path__)
    prefixes = tuple("deepseek_v4_1_kernels." + name for name in
                     ("ops", "runtime", "ascendflow_ops", "paths", "config"))
    if any(name == prefix or name.startswith(prefix + ".")
           for name in sys.modules for prefix in prefixes):
        raise RuntimeError("select the implementation before importing production modules")
    package.__path__ = [identity["root"]]


def loaded_identity():
    """Record actual imports/loaded AF libraries, plus the task cache inventory."""
    modules = {}
    products = {}
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("deepseek_v4_1_kernels.ops.", "deepseek_v4_1_kernels.runtime.",
                            "deepseek_v4_1_kernels.ascendflow_ops.", "ascendflow.")):
            source = getattr(module, "__file__", None)
            if source and Path(source).is_file():
                modules[name] = dict(path=str(Path(source).resolve()),
                                    sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    # The compiler publishes a ready record for each actual JIT specialization.
    import os
    cache = os.environ.get("ASCENDFLOW_CACHE_DIR")
    runtime = sys.modules.get("ascendflow.runtime.torch")
    loaded_libraries = getattr(runtime, "_LIBRARIES", {})
    loaded_paths = {str(Path(path).resolve()) for path in loaded_libraries}
    if cache and any(name.startswith("ascendflow.") for name in sys.modules):
        import json
        for ready in sorted(Path(cache).rglob("ready.json")):
            record = json.loads(ready.read_text())
            library = Path(record["library"])
            if str(library.resolve()) not in loaded_paths:
                continue
            if hashlib.sha256(library.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("AscendFlow compiled product changed")
            products[str(ready)] = record
    caches = {}
    for variable in ("ASCENDFLOW_CACHE_DIR", "DSV41_JIT_CACHE_DIR"):
        directory = os.environ.get(variable)
        if directory:
            caches[variable] = dict(root=str(Path(directory).resolve()), files={
                str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(directory).rglob("*"))
                if path.is_file() and path.suffix in {".json", ".so", ".asc", ".o", ".aibin"}})
    return dict(modules=modules, ascendflow_products=products, caches=caches,
                ascendflow_loaded_libraries=sorted(loaded_paths))

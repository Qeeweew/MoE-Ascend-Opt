"""Load only supplemental streaming primitives, alongside SGLang's dsv41 ops."""

import hashlib
import json
import os
from pathlib import Path
from threading import Lock

import torch

LIBRARY = "libmoe_offload_kernels.so"
_lock = Lock()
_loaded = None


def library_path(directory=None):
    root = directory or os.environ.get("MOE_OFFLOAD_NATIVE_DIR")
    if root is None:
        raise RuntimeError("set MOE_OFFLOAD_NATIVE_DIR; build with python -m moe_ascend_npu.build")
    return (Path(root) / LIBRARY).resolve(strict=True)


def load_library(directory=None):
    global _loaded
    with _lock:
        if directory is None and _loaded is not None:
            return torch.ops.moe_offload
        path = library_path(directory)
        if _loaded is not None:
            if path != _loaded:
                raise RuntimeError("restart before changing the offload native publication")
            return torch.ops.moe_offload
        manifest = json.loads((path.parent / "manifest.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["library_sha256"]:
            raise RuntimeError("offload native publication was modified")
        snapshot = path.parent / "source"
        for relative, digest in manifest["snapshot"].items():
            if hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"offload source snapshot was modified: {relative}")
        torch.ops.load_library(str(path))
        if torch.ops.moe_offload.abi() != 1:
            raise RuntimeError("incompatible offload ABI; rebuild")
        torch.ops.moe_offload.configure_jit(
            str(snapshot), manifest["signature"],
            os.environ.get("DSV41_JIT_CACHE_DIR", str(path.parents[2] / "jit-cache")),
        )
        _loaded = path
        return torch.ops.moe_offload

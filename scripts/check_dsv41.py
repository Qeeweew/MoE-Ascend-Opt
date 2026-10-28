"""Validate deployment libraries and CPU/pinned-memory ABIs before loading weights."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from deepseek_v4_1_kernels.config import V41
from deepseek_v4_1_kernels.paths import ROOT, native_library_path
from deepseek_v4_1_kernels.runtime.ascendflow import read_metadata


def main():
    expected = Path(os.environ["NANOVLLM_LIBRARY_DIR"]).resolve()
    spec = importlib.util.find_spec("nanovllm_ext")
    if spec is None or Path(spec.origin).parent.resolve() != expected:
        raise SystemExit(
            f"Build the CPU extension in {expected}; refusing a fallback nanovllm_ext"
        )

    import torch

    importlib.import_module("nanovllm_ext")
    import torch_npu  # noqa: F401

    from deepseek_v4_1_kernels.runtime.native import load_library
    from deepseek_v4_1_kernels.runtime.numa_pinned import (
        NumaPinnedBuffer,
        prefill_numa_node,
    )

    native = native_library_path()
    library = load_library(native)
    required = ("mhc_reduce_stats", "router_plan", "mxfp4_prefill_expert")
    for entry in required:
        getattr(library, entry)
    for entry in ("mhc_project", "mhc_combine_norm", "mhc_post", "mhc_collapse"):
        read_metadata(ROOT / "build/af" / entry / f"{entry}.so", entry)

    probe = torch.classes.nanovllm.MXFP4MoE(
        1, V41.hidden, V41.intermediate, 1, [0], 1, 10.0, True
    )
    if probe.packed_npu_abi() != 3:
        raise SystemExit("Rebuild the CPU extension: incompatible MXFP4 packed export")
    layout = probe.packed_layout()
    n, k, _, scale, *_ = layout[-7:]
    if scale + n * k // 32 != 3 * V41.hidden * V41.intermediate * 17 // 32:
        raise SystemExit("CPU extension has incompatible single-byte MXFP4 scales")

    enabled = os.environ["MOE_DSV41_NPU_PREFILL"]
    minimum = int(os.environ["DSV41_NPU_PREFILL_MIN_TOKENS"])
    tile = int(os.environ["DSV41_NPU_PREFILL_TILE_ROWS"])
    slots = int(os.environ["DSV41_NPU_PREFILL_TRANSFER_SLOTS"])
    if enabled not in ("0", "1") or minimum < 1 or tile < 1 or tile % 8 or slots < 2:
        raise SystemExit(
            "NPU prefill requires enable=0/1, threshold>0, tile%8=0 and slots>=2"
        )
    if enabled == "1":
        node = prefill_numa_node("npu:0")
        owner = NumaPinnedBuffer(65536, node)
        owner.close()
        print(
            f"NPU prefill: threshold={minimum}, tile={tile}, slots={slots}, pinned NUMA={node}",
            flush=True,
        )
    print(f"CPU extension: {Path(spec.origin).resolve()}", flush=True)
    print(f"Native kernels: {native}", flush=True)


if __name__ == "__main__":
    main()

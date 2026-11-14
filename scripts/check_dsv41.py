"""Validate deployment libraries and CPU/pinned-memory ABIs before loading weights."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

from deepseek_v4_1_kernels.config import V41
from deepseek_v4_1_kernels.paths import native_library_path


def check_cpu_offload(library):
    expected = Path(os.environ["NANOVLLM_LIBRARY_DIR"]).resolve()
    spec = importlib.util.find_spec("nanovllm_ext")
    if spec is None or Path(spec.origin).parent.resolve() != expected:
        raise SystemExit(
            f"Build the CPU extension in {expected}; refusing a fallback nanovllm_ext"
        )

    import torch

    importlib.import_module("nanovllm_ext")
    import torch_npu  # noqa: F401

    from deepseek_v4_1_kernels.runtime.numa_pinned import (
        NumaPinnedBuffer,
        prefill_numa_node,
    )

    probe = torch.classes.nanovllm.MXFP4MoE(
        1, V41.hidden, V41.intermediate, 1, [0], 1, 10.0, True
    )
    if probe.packed_npu_abi() != 4 or library.mxfp4_packed_abi() != 4:
        raise SystemExit(
            "Rebuild the CPU extension and native kernels: MXFP4 packed ABI must be 4"
        )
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
        _ = library.mxfp4_prefill_expert
        node = prefill_numa_node("npu:0")
        owner = NumaPinnedBuffer(65536, node)
        owner.close()
        print(
            f"NPU prefill: threshold={minimum}, tile={tile}, slots={slots}, pinned NUMA={node}",
            flush=True,
        )
    print(f"CPU extension: {Path(spec.origin).resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("cpu-offload", "8npu"), default="cpu-offload"
    )
    args = parser.parse_args()
    physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    count = 1 if args.mode == "cpu-offload" else 8
    if (
        len(physical) != count
        or len(set(physical)) != count
        or not all(p.isdigit() for p in physical)
    ):
        raise SystemExit(f"{args.mode} requires {count} distinct visible physical NPUs")
    from deepseek_v4_1_kernels.runtime.native import load_library

    try:
        library = load_library()
        for name in (
            "router",
            "fp8_weight",
            "rms_norm",
            "swiglu",
            "projection",
            "attention",
            "mhc_project",
            "mhc_stats",
            "mhc_combine",
            "mhc_post",
            "mhc_post_combine",
        ):
            getattr(library, name)
    except (RuntimeError, AttributeError) as error:
        raise SystemExit(
            f"{error}\nRebuild with: python -m deepseek_v4_1_kernels.build --backend native --jobs 2"
        ) from error
    if args.mode == "cpu-offload":
        check_cpu_offload(library)
    else:
        attn_dp = int(os.environ["DSV41_ATTN_DP_SIZE"])
        moe_ep = int(os.environ["DSV41_MOE_EP_SIZE"])
        if attn_dp not in (2, 4, 8) or moe_ep not in (1, 2, 4, 8):
            raise SystemExit("Unsupported attention DP or MoE EP")
        for name in (
            "route_gather",
            "route_combine",
            "route_bucket",
            "prepare_route_bucket",
            "mxfp4_pack",
        ):
            getattr(library, name)
        _ = library.quant_gmm_geometry
        print(
            f"Eight ranks: attention DP{attn_dp}/TP{8 // attn_dp}, MoE EP{moe_ep}/TP{8 // moe_ep}",
            flush=True,
        )
    w8a16 = os.environ["MOE_DSV41_W8A16"] == "1"
    if w8a16:
        # G256 quantization runs only while loading weights; forward consumes
        # BF16 activations directly and requires the new repacked-weight ABI.
        for name in ("w8a8_quantize", "w8a16", "prepare_w8a16"):
            getattr(library, name)
    try:
        if os.environ.get("DSV41_DRAFT_PAGE_METADATA_NATIVE") == "1":
            _ = library.draft_page_metadata
    except AttributeError as error:
        raise SystemExit(
            f"{error}\nRebuild the selected native library with page_metadata"
        ) from error
    print(
        f"Physical NPUs: {','.join(physical)}; W8A16 G256: target={int(w8a16)} "
        f"draft={int(w8a16 and os.environ.get('MOE_DSV41_DRAFT_W8A16', '1') == '1')} "
        f"shared={int(w8a16 and os.environ.get('MOE_DSV41_SHARED_W8A16', '1') == '1')}; "
        f"weight quantization={'ascendc, N16 repack' if w8a16 else 'disabled'}; dense activation quantization=disabled",
        flush=True,
    )
    print(f"Native kernels: {native_library_path()}", flush=True)


if __name__ == "__main__":
    main()

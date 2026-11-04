"""Validate deployment libraries and CPU/pinned-memory ABIs before loading weights."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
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
        for name in ("router_plan", "fp8_weight"):
            getattr(library, name)
    except (RuntimeError, AttributeError) as error:
        raise SystemExit(
            f"{error}\nRebuild with: python -m deepseek_v4_1_kernels.build --backend native --jobs 2"
        ) from error
    for dependency in ("ascendflow", "xdsl", "z3"):
        importlib.import_module(dependency)
    if shutil.which("bisheng") is None:
        raise SystemExit("JIT requires bisheng; source the CANN environment first")
    if args.mode == "cpu-offload":
        check_cpu_offload(library)
    else:
        attn_dp = int(os.environ["DSV41_ATTN_DP_SIZE"])
        moe_ep = int(os.environ["DSV41_MOE_EP_SIZE"])
        if attn_dp not in (2, 4, 8) or moe_ep not in (1, 2, 4, 8):
            raise SystemExit("Unsupported attention DP or MoE EP")
        for name in ("route_gather", "route_combine", "route_partition", "mxfp4_pack"):
            getattr(library, name)
        from deepseek_v4_1_kernels.builders.quant_grouped_gemm import verify_family

        moe_tp = 8 // moe_ep
        width = V41.intermediate // moe_tp
        root = os.environ.get("DSV41_QUANT_GMM_DIR")
        try:
            for k, n in ((V41.hidden, 2 * width), (width, V41.hidden)):
                print(
                    f"Ascend C MoE family: {verify_family(root, k=k, n=n)}", flush=True
                )
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(
                f"{error}\nPrebuild the complete native MoE with: "
                f"python -m deepseek_v4_1_kernels.builders.quant_grouped_gemm "
                f"--moe-tp {moe_tp}" + (f" --output {root}" if root else "")
            ) from error
        print(
            f"Eight ranks: attention DP{attn_dp}/TP{8 // attn_dp}, MoE EP{moe_ep}/TP{8 // moe_ep}",
            flush=True,
        )
    print(
        f"Physical NPUs: {','.join(physical)}; target W8A8 G256: {os.environ['MOE_DSV41_W8A8']}",
        flush=True,
    )
    print(f"Native kernels: {native_library_path()}", flush=True)


if __name__ == "__main__":
    main()

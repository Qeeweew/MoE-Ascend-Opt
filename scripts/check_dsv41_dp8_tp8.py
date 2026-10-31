"""Check native ABI and JIT dependencies without loading weights or a device."""

import importlib
import os
import shutil


def main():
    physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    if (
        len(physical) != 8
        or len(set(physical)) != 8
        or not all(p.isdigit() for p in physical)
    ):
        raise SystemExit("DP8/TP8 needs exactly eight distinct visible physical NPUs")
    attn_dp = int(os.environ.get("DSV41_ATTN_DP_SIZE", "8"))
    if attn_dp not in (2, 4, 8):
        raise SystemExit("DSV41_ATTN_DP_SIZE must be 8, 4 or 2")
    moe_ep = int(os.environ.get("DSV41_MOE_EP_SIZE", "1"))
    if moe_ep not in (1, 2, 4, 8):
        raise SystemExit("DSV41_MOE_EP_SIZE must be 1, 2, 4 or 8")
    from deepseek_v4_1_kernels.paths import native_library_path
    from deepseek_v4_1_kernels.runtime.native import load_library

    library = load_library()
    for name in (
        "router_plan",
        "route_gather",
        "route_combine",
        "route_partition",
        "route_tile_plans",
        "fp8_weight",
        "mxfp4_pack",
    ):
        getattr(library, name)
    for dependency in ("ascendflow", "xdsl", "z3"):
        importlib.import_module(dependency)
    if shutil.which("bisheng") is None:
        raise SystemExit("JIT requires bisheng; source the CANN environment first")
    print(
        f"Eight ranks: attention DP{attn_dp}/TP{8 // attn_dp}, MoE TP{8 // moe_ep}/EP{moe_ep}; shared compressed host Engram. Native: {native_library_path()}",
        flush=True,
    )


if __name__ == "__main__":
    main()

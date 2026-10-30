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
    from deepseek_v4_1_kernels.paths import native_library_path
    from deepseek_v4_1_kernels.runtime.native import load_library

    library = load_library()
    for name in (
        "router_plan",
        "route_gather",
        "route_combine",
        "fp8_weight",
        "mxfp4_pack",
    ):
        getattr(library, name)
    for dependency in ("ascendflow", "xdsl", "z3"):
        importlib.import_module(dependency)
    if shutil.which("bisheng") is None:
        raise SystemExit("JIT requires bisheng; source the CANN environment first")
    print(
        f"Eight ranks: attention DP8/TP1, MoE TP8/EP1; shared compressed host Engram. Native: {native_library_path()}",
        flush=True,
    )


if __name__ == "__main__":
    main()

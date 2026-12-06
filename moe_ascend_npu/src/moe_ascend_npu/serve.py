"""Enable the CPU offload plugin in SGLang's launcher and worker processes."""

import os

os.environ.setdefault("SGLANG_DSV41_910B", "1")
os.environ["MOE_CPU_OFFLOAD"] = "1"

if __name__ == "__main__":
    import sys

    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    # Keep launcher process completely free of NPU/CANN device initialization
    # before multiprocessing spawns sglang::scheduler (which runs load_plugins()).
    os.environ["MOE_OFFLOAD_LAUNCHER_ONLY"] = "1"
    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    os.environ.pop("MOE_OFFLOAD_LAUNCHER_ONLY", None)
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)

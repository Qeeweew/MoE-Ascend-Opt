"""Enable the CPU offload plugin in SGLang's launcher and worker processes."""

import os

os.environ["SGLANG_DSV41_910B"] = "1"
os.environ["MOE_CPU_OFFLOAD"] = "1"

if __name__ == "__main__":
    import sys

    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)

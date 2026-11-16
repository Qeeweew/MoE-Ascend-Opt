"""Exercise installed entry-point discovery and a fresh spawned worker."""

import multiprocessing
import os
import subprocess
import sys


def worker(queue):
    from sglang.srt.plugins import load_plugins
    from moe_ascend_npu.integrations import sglang

    load_plugins()
    assert sglang._installed
    sglang.install()  # Idempotent even after SGLang's own plugin guard.
    from sglang.srt.server_args import ServerArgs
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = ServerArgs.from_cli_args(parser.parse_args([
        "--model-path", "/mnt/models/DeepSeek-V4.1-Flash-1017", "--device", "npu",
        "--enable-moe-offload", "--disable-shared-experts-fusion",
    ]))
    assert args.enable_moe_offload and args.moe_offload_quant_type == "mxfp4"
    queue.put(True)


def main():
    subprocess.run([sys.executable, "-c",
                    "import sys, moe_ascend_npu; assert 'sglang' not in sys.modules"], check=True)
    subprocess.run([sys.executable, "-c", "from sglang.srt.plugins import load_plugins; "
                    "load_plugins(); from moe_ascend_npu.integrations.sglang import _installed; "
                    "assert not _installed"], env=dict(os.environ, MOE_CPU_OFFLOAD="0"), check=True)
    os.environ["MOE_CPU_OFFLOAD"] = "1"
    os.environ["SGLANG_DSV41_910B"] = "1"
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=worker, args=(queue,))
    child.start()
    child.join(120)
    if child.is_alive():
        child.terminate()
        child.join()
        raise AssertionError("spawned plugin worker timed out")
    assert child.exitcode == 0
    assert queue.get(timeout=5)
    print("PASS inert import, opt-in plugin, spawned worker and CLI", flush=True)


if __name__ == "__main__":
    main()

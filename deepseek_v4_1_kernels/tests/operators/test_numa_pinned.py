"""Real visible-device mapping, VMA policy, pinned residency and asynchronous H2D."""

import argparse
import ctypes as C
import os

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.runtime.numa_pinned import (
    NumaPinnedBuffer,
    prefill_numa_node,
)


def policy():
    fn = C.CDLL("libnuma.so.1", use_errno=True).get_mempolicy
    fn.argtypes = [
        C.POINTER(C.c_int),
        C.POINTER(C.c_ulong),
        C.c_ulong,
        C.c_void_p,
        C.c_ulong,
    ]
    fn.restype = C.c_int
    mode, mask = C.c_int(), C.c_ulong()
    assert fn(C.byref(mode), C.byref(mask), 64, None, 0) == 0
    return mode.value, mask.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-node", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    node = prefill_numa_node("npu:0")
    assert node == args.expected_node, (node, args.expected_node)
    original_policy, original_cpus = policy(), os.sched_getaffinity(0)
    for actual_node in (node, (node + 2) % 8):
        owner = NumaPinnedBuffer(18800640, actual_node)
        try:
            assert set(owner.page_nodes(1024)) == {actual_node}
            assert (
                policy() == original_policy and os.sched_getaffinity(0) == original_cpus
            )
            owner.tensor.fill_(actual_node + 37)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                output = owner.tensor.to("npu", non_blocking=True)
            stream.synchronize()
            assert (output.cpu() == actual_node + 37).all()
            assert set(owner.page_nodes(1024)) == {actual_node}
        finally:
            owner.close()
            owner.close()
    print(
        f"PASS visible NPU0 -> NUMA{node}; local/remote pinned residency, H2D, policy/affinity unchanged, close",
        flush=True,
    )


if __name__ == "__main__":
    main()

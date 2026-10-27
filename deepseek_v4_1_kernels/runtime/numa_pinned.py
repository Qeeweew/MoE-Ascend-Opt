"""Startup-only, physically placed registered host memory for streamed MoE.

Memory policy belongs to each mmap range, not the process or CPU worker pool.
The owner must outlive every asynchronous DMA using its tensor.
"""

from __future__ import annotations

import ctypes as C
import atexit
from functools import cache
import mmap
import os
from pathlib import Path
import re
import subprocess

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.runtime.native import npu_device


def _check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed: {rc}")


@cache
def _libraries():
    acl = C.CDLL("libascendcl.so")
    for name, args in {
        "aclrtGetPhyDevIdByUserDevId": [C.c_int32, C.POINTER(C.c_int32)],
        "aclrtHostRegisterV2": [C.c_void_p, C.c_uint64, C.c_uint32],
        "aclrtHostUnregister": [C.c_void_p],
    }.items():
        function = getattr(acl, name)
        function.argtypes, function.restype = args, C.c_int
    numa = C.CDLL("libnuma.so.1", use_errno=True)
    numa.mbind.argtypes = [
        C.c_void_p,
        C.c_ulong,
        C.c_int,
        C.POINTER(C.c_ulong),
        C.c_ulong,
        C.c_uint,
    ]
    numa.mbind.restype = C.c_int
    numa.numa_move_pages.argtypes = [
        C.c_int,
        C.c_ulong,
        C.POINTER(C.c_void_p),
        C.POINTER(C.c_int),
        C.POINTER(C.c_int),
        C.c_int,
    ]
    numa.numa_move_pages.restype = C.c_int
    return acl, numa


def _cpus(text):
    result = set()
    for span in text.strip().split(","):
        pair = span.split("-")
        result.update(range(int(pair[0]), int(pair[-1]) + 1))
    return result


@cache
def npu_numa_node(device):
    """Resolve visible user device -> physical NPU -> topology CPU NUMA node."""
    device = npu_device(device)
    acl, _ = _libraries()
    physical = C.c_int32()
    with torch.npu.device(device):
        _check(
            acl.aclrtGetPhyDevIdByUserDevId(device.index, C.byref(physical)),
            "aclrtGetPhyDevIdByUserDevId",
        )
    topology = subprocess.check_output(
        ["npu-smi", "info", "-t", "topo"], text=True, timeout=20
    )
    match = re.search(
        rf"^NPU{physical.value}\s+.*?\s+(\d[\d,-]*)\s*$", topology, re.MULTILINE
    )
    if match is None:
        raise RuntimeError(
            f"no CPU affinity for physical NPU{physical.value}; set DSV41_NPU_PREFILL_NUMA_NODE"
        )
    affinity = _cpus(match.group(1))
    nodes = [
        int(path.name[4:])
        for path in Path("/sys/devices/system/node").glob("node[0-9]*")
        if affinity & _cpus((path / "cpulist").read_text())
    ]
    if len(nodes) != 1:
        raise RuntimeError(f"ambiguous NUMA affinity for NPU{physical.value}: {nodes}")
    return nodes[0]


def prefill_numa_node(device, override=None):
    override = (
        os.environ.get("DSV41_NPU_PREFILL_NUMA_NODE", "auto")
        if override is None
        else str(override)
    )
    return (
        npu_numa_node(str(npu_device(device))) if override == "auto" else int(override)
    )


def node_cpus(node):
    return _cpus(Path(f"/sys/devices/system/node/node{node}/cpulist").read_text())


class NumaPinnedBuffer:
    def __init__(self, nbytes, node, *, device="npu:0"):
        self.device, self.node, self.nbytes = npu_device(device), int(node), int(nbytes)
        if (
            self.nbytes < 1
            or self.node < 0
            or not Path(f"/sys/devices/system/node/node{self.node}").is_dir()
        ):
            raise ValueError("invalid pinned NUMA node or byte count")
        self.mapping = self.tensor = None
        self.pointer, self.registered = 0, False
        acl, numa = _libraries()
        try:
            self.mapping = mmap.mmap(
                -1, self.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            self.pointer = C.addressof(C.c_uint8.from_buffer(self.mapping))
            word_bits = C.sizeof(C.c_ulong) * 8
            mask = (C.c_ulong * (self.node // word_bits + 1))()
            mask[self.node // word_bits] = 1 << (self.node % word_bits)
            if numa.mbind(self.pointer, self.nbytes, 2, mask, len(mask) * word_bits, 0):
                error = C.get_errno()
                raise OSError(error, os.strerror(error))
            # Fault ordinary pages under this VMA policy before pinning. This
            # does not change the CPU model weights' first-touch placement.
            C.memset(self.pointer, 0, self.nbytes)
            storage = (C.c_uint8 * self.nbytes).from_address(self.pointer)
            self.tensor = torch.frombuffer(storage, dtype=torch.uint8)
            with torch.npu.device(self.device):
                _check(
                    acl.aclrtHostRegisterV2(self.pointer, self.nbytes, 0x10000002),
                    "aclrtHostRegisterV2",
                )
                self.registered = True
                if not self.tensor.is_pinned():
                    raise RuntimeError("registered NUMA host tensor is not pinned")
            self.page_samples = self.page_nodes()
            if set(self.page_samples) != {self.node}:
                raise RuntimeError(
                    f"pinned pages are not on NUMA{self.node}: {self.page_samples}"
                )
            # Retain registered VMAs until explicit close or process shutdown,
            # including when an enclosing workspace allocation fails halfway.
            atexit.register(self._shutdown)
        except BaseException:
            self.close()
            raise

    def page_nodes(self, count=128):
        _, numa = _libraries()
        page = os.sysconf("SC_PAGE_SIZE")
        pages = (self.nbytes + page - 1) // page
        count = min(count, pages)
        addresses = (C.c_void_p * count)(
            *[self.pointer + (pages * i // count) * page for i in range(count)]
        )
        status = (C.c_int * count)()
        rc = numa.numa_move_pages(0, count, addresses, None, status, 0)
        if rc:
            raise RuntimeError(
                f"numa_move_pages query failed: {rc}, errno={C.get_errno()}"
            )
        return {node: list(status).count(node) for node in set(status)}

    def close(self):
        """Caller must retire all tensor users before closing this owner."""
        if self.registered:
            acl, _ = _libraries()
            with torch.npu.device(self.device):
                _check(acl.aclrtHostUnregister(self.pointer), "aclrtHostUnregister")
            self.registered = False
        self.tensor = None
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        self.pointer = 0

    def _shutdown(self):
        if self.registered:
            torch.npu.synchronize(self.device)
            self.close()

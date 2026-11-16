"""Startup-only, physically placed registered host memory for streamed MoE.

Memory policy belongs to each mmap range, not the process or CPU worker pool.
The owner must outlive every asynchronous DMA using its tensor.
"""

from __future__ import annotations

import atexit
import os
import re
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library, npu_device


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
    load_library()
    with torch.npu.device(device):
        physical = torch.ops.dsv41.physical_device(device.index)
    topology = subprocess.check_output(
        ["npu-smi", "info", "-t", "topo"], text=True, timeout=20
    )
    match = re.search(
        rf"^NPU{physical}\s+.*?\s+(\d[\d,-]*)\s*$", topology, re.MULTILINE
    )
    if match is None:
        raise RuntimeError(
            f"no CPU affinity for physical NPU{physical}; set DSV41_NPU_PREFILL_NUMA_NODE"
        )
    affinity = _cpus(match.group(1))
    nodes = [
        int(path.name[4:])
        for path in Path("/sys/devices/system/node").glob("node[0-9]*")
        if affinity & _cpus((path / "cpulist").read_text())
    ]
    if len(nodes) != 1:
        raise RuntimeError(f"ambiguous NUMA affinity for NPU{physical}: {nodes}")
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
        load_library()
        self._owner = torch.classes.dsv41.HostBuffer(
            [self.nbytes], self.device.index, self.node, False
        )
        self.tensor = self._owner.tensor()
        try:
            if not self.tensor.is_pinned():
                raise RuntimeError("registered NUMA host tensor is not pinned")
            self.page_samples = self.page_nodes()
            if set(self.page_samples) != {self.node}:
                raise RuntimeError(
                    f"pinned pages are not on NUMA{self.node}: {self.page_samples}"
                )
            atexit.register(self._shutdown)
        except BaseException:
            self.close()
            raise

    def page_nodes(self, count=128):
        return dict(Counter(torch.ops.dsv41.page_nodes(self.tensor, int(count))))

    def close(self):
        """Caller must retire all tensor users before closing this owner."""
        self.tensor = None
        self._owner.close()

    def _shutdown(self):
        if self.tensor is not None:
            torch.npu.synchronize(self.device)
            self.close()

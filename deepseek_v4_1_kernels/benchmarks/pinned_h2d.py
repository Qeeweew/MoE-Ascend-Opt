"""Pinned H2D vs physical NUMA residency; no server, GEMM or CPU MoE.

Each memory node runs in a fresh process to avoid the pinned allocator cache.
CPU submission stays on one fixed NUMA node. Runtime/stream initialization
precedes the memory-policy change; every sampled pinned page must match it.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import mmap
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def cpu_set(node):
    result = set()
    for span in (
        Path(f"/sys/devices/system/node/node{node}/cpulist")
        .read_text()
        .strip()
        .split(",")
    ):
        limits = span.split("-")
        result.update(range(int(limits[0]), int(limits[-1]) + 1))
    return result


def memory_policy(node):
    numa = C.CDLL("libnuma.so.1", use_errno=True)
    fn = numa.set_mempolicy
    fn.argtypes = [C.c_int, C.POINTER(C.c_ulong), C.c_ulong]
    fn.restype = C.c_int
    mask = C.c_ulong(1 << node)
    if fn(2, C.byref(mask), C.sizeof(mask) * 8):  # MPOL_BIND, this thread only
        error = C.get_errno()
        raise OSError(error, os.strerror(error))


def page_nodes(tensor):
    page = os.sysconf("SC_PAGE_SIZE")
    base = (tensor.data_ptr() + page - 1) // page * page
    pages = (tensor.data_ptr() + tensor.numel() - base) // page
    count = min(1024, pages)
    addresses = (C.c_void_p * count)(
        *[base + (pages * i // count) * page for i in range(count)]
    )
    status = (C.c_int * count)()
    fn = C.CDLL("libnuma.so.1", use_errno=True).numa_move_pages
    fn.argtypes = [
        C.c_int,
        C.c_ulong,
        C.POINTER(C.c_void_p),
        C.POINTER(C.c_int),
        C.POINTER(C.c_int),
        C.c_int,
    ]
    fn.restype = C.c_int
    rc = fn(0, count, addresses, None, status, 0)
    if rc:
        raise OSError(C.get_errno(), f"numa_move_pages query failed: {rc}")
    return {str(node): list(status).count(node) for node in set(status)}


def measure(args):
    os.sched_setaffinity(0, cpu_set(args.cpu_node))
    # Initialize the runtime and its submission threads using local memory.
    memory_policy(args.cpu_node)
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.empty(1, device="npu")
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    acl = C.CDLL("libascendcl.so")
    acl.aclrtHostRegisterV2.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32]
    acl.aclrtHostRegisterV2.restype = C.c_int
    acl.aclrtHostUnregister.argtypes = [C.c_void_p]
    acl.aclrtHostUnregister.restype = C.c_int
    results = []
    for size in args.bytes:
        device = [
            torch.empty(size, dtype=torch.uint8, device="npu")
            for _ in range(args.slots)
        ]
        memory_policy(args.memory_node)
        # aclrtMallocHost is a driver PFN mapping: move_pages cannot query it.
        # First-touch ordinary pages under MPOL_BIND, then register+pin them.
        mappings = [
            mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            for _ in range(args.slots)
        ]
        pointers = [C.addressof(C.c_uint8.from_buffer(mapping)) for mapping in mappings]
        host = [
            torch.frombuffer(
                (C.c_uint8 * size).from_address(pointer), dtype=torch.uint8
            )
            for pointer in pointers
        ]
        for slot, tensor in enumerate(host):
            tensor.fill_(37 + slot)
        memory_policy(args.cpu_node)
        before_registration = [page_nodes(tensor) for tensor in host]
        for pointer in pointers:
            rc = acl.aclrtHostRegisterV2(pointer, size, 0x10000002)  # MAPPED | PINNED
            if rc:
                raise RuntimeError(f"aclrtHostRegisterV2 failed: {rc}")
        residency = [page_nodes(tensor) for tensor in host]
        if any(
            set(sample) != {str(args.memory_node)}
            for sample in before_registration + residency
        ):
            raise RuntimeError(
                f"pinned allocation did not obey NUMA policy: {residency}"
            )
        assert all(tensor.is_pinned() for tensor in host)
        copies = max(args.slots, math.ceil(args.round_mib * 2**20 / size))
        events = []
        walls = []
        with torch.npu.stream(stream):
            for _ in range(4):
                for destination, source in zip(device, host):
                    destination.copy_(source, non_blocking=True)
            stream.synchronize()
            for _ in range(args.rounds):
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(
                    enable_timing=True
                )
                before = time.perf_counter()
                start.record(stream)
                for number in range(copies):
                    slot = number % args.slots
                    device[slot].copy_(host[slot], non_blocking=True)
                end.record(stream)
                end.synchronize()
                walls.append((time.perf_counter() - before) * 1000)
                events.append(start.elapsed_time(end))
        for slot, tensor in enumerate(device):
            assert (tensor[:32].cpu() == 37 + slot).all() and (
                tensor[-32:].cpu() == 37 + slot
            ).all()
        event_ms, wall_ms = statistics.median(events), statistics.median(walls)
        result = dict(
            cpu_node=args.cpu_node,
            memory_node=args.memory_node,
            bytes_per_copy=size,
            slots=args.slots,
            copies_per_round=copies,
            rounds=args.rounds,
            pinned=True,
            allocation="mmap+aclrtHostRegisterV2",
            page_samples=residency,
            pages_before_registration=before_registration,
            event_ms=event_ms,
            wall_ms=wall_ms,
            event_GBps=size * copies / event_ms / 1e6,
            wall_GBps=size * copies / wall_ms / 1e6,
            event_samples_ms=events,
            wall_samples_ms=walls,
        )
        print(json.dumps(result), flush=True)
        results.append(result)
        for pointer in pointers:
            rc = acl.aclrtHostUnregister(pointer)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister failed: {rc}")
        del host, device
        for mapping in mappings:
            mapping.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--cpu-node", type=int, default=0)
    parser.add_argument("--memory-nodes", type=int, nargs="+", default=list(range(8)))
    parser.add_argument(
        "--bytes", type=int, nargs="+", default=[18800640, 64 * 2**20, 256 * 2**20]
    )
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--round-mib", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--memory-node", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.slots, args.rounds, args.round_mib, *args.bytes) < 1:
        parser.error("positive dimensions required")
    if args.memory_node is not None:
        measure(args)
        return
    env = {
        **os.environ,
        "ASCEND_RT_VISIBLE_DEVICES": str(args.physical),
        "ASCEND_DEVICE_ID": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    results = []
    topology = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True)
    print(topology, flush=True)
    for node in args.memory_nodes:
        command = [
            sys.executable,
            "-m",
            "deepseek_v4_1_kernels.benchmarks.pinned_h2d",
            "--physical",
            str(args.physical),
            "--cpu-node",
            str(args.cpu_node),
            "--memory-node",
            str(node),
            "--bytes",
            *map(str, args.bytes),
            "--slots",
            str(args.slots),
            "--rounds",
            str(args.rounds),
            "--round-mib",
            str(args.round_mib),
        ]
        print(
            f"RUN pinned H2D: physical NPU{args.physical}, CPU node{args.cpu_node}, memory node{node}",
            flush=True,
        )
        completed = subprocess.run(
            command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        for line in completed.stdout.splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                results.append(record)
                print(
                    f"memory node{node}, {record['bytes_per_copy']/2**20:.2f} MiB: "
                    f"event {record['event_GBps']:.3f} GB/s, wall {record['wall_GBps']:.3f} GB/s; "
                    f"pages={record['page_samples']}",
                    flush=True,
                )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(
                    dict(physical=args.physical, topology=topology, results=results),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()

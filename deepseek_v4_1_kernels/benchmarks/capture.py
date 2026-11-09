"""Submit prepared workloads and record task boundaries, without timing APIs."""

from __future__ import annotations

import ctypes as ct
from dataclasses import asdict
from typing import Any

from .workload import Workload, sample_order


class TaskCursor:
    def __init__(self, stream):
        self._acl = ct.CDLL("libascendcl.so")
        self._last_task = self._acl.aclrtGetThreadLastTaskId
        self._last_task.argtypes = [ct.POINTER(ct.c_uint32)]
        self._last_task.restype = ct.c_int
        get_stream = self._acl.aclrtStreamGetId
        get_stream.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int32)]
        get_stream.restype = ct.c_int
        stream_id = ct.c_int32()
        self._check(get_stream(stream.npu_stream, ct.byref(stream_id)))
        self.stream_id = stream_id.value

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError(f"ACL task identity query failed: {status}")

    def read(self):
        task = ct.c_uint32()
        self._check(self._last_task(ct.byref(task)))
        return task.value


def _addresses(variant):
    return [buffer.data_ptr() for buffer in variant.buffers]


def collect(workload: Workload, stream, *, warmup: int, samples: int) -> dict[str, Any]:
    """Callbacks must submit all work on the supplied current stream.

    Validation and state restoration are outside recorded stage boundaries.
    Additional stages/tasks, allocation kernels and wrapped IDs cause analysis
    to fail rather than silently selecting a subset of the device work.
    """
    import torch

    if warmup < 1:
        raise ValueError("at least one warmup invocation required")
    variants = {variant.name: variant for variant in workload.variants}
    order = list(sample_order(tuple(variants), samples))
    records = []
    addresses = {name: _addresses(variant) for name, variant in variants.items()}

    def invoke(variant):
        if variant.restore is not None:
            variant.restore()
        for stage in variant.stages:
            stage.invoke()

    with torch.npu.stream(stream):
        cursor = TaskCursor(stream)
        for variant in variants.values():
            invoke(variant)
            stream.synchronize()
            variant.validate()
            for _ in range(warmup):
                invoke(variant)
        stream.synchronize()

        for pair, name in order:
            variant = variants[name]
            if variant.restore is not None:
                variant.restore()
            stages = []
            for stage in variant.stages:
                before = cursor.read()
                stage.invoke()
                after = cursor.read()
                if after <= before:
                    raise RuntimeError(f"{name}/{stage.name}: missing task or wrapped task ID")
                stages.append(dict(
                    name=stage.name, before_task_id=before, last_task_id=after,
                    expected_tasks=[asdict(task) for task in stage.tasks],
                ))
            records.append(dict(pair=pair, variant=name, stream_id=cursor.stream_id,
                                stages=stages))
        stream.synchronize()
        for name, variant in variants.items():
            variant.validate()
            if _addresses(variant) != addresses[name]:
                raise RuntimeError(f"{name}: buffers changed address during capture")

    return dict(warmup=warmup, samples_per_variant=samples,
                variants=list(variants), launches=records,
                buffer_addresses=addresses, ledger=workload.ledger,
                validation="passed")

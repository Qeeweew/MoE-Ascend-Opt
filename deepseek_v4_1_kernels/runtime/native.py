"""Common ND tensor, alias and device contracts for native 910B operators."""

from __future__ import annotations

import ctypes
from functools import cache

import torch
import torch_npu


def npu_device(device):
    result = torch.device(device)
    if result.type != "npu":
        raise ValueError("requires NPU")
    return (
        result
        if result.index is not None
        else torch.device("npu", torch.npu.current_device())
    )


def check_tensor(value, dtype, shape, device, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.device != device
        or value.dtype != dtype
        or not value.is_contiguous()
        or (shape is not None and tuple(value.shape) != tuple(shape))
    ):
        raise ValueError(f"{name} requires contiguous {dtype} {shape} on {device}")
    if torch_npu.get_npu_format(value) not in (0, 2):
        raise ValueError(f"{name} requires ND storage (format 0 or 2)")


def overlaps(first, second):
    if first is None or second is None or not first.numel() or not second.numel():
        return False
    return max(first.data_ptr(), second.data_ptr()) < min(
        first.data_ptr() + first.numel() * first.element_size(),
        second.data_ptr() + second.numel() * second.element_size(),
    )


def require_disjoint(outputs, inputs=()):
    seen = [tensor for tensor in inputs if tensor is not None]
    for output in outputs:
        if output is not None:
            if any(overlaps(output, other) for other in seen):
                raise ValueError(
                    "outputs/workspace must not overlap inputs or each other"
                )
            seen.append(output)


def record_inputs(owner, args, stream, *, attribute="_last"):
    """Protect raw launches without retaining the last eager activation.

    record_stream delays allocator reuse until the consumer stream completes.
    Graph callers still own their inputs; retain the capture-time references
    as before, while eager calls release their large temporary tensors.
    """
    tensors = tuple(value for value in args if isinstance(value, torch.Tensor))
    for tensor in tensors:
        tensor.record_stream(stream)
    setattr(owner, attribute, tensors if torch.npu.is_current_stream_capturing() else ())


@cache
def load_library(path):
    """Callers resolve version-selecting symlinks before entering this cache."""
    return ctypes.CDLL(str(path))


class NativeOperator:
    """Device ownership and common validation, independent of any operator family."""

    def __init__(self, device="npu:0"):
        self.device = npu_device(device)
        self.cores = torch.npu.get_device_properties(self.device).vector_core_num

    def _check(self, value, dtype, shape=None, name="tensor"):
        check_tensor(value, dtype, shape, self.device, name)

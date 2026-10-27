"""910B Engram: compressed E4M3FN/E8M0 rows, software decode to BF16.

No model/framework registration. Keep tables alive for all outstanding launches
and for the entire lifetime of any graph that captures their addresses.
"""

from __future__ import annotations

import ctypes
import mmap
from functools import cache
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import load_library


@cache
def _acl():
    lib = ctypes.CDLL("libascendcl.so")
    declarations = {
        "aclrtMallocHost": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint32,
        ],
        "aclrtFreeHost": [ctypes.c_void_p],
        "aclrtHostRegisterV2": [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32],
        "aclrtHostGetDevicePointer": [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
        ],
        "aclrtHostUnregister": [ctypes.c_void_p],
    }
    for name, args in declarations.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = ctypes.c_int
    return lib


def _check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} failed: ACL rc={rc}")


class HostBuffer:
    """Owned pinned, device-mapped byte storage. Registration is startup work.

    Allocation is deliberately uninitialized: loaders write compressed bytes
    directly into ``tensor`` without an additional full-table staging copy.
    """

    def __init__(self, shape, *, device=0, allocation="mmap"):
        self.device = int(device)
        self.shape = tuple(shape)
        self.nbytes = 1
        for size in shape:
            self.nbytes *= size
        if self.nbytes <= 0:
            raise ValueError("host buffer must be nonempty")
        self._pointer = ctypes.c_void_p()
        self._registered = False
        if allocation not in ("mmap", "acl"):
            raise ValueError("allocation must be 'mmap' or 'acl'")
        self.allocation = allocation
        self._mapping = None
        self._storage = None
        self.tensor = None
        self.device_pointer = None
        self.lib = _acl()
        with torch.npu.device(self.device):
            if allocation == "acl":
                _check(
                    self.lib.aclrtMallocHost(
                        ctypes.byref(self._pointer), self.nbytes, 0
                    ),
                    "aclrtMallocHost",
                )
            else:
                self._mapping = mmap.mmap(
                    -1, self.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
                )
                self._pointer = ctypes.c_void_p(
                    ctypes.addressof(ctypes.c_uint8.from_buffer(self._mapping))
                )
            try:
                self._storage = (ctypes.c_uint8 * self.nbytes).from_address(
                    self._pointer.value
                )
                self.tensor = torch.frombuffer(
                    self._storage, dtype=torch.uint8
                ).reshape(shape)
                # Standard runtime ABI: MAPPED | PINNED. Validated on 910B3/CANN 9.1.
                _check(
                    self.lib.aclrtHostRegisterV2(
                        self._pointer, self.nbytes, 0x10000002
                    ),
                    "aclrtHostRegisterV2",
                )
                self._registered = True
                address = ctypes.c_void_p()
                _check(
                    self.lib.aclrtHostGetDevicePointer(
                        self._pointer, ctypes.byref(address), 0
                    ),
                    "aclrtHostGetDevicePointer",
                )
                self.device_pointer = address.value
            except BaseException:
                self.close()
                raise

    def close(self):
        if not self._pointer.value:
            return
        with torch.npu.device(self.device):
            # A device address can be in use on any stream; never unregister early.
            torch.npu.synchronize()
            if self._registered:
                _check(
                    self.lib.aclrtHostUnregister(self._pointer), "aclrtHostUnregister"
                )
                self._registered = False
            self.tensor = None
            self._storage = None
            if self.allocation == "acl":
                _check(self.lib.aclrtFreeHost(self._pointer), "aclrtFreeHost")
            else:
                self._mapping.close()
                self._mapping = None
            self._pointer = ctypes.c_void_p()
            self.device_pointer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@cache
def _library(path):
    lib = load_library(path)
    launch = lib.dsv41_engram_launch
    launch.argtypes = (
        [ctypes.c_void_p, ctypes.c_uint32]
        + [ctypes.c_void_p] * 6
        + [ctypes.c_int64] * 2
    )
    launch.restype = None
    return lib


@cache
def _lookup_tables(device):
    # CPU FP8 decoding is only used to build the tiny 256-entry LUT at startup.
    # Model construction runs under a default NPU device context. These tiny
    # lookup tables are decoded on CPU because 910B has no native FP8 cast.
    fp8 = torch.arange(256, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float()
    scale = torch.tensor(
        [2.0 ** (i - 127) for i in range(255)] + [float("nan")], device="cpu"
    )
    with torch.npu.device(device):
        lut = torch.cat([fp8, scale]).to(f"npu:{device}")
        groups = (torch.arange(256, dtype=torch.int32, device="cpu") // 32 * 4).to(f"npu:{device}")
        # Startup only; permits later use on arbitrary caller streams.
        torch.npu.synchronize()
    return lut, groups


class EngramTable:
    """Single table, ``[vocab,256]`` E4M3 bytes and ``[vocab,8]`` E8M0.

    Construct with HostBuffers for host residency, or raw-byte NPU tensors for
    an HBM control. This operator only gathers and decodes; hashing/gating remain
    separate. Invalid IDs (negative or >= vocab) return an all-zero row.
    """

    def __init__(self, codes, scales, *, library=None, device=0):
        self.codes, self.scales = codes, scales
        self.device = int(device)
        self.library = _library(
            Path(library or ROOT / "build/native/libdsv41_engram.so").resolve()
        )
        c = codes.tensor if isinstance(codes, HostBuffer) else codes
        s = scales.tensor if isinstance(scales, HostBuffer) else scales
        if c is None or s is None or c.dtype != torch.uint8 or s.dtype != torch.uint8:
            raise ValueError("codes and scales must be live raw-byte buffers")
        if c.ndim != 2 or c.shape[1] != 256 or s.shape != (c.shape[0], 8):
            raise ValueError("expected codes[vocab,256], scales[vocab,8]")
        if not c.is_contiguous() or not s.is_contiguous():
            raise ValueError("codes and scales must be contiguous")
        for value in (codes, scales):
            if isinstance(value, HostBuffer):
                if value.device != self.device:
                    raise ValueError("host mapping belongs to another NPU")
            elif value.device.type != "npu" or value.device.index != self.device:
                raise ValueError(
                    "use HostBuffer for CPU data, or tensors on the selected NPU"
                )
        self.vocab = c.shape[0]
        self.lut, self.groups = _lookup_tables(self.device)

    @staticmethod
    def _pointer(value):
        if isinstance(value, HostBuffer):
            if value.device_pointer is None:
                raise RuntimeError("host buffer has already been closed")
            return value.device_pointer
        return value.data_ptr()

    def gather(self, ids, out=None):
        if (
            ids.device.type != "npu"
            or ids.device.index != self.device
            or ids.dtype != torch.int64
        ):
            raise ValueError("IDs must be int64 on the selected NPU")
        if not ids.is_contiguous():
            raise ValueError("IDs must be contiguous")
        shape = (*ids.shape, 256)
        if out is None:
            out = torch.empty(shape, dtype=torch.bfloat16, device=ids.device)
        if (
            out.shape != shape
            or out.dtype != torch.bfloat16
            or out.device != ids.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "output must be contiguous BF16 with shape ids.shape + (256,)"
            )
        if ids.numel() == 0:
            return out
        stream = torch.npu.current_stream(self.device)
        with torch.npu.device(self.device):
            self.library.dsv41_engram_launch(
                stream.npu_stream,
                min(40, ids.numel()),
                self._pointer(self.codes),
                self._pointer(self.scales),
                ids.data_ptr(),
                out.data_ptr(),
                self.lut.data_ptr(),
                self.groups.data_ptr(),
                ids.numel(),
                self.vocab,
            )
        # ctypes launches bypass Torch dispatcher allocator stream tracking.
        for tensor in (ids, out, self.lut, self.groups):
            tensor.record_stream(stream)
        for tensor in (self.codes, self.scales):
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(stream)
        return out

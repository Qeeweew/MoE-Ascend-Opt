"""Prepared native MXFP4 entry points; no allocations or host readbacks at replay.

Experimental independent interface: no production dispatcher is modified.
Input/output are ordinary contiguous ND FP16; only weights use compressed NZ.
"""

from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path


def _features_from_bits(bits):
    # Keep published bit positions stable; bits 0 and 2 are retired/reserved.
    features = tuple(
        feature
        for bit, feature in ((1, "wide_panel"), (3, "auto_bn256"))
        if bits & (1 << bit)
    )
    if "auto_bn256" in features and "wide_panel" not in features:
        raise RuntimeError("library advertises auto_bn256 without wide_panel")
    return features


class NativeMXFP4:
    def __init__(self, library, *, device=None):
        import torch
        import torch_npu  # noqa: F401

        path = Path(library).resolve()
        if path.is_dir():
            path = Path(json.loads((path / "manifest.json").read_text())["library"])
        self.library = ct.CDLL(str(path))
        auto_vector = getattr(self.library, "dsv41_native_mxfp4_auto_vector", None)
        self.auto_vector = True  # Frozen v08 libraries predate the capability query.
        if auto_vector is not None:
            auto_vector.argtypes = []
            auto_vector.restype = ct.c_uint32
            self.auto_vector = bool(auto_vector())
        feature_query = getattr(self.library, "dsv41_native_mxfp4_features", None)
        feature_bits = 0
        if feature_query is not None:
            feature_query.argtypes = []
            feature_query.restype = ct.c_uint32
            feature_bits = feature_query()
        self.features = _features_from_bits(feature_bits)
        self.device = (
            torch.device("npu", torch.npu.current_device())
            if device is None
            else torch.device(device)
        )
        if self.device.type != "npu":
            raise ValueError("native MXFP4 requires an NPU device")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.library.dsv41_native_mxfp4_cores.argtypes = [
            ct.c_int,
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint32),
        ]
        self.library.dsv41_native_mxfp4_cores.restype = ct.c_int
        cube, vector = ct.c_uint32(), ct.c_uint32()
        error = self.library.dsv41_native_mxfp4_cores(
            self.device.index, ct.byref(cube), ct.byref(vector)
        )
        if error or not cube.value or vector.value != 2 * cube.value:
            raise RuntimeError(
                f"910B mixed-core query failed: code={error}, AIC={cube.value}, AIV={vector.value}"
            )
        self.cube, self.vector = cube.value, vector.value
        self.gemm = self.library.dsv41_native_mxfp4_gemm
        self.gemm.argtypes = (
            [ct.c_void_p, ct.c_uint32, ct.c_uint32]
            + [ct.c_void_p] * 6
            + [ct.c_int64]
            + [ct.c_uint32] * 5
        )
        self.gemm.restype = None
        self.activate = self.library.dsv41_native_mxfp4_swiglu
        self.activate.argtypes = (
            [ct.c_void_p, ct.c_uint32]
            + [ct.c_void_p] * 3
            + [ct.c_int64, ct.c_uint32, ct.c_uint32]
        )
        self.activate.restype = None
        # This optional boundary is for msprof op's default-stream allocation
        # snapshots. It is outside device kernel timing, and stays off in Graph.
        self.acl = ct.CDLL("libascendcl.so")
        self.acl.aclrtSynchronizeStream.argtypes = [ct.c_void_p]
        self.acl.aclrtSynchronizeStream.restype = ct.c_int

    def _tensor(self, tensor, dtype, shape=None):
        if (
            tensor.device != self.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"contiguous {dtype} tensor on {self.device} required")
        if shape is not None and tuple(tensor.shape) != tuple(shape):
            raise ValueError(
                f"expected tensor shape {shape}, got {tuple(tensor.shape)}"
            )

    def bind(
        self,
        x,
        packed,
        scales,
        routing,
        *,
        out,
        block_m=0,
        block_n=None,
        metadata=True,
        workspace=None,
        profiler_boundary=False,
    ):
        """Device metadata selects BM by actual total/active expert counts.

        Default BN is host-selected BN128/64. Libraries advertising auto_bn256
        may use BN256/K256 for actual BM16/32/64 when K and N are divisible by
        256. K288 retains its original path. Explicit BN always overrides auto.
        BN256 requires BM<=128 due to L0C. All tiles are precompiled.
        No device histogram, activation, or routing value is copied to the host.
        """
        import torch

        if x.ndim != 2 or out.ndim != 2 or packed.ndim != 2 or scales.ndim != 2:
            raise ValueError("x/out and packed/scales must be matrices")
        capacity, k = x.shape
        n, experts = out.shape[1], packed.shape[0]
        auto_n = (
            block_n is None
            and "auto_bn256" in self.features
            and k % 256 == 0
            and n % 256 == 0
            and block_m != 1
        )
        block_n = (128 if n % 128 == 0 else 64) if block_n is None else block_n
        if min(k, n, experts) <= 0 or k % 32 or n % 64 or capacity < 0:
            raise ValueError(
                "positive K group32, N block64, E, and nonnegative capacity required"
            )
        if block_n not in (64, 128, 256) or n % block_n:
            raise ValueError("BN64/128/256 must divide N")
        if block_m not in (0, 1, 16, 32, 64, 128, 256) or (
            block_n == 256 and block_m == 256
        ):
            raise ValueError(
                "BM is auto/1(vector)/16/32/64/128/256; BN256 requires BM<=128"
            )
        if max(k, n, experts, capacity) > 2**31 - 1:
            raise ValueError("native local matrix dimensions must fit signed int32")
        self._tensor(x, torch.float16)
        self._tensor(out, torch.float16, (capacity, n))
        self._tensor(packed, torch.int32, (experts, k * n // 8))
        self._tensor(scales, torch.float16, (experts, k * n // 32))
        self._tensor(routing, torch.int64)
        if routing.ndim != 1 or routing.numel() < (
            4 + experts * 4 if metadata else experts
        ):
            raise ValueError("routing capacity does not cover the local experts")
        panel_k = (
            (256 if "wide_panel" in self.features else 128)
            if block_n == 256
            else 288
            if k == 288
            else 512
            if block_n == 64
            else 256
        )
        # Actual BM may cross the BN256/128 threshold during Graph replay.
        # Both branches use the same stable allocation reserved at bind time.
        panel_elements = max(panel_k * block_n, 256 * 256 if auto_n else 0)
        count = self.cube * 2 * panel_elements
        if workspace is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("bind workspace before Graph capture")
            workspace = x.new_empty(count)
        self._tensor(workspace, torch.float16)
        if workspace.numel() < count:
            raise ValueError(f"workspace needs {count} FP16 elements")
        keepalive = (x, packed, scales, routing, out, workspace)
        pointers = [ct.c_void_p(t.data_ptr()) for t in keepalive]
        arguments = (
            self.cube,
            0 if auto_n else block_n,
            *pointers,
            capacity,
            k,
            n,
            experts,
            int(metadata),
            block_m,
        )

        def launch():
            stream = torch.npu.current_stream(self.device).npu_stream
            if profiler_boundary:
                error = self.acl.aclrtSynchronizeStream(ct.c_void_p(stream))
                if error:
                    raise RuntimeError(
                        f"profiler producer synchronization failed: {error}"
                    )
            self.gemm(ct.c_void_p(stream), *arguments)

        launch.keepalive = keepalive
        launch.workspace = workspace
        launch.kernel_names = (f"mxfp4_native_grouped<{block_n}>",)
        launch.block_m = block_m
        launch.block_n = block_n
        launch.auto_block_n = auto_n
        return launch

    def bind_swiglu(
        self, gate_up, routing, *, out, metadata=True, profiler_boundary=False
    ):
        import torch

        if out.ndim != 2:
            raise ValueError("activation output must be [capacity,intermediate]")
        capacity, intermediate = out.shape
        if intermediate <= 0 or intermediate % 32:
            raise ValueError("intermediate must be a positive multiple of 32")
        self._tensor(out, torch.float16)
        self._tensor(gate_up, torch.float16, (capacity, intermediate * 2))
        self._tensor(routing, torch.int64)
        if routing.ndim != 1 or routing.numel() < (4 if metadata else 1):
            raise ValueError(
                "activation routing must contain metadata or a cumulative end"
            )
        rows = routing if metadata else routing[-1:]
        arguments = (
            self.vector,
            ct.c_void_p(gate_up.data_ptr()),
            ct.c_void_p(rows.data_ptr()),
            ct.c_void_p(out.data_ptr()),
            capacity,
            intermediate,
            int(metadata),
        )

        def launch():
            stream = torch.npu.current_stream(self.device).npu_stream
            if profiler_boundary:
                error = self.acl.aclrtSynchronizeStream(ct.c_void_p(stream))
                if error:
                    raise RuntimeError(
                        f"profiler producer synchronization failed: {error}"
                    )
            self.activate(ct.c_void_p(stream), *arguments)

        launch.keepalive = (gate_up, routing, rows, out)
        launch.kernel_names = ("mxfp4_native_swiglu",)
        return launch

"""Independent Ascend C grouped GEMM, sharing AscendFlow's v2 weight payloads."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path


class NativeQuantGroupedGemm:
    """Load a prebuilt immutable specialization; bind stable pointers before capture.

    Fixed compute geometry, arbitrary per-expert M. FP16 A/C, FP32 accumulation,
    MXFP4 ranks/S2 or signed INT4/actual group32 scales.
    Direct GroupList or compact metadata; no packing, device readback,
    preparation kernel, allocation, or conversion at launch.
    """

    def __init__(self, manifest, *, weight_format="mxfp4", metadata=True, device=None):
        import torch
        import torch_npu  # noqa: F401

        if weight_format not in ("mxfp4", "int4"):
            raise ValueError("weight_format must be mxfp4 or int4")
        self.manifest = Path(manifest).resolve(strict=True)
        identity = json.loads(self.manifest.read_text())
        if identity["abi"] != 1:
            raise ValueError("unsupported native GMM ABI")
        self.params = identity["params"]
        if identity.get("grouplist_compaction", False):
            raise ValueError("rebuild legacy GMM artifact with route preprocessing")
        if identity.get("adaptive", False):
            raise ValueError("prebuild fixed native geometries before binding")
        self.adaptive = False
        self.workspaces = {}
        self.k, self.n = self.params["K"], self.params["N"]
        self.path = Path(identity["library"]).resolve(strict=True)
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != identity["sha256"]:
            raise RuntimeError("immutable native library was modified")
        self.library = ct.CDLL(str(self.path))
        self.launch = self.library.dsv41_quant_gmm
        self.launch.argtypes = (
            [ct.c_void_p, ct.c_int]
            + [ct.c_void_p] * 6
            + [ct.c_int, ct.c_int, ct.c_int64, ct.c_int]
        )
        self.launch.restype = None
        self.weight_format, self.metadata = weight_format, bool(metadata)
        self.device = torch.device(device or f"npu:{torch.npu.current_device()}")
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("an indexed NPU device is required")
        # Query constants through Torch's public device properties.
        properties = torch.npu.get_device_properties(self.device)
        self.cores = properties.cube_core_num
        if (
            not properties.name.startswith("Ascend910B")
            or properties.vector_core_num != 2 * self.cores
        ):
            raise ValueError("native quantized GMM requires Ascend 910B mixed cores")
        self.output_alias_offset = 0
        if self.params["BM"] >= 128:
            # Match AscendFlow's large-tile OUTPUT_CACHE="bypass" launcher.
            # Resolve once before binding/capture; hot launches need no queries.
            from deepseek_v4_1_kernels.paths import CANN

            self.driver = ct.CDLL(str(CANN / "lib64/libruntime.so"))
            query = self.driver.rtGetL2CacheOffset
            query.argtypes, query.restype = (
                [ct.c_uint32, ct.POINTER(ct.c_uint64)],
                ct.c_int,
            )
            offset = ct.c_uint64()
            status = query(self.device.index, ct.byref(offset))
            if status or not offset.value:
                raise RuntimeError(f"910B L2 bypass alias unavailable: {status}")
            self.output_alias_offset = offset.value

    def bind(self, x, packed, scales, routing, *, out, workspace=None):
        import torch

        p = self.params
        if x.ndim != 2 or packed.ndim != 2:
            raise ValueError("matrix inputs are required")
        capacity, k = x.shape
        experts = packed.shape[0]
        n = p["N"]
        if k != p["K"] or experts < 1:
            raise ValueError("input dimensions differ from native specialization")

        def check(t, dtype, shape=None):
            if t.device != self.device or t.dtype != dtype or not t.is_contiguous():
                raise ValueError(f"contiguous {dtype} tensor on {self.device} required")
            if shape is not None and tuple(t.shape) != tuple(shape):
                raise ValueError(f"expected {shape}, got {tuple(t.shape)}")

        check(x, torch.float16)
        check(packed, torch.int32, (experts, k * n // 8))
        check(scales, torch.float16, (experts, k * n // 32))
        check(out, torch.float16, (capacity, n))
        check(routing, torch.int64)
        if routing.ndim != 1 or routing.numel() < (
            4 + 4 * experts if self.metadata else experts
        ):
            raise ValueError("routing capacity must cover all experts")
        count = self.cores * 2 * p["STEP_K"] * p["BN"]
        if workspace is None:
            stream = torch.npu.current_stream(self.device).npu_stream
            workspace = self.workspaces.get(stream)
            if workspace is None:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("warm native workspace on the capture stream")
                workspace = self.workspaces[stream] = x.new_empty(count)
        check(workspace, torch.float16)
        if workspace.numel() < count:
            raise ValueError(f"workspace needs {count} FP16 elements")
        tensors = (x, packed, scales, routing, out, workspace)
        pointers = [t.data_ptr() for t in tensors]
        pointers[4] += self.output_alias_offset
        args = (
            self.cores,
            *pointers,
            experts,
            int(self.metadata),
            capacity,
            int(self.weight_format == "int4"),
        )

        def invoke():
            self.launch(torch.npu.current_stream(self.device).npu_stream, *args)

        invoke.keepalive = (self, *tensors)
        invoke.workspace = workspace
        invoke.block_m = p["BM"]
        invoke.manifest = self.manifest
        invoke.kernel_names = ("quant_grouped_gemm",)
        return invoke

    def geometry_for_rows(self, rows, active):
        """Profiling compatibility: geometry is independent of the route counts."""
        return self.params

    def geometry_for_counts(self, counts):
        """Profiling compatibility: no device or host BM selection."""
        return self.params

    def __call__(self, x, packed, scales, routing, *, out=None):
        out = x.new_empty((x.shape[0], self.params["N"])) if out is None else out
        self.bind(x, packed, scales, routing, out=out)()
        return out


def select_geometry(geometries, *, rows, mean, bound, cores):
    """Select once at bind, with the same caller-known mean as AscendFlow.

    A caller-known M<=16 uses BM16. BM128 permits compact M operands for
    varying expert rows without a device BM scan. Prefill compares
    Cube/MTE1 lower bounds; no shape table or device routing scan is used.
    """
    if not math.isfinite(mean) or mean < 0 or not 0 <= bound <= rows:
        raise ValueError("valid host-known expert row bounds required")
    mean = min(mean, bound)
    bm = max(v for v in (16, 32, 64, 128, 256) if v <= max(16, mean))
    if bm < 128:
        compact = geometries[128]
        if bound > 16 and (compact["BM"] * compact["BN"] == 32768 or bm >= 32):
            return compact
        return geometries[bm]
    active = max(1, min(rows, math.ceil(rows / max(1, mean))))

    def work(p):
        tiles = active * math.ceil(mean / p["BM"]) * (p["N"] // p["BN"])
        cube = p["BM"] * p["BN"] * p["K"] / 4096
        operands = p["K"] * (p["BM"] + p["BN"]) / 64
        # With few experts, prefer reusing each decoded panel over more rows.
        # Steady streams can favor wider N for short reductions. Both choices
        # depend on occupancy and geometry, never a model-shape table.
        orientation = (
            p["BM"] if active <= cores or 2 * p["K"] > p["N"] else p["BN"]
        )
        return (math.ceil(tiles / cores) * max(cube, operands), -orientation)

    return min((geometries[128], geometries[256]), key=work)


class NativeGroupedGemm:
    """Prepared small/medium/prefill kernels sharing one compressed payload."""

    def __init__(
        self,
        manifest,
        *,
        experts,
        weight_format="mxfp4",
        metadata=True,
        device=None,
        runtime=None,
    ):
        self.manifest = Path(manifest).resolve(strict=True)
        family = json.loads(self.manifest.read_text())
        if family.get("abi") != 1 or set(family["members"]) != {
            "16",
            "32",
            "64",
            "128",
            "256",
        }:
            raise ValueError("complete native grouped GEMM family required")
        self.variants = {
            int(bm): NativeQuantGroupedGemm(
                path, weight_format=weight_format, metadata=metadata, device=device
            )
            for bm, path in family["members"].items()
        }
        self.params = self.variants[16].params
        self.k, self.n, self.experts = family["K"], family["N"], experts
        self.uses_metadata, self.weight_format = bool(metadata), weight_format
        self.runtime, self.adaptive = runtime, True
        self.cores = self.variants[16].cores
        for bm, op in self.variants.items():
            if (
                op.k,
                op.n,
                op.params["BM"],
                op.params["PANEL_K"],
                op.params["PACK_N"],
            ) != (self.k, self.n, bm, self.params["PANEL_K"], self.params["PACK_N"]):
                raise ValueError("native family members must share the weight layout")

    @classmethod
    def prepared(cls, k, n, **kwargs):
        from deepseek_v4_1_kernels.builders.quant_grouped_gemm import family_path

        root = os.environ.get("DSV41_QUANT_GMM_DIR")
        manifest, _ = family_path(root, k=k, n=n)
        if not manifest.is_file():
            raise RuntimeError(
                f"Missing native grouped GEMM family {manifest}. Prebuild with: "
                f"python -m deepseek_v4_1_kernels.builders.quant_grouped_gemm "
                f"--family --k {k} --n {n}" + (f" --output {root}" if root else "")
            )
        return cls(manifest, **kwargs)

    def geometry_for_rows(self, rows, active):
        return select_geometry(
            {k: v.params for k, v in self.variants.items()},
            rows=rows,
            mean=rows / active if active else 0,
            bound=rows,
            cores=self.cores,
        )

    def geometry_for_counts(self, counts):
        active = sum(v > 0 for v in counts)
        return select_geometry(
            {k: v.params for k, v in self.variants.items()},
            rows=sum(counts),
            mean=sum(counts) / active if active else 0,
            bound=max(counts, default=0),
            cores=self.cores,
        )

    def bind(
        self,
        x,
        packed,
        scales,
        routing,
        *,
        out,
        max_expert_rows=None,
        mean_expert_rows=None,
    ):
        rows = x.shape[0]
        bound = rows if max_expert_rows is None else max_expert_rows
        mean = rows / self.experts if mean_expert_rows is None else mean_expert_rows
        if packed.shape[0] != self.experts:
            raise ValueError("expert count differs from the prepared family")
        p = select_geometry(
            {k: v.params for k, v in self.variants.items()},
            rows=rows,
            mean=mean,
            bound=bound,
            cores=self.cores,
        )
        return self.variants[p["BM"]].bind(x, packed, scales, routing, out=out)

    def __call__(self, x, packed, scales, routing, *, out=None, **bounds):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out, **bounds)()
        return out

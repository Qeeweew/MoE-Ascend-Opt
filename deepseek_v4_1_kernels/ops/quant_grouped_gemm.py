"""Thin tensor interface to the linked C++ quantized grouped GEMM."""

from __future__ import annotations

_FIELDS = (
    "K",
    "N",
    "BM",
    "BN",
    "PACK_N",
    "PANEL_K",
    "STEP_K",
    "CK",
    "MICRO_K",
)


def geometry(k, n, *, block_m=16):
    """Inspect C++ runtime tiling against the compiled tile resource budgets."""
    from deepseek_v4_1_kernels.runtime.native import load_library

    return dict(zip(_FIELDS, load_library().quant_gmm_geometry(k, n, block_m)))


def select_geometry(k, n, *, rows, mean, bound, cores):
    from deepseek_v4_1_kernels.runtime.native import load_library

    bm = load_library().quant_gmm_select(k, n, rows, mean, bound, cores)
    return geometry(k, n, block_m=bm)


def mxfp4_fp16_scales_enabled():
    """Whether this library includes optional FP16-scale MXFP4 reference kernels."""
    from deepseek_v4_1_kernels.runtime.native import load_library

    return load_library().quant_gmm_mxfp4_fp16_scales()


class NativeGroupedGemm:
    """FP16 A/C, FP32 accumulation; C++ launches the kernel; Python caches per-stream workspace.

    block_m=0 selects tiling from caller-known row bounds. Keep tensors alive
    during Graph replay, and warm the workspace on the capture stream.
    MXFP4 scales use startup-packed uint8 interleaved FP16 high bytes,
    with sign-tagged subnormals. FP16 S/2 requires a reference build. Signed INT4
    retains arbitrary FP16 scales. Routing is always compact INT64 metadata:
    [active, valid_rows, 0, 1] followed by [expert, begin, rows, 0].
    """

    uses_metadata = True  # Fixed routing contract for local-expert composition.

    def __init__(
        self,
        k,
        n,
        *,
        experts,
        weight_format="mxfp4",
        device=None,
        runtime=None,
        block_m=0,
    ):
        import torch

        from deepseek_v4_1_kernels.runtime.native import load_library, npu_device

        if weight_format not in ("mxfp4", "int4") or experts < 1:
            raise ValueError("positive experts and mxfp4/int4 format required")
        library = load_library()
        self.device = npu_device(device or f"npu:{torch.npu.current_device()}")
        self.k, self.n, self.experts = k, n, experts
        self.weight_format = weight_format
        self.runtime, self.adaptive = runtime, block_m == 0
        self.block_m, self._workspaces = block_m, {}
        self.params = geometry(k, n, block_m=block_m or 16)
        self.cores = library.quant_gmm_cores(self.device.index)

    def geometry_for_rows(self, rows, active):
        if not self.adaptive:
            return self.params
        return select_geometry(
            self.k, self.n, rows=rows, mean=rows / active if active else 0,
            bound=rows, cores=self.cores,
        )

    def geometry_for_counts(self, counts):
        if not self.adaptive:
            return self.params
        rows, active = sum(counts), sum(v > 0 for v in counts)
        return select_geometry(
            self.k, self.n, rows=rows, mean=rows / active if active else 0,
            bound=max(counts, default=0), cores=self.cores,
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
        tiling_rows=None,
        workspace=None,
    ):
        import math

        import torch

        from deepseek_v4_1_kernels.runtime.native import (
            check_tensor,
            load_library,
            require_disjoint,
        )

        if packed.shape[0] != self.experts:
            raise ValueError("expert count differs from the operator")
        rows = x.shape[0]
        # Allocation capacity and the caller's established tiling budget need
        # not match after eager EP compaction. This hint never changes access
        # bounds, input/output shapes, or the device routing metadata.
        budget = rows if tiling_rows is None else tiling_rows
        bound = rows if max_expert_rows is None else max_expert_rows
        mean = rows / self.experts if mean_expert_rows is None else mean_expert_rows
        if not 0 <= bound <= rows <= budget or not math.isfinite(mean) or mean < 0:
            raise ValueError("valid host-known expert row bounds required")
        params = (
            select_geometry(self.k, self.n, rows=budget, mean=mean, bound=bound, cores=self.cores)
            if self.adaptive else self.params
        )
        bm = params["BM"]
        check_tensor(x, torch.float16, (rows, self.k), self.device, "input")
        check_tensor(packed, torch.int32, (self.experts, self.k * self.n // 8), self.device, "packed")
        if self.weight_format == "int4" and scales.dtype != torch.float16:
            raise ValueError("INT4 requires FP16 scales")
        if self.weight_format == "mxfp4":
            if scales.dtype == torch.float16 and not mxfp4_fp16_scales_enabled():
                raise ValueError("MXFP4 FP16 scales are disabled")
            if scales.dtype not in (torch.uint8, torch.float16):
                raise ValueError("MXFP4 requires preprocessed uint8 scales")
        check_tensor(scales, scales.dtype, (self.experts, self.k * self.n // 32), self.device, "scales")
        check_tensor(out, torch.float16, (rows, self.n), self.device, "output")
        check_tensor(routing, torch.int64, None, self.device, "routing")
        route_capacity = 4 * (self.experts + 1)
        if routing.ndim != 1 or routing.numel() < route_capacity:
            raise ValueError("compact metadata capacity must cover all experts")
        stream = torch.npu.current_stream(self.device)
        count = self.cores * 2 * params["BN"] * params["STEP_K"]
        if workspace is None:
            key = (stream.npu_stream, bm)
            if key not in self._workspaces:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("warm native workspace on the capture stream")
                self._workspaces[key] = x.new_empty(count)
            workspace = self._workspaces[key]
        check_tensor(workspace, torch.float16, None, self.device, "workspace")
        if workspace.numel() < count:
            raise ValueError(f"workspace needs {count} FP16 elements")
        require_disjoint((out, workspace), (x, packed, scales, routing))
        op = load_library().quant_gmm
        int4 = self.weight_format == "int4"

        def invoke():
            op(x, packed, scales, routing, out, workspace, bm, int4)

        invoke.params, invoke.workspace, invoke.block_m = params, workspace, bm
        invoke.kernel_names = (f"quant_grouped_gemm_bm{bm}_bn{params['BN']}",)
        return invoke

    def __call__(self, x, packed, scales, routing, *, out=None, **bounds):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out, **bounds)()
        return out

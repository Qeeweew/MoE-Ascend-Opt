"""Prepared local MXFP4 x FP16 GMM; current stream, stable Graph workspace."""

import math

from deepseek_v4_1_kernels.config import V41


def native_policy(k, n, *, policy="small", panel_k=None, block_n=None, block_m=None):
    """Native storage and compute geometry; both policies share weight payloads."""
    block_n = (128 if n % 128 == 0 else 64) if block_n is None else block_n
    default_panel = k if k <= 320 else math.gcd(k, 512 if block_n == 64 else 256)
    panel_k = default_panel if panel_k is None else panel_k
    if (
        min(k, n) <= 0
        or k % 32
        or n % 64
        or not 32 <= panel_k <= 512
        or panel_k % 32
        or k % panel_k
        or block_n not in (64, 128)
        or n % block_n
        or policy not in {"small", "large"}
    ):
        raise ValueError(
            "native K group32/N block64 geometry and small/large policy required"
        )
    large = policy == "large"
    if block_m is None:
        block_m = 256 if large else 16
    if block_m not in (16, 32, 64, 128, 256):
        raise ValueError("block_m must be 16, 32, 64, 128 or 256")
    bn = block_n if block_m >= 128 or n % 256 or block_n == 64 else 256
    # Keep startup packing fixed. BM256 consumes a 512-wide packed panel in
    # two 256-wide steps so the double-buffered A/B operands fit in L1.
    step_k = 256 if block_m == 256 and panel_k == 512 else panel_k
    vector_k = step_k // 2 if bn <= 128 else step_k
    width = min(bn, 128)
    # Double-buffered L0A/B must each fit 64 KiB. Select the largest
    # complete Cube K tile, including non-power-of-two divisors such as 48.
    limit = min(256, 16384 // max(block_m, bn))
    ck = max(v for v in range(16, limit + 1, 16) if step_k % v == 0)

    def ub_bytes(micro, slots):
        return (
            width * vector_k
            + 4 * width * math.ceil(vector_k / 32)
            + 2 * width * vector_k * slots
            + 6 * micro * width
            + 1024
        )

    micros = [
        v
        for v in range(16, vector_k + 1, 16)
        if vector_k % v == 0
        and (vector_k % 32 == 0 or v == 16)
        and ub_bytes(v, 1) <= 196608
    ]
    if not micros:
        raise ValueError("native policy exceeds the 910B UB budget")
    # Tile streams overlap decode/publish with two slots. Long-K full/tail
    # pipelines share one slot to stay within the event-ID budget.
    buffered = [v for v in micros if ub_bytes(v, 2) <= 196608]
    slots = 2 if buffered and (block_m < 128 or k <= panel_k) else 1
    micro = max(buffered if slots == 2 else micros)
    return dict(
        K=k,
        N=n,
        PANEL_K=panel_k,
        STEP_K=step_k,
        BM=block_m,
        BN=bn,
        CK=ck,
        MICRO_K=micro,
        DECODE_SLOTS=slots,
        OUTPUT_CACHE="bypass" if large else "normal",
    )


def mean_row_policy(k, n, mean_rows, *, panel_k=None, block_n=None):
    """Choose the largest BM <= mean rows/expert, clamped to [16, 256].

    The estimate comes from host-known route counts, never a device histogram.
    It affects tiling only: every expert's actual rows are still fully tiled.
    """
    if not math.isfinite(mean_rows) or mean_rows < 0:
        raise ValueError("finite nonnegative mean expert rows required")
    bm = max(b for b in (16, 32, 64, 128, 256) if b <= max(16, mean_rows))
    return native_policy(
        k,
        n,
        policy="large" if bm >= 128 else "small",
        panel_k=panel_k,
        block_n=block_n,
        block_m=bm,
    )


class MXFP4SwiGLU:
    """FP16 [gate,up] -> FP16 activation; arithmetic stays in FP32 UB."""

    def __init__(
        self, runtime=None, *, logical_d=V41.intermediate, limit=10.0, prefix=False
    ):
        from deepseek_v4_1_kernels.ascendflow_ops.elementwise import (
            mxfp4_swiglu,
            mxfp4_swiglu_prefix,
        )

        entry = mxfp4_swiglu_prefix if prefix else mxfp4_swiglu
        self.kernel = entry.compile(runtime=runtime, D=logical_d, CLAMP=limit)
        self.prefix = prefix
        self.entry = entry
        self.large = None
        self.d = logical_d
        self.limit = float(limit)

    def bind(self, gate_up, *, out, rows=None):
        import torch

        arguments = {"Rows": rows} if self.prefix else {}
        kernel = self.kernel
        if gate_up.shape[0] >= 80:
            if self.large is None:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("warm the SwiGLU row tile before Graph capture")
                self.large = self.entry.compile(
                    runtime=self.kernel.runtime,
                    D=self.d,
                    CLAMP=self.limit,
                    ROWS_PER_TASK=2,
                )
            kernel = self.large
        return kernel.bind(GateUp=gate_up, Y=out, **arguments)

    def __call__(self, gate_up, *, out=None, rows=None):
        if out is None:
            out = gate_up.new_empty((gate_up.shape[0], self.d))
        self.bind(gate_up, out=out, rows=rows)()
        return out


class MXFP4GroupedGemm:
    """One BM per invocation, estimated from mean rows/expert before capture.

    P/S2 are the plain GEMM's v2 packed payloads stacked on the expert axis.
    GroupList is device int64 cumulative exclusive ends, without a leading 0.
    The caller guarantees 0 <= ends[0] <= ... <= ends[-1] <= capacity.
    Empty experts are skipped; unused output capacity is untouched. No host readback,
    implicit packing, dtype conversion or communication occurs at launch.
    """

    def __init__(
        self,
        runtime=None,
        *,
        logical_k=V41.hidden,
        logical_n=2 * V41.intermediate,
        metadata=False,
        experts=V41.experts,
        policy="small",
        panel_k=None,
        block_n=None,
        block_m=None,
    ):
        if type(experts) is not int or experts <= 0:
            raise ValueError("positive expert count required")
        self.k, self.n, self.experts = logical_k, logical_n, experts
        self.adaptive = block_m is None
        self.variants = {}
        self.uses_metadata = metadata
        self.params = native_policy(
            logical_k,
            logical_n,
            policy=policy,
            panel_k=panel_k,
            block_n=block_n,
            block_m=block_m,
        )
        self.block_n = min(self.params["BN"], 128) if block_n is None else block_n
        self.kernel = self._compile(self.params, runtime)
        self.variants[self.params["BM"]] = self.kernel

    def _compile(self, params, runtime):
        from deepseek_v4_1_kernels.ascendflow_ops.mxfp4 import mxfp4_grouped_gemm

        return mxfp4_grouped_gemm.compile(
            runtime=runtime, E=self.experts, IS_METADATA=self.uses_metadata, **params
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
        """Bind one GEMM; EP callers estimate mean rows over the global experts.

        By default capacity is the local route budget. Shared global-capacity
        EP buffers must supply mean_expert_rows, excluding nonlocal capacity.
        """
        import torch

        from deepseek_v4_1_kernels.ops.mxfp4_routes import MXFP4Routes

        bound = x.shape[0] if max_expert_rows is None else max_expert_rows
        if not 0 <= bound <= x.shape[0]:
            raise ValueError("expert-row bound exceeds routed capacity")
        mean = (
            x.shape[0] / self.experts if mean_expert_rows is None else mean_expert_rows
        )
        if not math.isfinite(mean) or mean < 0:
            raise ValueError("finite nonnegative mean expert rows required")
        if self.adaptive:
            params = mean_row_policy(
                self.k,
                self.n,
                min(mean, bound),
                panel_k=self.params["PANEL_K"],
                block_n=self.block_n,
            )
        else:
            params = self.params
        bm, bn = params["BM"], params["BN"]
        if bm not in self.variants:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("warm the selected MoE tile before Graph capture")
            self.variants[bm] = self._compile(params, self.kernel.runtime)
        kernel = self.variants[bm]
        prepare = None
        plan = routing
        if bm < 128 or self.k <= params["STEP_K"]:
            tasks, prepare = MXFP4Routes(device=x.device).bind_tile_plans(
                routing,
                x.shape[0],
                self.n,
                [(bm, bn, 1, max(1, x.shape[0]), 0)],
                compact=self.uses_metadata,
            )
            plan = tasks[0]
        invoke = kernel.bind(A=x, P=packed, S2=scales, Routing=plan, C=out)

        def run():
            if prepare is not None:
                prepare()
            invoke()

        run.kernel_names = (kernel.name,)
        run.block_m = bm
        return run

    def __call__(
        self,
        x,
        packed,
        scales,
        routing,
        *,
        out=None,
        max_expert_rows=None,
        mean_expert_rows=None,
    ):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(
            x,
            packed,
            scales,
            routing,
            out=out,
            max_expert_rows=max_expert_rows,
            mean_expert_rows=mean_expert_rows,
        )()
        return out


class MXFP4LocalExperts:
    """Two prepared GMMs and the DSv4.1 clipped SiLU, in sorted local row order.

    The two weight pairs are (P,S2). GMM1 columns are [gate_local,up_local];
    GMM2 returns this rank's down-projection contribution. EP combine and TP
    all-reduce belong to the caller. All expert arithmetic uses FP16 operands,
    FP32 GEMM accumulation, and FP32 activation statistics.
    """

    def __init__(
        self,
        gate_up,
        down,
        gate_up_weight,
        down_weight,
        *,
        limit=10.0,
        activation_op=None,
    ):
        if (
            gate_up.experts != down.experts
            or gate_up.k != down.n
            or gate_up.n != 2 * down.k
            or gate_up.uses_metadata != down.uses_metadata
            or limit <= 0
        ):
            raise ValueError(
                "inconsistent local gate/up/down geometry or activation limit"
            )
        self.gate_up, self.down = gate_up, down
        self.gate_up_weight, self.down_weight = gate_up_weight, down_weight
        self.limit = float(limit)
        if activation_op is None:
            activation_op = MXFP4SwiGLU(
                gate_up.runtime
                if hasattr(gate_up, "runtime")
                else gate_up.kernel.runtime,
                logical_d=down.k,
                limit=self.limit,
                prefix=True,
            )
        if (
            activation_op.d != down.k
            or activation_op.limit != self.limit
            or not activation_op.prefix
        ):
            raise ValueError("activation geometry/clamp differs from the local experts")
        self.activation_op = activation_op

    def bind(
        self,
        x,
        routing,
        *,
        gate_up,
        activation,
        out,
        max_expert_rows=None,
        mean_expert_rows=None,
    ):
        """Bind two GEMMs and one activation to caller-owned stable buffers."""
        gate = self.gate_up.bind(
            x,
            *self.gate_up_weight,
            routing,
            out=gate_up,
            max_expert_rows=max_expert_rows,
            mean_expert_rows=mean_expert_rows,
        )
        rows = routing[1:2] if self.gate_up.uses_metadata else routing[-1:]
        activate = self.activation_op.bind(gate_up, out=activation, rows=rows)
        down = self.down.bind(
            activation,
            *self.down_weight,
            routing,
            out=out,
            max_expert_rows=max_expert_rows,
            mean_expert_rows=mean_expert_rows,
        )

        def invoke():
            gate()
            activate()
            down()
            return out

        invoke.projections = (gate, down)
        return invoke

    def __call__(
        self,
        x,
        routing,
        *,
        gate_up=None,
        activation=None,
        out=None,
        max_expert_rows=None,
        mean_expert_rows=None,
    ):
        gate_up = (
            x.new_empty((x.shape[0], self.gate_up.n)) if gate_up is None else gate_up
        )
        activation = (
            x.new_empty((x.shape[0], self.down.k)) if activation is None else activation
        )
        out = x.new_empty((x.shape[0], self.down.n)) if out is None else out
        return self.bind(
            x,
            routing,
            gate_up=gate_up,
            activation=activation,
            out=out,
            max_expert_rows=max_expert_rows,
            mean_expert_rows=mean_expert_rows,
        )()

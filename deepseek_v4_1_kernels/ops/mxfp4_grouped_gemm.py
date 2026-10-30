"""Prepared local MXFP4 x FP16 GMM; current stream, stable Graph workspace."""

import math

from deepseek_v4_1_kernels.config import V41


def native_policy(k, n, *, policy="small", panel_k=None, block_n=None):
    """Native storage and compute geometry; both policies share weight payloads."""
    panel_k = (k if k <= 320 else math.gcd(k, 256)) if panel_k is None else panel_k
    block_n = (128 if n % 128 == 0 else 64) if block_n is None else block_n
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
    bn = block_n if large or n % 256 or block_n == 64 else 256
    vector_k = panel_k // 2 if bn <= 128 else panel_k
    # PK<=320 keeps both native policies inside 910B UB/L1 budgets.
    if panel_k > 320:
        raise ValueError(
            "native panel_k must be <=320 for the 910B policy memory budget"
        )
    return dict(
        K=k,
        N=n,
        PANEL_K=panel_k,
        BM=256 if large else 32,
        BN=bn,
        CK=math.gcd(64, panel_k),
        MICRO_K=math.gcd(128 if large else 64, vector_k),
        DECODE_SLOTS=1,
        OUTPUT_CACHE="bypass" if large else "normal",
        SWIZZLE=8 if large and k > panel_k else 1,
    )


class MXFP4SwiGLU:
    """FP16 [gate,up] -> FP16 activation; arithmetic stays in FP32 UB."""

    def __init__(self, runtime=None, *, logical_d=V41.intermediate, limit=10.0, prefix=False):
        from deepseek_v4_1_kernels.ascendflow_ops.elementwise import mxfp4_swiglu, mxfp4_swiglu_prefix

        entry = mxfp4_swiglu_prefix if prefix else mxfp4_swiglu
        self.kernel = entry.compile(runtime=runtime, D=logical_d, CLAMP=limit)
        self.prefix = prefix
        self.d = logical_d
        self.limit = float(limit)

    def bind(self, gate_up, *, out, rows=None):
        arguments = {"Rows": rows} if self.prefix else {}
        return self.kernel.bind(GateUp=gate_up, Y=out, **arguments)

    def __call__(self, gate_up, *, out=None, rows=None):
        if out is None:
            out = gate_up.new_empty((gate_up.shape[0], self.d))
        self.bind(gate_up, out=out, rows=rows)()
        return out


class MXFP4GroupedGemm:
    """One JIT E/K/N policy, with dynamic capacity and device group ends.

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
    ):
        if type(experts) is not int or experts <= 0:
            raise ValueError("positive expert count required")
        self.k, self.n, self.experts = logical_k, logical_n, experts
        self.uses_metadata = metadata
        self.routing_name = "Metadata" if metadata else "GroupList"
        from deepseek_v4_1_kernels.ascendflow_ops.mxfp4 import (
            mxfp4_grouped_gemm,
            mxfp4_grouped_gemm_metadata,
        )

        definition = mxfp4_grouped_gemm_metadata if metadata else mxfp4_grouped_gemm
        self.kernel = definition.compile(
            runtime=runtime,
            E=experts,
            SEARCH_STEPS=experts.bit_length(),
            **native_policy(
                logical_k, logical_n, policy=policy, panel_k=panel_k, block_n=block_n
            ),
        )

    def bind(self, x, packed, scales, routing, *, out):
        """Routing is GroupList or router-produced metadata, chosen at construction."""
        return self.kernel.bind(
            A=x, P=packed, S2=scales, C=out, **{self.routing_name: routing}
        )

    def __call__(self, x, packed, scales, routing, *, out=None):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out)()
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
                gate_up.kernel.runtime,
                logical_d=down.k,
                limit=self.limit,
                prefix=True,
            )
        if activation_op.d != down.k or activation_op.limit != self.limit or not activation_op.prefix:
            raise ValueError("activation geometry/clamp differs from the local experts")
        self.activation_op = activation_op

    def bind(self, x, routing, *, gate_up, activation, out):
        """Bind two GEMMs and one activation to caller-owned stable buffers."""
        gate = self.gate_up.bind(x, *self.gate_up_weight, routing, out=gate_up)
        rows = routing[1:2] if self.gate_up.uses_metadata else routing[-1:]
        activate = self.activation_op.bind(gate_up, out=activation, rows=rows)
        down = self.down.bind(activation, *self.down_weight, routing, out=out)

        def invoke():
            gate()
            activate()
            down()
            return out

        return invoke

    def __call__(self, x, routing, *, gate_up=None, activation=None, out=None):
        gate_up = (
            x.new_empty((x.shape[0], self.gate_up.n)) if gate_up is None else gate_up
        )
        activation = (
            x.new_empty((x.shape[0], self.down.k)) if activation is None else activation
        )
        out = x.new_empty((x.shape[0], self.down.n)) if out is None else out
        return self.bind(x, routing, gate_up=gate_up, activation=activation, out=out)()

"""BF16 JIT projections and the shared expert MLP."""

from __future__ import annotations

from deepseek_v4_1_kernels.ascendflow_ops.projection import (
    dense_projection,
    wo_a_projection,
)
from deepseek_v4_1_kernels.config import V41


def repack_linear(weight):
    """Startup-only [N,K] BF16 checkpoint weight -> contiguous [1,K,N]."""
    if weight.ndim != 2 or str(weight.dtype) != "torch.bfloat16":
        raise ValueError("repack_linear expects [N,K] BF16 weight")
    return weight.T.contiguous().unsqueeze(0)


def repack_wo_a(weight, groups=8):
    """View checkpoint [G*R,K] as [G,R,K]; preserve storage without repack."""
    if str(weight.dtype) != "torch.bfloat16" or weight.ndim not in (2, 3):
        raise ValueError("repack_wo_a expects BF16 [G*R,K] or [G,R,K] weight")
    if not weight.is_contiguous():
        raise ValueError("wo_a checkpoint weight must be contiguous")
    if weight.ndim == 2:
        if groups <= 0 or weight.shape[0] % groups:
            raise ValueError("flattened wo_a rows must divide into complete groups")
        weight = weight.reshape(groups, weight.shape[0] // groups, weight.shape[1])
    return weight


class DenseProjection:
    def __init__(
        self,
        runtime=None,
        *,
        k=V41.hidden,
        columns=V41.head_dim,
        out_dtype="bf16",
    ):
        self.kernel = dense_projection.compile(
            runtime=runtime, K=k, COLUMNS=columns, OUT_DTYPE=out_dtype
        )
        self.runtime = self.kernel.runtime
        self.columns = columns
        self.dtype = getattr(
            self.runtime.torch, "bfloat16" if out_dtype == "bf16" else "float32"
        )

    def bind(self, x, weight, *, out):
        return self.kernel.bind(X=x, W=weight, Y=out)

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], self.columns), dtype=self.dtype)
        self.kernel(X=x, W=weight, Y=out)
        return out


class WoAProjection:
    def __init__(
        self,
        runtime=None,
        *,
        k=V41.wo_k,
        groups=V41.wo_groups,
        rank=V41.wo_rank,
    ):
        self.kernel = wo_a_projection.compile(
            runtime=runtime,
            K=k,
            GROUP_COUNT=groups,
            RANK=rank,
            BN=128 if rank % 256 else 256,
        )
        self.runtime = self.kernel.runtime
        self.groups, self.rank = groups, rank

    def bind(self, x, weight, *, out):
        return self.kernel.bind(X=x, W=weight, Y=out)

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], self.groups, self.rank))
        self.kernel(X=x, W=weight, Y=out)
        return out


class SharedMLP:
    """BF16 gate/up -> clipped SwiGLU -> BF16 down; caller supplies scratch."""

    def __init__(
        self,
        gate_projection,
        up_projection,
        down_projection,
        swiglu,
        gate_weight,
        up_weight,
        down_weight,
    ):
        if any(
            op.dtype != op.runtime.torch.bfloat16
            for op in (gate_projection, up_projection, down_projection)
        ):
            raise ValueError("shared MLP projections must publish BF16 outputs")
        self.gate, self.up, self.down, self.swiglu = (
            gate_projection,
            up_projection,
            down_projection,
            swiglu,
        )
        self.gate_weight, self.up_weight, self.down_weight = (
            gate_weight,
            up_weight,
            down_weight,
        )

    def __call__(self, x, *, gate, up, activation, out):
        self.gate(x, self.gate_weight, out=gate)
        self.up(x, self.up_weight, out=up)
        self.swiglu(gate, up, out=activation)
        self.down(activation, self.down_weight, out=out)
        return out

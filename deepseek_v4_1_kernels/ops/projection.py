"""Precompiled BF16 dense/shared-MLP/wo_a projections; no online compilation."""

from __future__ import annotations

from deepseek_v4_1_kernels.runtime.ascendflow import load_kernel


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
    def __init__(self, runtime, library):
        self.kernel = load_kernel(runtime, library, "dense_projection")
        self.runtime = self.kernel.runtime
        spec = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "Y")
        self.columns = spec["shape"][1]
        self.dtype = getattr(
            self.runtime.torch, "bfloat16" if spec["dtype"] == "bf16" else "float32"
        )

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], self.columns), dtype=self.dtype)
        self.kernel(X=x, W=weight, Y=out)
        return out


class WoAProjection:
    def __init__(self, runtime, library):
        self.kernel = load_kernel(runtime, library, "wo_a_projection")
        self.runtime = self.kernel.runtime
        spec = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "Y")
        self.groups, self.rank = spec["shape"][1:]
        weight = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "W")
        if weight["shape"][:2] != [self.groups, self.rank]:
            raise ValueError("rebuild wo_a_projection for checkpoint [G,R,K] weights")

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

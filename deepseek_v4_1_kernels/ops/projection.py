"""Precompiled BF16 dense/shared-MLP/wo_a projections; no online compilation."""

from __future__ import annotations


def repack_linear(weight):
    """Startup-only [N,K] BF16 checkpoint weight -> contiguous [1,K,N]."""
    if weight.ndim != 2 or str(weight.dtype) != "torch.bfloat16":
        raise ValueError("repack_linear expects [N,K] BF16 weight")
    return weight.T.contiguous().unsqueeze(0)


def repack_wo_a(weight, groups=8):
    """Startup-only [G*R,K] or [G,R,K] BF16 weight -> contiguous [G,K,R]."""
    if str(weight.dtype) != "torch.bfloat16" or weight.ndim not in (2, 3):
        raise ValueError("repack_wo_a expects BF16 [G*R,K] or [G,R,K] weight")
    if weight.ndim == 2:
        if groups <= 0 or weight.shape[0] % groups:
            raise ValueError("flattened wo_a rows must divide into complete groups")
        weight = weight.reshape(groups, weight.shape[0] // groups, weight.shape[1])
    return weight.transpose(1, 2).contiguous()


class DenseProjection:
    def __init__(self, runtime, library):
        self.runtime = runtime
        self.kernel = runtime.kernel(library, "dense_projection")
        spec = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "Y")
        self.columns = spec["shape"][1]
        self.dtype = getattr(
            runtime.torch, "bfloat16" if spec["dtype"] == "bf16" else "float32"
        )

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], self.columns), dtype=self.dtype)
        self.kernel(X=x, W=weight, Y=out)
        return out


class WoAProjection:
    def __init__(self, runtime, library):
        self.runtime = runtime
        self.kernel = runtime.kernel(library, "wo_a_projection")
        spec = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "Y")
        self.groups, self.rank = spec["shape"][1:]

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

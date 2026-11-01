"""BF16 RMSNorm and clipped SwiGLU."""

from deepseek_v4_1_kernels.ascendflow_ops.elementwise import (
    clipped_swiglu,
    clipped_swiglu_packed,
    rms_norm,
)
from deepseek_v4_1_kernels.config import V41


class RMSNorm:
    def __init__(self, runtime=None, *, dimension=V41.hidden, epsilon=1e-20):
        self.kernel = rms_norm.compile(runtime=runtime, D=dimension, EPS=epsilon)

    def bind(self, x, weight, *, out):
        return self.kernel.bind(X=x, Weight=weight, Y=out)

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty(x.shape)
        self.kernel(X=x, Weight=weight, Y=out)
        return out


class ClippedSwiGLU:
    def __init__(self, runtime=None, *, dimension=V41.intermediate, limit=10.0):
        self.kernel = clipped_swiglu.compile(runtime=runtime, D=dimension, CLAMP=limit)

    def bind(self, gate, up, *, out):
        return self.kernel.bind(Gate=gate, Up=up, Y=out)

    def __call__(self, gate, up, *, out=None):
        if out is None:
            out = gate.new_empty(gate.shape)
        self.kernel(Gate=gate, Up=up, Y=out)
        return out


class PackedClippedSwiGLU:
    """BF16 [gate, up] input with an explicit caller-owned output."""

    def __init__(self, runtime=None, *, dimension=V41.intermediate, limit=10.0):
        self.kernel = clipped_swiglu_packed.compile(
            runtime=runtime, D=dimension, CLAMP=limit
        )

    def __call__(self, gate_up, *, out):
        self.kernel(GateUp=gate_up, Y=out)
        return out

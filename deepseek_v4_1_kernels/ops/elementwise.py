"""BF16 RMSNorm and clipped SwiGLU."""

from deepseek_v4_1_kernels.runtime.ascendflow import Operator


class RMSNorm(Operator):
    def __init__(self, runtime, library):
        super().__init__(runtime, library, "rms_norm")

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty(x.shape)
        self.kernel(X=x, Weight=weight, Y=out)
        return out


class ClippedSwiGLU(Operator):
    def __init__(self, runtime, library):
        super().__init__(runtime, library, "clipped_swiglu")

    def __call__(self, gate, up, *, out=None):
        if out is None:
            out = gate.new_empty(gate.shape)
        self.kernel(Gate=gate, Up=up, Y=out)
        return out

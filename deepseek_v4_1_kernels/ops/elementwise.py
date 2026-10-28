"""BF16 RMSNorm and clipped SwiGLU."""

from deepseek_v4_1_kernels.runtime.ascendflow import load_kernel


class RMSNorm:
    def __init__(self, runtime, library):
        self.kernel = load_kernel(runtime, library, "rms_norm")

    def __call__(self, x, weight, *, out=None):
        if out is None:
            out = x.new_empty(x.shape)
        self.kernel(X=x, Weight=weight, Y=out)
        return out


class ClippedSwiGLU:
    def __init__(self, runtime, library):
        self.kernel = load_kernel(runtime, library, "clipped_swiglu")

    def __call__(self, gate, up, *, out=None):
        if out is None:
            out = gate.new_empty(gate.shape)
        self.kernel(Gate=gate, Up=up, Y=out)
        return out

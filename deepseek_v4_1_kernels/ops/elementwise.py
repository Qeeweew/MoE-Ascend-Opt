"""BF16 RMSNorm and dtype-specialized clipped SwiGLU."""

from deepseek_v4_1_kernels.ascendflow_ops.elementwise import (
    clipped_swiglu,
    clipped_swiglu_packed,
    clipped_swiglu_packed_prefix,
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


def _row_kernel(op, rows):
    """The same row policy for both storage dtypes and input layouts."""
    import torch

    if rows < 80:
        return op.kernel
    if op.large is None:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("warm the SwiGLU row tile before Graph capture")
        op.large = op.entry.compile(
            runtime=op.kernel.runtime,
            D=op.d,
            CLAMP=op.limit,
            DTYPE=op.dtype,
            ROWS_PER_TASK=2,
        )
    return op.large


class ClippedSwiGLU:
    def __init__(
        self, runtime=None, *, dimension=V41.intermediate, limit=10.0, dtype="bf16"
    ):
        self.entry = clipped_swiglu
        self.kernel = self.entry.compile(
            runtime=runtime, D=dimension, CLAMP=limit, DTYPE=dtype
        )
        self.d, self.limit, self.dtype = dimension, float(limit), dtype
        self.large = None

    def bind(self, gate, up, *, out):
        return _row_kernel(self, gate.shape[0]).bind(Gate=gate, Up=up, Y=out)

    def __call__(self, gate, up, *, out=None):
        if out is None:
            out = gate.new_empty(gate.shape)
        self.bind(gate, up, out=out)()
        return out


class PackedClippedSwiGLU:
    """FP16/BF16 [gate, up], FP32 UB arithmetic and optional device row count."""

    def __init__(
        self,
        runtime=None,
        *,
        dimension=V41.intermediate,
        limit=10.0,
        dtype="bf16",
        prefix=False,
    ):
        self.entry = clipped_swiglu_packed_prefix if prefix else clipped_swiglu_packed
        self.kernel = self.entry.compile(
            runtime=runtime, D=dimension, CLAMP=limit, DTYPE=dtype
        )
        self.d, self.limit, self.dtype = dimension, float(limit), dtype
        self.prefix, self.large = prefix, None

    def bind(self, gate_up, *, out, rows=None):
        arguments = {"Rows": rows} if self.prefix else {}
        kernel = _row_kernel(self, gate_up.shape[0])
        return kernel.bind(GateUp=gate_up, Y=out, **arguments)

    def __call__(self, gate_up, *, out=None, rows=None):
        if out is None:
            out = gate_up.new_empty((gate_up.shape[0], self.d))
        self.bind(gate_up, out=out, rows=rows)()
        return out

"""Precompiled AscendFlow calls; no compiler imports or online builds."""


class Operator:
    """One artifact and caller-owned runtime; no compile on first invocation."""

    def __init__(self, runtime, library, entry):
        self.runtime = runtime
        self.kernel = runtime.kernel(library, entry)

    def _empty_attention(self, q, out):
        """Validate the no-launch zero-token case without reading metadata values."""
        spec = next(t for t in self.kernel.metadata["tensors"] if t["name"] == "q")
        if (
            q.ndim != 3
            or tuple(q.shape[1:]) != tuple(spec["shape"][1:])
            or q.dtype != self.runtime.torch.bfloat16
            or not q.is_contiguous()
            or q.device.type != "npu"
            or q.device.index != 0
        ):
            raise ValueError(
                "empty Q must match the artifact's BF16 [0,H,D] NPU-0 layout"
            )
        if (
            tuple(out.shape) != tuple(q.shape)
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "empty output must match Q shape, dtype, device and layout"
            )
        return out

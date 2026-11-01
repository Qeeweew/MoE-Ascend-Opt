"""Stream-ordered MoE collective buffers with stable Graph generations.

HCCL records uses on its communication stream. Allocating a new gather/result
at every layer leaves many large buffers awaiting allocator events while the
host runs ahead. The decoder already orders each collective and its consumers
on the compute stream, so serial layers can explicitly reuse these buffers.
"""

from contextvars import ContextVar
from functools import cache, wraps

import torch

_in_moe = ContextVar("dsv41_moe_collectives", default=False)


class RowBuffer:
    def __init__(self, device, width, dtype):
        self.device, self.width, self.dtype = device, width, dtype
        self.tensor, self.captured, self.retired = None, False, []

    def get(self, rows):
        capturing = torch.npu.is_current_stream_capturing()
        shrink = (
            self.tensor is not None
            and not capturing
            and not self.captured
            and 0 < rows * 4 <= self.tensor.shape[0]
        )
        if self.tensor is None or rows > self.tensor.shape[0] or shrink:
            if capturing:
                raise RuntimeError("warm MoE collective buffers before Graph capture")
            if self.tensor is not None and self.captured:
                self.retired.append(self.tensor)
            self.tensor, self.captured = None, False
            self.tensor = torch.empty(
                (rows, self.width), dtype=self.dtype, device=self.device
            )
        self.captured |= capturing
        return self.tensor[:rows]


@cache
def row_buffer(role, device, stream, width, dtype=torch.bfloat16):
    return RowBuffer(device, width, dtype)


def apply():
    from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper as geometry
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.models import deepseek_v4
    from sglang.srt.runtime_context import get_parallel

    from deepseek_v4_1_kernels.ops.mxfp4_routes import MXFP4Routes
    from moe_ascend_npu.patches import dsv41_moe_sp

    original = deepseek_v4.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    if getattr(original, "_dsv41_buffers", False):
        return
    original_global = deepseek_v4.get_global_dp_buffer
    original_local = deepseek_v4.get_local_dp_buffer
    original_combine = MXFP4Routes.combine
    original_variable_scatter = deepseek_v4.should_use_dp_reduce_scatterv

    def variable_scatter():
        # Upstream enables PyNCCL reduce_scatterv automatically for EP=DP.
        # The resident 910B path uses HCCL: equal-padded decode reduces and
        # scatters once; SUM_LEN prefill sums expert partials before slicing.
        return False if _in_moe.get() else original_variable_scatter()

    def buffer(role, rows, width):
        device = geometry.get_dp_device()
        stream = torch.npu.current_stream(device).npu_stream
        return row_buffer(role, device, stream, width, geometry.get_dp_dtype()).get(
            rows
        )

    def global_buffer(group):
        if not _in_moe.get():
            return original_global(group)
        return buffer(
            "gather", geometry.get_global_dp_buffer_len(), geometry.get_dp_hidden_size()
        )

    def local_buffer(group, hidden_size=None):
        if not _in_moe.get():
            return original_local(group, hidden_size)
        return buffer(
            "scatter",
            geometry.get_local_dp_buffer_len(),
            hidden_size or geometry.get_dp_hidden_size(),
        )

    @wraps(original_combine)
    def combine(routes, values, inverse, routing, *, out=None):
        if out is None and _in_moe.get():
            stream = torch.npu.current_stream(values.device).npu_stream
            out = row_buffer("combine", values.device, stream, values.shape[1]).get(
                routing.ids.shape[0]
            )
        return original_combine(routes, values, inverse, routing, out=out)

    @wraps(original)
    def run(layer, hidden_states, forward_batch, **kwargs):
        if (
            layer.config.model_type != "deepseek_v41"
            or hidden_states.device.type != "npu"
        ):
            return original(layer, hidden_states, forward_batch, **kwargs)
        token = _in_moe.set(True)
        try:
            if (
                dsv41_moe_sp.enabled(get_parallel(), forward_batch)
                and get_moe_a2a_backend().is_none()
                and not deepseek_v4.is_cp_active(forward_batch)
                and (
                    getattr(layer.mlp, "shared_experts", None) is None
                    or (
                        deepseek_v4._SHARED_EXPERT_LOCAL
                        and getattr(layer.mlp, "_shared_expert_tp1", False)
                    )
                )
            ):
                return dsv41_moe_sp.run(layer, hidden_states, forward_batch, **kwargs)
            return original(layer, hidden_states, forward_batch, **kwargs)
        finally:
            _in_moe.reset(token)

    run._dsv41_buffers = True
    deepseek_v4.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync = run
    deepseek_v4.get_global_dp_buffer = global_buffer
    deepseek_v4.get_local_dp_buffer = local_buffer
    deepseek_v4.should_use_dp_reduce_scatterv = variable_scatter
    MXFP4Routes.combine = combine

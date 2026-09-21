"""Actual model-forward phase for expert-cache dispatch."""
from contextvars import ContextVar

_PREFILL_PHASE = ContextVar("moe_prefill_phase", default=None)

def is_prefill_phase():
    value = _PREFILL_PHASE.get()
    if value is not None:
        return value
    # Direct graph capture happens outside ModelRunner.forward and explicitly
    # sets the upstream flag to false. Retain that capture behavior.
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    return get_is_extend_in_batch()

def install_model_forward_phase():
    from functools import wraps
    from sglang.srt.model_executor.model_runner import ModelRunner
    original = ModelRunner.forward
    @wraps(original)
    def forward(self, forward_batch, *args, **kwargs):
        mode = forward_batch.forward_mode
        is_prefill = (mode.is_extend(include_draft_extend_v2=True)
                      or mode.is_split_prefill())
        token = _PREFILL_PHASE.set(is_prefill)
        try:
            from moe_ascend_npu.replay_timeline import forward_scope
            with forward_scope(int(forward_batch.batch_size),is_prefill):
                result = original(self, forward_batch, *args, **kwargs)
            import os
            if os.environ.get("AKMOE_REPLAY_DIAGNOSTICS"):
                from moe_ascend_npu.replay_diagnostics import after_forward
                after_forward(self, forward_batch, is_prefill)
            from moe_ascend_npu.runtime_memory import after_forward as record_memory
            record_memory()
            from moe_ascend_npu.replay_timeline import after_forward as timeline_after
            timeline_after(self,forward_batch,is_prefill)
            return result
        finally:
            _PREFILL_PHASE.reset(token)
    ModelRunner.forward = forward

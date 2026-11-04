"""Skip consumer layers for globally empty CED chunks in eager prefill."""

from functools import wraps


def placeholder_aux(model, state, capture):
    """Keep the runner's unused intermediate-chunk output ABI.

    These rows are not model results: the scheduler does not sample unfinished
    chunks, no consumer SWA was computed, and draft injection is suppressed.
    """
    from sglang.srt.model_executor.forward_context import get_attn_backend

    from moe_ascend_npu.patches.dsv41_aux import capture_aux

    backend = get_attn_backend()
    backend._dsv41_skip_prefill_injection = True
    backend._ced_pending = None
    if not capture:
        return []
    return [
        capture_aux(model, state.residual, layer)
        for layer in model.dspark_layers_to_capture
    ]


def install():
    import ast

    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
        TargetHiddenKvInjector,
    )

    from moe_ascend_npu.patches.dsv41_aux import fuse_aux_capture

    def transform(tree):
        loops = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and ast.unparse(node.iter) == "range(self.start_layer, self.end_layer)"
        ]
        if len(loops) != 1:
            raise RuntimeError("V4.1 CED chunk layer loop changed")
        loop = loops[0]
        boundaries = [
            i
            for i, node in enumerate(loop.body)
            if isinstance(node, ast.If)
            and ast.unparse(node.test)
            == "late_dp_counts is not None and i == self.late_layer_start"
        ]
        if len(boundaries) != 1:
            raise RuntimeError("V4.1 CED chunk DP boundary changed")
        insertion = ast.parse(
            """
if i == self.late_layer_start and getattr(forward_batch, '_dsv41_ced_skip_all', False):
    dspark_aux_hidden_states.extend(_dsv41_placeholder_aux(self, state, capture_dspark))
    break
"""
        ).body
        loop.body[boundaries[0] : boundaries[0]] = insertion

    loop = fuse_aux_capture(
        DeepseekV4Model._forward_layers_hc_pre_from_prev, transform=transform
    )
    loop.__globals__["_dsv41_placeholder_aux"] = placeholder_aux
    DeepseekV4Model._forward_layers_hc_pre_from_prev = loop

    original = TargetHiddenKvInjector.inject_target_hidden

    @wraps(original)
    def inject(injector, *args, **kwargs):
        backend = injector.model_runner.attn_backend
        if getattr(injector, "_dsv41_in_prefill", False) and getattr(
            backend, "_dsv41_skip_prefill_injection", False
        ):
            return
        return original(injector, *args, **kwargs)

    TargetHiddenKvInjector.inject_target_hidden = inject

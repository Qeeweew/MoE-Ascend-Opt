"""DSpark mean/packing fusion and prompt-residual lifetime boundaries."""

from __future__ import annotations

from functools import wraps

import torch

from moe_ascend_npu.patches.dsv41_mhc import (
    prefill_fusion_state,
    prefill_fusions_enabled,
)


def capture_aux(model, residual, layer_id):
    state = prefill_fusion_state()
    if state is None:
        return residual.mean(dim=1)
    captures = model.dspark_layers_to_capture
    index, width = captures.index(layer_id), residual.shape[-1]
    if "aux" not in state:
        # Mean + packing write directly to this forward's independent output.
        # No storage from attention, MoE or an earlier forward is borrowed.
        state["aux"] = torch.empty(
            (residual.shape[0], len(captures) * width),
            dtype=residual.dtype,
            device=residual.device,
        )
    output = state["aux"]
    from moe_ascend_npu.patches.dsv41_mhc import operator

    return operator().mean_packed(residual, output, index)


def fuse_aux_capture(original, *, transform=None):
    """Pack independent captures and release prompt aliases at their last use."""
    import ast
    import inspect
    import textwrap

    source, first_line = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(source)))
    captures = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "append"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "dspark_aux_hidden_states"
    ]
    if len(captures) != 1:
        raise RuntimeError("V4.1 auxiliary capture changed; review the model loop")
    mean = captures[0].args[0]
    if not (
        isinstance(mean, ast.Call)
        and isinstance(mean.func, ast.Attribute)
        and mean.func.attr == "mean"
    ):
        raise RuntimeError("V4.1 auxiliary capture must be a residual mean")
    captures[0].args[0] = ast.Call(
        func=ast.Name(id="_dsv41_capture_aux", ctx=ast.Load()),
        args=[
            ast.Name(id="self", ctx=ast.Load()),
            mean.func.value,
            ast.Name(id="i", ctx=ast.Load()),
        ],
        keywords=[],
    )
    # HcState owns the live residual. These aliases are last used here, but
    # ordinary Python locals otherwise retain full prompt tensors across layers.
    release_after = {
        "mhc.HcState(hidden_states)": ("hidden_states",),
        "state.with_residual(hidden_states)": ("before_engram", "hidden_states"),
    }
    released = []
    for node in list(ast.walk(tree)):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        updated = []
        for statement in body:
            updated.append(statement)
            names = ()
            if isinstance(statement, ast.Assign):
                names = release_after.get(ast.unparse(statement.value), ())
            elif isinstance(statement, ast.Expr) and statement.value is captures[0]:
                names = ("aux",)
            if names:
                released.append(names)
                deletion = ast.Delete([ast.Name(name, ast.Del()) for name in names])
                updated.append(ast.copy_location(deletion, statement))
        node.body = updated
    if sorted(released) != sorted([*release_after.values(), ("aux",)]):
        raise RuntimeError("V4.1 residual ownership changed; review the model loop")
    if transform is not None:
        transform(tree)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    namespace = dict(original.__globals__, _dsv41_capture_aux=capture_aux)
    exec(compile(tree, inspect.getfile(original), "exec"), namespace)  # noqa: S102
    return namespace[original.__name__]


def install_aux_pruning():
    """FULL capture consumes the original aux rows, so LAST copies are unused."""
    from sglang.srt.layers.logits_processor import LogitsProcessor

    original = LogitsProcessor._get_pruned_states
    if getattr(original, "_dsv41_full_aux", False):
        return

    @wraps(original)
    def prune(
        processor,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    ):
        if prefill_fusions_enabled() and logits_metadata.capture_hidden_mode.is_full():
            # Indexing the strided packed columns materializes large contiguous
            # copies on 910B. FULL returns the original packed captures below.
            aux_hidden_states = None
        return original(
            processor,
            hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            logits_metadata,
        )

    prune._dsv41_full_aux = True
    LogitsProcessor._get_pruned_states = prune


def apply():
    from sglang.srt.layers import logits_processor
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model

    install_aux_pruning()
    original_pack = logits_processor.pack_aux_hidden_states
    if getattr(original_pack, "_dsv41_aux_fusion", False):
        return
    captured_forward = fuse_aux_capture(
        DeepseekV4Model._forward_layers_hc_pre_from_prev
    )

    @wraps(original_pack)
    def pack(aux):
        state = prefill_fusion_state()
        output = None if state is None else state.get("aux")
        if output is not None and isinstance(aux, list):
            offset = 0
            for value in aux:
                if (
                    value.shape[0] != output.shape[0]
                    or value.data_ptr()
                    != output.data_ptr() + offset * output.element_size()
                    or value.stride() != (output.shape[1], 1)
                ):
                    break
                offset += value.shape[1]
            else:
                if offset == output.shape[1]:
                    return output
        return original_pack(aux)

    pack._dsv41_aux_fusion = True
    DeepseekV4Model._forward_layers_hc_pre_from_prev = captured_forward
    logits_processor.pack_aux_hidden_states = pack

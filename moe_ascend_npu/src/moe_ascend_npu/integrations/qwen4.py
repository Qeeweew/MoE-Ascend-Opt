"""Qwen4 SGLang CPU-offload + Unified G32 Cache plugin integration.

Supports ``Qwen4MoeForConditionalGeneration`` and ``Qwen4ExpForConditionalGeneration``
on ``quarot_h32_int4_g32_v1`` checkpoints:
  - Intercepts ``Qwen2MoeSparseMoeBlock.experts`` into CPU ``QuaRotG32MoE`` +
    NPU ``UnifiedG32ExpertPool`` (Streaming Co-Residency for Prefill, Graph-safe
    ``HybridG32Executor`` for Decode/MTP Verify).
  - Keeps ``shared_expert``, ``shared_expert_gate``, GDN, QSA, HC, and MTP
    resident on NPU, and PLE embedding tables on CPU.
"""

from __future__ import annotations

import logging
import re
from functools import wraps

import torch

logger = logging.getLogger(__name__)

_QWEN4_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe", "qwen4_text", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"})
_QWEN4_ARCHITECTURES = frozenset(
    {
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ForCausalLM",
        "Qwen4ExpForCausalLM",
    }
)
_G32_FORMAT = "quarot_h32_int4_g32_v1"

# Matches both standard Qwen gate/up/down and compact w1/w3/w2 expert tensor names
_QWEN4_G32_EXPERT_RE = re.compile(
    r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.(weight|scale|weight_scale|weight_scale_inv)$"
)
_QWEN4_G32_FUSED_RE = re.compile(
    r"^.*layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)\.(weight|scale|weight_scale|weight_scale_inv)$"
)
_LAYER_ID_RE = re.compile(r"layers\.(\d+)\.mlp\.experts$")
_PROJ_TO_SHARD = {
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def is_qwen4_model_config(hf_config) -> bool:
    if hf_config is None:
        return False
    text = getattr(hf_config, "text_config", hf_config)
    model_type = getattr(hf_config, "model_type", None)
    text_type = getattr(text, "model_type", None)
    if model_type in _QWEN4_MODEL_TYPES or text_type in _QWEN4_MODEL_TYPES:
        return True
    archs = getattr(hf_config, "architectures", None) or ()
    return any(arch in _QWEN4_ARCHITECTURES for arch in archs)


def _extract_moe_format(obj) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for key in (
            "quarot_g32_format",
            "moe_format",
            "qwen4_target_moe_format",
            "dsv41_target_moe_format",
            "target_moe_format",
            "format",
            "quant_method",
        ):
            val = obj.get(key)
            if isinstance(val, str) and val == _G32_FORMAT:
                return val
        return None
    for attr in (
        "quarot_g32_format",
            "moe_format",
        "qwen4_target_moe_format",
        "dsv41_target_moe_format",
        "target_moe_format",
        "format",
    ):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val == _G32_FORMAT:
            return val
    return None


def extract_mid_hadamard(hf_config=None, quant_config=None) -> int:
    """Read ``quarot_g32_mid_hadamard`` (32 or 128, default 32) from model or quant config."""
    text = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None
    containers = (
        quant_config,
        text,
        hf_config,
        getattr(text, "quantization_config", None) if text is not None else None,
        getattr(hf_config, "quantization_config", None) if hf_config is not None else None,
    )
    for key in ("quarot_g32_mid_hadamard", "mid_hadamard"):
        for obj in containers:
            if obj is None:
                continue
            val = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            if val is not None:
                mh = int(val)
                if mh not in (32, 128):
                    raise ValueError(
                        f"unsupported quarot_g32_mid_hadamard={mh}; expected 32 or 128"
                    )
                return mh
    return 32


def is_qwen4_g32_checkpoint(hf_config=None, quant_config=None) -> bool:
    """Return True when the model is Qwen4 with a ``quarot_h32_int4_g32_v1`` expert checkpoint."""
    if quant_config is not None:
        if (getattr(quant_config, "_qwen4_g32", False) or getattr(quant_config, "_quarot_g32", False) or (callable(getattr(quant_config, "get_name", None)) and quant_config.get_name() == "quarot_g32")):
            return True
        if _extract_moe_format(quant_config) == _G32_FORMAT:
            return True
    if hf_config is None or not is_qwen4_model_config(hf_config):
        return False
    text = getattr(hf_config, "text_config", hf_config)
    for container in (
        hf_config,
        text,
        getattr(hf_config, "quantization_config", None),
        getattr(text, "quantization_config", None),
    ):
        if _extract_moe_format(container) == _G32_FORMAT:
            return True
    return False


def qwen4_moe_forward(
    self,
    hidden_states: torch.Tensor,
    forward_batch=None,
    defer_finalize: bool = False,
) -> torch.Tensor:
    """Forward for ``Qwen2MoeSparseMoeBlock`` when routed experts use ``CPUOffloadMethod``.

    Keeps ``self.shared_expert`` and ``self.shared_expert_gate`` resident on NPU
    while overlapping CPU/hybrid routed execution with NPU shared MLP.
    """
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.utils import reduce_moe_output

    if defer_finalize:
        raise ValueError("Qwen4 CPU/cache offload does not use FlashInfer deferred finalize")

    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    x = hidden_states.view(-1, hidden_dim)
    num_tokens = x.shape[0]
    if num_tokens == 0:
        return hidden_states.new_empty(orig_shape)

    method = self.experts.quant_method
    router_logits, _ = self.gate(x)
    topk_output = self.topk(x, router_logits)
    if not TopKOutputChecker.format_is_standard(topk_output):
        raise ValueError("Qwen4 CPU/cache offload expects standard TopKOutput(weights, ids, logits)")

    prefill = (
        getattr(method, "npu_prefill", None) is not None
        and forward_batch is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
        and num_tokens >= method.npu_prefill_min_tokens
        and not torch.npu.is_current_stream_capturing()
    )

    if prefill:
        ticket = method.start(x, topk_output, npu_prefill=True)
        if getattr(self, "shared_expert", None) is not None:
            if num_tokens > 4096:
                shared_output = torch.empty_like(x)
                for _s in range(0, num_tokens, 4096):
                    _e = min(_s + 4096, num_tokens)
                    shared_output[_s:_e] = self._forward_shared_experts(
                        x[_s:_e], apply_gate=True
                    )
            else:
                shared_output = self._forward_shared_experts(x, apply_gate=True)
        else:
            shared_output = None
        routed = method.finish(ticket)
        output = routed if shared_output is None else routed + shared_output
    elif getattr(method, "hybrid_executor", None) is not None:
        if getattr(self, "shared_expert", None) is not None:
            shared_fn = getattr(self, "_moe_offload_shared_cb", None)
            if shared_fn is None:
                def shared_fn(inp, _q, _blk=self):
                    return _blk._forward_shared_experts(inp, apply_gate=True)
                self._moe_offload_shared_cb = shared_fn
        else:
            shared_fn = None
        output = method.hybrid_executor(
            x,
            topk_output.topk_ids,
            topk_output.topk_weights,
            shared_fn=shared_fn,
        )
    else:
        ticket = method.start(x, topk_output, npu_prefill=False)
        shared_output = (
            self._forward_shared_experts(x, apply_gate=True)
            if getattr(self, "shared_expert", None) is not None
            else None
        )
        routed = method.finish(ticket)
        output = routed if shared_output is None else routed + shared_output

    if getattr(self, "reduce_results", False):
        output = reduce_moe_output(output)
    return output.view(orig_shape)


def _stream_qwen4_g32_weights(model, weights, original_load_weights):
    """Intercept ``quarot_h32_int4_g32_v1`` routed expert tensors before SGLang's generic loader.

    Qwen4 G32 checkpoints store four 3D fused tensors per layer
    (``gate_up_proj.{weight,scale}``, ``down_proj.{weight,scale}``).  Buffer the
    compact uint8 tensors per layer until all four arrive, then flush them in
    strict expert-major order (all 6 projections per expert consecutively) and
    immediately free the layer staging tensors.
    """
    from moe_ascend_npu.integrations.routed import CPUOffloadMethod

    offload_params: dict[str, torch.nn.Parameter] = {}
    layer_offload_params: dict[int, dict[str, torch.nn.Parameter]] = {}
    for mod_name, mod in model.named_modules():
        qm = getattr(mod, "quant_method", None)
        if isinstance(qm, CPUOffloadMethod) and qm.g32:
            m_layer = _LAYER_ID_RE.search(mod_name)
            layer_bucket = (
                layer_offload_params.setdefault(int(m_layer.group(1)), {})
                if m_layer
                else None
            )
            for pname, param in mod.named_parameters(recurse=False):
                full = f"{mod_name}.{pname}" if mod_name else pname
                offload_params[full] = param
                if layer_bucket is not None:
                    layer_bucket[pname] = param

    if not offload_params:
        return original_load_weights(model, weights)

    layer_staging: dict[int, dict[str, tuple[str, torch.Tensor]]] = {}

    def _flush_layer(layer_idx: int) -> None:
        staged = layer_staging.pop(layer_idx)
        bucket = layer_offload_params[layer_idx]
        gu_w_name, gu_w = staged["gu_w"]
        gu_s_name, gu_s = staged["gu_s"]
        dn_w_name, dn_w = staged["dn_w"]
        dn_s_name, dn_s = staged["dn_s"]
        p_w13 = bucket["w13_weight"]
        p_s13 = bucket["w13_weight_scale_inv"]
        p_w2 = bucket["w2_weight"]
        p_s2 = bucket["w2_weight_scale_inv"]
        num_e = int(gu_w.shape[0])
        inter = int(gu_w.shape[1]) // 2
        for e in range(num_e):
            p_w13.weight_loader(p_w13, gu_w[e, :inter], gu_w_name, shard_id="w1", expert_id=e)
            p_s13.weight_loader(p_s13, gu_s[e, :inter], gu_s_name, shard_id="w1", expert_id=e)
            p_w13.weight_loader(p_w13, gu_w[e, inter:], gu_w_name, shard_id="w3", expert_id=e)
            p_s13.weight_loader(p_s13, gu_s[e, inter:], gu_s_name, shard_id="w3", expert_id=e)
            p_w2.weight_loader(p_w2, dn_w[e], dn_w_name, shard_id="w2", expert_id=e)
            p_s2.weight_loader(p_s2, dn_s[e], dn_s_name, shard_id="w2", expert_id=e)
        del staged, gu_w, gu_s, dn_w, dn_s

    def _filtered_weights():
        for name, loaded_weight in weights:
            fmatch = _QWEN4_G32_FUSED_RE.fullmatch(name)
            if fmatch is not None and "mtp." not in name:
                layer_idx = int(fmatch.group(1))
                proj, kind = fmatch.group(2), fmatch.group(3)
                if layer_idx in layer_offload_params:
                    is_scale = kind != "weight"
                    slot_key = ("gu_" if proj == "gate_up_proj" else "dn_") + ("s" if is_scale else "w")
                    staged = layer_staging.setdefault(layer_idx, {})
                    staged[slot_key] = (name, loaded_weight.to(device="cpu").contiguous())
                    if len(staged) == 4:
                        _flush_layer(layer_idx)
                    continue

            match = _QWEN4_G32_EXPERT_RE.fullmatch(name)
            if match is not None and "mtp." not in name:
                prefix, expert_str, proj, kind = match.groups()
                shard_id = _PROJ_TO_SHARD[proj]
                is_scale = kind != "weight"
                target_base = "w13" if shard_id in ("w1", "w3") else "w2"
                param_key = (
                    f"{prefix}.{target_base}_{'weight_scale_inv' if is_scale else 'weight'}"
                )
                param = offload_params.get(param_key)
                if param is None and not prefix.startswith("model."):
                    param = offload_params.get(f"model.{param_key}")
                if param is None and prefix.startswith("language_model."):
                    param = offload_params.get(param_key.replace("language_model.", "", 1))
                if param is None:
                    m_lid = re.search(r"layers\.(\d+)\.mlp\.experts", prefix)
                    if m_lid is not None:
                        bucket = layer_offload_params.get(int(m_lid.group(1)))
                        if bucket is not None:
                            param = bucket.get(
                                f"{target_base}_{'weight_scale_inv' if is_scale else 'weight'}"
                            )
                if param is not None:
                    param.weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=int(expert_str),
                    )
                    continue
            yield name, loaded_weight

        if layer_staging:
            missing = {k: sorted(v.keys()) for k, v in layer_staging.items()}
            raise ValueError(f"incomplete Qwen4 G32 fused expert layers in checkpoint: {missing}")

    return original_load_weights(model, _filtered_weights())

def install_qwen4_patches() -> None:
    """Install Qwen4 MoE forward & G32 weight-loading hooks idempotently."""
    from moe_ascend_npu.integrations.routed import CPUOffloadMethod
    from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    if not getattr(Qwen2MoeSparseMoeBlock.forward, "_moe_offload_qwen4_patched", False):
        original_block_forward = Qwen2MoeSparseMoeBlock.forward

        @wraps(original_block_forward)
        def patched_block_forward(
            self,
            hidden_states: torch.Tensor,
            forward_batch=None,
            defer_finalize: bool = False,
        ) -> torch.Tensor:
            if isinstance(getattr(self.experts, "quant_method", None), CPUOffloadMethod):
                return qwen4_moe_forward(
                    self,
                    hidden_states,
                    forward_batch=forward_batch,
                    defer_finalize=defer_finalize,
                )
            return original_block_forward(
                self,
                hidden_states,
                forward_batch=forward_batch,
                defer_finalize=defer_finalize,
            )

        patched_block_forward._moe_offload_qwen4_patched = True
        Qwen2MoeSparseMoeBlock.forward = patched_block_forward

    try:
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        if not getattr(
            Qwen4ExpForConditionalGeneration.load_weights, "_moe_offload_qwen4_patched", False
        ):
            original_load = Qwen4ExpForConditionalGeneration.load_weights

            @wraps(original_load)
            def patched_load_weights(self, weights):
                return _stream_qwen4_g32_weights(self, weights, original_load)

            patched_load_weights._moe_offload_qwen4_patched = True
            Qwen4ExpForConditionalGeneration.load_weights = patched_load_weights
    except ImportError:
        logger.debug("Qwen4ExpForConditionalGeneration not available in this SGLang build")

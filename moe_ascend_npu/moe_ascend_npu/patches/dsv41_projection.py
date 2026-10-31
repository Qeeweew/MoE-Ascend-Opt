"""V4.1/910B BF16 Q/K preparation and FP32 compressor projections.

The C2 GEMMs consume startup-repacked BF16 weights and publish FP32 directly.
JIT specializations are prepared before Graph capture; repacking occurs at load time.
"""

from __future__ import annotations

import logging
from functools import cache, wraps

import torch

from deepseek_v4_1_kernels.config import V41
from moe_ascend_npu.patches.dsv41_weights import enabled

logger = logging.getLogger(__name__)


def gather_rope(freqs_cis, positions):
    """Gather from CUDA's compact complex64 table without full-length copies."""
    from deepseek_v4_1_kernels.ops.position_quant import RopeTables

    table = torch.view_as_real(freqs_cis).flatten(-2)
    valid = (positions >= 0) & (positions < table.shape[0])
    rows = table.index_select(0, positions.clamp(0, table.shape[0] - 1))
    cos = torch.where(valid[:, None], rows[:, 0::2], 1.0).contiguous()
    sin = torch.where(valid[:, None], rows[:, 1::2], 0.0).contiguous()
    return RopeTables(cos, sin, valid.int(), None)


def expanded_rope(trig):
    """Share upstream's repeated lanes and the native compact inputs per forward."""
    cos = trig.cos.repeat_interleave(2, dim=-1).view(-1, 1, 1, 64)
    sin = trig.sin.repeat_interleave(2, dim=-1).view(-1, 1, 1, 64)
    inverse_sin = -sin
    # The native rotary consumes compact FP32 lanes. Preserve those references
    # through the upstream 64-lane interface instead of slicing/copying them
    # back at every layer. Negation stays inside the native inverse kernel.
    sin._dsv41_compact_rope = (trig.cos, trig.sin, False)
    inverse_sin._dsv41_compact_rope = (trig.cos, trig.sin, True)
    return (cos, sin), (cos, inverse_sin)


def prime_rope(attentions, forward_batch, positions):
    memo = {}
    for attn in attentions:
        key = id(attn.freqs_cis)
        if key not in memo:
            trig = gather_rope(attn.freqs_cis, positions.long())
            memo[key] = (positions, trig, expanded_rope(trig))
    forward_batch._dsv41_rope_memo = memo


def compact_rope_storage(model):
    """Drop NPU adapter/legacy full-table copies after model construction."""
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

    before = torch.npu.memory_allocated()
    seen = set()
    for module in model.modules():
        freqs = getattr(module, "freqs_cis", None)
        if not isinstance(freqs, torch.Tensor) or freqs.device.type != "npu":
            continue
        seen.add(freqs.untyped_storage().data_ptr())
        owner = getattr(module, "rotary_emb", None)
        if owner is not None:
            for name in tuple(owner._buffers):
                if "cos_sin_cache" in name or name.startswith("_npu_interleaved_rope_"):
                    delattr(owner, name)
            for name in ("cos_cached_total", "sin_cached_total"):
                if hasattr(owner, name):
                    setattr(owner, name, None)
        cached = Dsv4NpuRoPE._instances.get(id(freqs))
        if cached is not None:
            cached._real_imag = None
            cached._tables.clear()
        for name in ("_dsv41_cos", "_dsv41_sin"):
            if name in module._buffers:
                delattr(module, name)
    logger.info(
        "V4.1 compact RoPE: %d shared frequency tables; released %.3f GiB full-table copies",
        len(seen),
        (before - torch.npu.memory_allocated()) / 2**30,
    )


@cache
def compressor_projection():
    from deepseek_v4_1_kernels.ops import DenseProjection

    return DenseProjection(k=V41.hidden, columns=V41.head_dim, out_dtype="f32")


@cache
def wo_a_operator(groups=V41.wo_groups):
    from deepseek_v4_1_kernels.ops import WoAProjection

    return WoAProjection(groups=groups)


@cache
def position_operator(device):
    from deepseek_v4_1_kernels.ops import PositionQuant

    return PositionQuant(device=device)


def prepare_compressor(module):
    """Load-time repack only; keep source parameters for checkpoint bookkeeping."""
    if module.compress_ratio != 2:
        return
    if module.use_fused_gate:
        raise ValueError(
            "V4.1/910B requires separate C2 wkv and wgate checkpoint weights"
        )
    from deepseek_v4_1_kernels.ops import repack_linear

    for suffix in ("wkv", "wgate"):
        weight = getattr(module, suffix).weight
        if (
            weight.shape != (V41.head_dim, V41.hidden)
            or weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
        ):
            raise ValueError(
                "V4.1/910B compressor weights must be BF16 [512,5120] on NPU"
            )
        value = repack_linear(weight.detach())
        name = "_dsv41_packed_" + suffix
        if name in module._buffers:
            setattr(module, name, value)
        else:
            module.register_buffer(name, value, persistent=False)


def apply():
    if not enabled():
        return
    import torch_npu
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_v4 import (
        DeepseekV4ForCausalLM,
        MqaAttentionBase,
        MQALayer,
    )

    if getattr(MQALayer._forward_prepare, "_dsv41_910b_projection", False):
        return
    original_kernel_heads = MqaAttentionBase._kernel_num_heads
    original_wo_a = deepseek_v4._apply_wo_a_bf16_matmul
    original_prepare = MQALayer._forward_prepare
    original_multi_prepare = MQALayer._forward_prepare_multi_stream_npu
    original_project = DeepseekV41Compressor.project
    original_post_load = DeepseekV4ForCausalLM.post_load_weights
    original_rotary = Dsv4NpuRoPE.apply_rotary_mul_inplace
    original_rope_positions = MQALayer._get_npu_rope_position_cache
    deepseek_v4.prime_rope_cos_sin = prime_rope

    @wraps(original_kernel_heads)
    def kernel_heads(self, num_tokens):
        if enabled() and self.is_dsv41:
            if self.n_local_heads not in (16, 32, 64):
                raise ValueError("V4.1/910B requires attention TP1/2/4")
            return self.n_local_heads
        return original_kernel_heads(self, num_tokens)

    MqaAttentionBase._kernel_num_heads = kernel_heads

    @wraps(original_wo_a)
    def wo_a(o, weight, *args, **kwargs):
        if enabled() and weight.dtype == torch.int8:
            from moe_ascend_npu.patches.dsv41_w8a8 import project_wo_a

            return project_wo_a(o, weight)
        if (
            enabled()
            and o.device.type == "npu"
            and o.dtype == weight.dtype == torch.bfloat16
            and o.ndim == 3
            and o.shape[1] in (2, 4, 8)
            and o.shape[2] == V41.wo_k
            and weight.shape == (o.shape[1], V41.wo_rank, V41.wo_k)
        ):
            if kwargs.get("fuse_mxfp8_quant") or kwargs.get("emit_fp8"):
                raise ValueError("V4.1/910B wo_a requires BF16 output")
            return wo_a_operator(o.shape[1])(o, weight)
        return original_wo_a(o, weight, *args, **kwargs)

    @wraps(original_rope_positions)
    def rope_positions(self, forward_batch, positions, dtype, inverse=False):
        if enabled() and self.is_dsv41 and positions.device.type == "npu":
            # V4.1's GPU reference reads FP32 complex frequencies. BF16
            # activation storage does not imply truncating the trig tables.
            memo = getattr(forward_batch, "_dsv41_rope_memo", {})
            entry = memo.get(id(self.freqs_cis))
            if entry is not None and entry[0] is positions:
                return entry[2][int(inverse)]
            # Standalone layer calls have no per-forward priming boundary.
            # Recompute there; never retain values by shape or tensor identity
            # across forwards, since Graph inputs update in place.
            return expanded_rope(gather_rope(self.freqs_cis, positions.long()))[
                int(inverse)
            ]
        return original_rope_positions(self, forward_batch, positions, dtype, inverse)

    @wraps(original_rotary)
    def rotary(q_rope, kv_rope, cos4, sin4, qk_nope_dim=0):
        if not enabled() or q_rope.device.type != "npu":
            return original_rotary(q_rope, kv_rope, cos4, sin4, qk_nope_dim)
        if q_rope.shape[-1] - qk_nope_dim != 64 or cos4.shape[-1] != 64:
            raise ValueError(
                "V4.1/910B rotary adapter requires a tail of 64 adjacent-pair dimensions"
            )
        rows = q_rope.shape[0]
        # SGLang passes repeated trig lanes [c0,c0,c1,c1,...]. The V4.1
        # getter retains FP32 table precision before the BF16 output rounding.
        compact = getattr(sin4, "_dsv41_compact_rope", None)
        if compact is None:
            cos = cos4.reshape(rows, 64)[:, ::2].float().contiguous()
            sin = sin4.reshape(rows, 64)[:, ::2].float().contiguous()
            inverse = False
        else:
            cos, sin, inverse = compact
        op = position_operator(q_rope.device)
        for value in (q_rope, kv_rope):
            if value is None:
                continue
            target = value if value.is_contiguous() else value.contiguous()
            op.rope(target, cos, sin, inverse=inverse, out=target)
            if target is not value:
                value.copy_(target)

    @wraps(original_prepare)
    def prepare(
        self,
        x,
        positions,
        forward_batch,
        attn_backend,
        q_out=None,
        x_quant=None,
        q_rope_out=None,
        k_nope_out=None,
        k_rope_out=None,
    ):
        if not (enabled() and self.is_dsv41 and x.device.type == "npu"):
            return original_prepare(
                self,
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
                q_rope_out=q_rope_out,
                k_nope_out=k_nope_out,
                k_rope_out=k_rope_out,
            )
        if x_quant is not None or any(
            t is not None for t in (q_rope_out, k_nope_out, k_rope_out)
        ):
            raise ValueError(
                "V4.1/910B preparation uses BF16 projections and a BF16 KV cache"
            )
        if x.dtype != torch.bfloat16:
            raise ValueError("V4.1/910B attention input must be BF16")
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x)
            q_lora = qkv_a[..., : self.q_lora_rank]
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            q_lora, _ = self.wq_a(x)
            kv, _ = self.wkv(x)
        q_lora = self.q_norm(q_lora)
        from moe_ascend_npu.patches.dsv41_w8a8 import W8A8LinearMethod

        query = getattr(getattr(attn_backend, "forward_metadata", None), "query", None)
        if (
            isinstance(self.wq_b.quant_method, W8A8LinearMethod)
            and query is not None
            and getattr(forward_batch, "_dsv41_reuse_outputs", False)
        ):
            if self.wq_b.gather_output or self.wq_b.bias is not None:
                raise ValueError("910B Q scratch requires the local bias-free projection")
            # Q is dead after this layer's attention. Its fixed-address backend
            # storage can be reused by the next layer on the same stream.
            q = self.wq_b.quant_method.apply_into(
                self.wq_b, q_lora, query.view(query.shape[0], -1)
            )
        else:
            q, _ = self.wq_b(q_lora)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        # V4.1 Flash sets q_head_norm=False. The upstream arch22 branch
        # unconditionally normalizes here, changing attention logit scales.
        if self.q_head_norm:
            q = torch_npu.npu_rms_norm(q, self.q_rms_norm_ones, self.eps)[0]
        kv = self.kv_norm(kv)
        cos, sin = self._get_npu_rope_position_cache(
            forward_batch, positions, q.dtype, inverse=False
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q, kv.unsqueeze(1), cos, sin, qk_nope_dim=self.qk_nope_head_dim
        )
        attn_backend.store_cache(
            layer_id=self.layer_id, swa_k=kv, forward_batch=forward_batch
        )
        if q_out is not None:
            if q_out.dtype != torch.bfloat16:
                raise ValueError("V4.1/910B Q storage must be BF16")
            q_out.copy_(q)
        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
            attn_backend.forward_low_ratio_sources(
                layer=self,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
        return q, None

    @wraps(original_project)
    def project(self, x):
        if not enabled() or x.device.type != "npu":
            return original_project(self, x)
        if self.compress_ratio == 1:
            return self.wkv(x), None
        if not hasattr(self, "_dsv41_packed_wkv"):
            raise RuntimeError(
                "C2 weights must be repacked with prepare_compressor after checkpoint load"
            )
        op = compressor_projection()
        return op(x, self._dsv41_packed_wkv), op(x, self._dsv41_packed_wgate)

    @wraps(original_multi_prepare)
    def multi_prepare(
        self, x, positions, forward_batch, attn_backend, q_out=None, x_quant=None
    ):
        if enabled() and self.is_dsv41 and x.device.type == "npu":
            # The upstream arch22 side-stream prepare has the same unconditional
            # q-head norm and unsupported rotary entry. Use the validated BF16
            # prepare on the caller stream; shared/CPU MoE overlap is separate.
            return prepare(
                self,
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out=q_out,
                x_quant=x_quant,
            )[0]
        return original_multi_prepare(
            self, x, positions, forward_batch, attn_backend, q_out, x_quant=x_quant
        )

    @wraps(original_post_load)
    def post_load(model, *args, **kwargs):
        result = original_post_load(model, *args, **kwargs)
        if getattr(model.config, "model_type", None) == "deepseek_v41":
            for module in model.modules():
                if (
                    isinstance(module, DeepseekV41Compressor)
                    and module.norm.weight.device.type == "npu"
                ):
                    prepare_compressor(module)
            compact_rope_storage(model)
        return result

    prepare._dsv41_910b_projection = True
    deepseek_v4._apply_wo_a_bf16_matmul = wo_a
    MQALayer._forward_prepare = prepare
    MQALayer._get_npu_rope_position_cache = rope_positions
    MQALayer._forward_prepare_multi_stream_npu = multi_prepare
    DeepseekV41Compressor.project = project
    DeepseekV4ForCausalLM.post_load_weights = post_load
    Dsv4NpuRoPE.apply_rotary_mul_inplace = staticmethod(rotary)
    logger.info(
        "V4.1/910B: BF16 Q/K preparation, checkpoint-layout wo_a, tail64 RoPE and FP32 compressor installed"
    )

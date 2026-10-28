"""Run SGLang's V4.1 mHC state machine with offline 910B kernels."""

from __future__ import annotations

import logging
from functools import cache, wraps

import torch

from deepseek_v4_1_kernels.config import V41
from moe_ascend_npu.patches.dsv41_weights import enabled

logger = logging.getLogger(__name__)


@cache
def operator():
    from deepseek_v4_1_kernels.ops import MHC
    from deepseek_v4_1_kernels.runtime.ascendflow import default_runtime

    runtime = default_runtime()
    # The operator owns the runtime for the lifetime of captured graphs.
    return MHC(runtime)


def _supported(cfg, residual):
    return enabled() and residual.device.type == "npu" and cfg.pre_from_prev


def _validate_config(cfg):
    if (cfg.mult, cfg.hidden, cfg.sinkhorn_iters, cfg.eps, cfg.rms_eps) != (
        4,
        V41.hidden,
        20,
        1e-6,
        1e-20,
    ):
        raise ValueError(
            "V4.1/910B mHC requires H=4,D=5120,20 Sinkhorn iterations,eps=1e-6,rms_eps=1e-20"
        )


def cache_norm_weight(norm):
    """Refresh after checkpoint load; keep the BF16 parameter name unchanged."""
    if norm.variance_epsilon != 1e-20:
        raise ValueError("V4.1/910B mHC main RMSNorm requires epsilon=1e-20")
    norm._dsv41_mhc_norm_fp32 = norm.weight.detach().float().contiguous()
    return norm._dsv41_mhc_norm_fp32


def _norm_weight(norm):
    weight = getattr(norm, "_dsv41_mhc_norm_fp32", None)
    if weight is None:
        weight = cache_norm_weight(norm)
    return weight


def apply():
    if not enabled():
        return
    from sglang.kernels.ops.layernorm import mhc as kernel_mhc
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models import deepseek_v4_mhc as mhc

    if getattr(mhc._mix_stats_impl, "_moe_dsv41_mhc", False):
        return
    original_stats = mhc._mix_stats_impl
    original_combine = mhc._combine
    original_post = mhc.post
    original_boundary = mhc.make_boundary
    original_refresh = deepseek_v4.DeepseekV4DecoderLayer.refresh_mhc_norm_weight_cache
    original_head_collapse = kernel_mhc.hc_combine
    original_broadcast = kernel_mhc.hc_broadcast

    @wraps(original_stats)
    def stats(hc, x):
        if not _supported(hc.cfg, x):
            return original_stats(hc, x)
        _validate_config(hc.cfg)
        return tuple(operator().stats(x.contiguous(), hc.fn, hc.scale, hc.base))

    @wraps(original_combine)
    def combine(hc, state, quantized):
        residual = state.residual
        if not _supported(hc.cfg, residual):
            return original_combine(hc, state, quantized)
        _validate_config(hc.cfg)
        # V4.1/910B computes all ordinary projections in BF16.  A quantized
        # input would ask the next projection to consume an unsupported FP8 ABI.
        if quantized is not None:
            raise ValueError("V4.1/910B mHC does not produce FP8 activations")
        return operator().combine(
            residual.contiguous(), state.pre, _norm_weight(hc.norm)
        )

    @wraps(original_post)
    def post(cfg, x, residual, post_mix, comb):
        if not _supported(cfg, residual):
            return original_post(cfg, x, residual, post_mix, comb)
        _validate_config(cfg)
        return operator().post(
            x.contiguous(),
            residual.contiguous(),
            post_mix.contiguous(),
            comb.contiguous(),
        )

    @wraps(original_boundary)
    def boundary(norm, *, accepts_mxfp8, hc=None):
        if norm.weight.device.type == "npu" and (hc is None or hc.cfg.pre_from_prev):
            return mhc.HcNextBoundary(norm, False, False, hc)
        return original_boundary(norm, accepts_mxfp8=accepts_mxfp8, hc=hc)

    @wraps(original_refresh)
    def refresh(layer):
        result = original_refresh(layer)
        if (
            layer.hc_pre_from_prev_sublayer
            and layer.input_layernorm.weight.device.type == "npu"
        ):
            cache_norm_weight(layer.input_layernorm)
            cache_norm_weight(layer.post_attention_layernorm)
        return result

    @wraps(original_head_collapse)
    def head_collapse(x_flat, pre, hc, out_dtype):
        if (
            enabled()
            and x_flat.device.type == "npu"
            and hc == 4
            and x_flat.ndim == 2
            and x_flat.shape[1] == 20480
        ):
            if out_dtype != torch.bfloat16:
                raise ValueError("V4.1/910B mHC head output must be BF16")
            return operator().collapse(x_flat.contiguous(), pre.contiguous())
        return original_head_collapse(x_flat, pre, hc, out_dtype)

    @wraps(original_broadcast)
    def broadcast(x, hc_mult):
        if (
            enabled()
            and x.device.type == "npu"
            and hc_mult == 4
            and x.shape[-1] == V41.hidden
        ):
            return x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
        return original_broadcast(x, hc_mult)

    stats._moe_dsv41_mhc = True
    mhc._mix_stats_impl = stats
    mhc._combine = combine
    mhc.post = post
    mhc.make_boundary = boundary
    deepseek_v4.DeepseekV4DecoderLayer.refresh_mhc_norm_weight_cache = refresh
    kernel_mhc.hc_combine = head_collapse
    kernel_mhc.hc_broadcast = broadcast
    logger.info(
        "V4.1/910B: AscendFlow mHC FP32 Cube/AIV projection, combine/post/head, native Sinkhorn installed"
    )

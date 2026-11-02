"""Run SGLang's V4.1 mHC state machine with offline 910B kernels."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps

import torch

from deepseek_v4_1_kernels.config import V41
from moe_ascend_npu.patches.dsv41_weights import enabled

logger = logging.getLogger(__name__)
_prefill_fusions = ContextVar("dsv41_prefill_fusions", default=None)


@contextmanager
def prefill_fusions(enabled):
    """Enable prefill fusions; tensors keep independent output storage."""
    token = _prefill_fusions.set({} if enabled else None)
    try:
        yield
    finally:
        _prefill_fusions.reset(token)


def prefill_fusions_enabled():
    return _prefill_fusions.get() is not None


def prefill_fusion_state():
    return _prefill_fusions.get()


def _head_input(model, residual):
    if (
        enabled()
        and model.config.model_type == "deepseek_v41"
        and residual.device.type == "npu"
    ):
        return residual
    return residual.float()


def _head_combine(model, residual, pre, mult, dtype):
    from sglang.kernels.ops.layernorm.mhc import hc_combine

    if prefill_fusions_enabled() and residual.device.type == "npu":
        # Fuse collapse and normalization, preserving the BF16 handoff.
        residual = residual.view(-1, mult, V41.hidden)
        return operator().combine(
            residual,
            pre,
            _norm_weight(model.norm),
        )
    return hc_combine(residual, pre, mult, dtype)


def _head_norm(model, value):
    if prefill_fusions_enabled() and value.device.type == "npu":
        return value
    return model.norm(value)


def _head_forward(original, *, fuse_norm=False):
    """Use the qualified BF16 head and fuse its prefill normalization."""
    import ast
    import inspect
    import textwrap

    original = inspect.unwrap(original)
    source, first_line = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(source)))
    casts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hc_combine"
        and node.args
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Attribute)
        and node.args[0].func.attr == "float"
        and not node.args[0].args
        and not node.args[0].keywords
    ]
    if len(casts) != 1:
        raise RuntimeError("V4.1 head cast changed; review the upstream forward")
    casts[0].args[0] = ast.Call(
        func=ast.Name(id="_dsv41_head_input", ctx=ast.Load()),
        args=[ast.Name(id="self", ctx=ast.Load()), casts[0].args[0].func.value],
        keywords=[],
    )
    if fuse_norm:
        handoffs = []
        for branch in ast.walk(tree):
            if not isinstance(branch, ast.If):
                continue
            for index, statement in enumerate(branch.body):
                call = statement.value if isinstance(statement, ast.Assign) else None
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "_forward_layers_hc_pre_from_prev"
                ):
                    handoffs.append((branch, index, call))
        if len(handoffs) != 1:
            raise RuntimeError("V4.1 residual handoff changed; review the model forward")
        branch, index, call = handoffs[0]
        if len(call.args) != 7 or ast.unparse(call.args[1]) != "hidden_states":
            raise RuntimeError("V4.1 layer-loop arguments changed")
        # The outer forward must not pin the initial 4-stream tensor while the
        # layer loop runs. Pop transfers its sole local reference to that loop;
        # the outer frame retains only an empty Python list until return.
        owner = ast.parse("hidden_states = [hidden_states]").body[0]
        ast.copy_location(owner, branch.body[index])
        branch.body.insert(index, owner)
        call.args[1] = ast.parse("hidden_states.pop()", mode="eval").body

        casts[0].func = ast.Name(id="_dsv41_head_combine", ctx=ast.Load())
        casts[0].args.insert(0, ast.Name(id="self", ctx=ast.Load()))
        norms = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "norm"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ]
        if len(norms) != 1:
            raise RuntimeError("V4.1 head norm changed; review the upstream forward")
        norms[0].func = ast.Name(id="_dsv41_head_norm", ctx=ast.Load())
        norms[0].args.insert(0, ast.Name(id="self", ctx=ast.Load()))
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    namespace = dict(
        original.__globals__,
        _dsv41_head_input=_head_input,
        _dsv41_head_combine=_head_combine,
        _dsv41_head_norm=_head_norm,
    )
    exec(compile(tree, inspect.getfile(original), "exec"), namespace)  # noqa: S102
    return namespace[original.__name__]


@cache
def operator():
    from ascendflow.runtime.torch import default_runtime

    from deepseek_v4_1_kernels.ops import MHC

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
    from sglang.srt.models import deepseek_v4, deepseek_v4_dspark
    from sglang.srt.models import deepseek_v4_mhc as mhc

    if getattr(mhc._mix_stats_impl, "_moe_dsv41_mhc", False):
        return
    original_stats = mhc._mix_stats_impl
    original_combine = mhc._combine
    original_post = mhc.post
    original_post_fusion = mhc._post_fusion
    original_attn_post = mhc.run_attn_post
    original_moe_post = mhc.run_moe_post
    original_boundary = mhc.make_boundary
    original_refresh = deepseek_v4.DeepseekV4DecoderLayer.refresh_mhc_norm_weight_cache
    original_head_collapse = kernel_mhc.hc_combine
    original_broadcast = kernel_mhc.hc_broadcast
    head_forward = _head_forward(deepseek_v4.DeepseekV4Model.forward, fuse_norm=True)
    draft_head_forward = _head_forward(
        deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.forward
    )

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
            residual.contiguous(),
            state.pre,
            _norm_weight(hc.norm),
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

    def fused_post_runner(original):
        @wraps(original)
        def run(hc, out, residual, *, stats_stream, next, world_size, precomputed=None):
            if (
                _supported(hc.cfg, residual)
                and isinstance(out, torch.Tensor)
                and precomputed is None
                and 0 < residual.shape[0] <= 10
            ):
                _validate_config(hc.cfg)
                # A Tensor is already finalized/reduced by the sublayer. The
                # collective/deferred-output variants retain their own owner.
                # Four D1280 tiles per row fit one wave of 40 AIVs through M10.
                # Small rows keep post D-tile parallelism while each tile
                # independently computes the tiny triplet; no grid barrier.
                updated, triplet = operator().stats_post(
                    out.contiguous(), residual.contiguous(), hc.fn, hc.scale, hc.base
                )
                return mhc.HcState(updated, triplet.pre)
            return original(
                hc,
                out,
                residual,
                stats_stream=stats_stream,
                next=next,
                world_size=world_size,
                precomputed=precomputed,
            )

        return run

    @wraps(original_boundary)
    def boundary(norm, *, accepts_mxfp8, hc=None):
        if norm.weight.device.type == "npu" and (hc is None or hc.cfg.pre_from_prev):
            candidate = original_boundary(norm, accepts_mxfp8=False, hc=hc)
            return mhc.HcNextBoundary(norm, False, candidate.norm_fusable, hc)
        return original_boundary(norm, accepts_mxfp8=accepts_mxfp8, hc=hc)

    @wraps(original_post_fusion)
    def post_fusion(hc, y, residual, coefficients, next):
        if (
            _supported(hc.cfg, residual)
            and next is not None
            and next.hc is not None
            and next.hc.cfg.pre_from_prev
            and next.norm_fusable
            and y.shape[0] >= 16
        ):
            _validate_config(hc.cfg)
            _validate_config(next.hc.cfg)
            pre, post_mix, comb = coefficients
            updated, normalized = operator().post_combine(
                y.contiguous(),
                residual.contiguous(),
                pre.contiguous(),
                post_mix.contiguous(),
                comb.contiguous(),
                _norm_weight(next.norm),
            )
            return mhc.HcState(updated, pre, mhc.HcNormed(normalized))
        return original_post_fusion(hc, y, residual, coefficients, next)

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
    mhc._post_fusion = post_fusion
    mhc.run_attn_post = fused_post_runner(original_attn_post)
    mhc.run_moe_post = fused_post_runner(original_moe_post)
    mhc.make_boundary = boundary
    deepseek_v4.DeepseekV4DecoderLayer.refresh_mhc_norm_weight_cache = refresh
    deepseek_v4.DeepseekV4Model.forward = head_forward
    deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark.forward = draft_head_forward
    kernel_mhc.hc_combine = head_collapse
    kernel_mhc.hc_broadcast = broadcast
    logger.info(
        "V4.1/910B: AscendFlow mHC projection, FP32 Sinkhorn, tiled stats/post and combine/head installed"
    )

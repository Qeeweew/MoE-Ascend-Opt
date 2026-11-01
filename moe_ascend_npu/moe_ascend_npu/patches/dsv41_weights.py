"""V4.1/910B checkpoint decoding: BF16 loading buffers, compressed experts.

This patch is enabled only by ``MOE_DSV41_910B=1``.  Keep the original FP8
configuration for checkpoint identification and expert routing, but construct
ordinary linears through the selected BF16 or G256 INT8 method. Decode each pair on the
NPU before the upstream loader consumes it.  This bounds transient device
storage to one decoded matrix and 64 MiB of compressed staging; neither routed
experts nor the host Engram embedding tables enter this conversion path.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Iterator
from functools import wraps

import torch

logger = logging.getLogger(__name__)
_MARKER = "_moe_dsv41_bf16_dense"


def enabled() -> bool:
    return os.environ.get("MOE_DSV41_910B") == "1"


def _is_v41(config) -> bool:
    return (
        getattr(config, "model_type", None) == "deepseek_v41"
        or getattr(getattr(config, "text_config", None), "model_type", None)
        == "deepseek_v41"
    )


def _is_compressed_host_weight(name: str) -> bool:
    return ".experts." in name or ".engram.embed." in name


def _scale_prefix(name: str) -> str | None:
    for suffix in (".scale", ".weight_scale_inv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return None


def prepare_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    decoder: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream matched FP8 pairs, preserving original names for HF remapping.

    The source may emit scale or weight first, including pairs in different
    safetensors shards.  Unrelated tensors pass through without copies.  A
    missing scale is an error instead of silently interpreting FP8 as BF16.
    ``decoder`` is injectable for CPU-only loader contract tests.
    """
    pending: dict[str, dict[str, torch.Tensor]] = {}
    converter = None
    converted = 0
    for name, tensor in weights:
        if _is_compressed_host_weight(name):
            yield name, tensor
            continue
        if name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn:
            prefix, kind = name[: -len(".weight")], "weight"
        elif (
            prefix := _scale_prefix(name)
        ) is not None and tensor.dtype == torch.float8_e8m0fnu:
            kind = "scale"
        else:
            yield name, tensor
            continue
        bucket = pending.setdefault(prefix, {})
        if kind in bucket:
            raise ValueError(f"duplicate V4.1 FP8 {kind}: {prefix}")
        # A streaming loader can reuse its CPU buffer after advancing.  Only
        # pending compressed tensors need ownership across iterator steps.
        if getattr(tensor, "_sglang_runai_streamer_tensor", False):
            tensor = tensor.clone()
        bucket[kind] = tensor
        if len(bucket) != 2:
            continue
        weight, scale = bucket["weight"], bucket["scale"]
        if weight.ndim != 2 or scale.shape != (
            (weight.shape[0] + 31) // 32,
            (weight.shape[1] + 31) // 32,
        ):
            raise ValueError(f"invalid V4.1 32x32 FP8 scales for {prefix}")
        if decoder is None:
            if converter is None:
                from deepseek_v4_1_kernels.ops import FP8Weight

                converter = FP8Weight()
            decoded = converter.load_cpu(weight.contiguous(), scale.contiguous())
        else:
            decoded = decoder(weight, scale)
        if decoded.dtype != torch.bfloat16 or decoded.shape != weight.shape:
            raise ValueError(
                f"V4.1 FP8 decoder returned an invalid BF16 matrix: {prefix}"
            )
        del pending[prefix]
        converted += 1
        yield prefix + ".weight", decoded
    if pending:
        missing = [
            f"{name} ({'scale' if 'weight' in pair else 'weight'} missing)"
            for name, pair in pending.items()
        ]
        raise ValueError(
            "incomplete V4.1 FP8 checkpoint pairs: " + ", ".join(missing[:8])
        )
    logger.info("V4.1/910B decoded %d FP8 dense/shared checkpoint matrices to BF16 loading buffers", converted)


def apply() -> None:
    """Install the opt-in policy before constructing the SGLang model."""
    if not enabled():
        return
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.model_loader import loader
    from sglang.srt.models import deepseek_v4

    from moe_ascend_npu.patches import dsv41_checkpoint

    dsv41_checkpoint.apply()

    if getattr(loader._get_quantization_config, "_moe_dsv41_weights", False):
        return
    original_get_config = loader._get_quantization_config
    original_get_method = Fp8Config.get_quant_method
    original_prepare = deepseek_v4._prepare_deepseek_v4_weights

    @wraps(original_get_config)
    def get_config(model_config, load_config):
        config = original_get_config(model_config, load_config)
        if enabled() and _is_v41(model_config.hf_config):
            if not isinstance(config, Fp8Config) or config.weight_block_size != [
                32,
                32,
            ]:
                raise ValueError(
                    "V4.1/910B requires the source FP8 checkpoint with 32x32 scales"
                )
            if model_config.dtype != torch.bfloat16:
                raise ValueError(
                    "V4.1/910B dense/shared computation requires --dtype bfloat16"
                )
            setattr(config, _MARKER, True)
            config._moe_dsv41_is_draft = model_config.is_draft_model
        return config

    @wraps(original_get_method)
    def get_method(config, layer, prefix):
        if getattr(config, _MARKER, False) and isinstance(layer, LinearBase):
            # Shared experts keep checkpoint-decoded BF16 weights in both the
            # target and DSpark stages, independently of the dense INT8 policy.
            if "shared_experts" in prefix.split("."):
                return UnquantizedLinearMethod()
            from moe_ascend_npu.patches.dsv41_w8a8 import W8A8LinearMethod, enabled_for

            return W8A8LinearMethod() if enabled_for(config) else UnquantizedLinearMethod()
        if getattr(config, _MARKER, False) and os.environ.get("MOE_DSV41_NPU_EXPERTS") == "1":
            from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
            if isinstance(layer, FusedMoE):
                from moe_ascend_npu.patches.dsv41_npu_moe import ResidentMXFP4Method
                return ResidentMXFP4Method()
        return original_get_method(config, layer, prefix)

    @wraps(original_prepare)
    def prepare(weights, quant_config):
        if getattr(quant_config, _MARKER, False):
            return prepare_weights(weights)
        return original_prepare(weights, quant_config)

    get_config._moe_dsv41_weights = True
    loader._get_quantization_config = get_config
    Fp8Config.get_quant_method = get_method
    deepseek_v4._prepare_deepseek_v4_weights = prepare
    from moe_ascend_npu.patches import dsv41_w8a8

    dsv41_w8a8.apply()
    logger.info(
        "V4.1/910B: BF16 checkpoint decoding; target G256 W8A8=%s; draft/shared BF16",
        dsv41_w8a8.enabled(),
    )

"""SGLang multi-model MoE offload integrations (DeepSeek V4.1 + Qwen4)."""

from moe_ascend_npu.integrations.qwen4 import (
    install_qwen4_patches,
    is_qwen4_g32_checkpoint,
    is_qwen4_model_config,
    qwen4_moe_forward,
)
from moe_ascend_npu.integrations.routed import (
    CPUDispatcher,
    CPUOffloadMethod,
    is_dsv41_expert_config,
)

__all__ = [
    "CPUDispatcher",
    "CPUOffloadMethod",
    "install_qwen4_patches",
    "is_dsv41_expert_config",
    "is_qwen4_g32_checkpoint",
    "is_qwen4_model_config",
    "qwen4_moe_forward",
]

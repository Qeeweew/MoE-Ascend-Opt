"""The only SGLang patches: CLI, CPU method selection, load ownership, MoE."""

import inspect
import os
from contextlib import contextmanager
from functools import wraps

_installed = False


def plugin():
    """SGLang loads this in the launcher and each scheduler worker."""
    if os.environ.get("MOE_CPU_OFFLOAD") == "1":
        try:
            install()
        except Exception as error:
            # SGLang logs and swallows ordinary plugin exceptions. An explicit
            # CPU-offload launch must not fall through to resident NPU experts.
            raise SystemExit(f"CPU offload plugin installation failed: {error}") from error


def install():
    global _installed
    if _installed:
        return
    if os.environ.get("SGLANG_DSV41_910B") != "1":
        raise RuntimeError("set SGLANG_DSV41_910B=1 before importing SGLang")

    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.model_loader import loader
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    from sglang.srt.runtime_context import get_server_args
    from sglang.srt.server_args import ServerArgs

    from moe_ascend_npu.integrations.moe import forward as offload_forward
    from moe_ascend_npu.integrations.routed import (
        CPUOffloadMethod,
        is_dsv41_expert_config,
    )

    original_cli = ServerArgs.add_cli_args
    original_from_cli = ServerArgs.from_cli_args
    original_init = FusedMoE.__init__
    signature = inspect.signature(original_init)
    original_loading = loader.device_loading_context
    original_forward = DeepseekV2MoE.forward

    def add_cli_args(parser, *args, **kwargs):
        original_cli(parser, *args, **kwargs)
        parser.add_argument("--enable-moe-offload", action="store_true")
        parser.add_argument("--moe-offload-quant-type", choices=["auto", "mxfp4", "quarot_g32"], default="auto")

    def from_cli_args(cls, args):
        value = original_from_cli(args)
        value.enable_moe_offload = args.enable_moe_offload
        value.moe_offload_quant_type = args.moe_offload_quant_type
        if value.enable_moe_offload and (
            value.tp_size != 1 or value.ep_size != 1
            or (value.attn_dp_size is not None and value.attn_dp_size != 1)
        ):
            raise ValueError("CPU offload requires model TP/EP/attention DP=1")
        return value

    @wraps(original_init)
    def init(self, *args, **kwargs):
        bound = signature.bind_partial(self, *args, **kwargs)
        server_args = get_server_args()
        if getattr(server_args, "enable_moe_offload", False):
            config = bound.arguments.get("quant_config")
            if not is_dsv41_expert_config(config):
                raise ValueError("CPU offload requires a V4.1 MXFP4 or G32 expert checkpoint")
            fmt = "quarot_g32" if getattr(config, "_dsv41_g32", False) else "mxfp4"
            requested = getattr(server_args, "moe_offload_quant_type", "auto")
            if not getattr(config, "_dsv41_is_draft", False) and requested not in ("auto", fmt):
                raise ValueError(f"requested CPU format {requested} conflicts with target checkpoint {fmt}")
            bound.arguments["quant_method"] = CPUOffloadMethod(weight_format=fmt)
        return original_init(*bound.args, **bound.kwargs)

    @contextmanager
    @wraps(original_loading)
    def device_loading_context(module, target_device):
        if isinstance(getattr(module, "quant_method", None), CPUOffloadMethod):
            if any(p.device.type != "cpu" for p in module.parameters(recurse=False)):
                raise ValueError("CPU expert checkpoint storage must remain on CPU")
            yield module
        else:
            with original_loading(module, target_device):
                yield module

    @wraps(original_forward)
    def forward(self, hidden_states, forward_batch=None, gemm_output_zero_allocator=None,
                input_ids=None, input_ids_global=None, skip_shared_experts=False,
                return_moe_output=False, leave_output_sum=False):
        arguments = (self, hidden_states, forward_batch, gemm_output_zero_allocator,
                     input_ids, input_ids_global, skip_shared_experts, return_moe_output)
        if isinstance(self.experts.quant_method, CPUOffloadMethod):
            return offload_forward(*arguments, leave_output_sum=leave_output_sum)
        return original_forward(*arguments, leave_output_sum=leave_output_sum)

    ServerArgs.add_cli_args = staticmethod(add_cli_args)
    ServerArgs.from_cli_args = classmethod(from_cli_args)
    FusedMoE.__init__ = init
    loader.device_loading_context = device_loading_context
    DeepseekV2MoE.forward = forward
    _installed = True

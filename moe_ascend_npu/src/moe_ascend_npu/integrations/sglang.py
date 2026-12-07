"""SGLang plugin: CLI/env controls, multi-model MoE offload (DSv4.1 + Qwen4),
and graph-outside unified cache lifecycle hooks.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
from contextlib import contextmanager
from functools import wraps

logger = logging.getLogger(__name__)
_cli_installed = False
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


def _cache_config_from_server_args(server_args):
    from moe_ascend_npu.offload.expert_cache import UnifiedCacheConfig

    return UnifiedCacheConfig.from_env(
        slots=getattr(server_args, "moe_cache_slots", None),
        cache_gb=getattr(server_args, "moe_cache_gb", None),
        policy=getattr(server_args, "moe_cache_policy", None),
        prefill_warmstart=getattr(server_args, "moe_prefill_warmstart", None),
    )


def _install_cache_graph_hooks():
    """Install graph-outside maintenance boundaries for NPU Graph replay and worker steps."""
    from moe_ascend_npu.offload.expert_cache import get_unified_cache_manager

    def _patch_graph_runner_cls(runner_cls):
        orig_replay = getattr(runner_cls, "replay", None)
        orig_capture = getattr(runner_cls, "capture", None)
        if orig_replay is None or getattr(orig_replay, "_unified_g32_cache_patched", False):
            return
        if orig_capture is not None:
            @wraps(orig_capture)
            def capture(self, *args, **kwargs):
                manager = get_unified_cache_manager()
                if manager is not None:
                    manager.initialize()
                return orig_capture(self, *args, **kwargs)
            runner_cls.capture = capture

        @wraps(orig_replay)
        def replay(self, *args, **kwargs):
            manager = get_unified_cache_manager()
            if manager is not None:
                manager.before_replay()
            return orig_replay(self, *args, **kwargs)

        replay._unified_g32_cache_patched = True
        runner_cls.replay = replay

    for mod_path, cls_name in (
        ("sglang.srt.model_executor.runner.decode_cuda_graph_runner", "DecodeCudaGraphRunner"),
        ("sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner", "NPUGraphRunner"),
    ):
        try:
            import importlib
            mod = importlib.import_module(mod_path)
            _patch_graph_runner_cls(getattr(mod, cls_name))
        except (ImportError, AttributeError):
            pass

    def _wrap_worker_cls(cls):
        original = getattr(cls, "forward_batch_generation", None)
        if original is None or getattr(original, "_unified_g32_cache_round", False):
            return

        @wraps(original)
        def forward_batch_generation(self, batch, *args, **kwargs):
            manager = get_unified_cache_manager()
            if manager is None:
                return original(self, batch, *args, **kwargs)
            depth = getattr(manager.local, "depth", 0)
            if depth:
                return original(self, batch, *args, **kwargs)
            live = batch if batch is not None else kwargs.get("forward_batch", args[0] if args else None)
            mode = getattr(live, "forward_mode", None)
            is_decode = mode is not None and (mode.is_decode() or mode.is_target_verify())
            if is_decode and not getattr(live, "is_extend_in_batch", False):
                manager.before_step()
            manager.local.depth = depth + 1
            try:
                return original(self, batch, *args, **kwargs)
            finally:
                manager.local.depth = depth
                if depth == 0:
                    manager.record_use()

        forward_batch_generation._unified_g32_cache_round = True
        cls.forward_batch_generation = forward_batch_generation

    try:
        from sglang.srt.managers.tp_worker import TpModelWorker

        _wrap_worker_cls(TpModelWorker)
    except ImportError:
        pass
    try:
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

        _wrap_worker_cls(DSparkWorkerV2)
    except ImportError:
        pass
    try:
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        _wrap_worker_cls(EAGLEWorkerV2)
    except ImportError:
        pass


def _install_cli_args():
    global _cli_installed
    if _cli_installed:
        return
    from sglang.srt.server_args import ServerArgs

    original_cli = ServerArgs.add_cli_args
    original_from_cli = ServerArgs.from_cli_args


    def add_cli_args(parser, *args, **kwargs):
        original_cli(parser, *args, **kwargs)
        parser.add_argument("--enable-moe-offload", action="store_true")
        parser.add_argument(
            "--moe-offload-quant-type",
            choices=["auto", "mxfp4", "quarot_g32"],
            default="auto",
        )
        def _parse_cache_slots(val: str) -> int | str:
            text = str(val).strip().lower()
            if text == "auto":
                return "auto"
            return int(text)

        parser.add_argument(
            "--moe-cache-slots",
            type=_parse_cache_slots,
            default=None,
            help="Active NPU expert cache slots K or 'auto' (overrides MOE_CACHE_SLOTS)",
        )
        parser.add_argument(
            "--moe-cache-gb",
            type=float,
            default=None,
            help="Fixed NPU expert cache memory budget in GiB (overrides MOE_CACHE_GB)",
        )
        parser.add_argument(
            "--moe-cache-policy",
            choices=["cost_aware", "ema_lfu", "static", "off"],
            default=None,
            help="Expert cache replacement policy (overrides MOE_CACHE_POLICY)",
        )
        parser.add_argument(
            "--moe-keep-dspark-on-npu",
            action="store_true",
            default=os.environ.get("MOE_OFFLOAD_DSPARK_RESIDENT", "0") == "1",
            help="Keep DeepSeek-V4.1 3-layer DSpark draft routed experts (~6.72 GiB MXFP4) resident on NPU.",
        )
        parser.add_argument(
            "--moe-prefill-warmstart",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable zero-PCIe HBM->HBM Prefill-to-Decode warm-start promotion (MOE_PREFILL_WARMSTART)",
        )
        parser.add_argument(
            "--moe-host-mapped-vram",
            action="store_true",
            default=os.environ.get("SGLANG_QUAROT_G32_HOST_MAPPED_VRAM", "0") == "1",
            help="Baseline mode: store G32 routed experts in ACL_HOST_REG_MAPPED pinned host memory "
            "and execute 1C2V int4_g32_a8 directly on NPU over PCIe (Engram-style zero-copy VRAM).",
        )

    def from_cli_args(cls, args):
        value = original_from_cli(args)
        value.enable_moe_offload = args.enable_moe_offload
        value.moe_offload_quant_type = args.moe_offload_quant_type
        value.moe_cache_slots = getattr(args, "moe_cache_slots", None)
        value.moe_cache_gb = getattr(args, "moe_cache_gb", None)
        value.moe_cache_policy = getattr(args, "moe_cache_policy", None)
        value.moe_prefill_warmstart = getattr(args, "moe_prefill_warmstart", None)
        value.moe_host_mapped_vram = bool(getattr(args, "moe_host_mapped_vram", False))
        if value.moe_host_mapped_vram:
            if value.enable_moe_offload:
                raise ValueError(
                    "--moe-host-mapped-vram is mutually exclusive with --enable-moe-offload"
                )
            os.environ["SGLANG_QUAROT_G32_HOST_MAPPED_VRAM"] = "1"
        if value.enable_moe_offload and (
            value.tp_size != 1
            or value.ep_size != 1
            or (value.attn_dp_size is not None and value.attn_dp_size != 1)
        ):
            raise ValueError("CPU offload requires model TP/EP/attention DP=1")
        # Validate cache configuration early on CLI parse
        _cache_config_from_server_args(value)
        return value


    ServerArgs.add_cli_args = staticmethod(add_cli_args)
    ServerArgs.from_cli_args = classmethod(from_cli_args)
    _cli_installed = True


def install():
    global _installed
    _install_cli_args()
    if os.environ.get("MOE_OFFLOAD_LAUNCHER_ONLY") == "1":
        return
    if _installed:
        return

    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.model_loader import loader
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    from sglang.srt.runtime_context import get_server_args

    from moe_ascend_npu.integrations.moe import forward as offload_forward
    from moe_ascend_npu.integrations.qwen4 import (
        extract_mid_hadamard,
        install_qwen4_patches,
        is_qwen4_g32_checkpoint,
    )
    from moe_ascend_npu.integrations.routed import (
        CPUOffloadMethod,
        is_dsv41_expert_config,
    )

    original_init = FusedMoE.__init__
    signature = inspect.signature(original_init)
    original_loading = loader.device_loading_context
    original_forward = DeepseekV2MoE.forward


    def _is_qwen4_draft_context(hf_cfg):
        from moe_ascend_npu.integrations.qwen4 import is_qwen4_model_config

        try:
            from sglang.srt.runtime_context import get_model

            mc = get_model()
            if mc is not None and getattr(mc, "is_draft_model", False):
                return True
        except Exception:
            pass
        return is_qwen4_model_config(hf_cfg)

    def _current_hf_config():
        try:
            from sglang.srt.runtime_context import get_model

            mc = get_model()
            return getattr(mc, "hf_config", None) if mc is not None else None
        except Exception:
            return None

    @wraps(original_init)
    def init(self, *args, **kwargs):
        bound = signature.bind_partial(self, *args, **kwargs)
        server_args = get_server_args()
        if getattr(server_args, "enable_moe_offload", False):
            config = bound.arguments.get("quant_config")
            hf_config = _current_hf_config()
            cache_cfg = _cache_config_from_server_args(server_args)
            requested = getattr(server_args, "moe_offload_quant_type", "auto")

            if is_dsv41_expert_config(config):
                if os.environ.get("SGLANG_DSV41_910B") != "1":
                    raise RuntimeError("set SGLANG_DSV41_910B=1 before importing SGLang for V4.1")
                fmt = "quarot_g32" if getattr(config, "_dsv41_g32", False) else "mxfp4"
                is_draft = bool(getattr(config, "_dsv41_is_draft", False))
                if not is_draft and requested not in ("auto", fmt):
                    raise ValueError(
                        f"requested CPU format {requested} conflicts with target checkpoint {fmt}"
                    )
                keep_dspark_npu = is_draft and (
                    getattr(server_args, "moe_keep_dspark_on_npu", False)
                    or os.environ.get("MOE_OFFLOAD_DSPARK_RESIDENT", "0") == "1"
                )
                if keep_dspark_npu:
                    # Keep 3-layer DSpark MXFP4 routed experts (~6.72 GiB) resident on NPU
                    # via ResidentMXFP4Method to eliminate 3x CPU draft round-trips.
                    pass
                else:
                    bound.arguments["quant_method"] = CPUOffloadMethod(
                        weight_format=fmt,
                        cache_config=cache_cfg if not is_draft else None,
                        role="draft" if is_draft else "target",
                        model_family="dsv41",
                        mid_hadamard=extract_mid_hadamard(hf_config, config) if fmt == "quarot_g32" else 32,
                    )
            elif is_qwen4_g32_checkpoint(hf_config, config):
                prefix = str(bound.arguments.get("prefix", "") or "")
                is_mtp_layer = prefix.startswith("mtp.") or ".mtp." in prefix
                if not is_mtp_layer:
                    if requested not in ("auto", "quarot_g32"):
                        raise ValueError(
                            f"Qwen4 G32 offload requires quarot_g32 format, got {requested}"
                        )
                    bound.arguments["quant_method"] = CPUOffloadMethod(
                        weight_format="quarot_g32",
                        cache_config=cache_cfg,
                        role="target",
                        model_family="qwen4",
                        mid_hadamard=extract_mid_hadamard(hf_config, config),
                    )
            elif (
                str(bound.arguments.get("prefix", "") or "").startswith("mtp.")
                or ".mtp." in str(bound.arguments.get("prefix", "") or "")
                or _is_qwen4_draft_context(hf_config)
            ):
                # Keep Qwen4/Qwen3.8 1-layer MTP draft experts resident on NPU
                # (online INT8 G256 W8A16 or BF16).
                pass
            else:
                raise ValueError(
                    "CPU offload requires a V4.1 MXFP4/G32 or Qwen4 quarot_h32_int4_g32_v1 checkpoint"
                )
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
    def forward(
        self,
        hidden_states,
        forward_batch=None,
        gemm_output_zero_allocator=None,
        input_ids=None,
        input_ids_global=None,
        skip_shared_experts=False,
        return_moe_output=False,
        leave_output_sum=False,
    ):
        arguments = (
            self,
            hidden_states,
            forward_batch,
            gemm_output_zero_allocator,
            input_ids,
            input_ids_global,
            skip_shared_experts,
            return_moe_output,
        )
        if isinstance(self.experts.quant_method, CPUOffloadMethod):
            return offload_forward(*arguments, leave_output_sum=leave_output_sum)
        return original_forward(*arguments, leave_output_sum=leave_output_sum)

    FusedMoE.__init__ = init
    loader.device_loading_context = device_loading_context
    DeepseekV2MoE.forward = forward
    install_qwen4_patches()
    _install_cache_graph_hooks()
    _register_sglang_hetero_telemetry_bridge()
    _installed = True


def _register_sglang_hetero_telemetry_bridge(mgr=None) -> None:
    try:
        from moe_ascend_npu.offload.expert_cache import get_unified_cache_manager
        from sglang.srt.speculative.hetero_moe_telemetry import report_cache_metrics
    except Exception:
        return

    if mgr is None:
        mgr = get_unified_cache_manager()
    if mgr is None:
        return
    if getattr(mgr, "_sglang_hetero_bridge_registered", False):
        return

    def _push(t):
        try:
            report_cache_metrics(
                hit_rate=float(t.window_hit_rate if t.window > 0 else t.hit_rate),
                active_experts_mean=float(t.avg_active_experts),
                offload_enabled=True,
                cpu_branch_ms=0.0,
            )
        except Exception:
            pass

    mgr.register_telemetry_callback(_push)
    mgr._sglang_hetero_bridge_registered = True

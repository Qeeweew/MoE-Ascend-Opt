"""Expert-major CPU loading, Graph callbacks, unified cache and streaming prefill."""

from __future__ import annotations

import logging
import os
import time
from itertools import count

import torch
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

logger = logging.getLogger(__name__)
_layer_id_fallback = count(0)


class CPUDispatcher(BaseDispatcher):
    """Keep original tokens/routes: the CPU kernel owns gather and scatter.

    Ascend's normal TP dispatcher expands and permutes tokens on the NPU,
    which would duplicate both routing and output weighting in this kernel.
    """

    def dispatch(self, hidden_states, topk_output):
        return StandardDispatchOutput(hidden_states, None, topk_output)

    def combine(self, combine_input):
        return combine_input.hidden_states


def is_dsv41_expert_config(config):
    if config is None:
        return False
    return (
        bool(getattr(config, "is_fp4_experts", False)) or config.get_name() == "mxfp4"
    )


def _raw_bytes(value):
    if value.element_size() != 1:
        raise ValueError(
            "CPU MoE checkpoint weights/scales must contain raw one-byte values"
        )
    return value.view(torch.uint8)


class CPUOffloadMethod(FusedMoEMethodBase):
    # The model's TopK applies routed_scaling_factor once to the coefficients.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(
        self,
        cpu_tp_size=None,
        *,
        weight_format="mxfp4",
        cache_config=None,
        role="target",
        model_family="dsv41",
        mid_hadamard: int = 32,
    ):
        if weight_format not in ("mxfp4", "quarot_g32"):
            raise ValueError(f"unknown CPU expert format {weight_format}")
        self.weight_format = weight_format
        self.g32 = weight_format == "quarot_g32"
        self.role = str(role)
        self.model_family = str(model_family)
        self.mid_hadamard = int(mid_hadamard)
        if self.mid_hadamard not in (32, 128):
            raise ValueError(f"G32 mid_hadamard must be 32 or 128, got {self.mid_hadamard}")
        self._cpu_tp_explicit = (cpu_tp_size is not None) or (
            "NANOVLLM_TP_SIZE" in os.environ
        )
        self.cpu_tp_size = (
            int(os.environ.get("NANOVLLM_TP_SIZE", "4"))
            if cpu_tp_size is None
            else cpu_tp_size
        )
        self.threads_per_node = int(
            os.environ.get("NANOVLLM_TP_THREADS_PER_NODE", "20")
        )
        if self.cpu_tp_size < 1 or self.threads_per_node < 1:
            raise ValueError("CPU NUMA TP and per-node worker counts must be positive")
        self.handle = None
        self.bridge = None
        self.npu_prefill = None
        self.cache_pool = None
        self.hybrid_executor = None
        self.shared_activate = None
        self.layer_id = None
        self.limit = 0.0
        self.topk = None

        if cache_config is None:
            from moe_ascend_npu.offload.expert_cache import UnifiedCacheConfig

            cache_config = UnifiedCacheConfig.from_env()
        self.cache_config = cache_config

        if os.environ.get("MOE_CPU_OFFLOAD_NPU_PREFILL", "0") not in ("0", "1"):
            raise ValueError("MOE_CPU_OFFLOAD_NPU_PREFILL must be 0 or 1")
        self.npu_prefill_min_tokens = int(
            os.environ.get("DSV41_NPU_PREFILL_MIN_TOKENS", "8192")
        )
        if self.npu_prefill_min_tokens < 1:
            raise ValueError("NPU prefill minimum token count must be positive")

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        if (
            getattr(layer, "moe_ep_size", 1) != 1
            or getattr(layer, "moe_tp_size", 1) != 1
        ):
            raise ValueError(
                "CPU MoE offload uses CPU-internal TP; model MoE TP/EP must be 1"
            )
        if getattr(layer, "num_fused_shared_experts", 0):
            raise ValueError(
                "CPU MoE offload requires separate native shared experts; shared weights can have a different format"
            )
        if attrs.get("with_bias", False):
            raise ValueError("CPU offload routed experts do not support GEMM biases")
        self.e, self.h, self.i = (
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
        )
        self.global_i = attrs.get("moe_intermediate_size", self.i)
        if self.global_i != self.i:
            raise ValueError("CPU TP loads complete expert matrices")
        self.params_dtype = params_dtype
        self.layer_id = getattr(layer, "layer_id", None)
        if self.h % 32 or self.i % 32:
            raise ValueError("CPU MoE hidden/intermediate TP shards must align to 32")
        if self.g32 and (self.h % 256 or self.i < 256 or self.i % 64):
            raise ValueError(
                f"G32 NPU projections require H%256==0 and I>=256 with I%64==0, got H={self.h}, I={self.i}"
            )
        if self.g32 and self.mid_hadamard == 128 and self.i % 128:
            raise ValueError(
                f"G32 mid_hadamard=128 requires I%128==0, got I={self.i}"
            )
        self.loaded = [[False] * 6 for _ in range(self.e)]
        self._pending_expert = None
        self._pending = {}
        self.staging_peak_bytes = 0
        self.repack_seconds = 0.0
        for name in (
            "w13_weight",
            "w13_weight_scale_inv",
            "w2_weight",
            "w2_weight_scale_inv",
        ):
            param = torch.nn.Parameter(
                torch.empty((0,), dtype=torch.uint8, device="cpu"),
                requires_grad=False,
            )
            param.weight_loader = self.weight_loader
            param.format_ue8m0 = False
            param.quant_method = "block"
            layer.register_parameter(name, param)

    def weight_loader(
        self, param, loaded_weight, weight_name, shard_id, expert_id, **kwargs
    ):
        if shard_id not in ("w1", "w3", "w2") or not 0 <= expert_id < self.e:
            raise ValueError("invalid CPU MoE expert projection/id")
        raw = _raw_bytes(loaded_weight).to(device="cpu")
        scale = "scale" in weight_name
        projection = {"w1": 0, "w3": 1, "w2": 2}[shard_id]
        rows, depth = (self.i, self.h) if projection < 2 else (self.h, self.i)
        cols = depth // 2
        if scale:
            cols = depth // 32 + 4 if self.g32 else depth // 32
        expected = (rows, cols)
        if tuple(raw.shape) != expected or not raw.is_contiguous():
            raise ValueError(
                f"CPU MoE {shard_id} expects contiguous raw bytes {expected}, got {tuple(raw.shape)}"
            )
        if self._pending_expert not in (None, expert_id):
            raise ValueError(
                "streaming CPU MoE requires expert-major checkpoint input; refusing unbounded staging"
            )
        slot = projection * 2 + int(scale)
        if self.loaded[expert_id][slot] or slot in self._pending:
            raise ValueError(
                f"duplicate streaming CPU MoE expert {expert_id}/{shard_id}/{scale}"
            )
        self._pending_expert = expert_id
        self._pending[slot] = raw
        self.staging_peak_bytes = max(
            self.staging_peak_bytes, sum(x.numel() for x in self._pending.values())
        )
        if len(self._pending) == 6:
            try:
                self._create_handle()
                started = time.perf_counter()
                # Native publication is all-or-nothing across NUMA shards.
                self.handle.load_expert(expert_id, *(self._pending[n] for n in range(6)))
                self.repack_seconds += time.perf_counter() - started
                self.loaded[expert_id] = [True] * 6
            finally:
                self._pending.clear()
                self._pending_expert = None
        return True

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            raise ValueError(
                "CPU MoE offload uses TP with the standard MoE A2A backend 'none'"
            )
        if moe_runner_config.activation != "silu" or not moe_runner_config.is_gated:
            raise ValueError("CPU MoE offload requires gated SiLU experts")
        if moe_runner_config.apply_router_weight_on_input:
            raise ValueError(
                "CPU MoE offload expects router weights on expert outputs"
            )
        self.limit = float(moe_runner_config.swiglu_limit or 0.0)
        self.topk = getattr(moe_runner_config, "top_k", None)

    def _create_handle(self):
        if self.handle is not None:
            return
        if not self._cpu_tp_explicit:
            # Cap at max 4-NUMA globally; use 2-NUMA for compact 35B geometry (H<=2048, I<=512)
            # where 4-NUMA sharding fragments intermediate panels below cache-line efficiency.
            self.cpu_tp_size = 2 if (self.h <= 2048 and self.global_i <= 512) else 4
        name = "QuaRotG32MoE" if self.g32 else "MXFP4MoE"
        try:
            handle_type = getattr(torch.classes.nanovllm, name)
        except RuntimeError:
            import nanovllm_ext  # noqa: F401

            handle_type = getattr(torch.classes.nanovllm, name)
        args = (
            self.e,
            self.h,
            self.global_i,
            self.cpu_tp_size,
            [],
            self.threads_per_node,
            self.limit,
        )
        if self.g32:
            self.handle = handle_type(
                *args, (self.global_i % 256 == 0), True, int(self.mid_hadamard)
            )
        else:
            self.handle = handle_type(*args, self.params_dtype == torch.bfloat16)

    def process_weights_after_loading(self, layer):
        missing = [e for e, flags in enumerate(self.loaded) if not all(flags)]
        if missing:
            raise ValueError(
                f"CPU MoE expert weights/scales were not completely loaded: {missing[:8]}"
            )
        self._create_handle()
        from moe_ascend_npu.offload.bridge import CPUBridge

        self.bridge = CPUBridge(self.handle)
        layer.dispatcher = CPUDispatcher()
        if self.role == "target":
            self._needs_initial_telemetry = True
        if self.layer_id is None:
            self.layer_id = getattr(layer, "layer_id", None)
        if self.layer_id is None:
            self.layer_id = next(_layer_id_fallback)

        if self.g32 and self.limit > 0.0 and self.model_family == "dsv41":
            from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.elementwise import (
                PackedClippedSwiGLU,
            )

            self.shared_activate = PackedClippedSwiGLU(
                dimension=self.i, dtype="bf16", limit=self.limit
            )

        # Register into UnifiedG32ExpertPool when cache budget is enabled (supports both quarot_g32 and native mxfp4)
        if (
            self.cache_config is not None
            and self.cache_config.enabled
            and (self.g32 or hasattr(self.handle, "copy_expert_packed_grouped_npu"))
        ):
            from moe_ascend_npu.offload.expert_cache import get_unified_cache_manager
            from moe_ascend_npu.offload.hybrid_executor import HybridG32Executor

            manager = get_unified_cache_manager(self.cache_config)
            from moe_ascend_npu.integrations.sglang import _register_sglang_hetero_telemetry_bridge
            _register_sglang_hetero_telemetry_bridge(manager)
            self.cache_pool = manager.register_layer(
                role=self.role,
                layer_id=self.layer_id,
                handle=self.handle,
                num_experts=self.e,
                hidden=self.h,
                intermediate=self.i,
                topk=self.topk or (8 if self.model_family == "qwen4" else 6),
                device=f"npu:{torch.npu.current_device()}",
                weight_format=self.weight_format,
            )
            if self.cache_pool is not None:
                self.hybrid_executor = HybridG32Executor(
                    self.cache_pool,
                    self.layer_id,
                    self.bridge,
                    limit=self.limit,
                    mid_hadamard=self.mid_hadamard,
                )

        if getattr(self, "_needs_initial_telemetry", False):
            self._needs_initial_telemetry = False
            try:
                from sglang.srt.speculative.hetero_moe_telemetry import report_cache_metrics

                init_hit = 0.0
                if self.cache_pool is not None and self.e > 0:
                    init_hit = min(0.85, float(self.cache_pool.active_slots) / float(max(1, self.e * 40)))
                elif self.cache_config is not None and self.cache_config.enabled and self.e > 0:
                    init_hit = min(0.85, float(getattr(self.cache_config, "active_slots", 0)) / float(max(1, self.e * 40)))
                report_cache_metrics(
                    hit_rate=init_hit,
                    active_experts_mean=float(self.topk or 0),
                    offload_enabled=True,
                    num_experts=int(self.e),
                    top_k=int(self.topk or 0),
                )
            except Exception:
                pass

        if os.environ.get("MOE_CPU_OFFLOAD_NPU_PREFILL", "0") == "1":
            from moe_ascend_npu.offload.prefill import StreamedMoE

            warmstart = (
                bool(self.cache_config.prefill_warmstart)
                if self.cache_config is not None
                else (os.environ.get("MOE_PREFILL_WARMSTART", "1") != "0")
            )
            # Reserve ONE shared device/pinned workspace before KV planning,
            # rather than allocating a weight ring independently for 40 layers.
            self.npu_prefill = StreamedMoE(
                self.handle,
                self.h,
                self.i,
                self.e,
                device=f"npu:{torch.npu.current_device()}",
                limit=self.limit,
                mid_hadamard=self.mid_hadamard,
                topk=self.topk,
                tile_rows=int(os.environ.get("DSV41_NPU_PREFILL_TILE_ROWS", "1024")),
                slots=int(os.environ.get("DSV41_NPU_PREFILL_TRANSFER_SLOTS", "8")),
                cache_pool=self.cache_pool,
                layer_id=self.layer_id,
                prefill_warmstart=warmstart,
            )

        logger.debug(
            "CPU %s (%s) layer %s: repacked %d experts, NUMA TP=%d, workers/node=%d, %.2f s; "
            "packed=%d bytes, cache=%s",
            self.weight_format,
            self.model_family,
            self.layer_id,
            self.e,
            self.cpu_tp_size,
            self.threads_per_node,
            self.repack_seconds,
            self.handle.packed_bytes(),
            self.cache_config.policy if self.cache_pool is not None else "off",
        )

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        if self.handle is None:
            raise RuntimeError("CPU expert weights have not been processed")
        x = dispatch_output.hidden_states
        ids = dispatch_output.topk_output.topk_ids.to(torch.int32).contiguous()
        weights = dispatch_output.topk_output.topk_weights.float().contiguous()
        if x.device.type == "cpu":
            out = self.handle.forward(x, ids, weights)
        elif self.hybrid_executor is not None:
            out = self.hybrid_executor(x, ids, weights)
        else:
            out = self.bridge.apply(x, ids, weights)
        return StandardCombineInput(hidden_states=out.to(x.dtype))

    def start(
        self,
        x,
        topk_output,
        *,
        npu_prefill=False,
        routing_plan=None,
        quantized_input=None,
    ):
        if self.handle is None:
            raise RuntimeError("CPU expert weights have not been processed")
        ids = topk_output.topk_ids.to(torch.int32).contiguous()
        weights = topk_output.topk_weights.float().contiguous()
        if (
            npu_prefill
            and self.npu_prefill is not None
            and x.shape[0] >= self.npu_prefill_min_tokens
            and not torch.npu.is_current_stream_capturing()
        ):
            return self.npu_prefill.start(
                x.contiguous(),
                ids,
                weights,
                routing_plan=routing_plan,
                quantized_input=quantized_input,
            )
        return self.bridge.start(x, ids, weights)

    def finish(self, ticket):
        if isinstance(ticket, tuple):
            return self.bridge.finish(ticket)
        return self.npu_prefill.finish(ticket)

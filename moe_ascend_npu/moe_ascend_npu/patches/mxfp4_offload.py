"""Packed MXFP4 experts, CPU-internal NUMA TP and graph-safe NPU transfers.

The native checkpoint loader supplies each w1/w3/w2 projection separately.
The CPU engine loads full projections and owns every TP shard and CPU sum.
FP4 weights never expand in RAM; no device collective completes the result.
"""

import logging
import os
import time

import torch
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

logger = logging.getLogger(__name__)


def stream_experts_enabled():
    return (
        os.environ.get("MOE_DSV41_910B") == "1"
        and os.environ.get("MOE_DSV41_STREAM_EXPERTS", "1") == "1"
    )


class MXFP4CPUDispatcher(BaseDispatcher):
    """Keep original tokens/routes: the CPU kernel owns gather and scatter.

    Ascend's normal TP dispatcher expands and permutes tokens on the NPU,
    which would duplicate both routing and output weighting in this kernel.
    """

    def dispatch(self, hidden_states, topk_output):
        return StandardDispatchOutput(hidden_states, None, topk_output)

    def combine(self, combine_input):
        return combine_input.hidden_states


def is_mxfp4_config(config):
    if config is None:
        return False
    return (
        bool(getattr(config, "is_fp4_experts", False)) or config.get_name() == "mxfp4"
    )


def _raw_bytes(value):
    if value.element_size() != 1:
        raise ValueError(
            "MXFP4 checkpoint weights/scales must contain raw one-byte values"
        )
    return value.view(torch.uint8)


class MXFP4OffloadMethod(FusedMoEMethodBase):
    # The model's TopK applies routed_scaling_factor once to the coefficients.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, cpu_tp_size=None):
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
        self.contexts = {}
        self.eager_contexts = {}
        self.runner = None
        self.npu_prefill = None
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
                "MXFP4 offload uses CPU-internal TP; model MoE TP/EP must be 1"
            )
        if getattr(layer, "num_fused_shared_experts", 0):
            raise ValueError(
                "MXFP4 CPU offload requires separate native shared experts; shared weights can have a different format"
            )
        if attrs.get("with_bias", False):
            raise ValueError("DeepSeek MXFP4 CPU experts do not have GEMM biases")
        self.e, self.h, self.i = (
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
        )
        self.global_i = attrs.get("moe_intermediate_size", self.i)
        if self.global_i != self.i:
            raise ValueError("MXFP4 CPU TP loads complete expert matrices")
        self.params_dtype = params_dtype
        if self.h % 32 or self.i % 32:
            raise ValueError("MXFP4 hidden/intermediate TP shards must align to 32")
        self.loaded = [[False] * 6 for _ in range(self.e)]
        self.streaming = stream_experts_enabled()
        self._pending_expert = None
        self._pending = {}
        self.staging_peak_bytes = 0
        self.repack_seconds = 0.0
        for name, shape in (
            ("w13_weight", (self.e, 2 * self.i, self.h // 2)),
            ("w13_weight_scale_inv", (self.e, 2 * self.i, self.h // 32)),
            ("w2_weight", (self.e, self.h, self.i // 2)),
            ("w2_weight_scale_inv", (self.e, self.h, self.i // 32)),
        ):
            param = torch.nn.Parameter(
                torch.empty(
                    (0,) if self.streaming else shape, dtype=torch.uint8, device="cpu"
                ),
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
            raise ValueError("invalid MXFP4 expert projection/id")
        raw = _raw_bytes(loaded_weight).to(device="cpu")
        scale = "scale" in weight_name
        projection = {"w1": 0, "w3": 1, "w2": 2}[shard_id]
        if self.streaming:
            expected = (
                (self.i, self.h // (32 if scale else 2))
                if projection < 2
                else (self.h, self.i // (32 if scale else 2))
            )
            if tuple(raw.shape) != expected or not raw.is_contiguous():
                raise ValueError(
                    f"MXFP4 {shard_id} expects contiguous raw bytes {expected}"
                )
            if self._pending_expert not in (None, expert_id):
                raise ValueError(
                    "streaming MXFP4 requires expert-major checkpoint input; refusing unbounded staging"
                )
            slot = projection * 2 + int(scale)
            if self.loaded[expert_id][slot] or slot in self._pending:
                raise ValueError(
                    f"duplicate streaming MXFP4 expert {expert_id}/{shard_id}/{scale}"
                )
            self._pending_expert = expert_id
            self._pending[slot] = raw
            self.staging_peak_bytes = max(
                self.staging_peak_bytes, sum(x.numel() for x in self._pending.values())
            )
            if len(self._pending) == 6:
                self._create_handle()
                started = time.perf_counter()
                # Native load_expert drains/joins all workers before returning
                # or raising. Borrowed mmap inputs remain owned until then.
                self.handle.load_expert(
                    expert_id, *(self._pending[n] for n in range(6))
                )
                self.repack_seconds += time.perf_counter() - started
                self.loaded[expert_id] = [True] * 6
                self._pending.clear()
                self._pending_expert = None
            return True
        if projection < 2:
            target = param.data[
                expert_id, projection * self.i : (projection + 1) * self.i
            ]
        else:
            target = param.data[expert_id]
        if raw.shape != target.shape:
            raise ValueError(
                f"MXFP4 {shard_id} shape mismatch: checkpoint {tuple(raw.shape)}, CPU target {tuple(target.shape)}"
            )
        target.copy_(raw)
        self.loaded[expert_id][projection * 2 + int(scale)] = True
        return True

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            raise ValueError(
                "MXFP4 CPU offload uses TP with the standard MoE A2A backend 'none'"
            )
        if moe_runner_config.activation != "silu" or not moe_runner_config.is_gated:
            raise ValueError("MXFP4 CPU offload requires gated SiLU experts")
        if moe_runner_config.apply_router_weight_on_input:
            raise ValueError(
                "MXFP4 CPU offload expects router weights on expert outputs"
            )
        self.limit = float(moe_runner_config.swiglu_limit or 0.0)

    def _create_handle(self):
        if self.handle is not None:
            return
        try:
            handle_type = torch.classes.nanovllm.MXFP4MoE
        except RuntimeError:
            import nanovllm_ext  # noqa: F401

            handle_type = torch.classes.nanovllm.MXFP4MoE
        self.handle = handle_type(
            self.e,
            self.h,
            self.global_i,
            self.cpu_tp_size,
            [],
            self.threads_per_node,
            self.limit,
            self.params_dtype == torch.bfloat16,
        )

    def process_weights_after_loading(self, layer):
        started = time.perf_counter()
        missing = [e for e, flags in enumerate(self.loaded) if not all(flags)]
        if missing:
            raise ValueError(
                f"MXFP4 expert weights/scales were not completely loaded: {missing[:8]}"
            )
        self._create_handle()
        if not self.streaming:
            for e in range(self.e):
                self.handle.load_expert(
                    e,
                    layer.w13_weight[e, : self.i].contiguous(),
                    layer.w13_weight_scale_inv[e, : self.i].contiguous(),
                    layer.w13_weight[e, self.i :].contiguous(),
                    layer.w13_weight_scale_inv[e, self.i :].contiguous(),
                    layer.w2_weight[e].contiguous(),
                    layer.w2_weight_scale_inv[e].contiguous(),
                )
            self.repack_seconds = time.perf_counter() - started
        # Retain parameter names for loader bookkeeping; release the raw copies.
        for name in (
            "w13_weight",
            "w13_weight_scale_inv",
            "w2_weight",
            "w2_weight_scale_inv",
        ):
            getattr(layer, name).data = torch.empty(0, dtype=torch.uint8, device="cpu")
        layer.dispatcher = MXFP4CPUDispatcher()
        if os.environ.get("MOE_DSV41_NPU_PREFILL", "0") == "1":
            from deepseek_v4_1_kernels.runtime.mxfp4_prefill import StreamedMXFP4MoE

            # Reserve ONE shared device/pinned workspace before KV planning,
            # rather than allocating a weight ring independently for 40 layers.
            self.npu_prefill = StreamedMXFP4MoE(
                self.handle,
                self.h,
                self.i,
                self.e,
                device=f"npu:{torch.npu.current_device()}",
                limit=self.limit,
                tile_rows=int(os.environ.get("DSV41_NPU_PREFILL_TILE_ROWS", "1024")),
                slots=int(os.environ.get("DSV41_NPU_PREFILL_TRANSFER_SLOTS", "8")),
            )
        logger.info(
            "CPU MXFP4 layer %s: repacked %d experts, NUMA TP=%d, workers/node=%d, %.2f s; streaming=%s, packed=%d bytes, input peak=%d bytes",
            getattr(layer, "layer_id", "?"),
            self.e,
            self.cpu_tp_size,
            self.threads_per_node,
            self.repack_seconds,
            self.streaming,
            self.handle.packed_bytes(),
            self.staging_peak_bytes,
        )

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        if self.handle is None:
            raise RuntimeError("MXFP4 CPU weights have not been processed")
        x = dispatch_output.hidden_states
        ids = dispatch_output.topk_output.topk_ids.to(torch.int32).contiguous()
        weights = dispatch_output.topk_output.topk_weights.float().contiguous()
        if x.device.type == "cpu":
            out = self.handle.forward(x, ids, weights)
        else:
            context = self._context(x, ids)
            out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            torch.ops.nanovllm.mxfp4_moe_npu_out(
                x.contiguous(), ids, weights, context, out
            )
            self._record_context_use(context, x.device)
        # CPU NUMA shards have already been reduced into the complete output.
        return StandardCombineInput(hidden_states=out.to(x.dtype))

    def _context(self, x, ids):
        import torch_npu

        from moe_ascend_npu.patches.offload import (
            _get_or_create_global_callback_manager,
        )

        stream = int(torch_npu.npu.current_stream(x.device).npu_stream)
        key = (x.device.index, stream, x.shape[0], ids.shape[1], x.dtype)
        if key in self.contexts:
            return self.contexts[key]
        base = (x.device.index, stream, ids.shape[1], x.dtype)
        previous = self.eager_contexts.get(base)
        capturing = torch_npu.npu.is_current_stream_capturing()
        if previous is not None and previous[0] == x.shape[0]:
            context = previous[1]
        else:
            if previous is not None and not capturing:
                # The raw C callbacks/D2H/H2D borrow pinned host addresses.
                # Retire them only after their last eager use, rather than
                # keeping a large pinned allocation for every past row count.
                previous[2].synchronize()
                del self.eager_contexts[base]
                previous = None
            _get_or_create_global_callback_manager(stream, x.device.index)
            code = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]
            context = torch.classes.nanovllm.MXFP4MoEContext(
                self.handle, x.shape[0], ids.shape[1], code
            )
        if capturing:
            self.contexts[key] = context
            if previous is not None and previous[1] is context:
                del self.eager_contexts[base]
        elif previous is None:
            self.eager_contexts[base] = (x.shape[0], context, torch_npu.npu.Event())
        return context

    def _record_context_use(self, context, device):
        if not torch.npu.is_current_stream_capturing():
            for _, cached, event in self.eager_contexts.values():
                if cached is context:
                    event.record(torch.npu.current_stream(device))
                    break

    def start(self, x, topk_output, *, npu_prefill=False, routing_plan=None):
        """Submit routed MoE before the independent BF16 shared expert.

        Pair with finish on the same stream. Large eager prefill can stream
        experts to NPU; CPU contexts retain stable buffers for Graph replay.
        """
        if self.handle is None:
            raise RuntimeError("MXFP4 CPU weights have not been processed")
        ids = topk_output.topk_ids.to(torch.int32).contiguous()
        weights = topk_output.topk_weights.float().contiguous()
        if (
            npu_prefill
            and self.npu_prefill is not None
            and x.shape[0] >= self.npu_prefill_min_tokens
            and not torch.npu.is_current_stream_capturing()
        ):
            return self.npu_prefill.start(
                x.contiguous(), ids, weights, routing_plan=routing_plan
            )
        context = self._context(x, ids)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        torch.ops.nanovllm.mxfp4_moe_npu_start(x.contiguous(), ids, weights, context)
        return context, out, x.dtype

    def finish(self, ticket):
        if not isinstance(ticket, tuple):
            return self.npu_prefill.finish(ticket)
        context, out, dtype = ticket
        torch.ops.nanovllm.mxfp4_moe_npu_wait_out(out, context)
        self._record_context_use(context, out.device)
        return out.to(dtype)

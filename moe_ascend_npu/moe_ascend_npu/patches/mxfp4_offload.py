"""Packed MXFP4 CPU experts, with model TP and graph-safe NPU transfers.

The native checkpoint loader supplies each w1/w3/w2 projection separately.
Only byte views and TP slices are taken here; FP4 weights never expand in RAM.
The surrounding FusedMoE/model retains ownership of the TP collective.
"""
import torch

from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput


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
    return bool(getattr(config, "is_fp4_experts", False)) or config.get_name() == "mxfp4"


def _raw_bytes(value):
    if value.element_size() != 1:
        raise ValueError("MXFP4 checkpoint weights/scales must contain raw one-byte values")
    return value.view(torch.uint8)


class MXFP4OffloadMethod(FusedMoEMethodBase):
    # The model's TopK applies routed_scaling_factor once to the coefficients.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self):
        self.handle = None
        self.contexts = {}
        self.runner = None

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        if getattr(layer, "moe_ep_size", 1) != 1:
            raise ValueError("MXFP4 CPU offload currently requires EP=1; model TP is supported")
        if getattr(layer, "num_fused_shared_experts", 0):
            raise ValueError("MXFP4 CPU offload requires separate native shared experts; shared weights can have a different format")
        if attrs.get("with_bias", False):
            raise ValueError("DeepSeek MXFP4 CPU experts do not have GEMM biases")
        self.tp_rank, self.tp_size = layer.moe_tp_rank, layer.moe_tp_size
        self.e, self.h, self.i = num_experts, hidden_size, intermediate_size_per_partition
        self.global_i = attrs.get("moe_intermediate_size", self.i * self.tp_size)
        self.params_dtype = params_dtype
        if self.h % 32 or self.i % 32:
            raise ValueError("MXFP4 hidden/intermediate TP shards must align to 32")
        self.loaded = [[False] * 6 for _ in range(self.e)]
        for name, shape in (
            ("w13_weight", (self.e, 2 * self.i, self.h // 2)),
            ("w13_weight_scale_inv", (self.e, 2 * self.i, self.h // 32)),
            ("w2_weight", (self.e, self.h, self.i // 2)),
            ("w2_weight_scale_inv", (self.e, self.h, self.i // 32)),
        ):
            param = torch.nn.Parameter(torch.empty(shape, dtype=torch.uint8, device="cpu"), requires_grad=False)
            param.weight_loader = self.weight_loader
            param.format_ue8m0 = False
            param.quant_method = "block"
            layer.register_parameter(name, param)

    def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id, **kwargs):
        if shard_id not in ("w1", "w3", "w2") or not 0 <= expert_id < self.e:
            raise ValueError("invalid MXFP4 expert projection/id")
        raw = _raw_bytes(loaded_weight).to(device="cpu")
        scale = "scale" in weight_name
        projection = {"w1": 0, "w3": 1, "w2": 2}[shard_id]
        if projection < 2:
            if raw.shape[0] == self.global_i and self.tp_size > 1:
                raw = raw.narrow(0, self.tp_rank * self.i, self.i)
            target = param.data[expert_id, projection * self.i:(projection + 1) * self.i]
        else:
            divisor = 32 if scale else 2
            if raw.shape[1] == self.global_i // divisor and self.tp_size > 1:
                raw = raw.narrow(1, self.tp_rank * (self.i // divisor), self.i // divisor)
            target = param.data[expert_id]
        if raw.shape != target.shape:
            raise ValueError(f"MXFP4 {shard_id} shape mismatch: checkpoint {tuple(raw.shape)}, rank target {tuple(target.shape)}")
        target.copy_(raw)
        self.loaded[expert_id][projection * 2 + int(scale)] = True
        return True

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            raise ValueError("MXFP4 CPU offload uses TP with the standard MoE A2A backend 'none'")
        if moe_runner_config.activation != "silu" or not moe_runner_config.is_gated:
            raise ValueError("MXFP4 CPU offload requires gated SiLU experts")
        if moe_runner_config.apply_router_weight_on_input:
            raise ValueError("MXFP4 CPU offload expects router weights on expert outputs")
        self.limit = float(moe_runner_config.swiglu_limit or 0.)

    def process_weights_after_loading(self, layer):
        missing = [e for e, flags in enumerate(self.loaded) if not all(flags)]
        if missing:
            raise ValueError(f"MXFP4 expert weights/scales were not completely loaded: {missing[:8]}")
        try:
            handle_type = torch.classes.nanovllm.MXFP4MoE
        except RuntimeError:
            import nanovllm_ext  # noqa: F401
            handle_type = torch.classes.nanovllm.MXFP4MoE
        self.handle = handle_type(self.e, self.h, self.global_i, self.tp_rank, self.tp_size,
                                  [], 0, self.limit, self.params_dtype == torch.bfloat16)
        for e in range(self.e):
            self.handle.load_expert(e,
                layer.w13_weight[e, :self.i].contiguous(), layer.w13_weight_scale_inv[e, :self.i].contiguous(),
                layer.w13_weight[e, self.i:].contiguous(), layer.w13_weight_scale_inv[e, self.i:].contiguous(),
                layer.w2_weight[e].contiguous(), layer.w2_weight_scale_inv[e].contiguous())
        # Retain parameter names for loader bookkeeping; release the raw copies.
        for name in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
            getattr(layer, name).data = torch.empty(0, dtype=torch.uint8, device="cpu")
        layer.dispatcher = MXFP4CPUDispatcher()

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
            import torch_npu

            from moe_ascend_npu.patches.offload import _get_or_create_global_callback_manager

            stream = int(torch_npu.npu.current_stream(x.device).npu_stream)
            key = (x.device.index, stream, x.shape[0], ids.shape[1], x.dtype)
            if key not in self.contexts:
                # CANN report subscriptions belong to streams, not model layers.
                _get_or_create_global_callback_manager(stream, x.device.index)
                code = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]
                self.contexts[key] = torch.classes.nanovllm.MXFP4MoEContext(self.handle, x.shape[0], ids.shape[1], code)
            out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            torch.ops.nanovllm.mxfp4_moe_npu_out(x.contiguous(), ids, weights, self.contexts[key], out)
        # Return a rank partial. FusedMoE/model performs its normal TP collective.
        return StandardCombineInput(hidden_states=out.to(x.dtype))

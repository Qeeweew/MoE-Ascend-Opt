"""V4.1 single-NPU scheduling: CPU routed experts overlap NPU shared MLP.

The Graph captures D2H -> start callback -> shared MLP -> join callback -> H2D.
The start callback only wakes an independent CPU coordinator. No NPU stream
waits for CPU computation until after the shared MLP has finished.
"""

import torch


def forward(
    self,
    hidden_states,
    forward_batch,
    gemm_output_zero_allocator,
    input_ids,
    input_ids_global,
    skip_shared_experts,
    return_moe_output,
    leave_output_sum=False,
):
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models.deepseek_v2 import MoEOutput

    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops import Router

    if self.tp_size != 1 or self.moe_ep_size != 1 or self._enable_a2a_moe:
        raise ValueError(
            "V4.1 CPU offload requires model TP/EP=1; CPU NUMA TP is independent"
        )
    if self.num_fused_shared_experts or self._fuse_shared_experts_inside_sbo:
        raise ValueError("V4.1 CPU offload requires separate NPU shared experts")
    if self.is_hash:
        raise ValueError("V4.1 CPU offload does not support hash routing")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("V4.1 CPU offload expects BF16 activations")
    if hasattr(self, "shared_experts"):
        from sglang.srt.hardware_backend.npu.dsv41.linear import SharedW8A8Method, W8A16LinearMethod

        for projection in (self.shared_experts.gate_up_proj, self.shared_experts.down_proj):
            expected = (
                torch.int8 if isinstance(projection.quant_method, (W8A16LinearMethod, SharedW8A8Method))
                else torch.bfloat16
            )
            if (
                projection.weight.dtype != expected
                or projection.weight.device != hidden_states.device
            ):
                raise ValueError("V4.1 shared experts require NPU weights matching the shared quantization method")
    if not hasattr(self, "_dsv41_router"):
        self._dsv41_router = Router(device=hidden_states.device)

    logits = self.gate(hidden_states, gemm_output_zero_allocator).float()
    valid = (
        forward_batch.moe_num_token_non_padded() if forward_batch is not None else None
    )
    if forward_batch is not None:
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            has_forward_context,
        )

        if has_forward_context():
            metadata = get_attn_backend().forward_metadata
            metadata_valid = getattr(metadata, "routed_rows", None)
            if metadata_valid is None and hasattr(metadata, "accepted"):
                # Model EP=1 does not always publish SGLang's optional count.
                # Our scheduler metadata still identifies Graph padding. Skip
                # its expert weights instead of spending CPU memory bandwidth.
                metadata_valid = metadata.accepted.sum(dtype=torch.int32)
            if metadata_valid is not None:
                metadata_valid = metadata_valid.reshape(1)
                valid = (
                    metadata_valid
                    if valid is None
                    else torch.minimum(valid.reshape(1), metadata_valid)
                )
    if valid is not None:
        # SGLang stores the count as a scalar; the standalone kernel ABI uses
        # one element. This is a view and preserves the Graph input address.
        valid = valid.reshape(1)
    # Native Router supports the real 384/top6 model and 128/top3 draft layouts.
    # The checkpoint correction bias changes selection only; scale 1.5 is folded
    # into the normalized coefficients exactly once, never multiplied on output.
    alternate = getattr(self.gate, "e_score_correction_bias_vl", None)
    tokens = input_ids_global
    image_mask = None
    if alternate is not None and tokens is not None:
        if tokens.numel() != hidden_states.shape[0]:
            raise ValueError("V4.1 vision routing token IDs disagree with hidden rows")
        image_mask = (
            (tokens.reshape(-1) == self.config.image_token_id).int().contiguous()
        )
    method = self.experts.quant_method
    prefill = (
        getattr(method, "npu_prefill", None) is not None
        and forward_batch is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
        and hidden_states.shape[0] >= method.npu_prefill_min_tokens
        and not torch.npu.is_current_stream_capturing()
    )
    router = self._dsv41_router.route if prefill else self._dsv41_router
    routing = router(
        logits,
        self.gate.e_score_correction_bias,
        factor=self.routed_scaling_factor,
        valid_rows=valid,
        alternate_bias=alternate if image_mask is not None else None,
        image_mask=image_mask,
    )
    ids, weights = (routing.ids, routing.weights) if prefill else routing
    topk = StandardTopKOutput(weights, ids, logits)
    g32 = getattr(method, "g32", False)
    ticket = (
        method.start(hidden_states, topk, npu_prefill=True, routing_plan=routing)
        if prefill
        else method.start(hidden_states, topk)
    )
    quantized = ticket.quantized_input if prefill and g32 else None
    shared = None
    if (
        not skip_shared_experts
        and hasattr(self, "shared_experts")
        and hidden_states.shape[0]
    ):
        if g32:
            if quantized is None:
                from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import h32_quant
                quantized = h32_quant(hidden_states, False)
            expert = self.shared_experts
            gate = SharedW8A8Method.from_quantized(
                expert.gate_up_proj, *quantized
            )
            mid = method.shared_activate(gate)
            shared, _ = expert.down_proj(mid)
        else:
            shared = self._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
    routed = method.finish(ticket)
    if return_moe_output or leave_output_sum:
        return MoEOutput(
            routed,
            shared,
            self.experts,
            self.routed_scaling_factor,
            self._shared_expert_tp1,
        )
    # All CPU NUMA TP partials have already been reduced. Model TP=1 needs no
    # HCCL operation and the replicated shared expert is added exactly once.
    return routed if shared is None else routed + shared

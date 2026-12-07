"""V4.1 single-NPU scheduling: hybrid cached/CPU routed experts overlap NPU shared MLP.

In Decode/Verify:
  - When ``UnifiedG32ExpertPool`` is enabled, ``HybridG32Executor`` splits routes
    into NPU cached hits and CPU misses, launches the async CPU callback on
    ``miss_ids``, executes NPU 1C2V cached hits + shared MLP concurrently (reusing
    a single ``h32_quant`` pass!), and joins CPU misses into the combined output.
  - When cache is disabled, the Graph captures D2H -> start callback -> shared MLP
    -> join callback -> H2D unchanged.
In Prefill:
  - ``StreamedMoE`` executes Streaming Co-Residency (resident PCIe skip + zero-PCIe
    HBM->HBM warm-start promotion) overlapped with NPU shared MLP.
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
        from sglang.srt.hardware_backend.npu.dsv41.linear import (
            SharedW8A8Method,
            W8A16LinearMethod,
        )

        for projection in (
            self.shared_experts.gate_up_proj,
            self.shared_experts.down_proj,
        ):
            expected = (
                torch.int8
                if isinstance(
                    projection.quant_method, (W8A16LinearMethod, SharedW8A8Method)
                )
                else torch.bfloat16
            )
            if (
                projection.weight.dtype != expected
                or projection.weight.device != hidden_states.device
            ):
                raise ValueError(
                    "V4.1 shared experts require NPU weights matching the shared quantization method"
                )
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
                metadata_valid = metadata.accepted.sum(dtype=torch.int32)
            if metadata_valid is not None:
                metadata_valid = metadata_valid.reshape(1)
                valid = (
                    metadata_valid
                    if valid is None
                    else torch.minimum(valid.reshape(1), metadata_valid)
                )
    if valid is not None:
        valid = valid.reshape(1)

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
    g32 = getattr(method, "g32", False)
    run_shared = (
        not skip_shared_experts
        and hasattr(self, "shared_experts")
        and hidden_states.shape[0] > 0
    )

    # Decode/Verify Unified Expert Cache path (supports both quarot_g32 and native mxfp4)
    if not prefill and getattr(method, "hybrid_executor", None) is not None:
        quantized = None
        shared_fn = None
        if run_shared:
            if g32:
                from sglang.srt.hardware_backend.npu.dsv41.linear import SharedW8A8Method

                # Let hybrid_executor run h32_quant AFTER route_split & bridge.start so
                # CPU miss execution launches immediately while reusing (qx, scales) for shared_fn.
                expert = self.shared_experts

                def _run_shared(_x, q):
                    gate = SharedW8A8Method.from_quantized(expert.gate_up_proj, *q)
                    mid = method.shared_activate(gate)
                    out, _ = expert.down_proj(mid)
                    return out

                shared_fn = _run_shared
            else:
                def _run_shared_w8a16(x_in, _q):
                    return self._forward_shared_experts(
                        x_in, gemm_output_zero_allocator
                    )

                shared_fn = _run_shared_w8a16

        routed, shared = method.hybrid_executor(
            hidden_states,
            ids,
            weights,
            valid_tokens=valid,
            quantized_input=quantized,
            shared_fn=shared_fn,
            return_separate_shared=True,
        )
        if return_moe_output or leave_output_sum:
            return MoEOutput(
                routed,
                shared,
                self.experts,
                self.routed_scaling_factor,
                self._shared_expert_tp1,
            )
        return routed if shared is None else routed + shared

    # Prefill Streaming Co-Residency OR CPU-only Decode/Verify fallback
    topk = StandardTopKOutput(weights, ids, logits)
    ticket = (
        method.start(hidden_states, topk, npu_prefill=True, routing_plan=routing)
        if prefill
        else method.start(hidden_states, topk)
    )
    quantized = ticket.quantized_input if prefill and g32 else None
    shared = None
    if run_shared:
        if g32:
            from sglang.srt.hardware_backend.npu.dsv41.linear import SharedW8A8Method

            if quantized is None:
                from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import (
                    h32_quant,
                )

                quantized = h32_quant(hidden_states, False)
            expert = self.shared_experts
            _m_tot = hidden_states.shape[0]
            if prefill and _m_tot > 4096:
                q_codes, q_scales = quantized
                shared = torch.empty_like(hidden_states)
                for _s in range(0, _m_tot, 4096):
                    _e = min(_s + 4096, _m_tot)
                    gate = SharedW8A8Method.from_quantized(
                        expert.gate_up_proj, q_codes[_s:_e], q_scales[_s:_e]
                    )
                    mid = method.shared_activate(gate)
                    shared[_s:_e], _ = expert.down_proj(mid)
            else:
                gate = SharedW8A8Method.from_quantized(expert.gate_up_proj, *quantized)
                mid = method.shared_activate(gate)
                shared, _ = expert.down_proj(mid)
        else:
            shared = self._forward_shared_experts(
                hidden_states, gemm_output_zero_allocator
            )
    routed = method.finish(ticket)
    if return_moe_output or leave_output_sum:
        return MoEOutput(
            routed,
            shared,
            self.experts,
            self.routed_scaling_factor,
            self._shared_expert_tp1,
        )
    return routed if shared is None else routed + shared

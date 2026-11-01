"""Eager CED integration; no whole-model loading or compilation in forward.

The upstream model owns HcState selection and DSpark/logits row mapping. This
module supplies its tail interface and failure boundary for the 910B backend.
Encoder replay is deliberately gated until its request-window ABI is ready.
"""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from functools import wraps

import torch


def ced_enabled():
    from sglang.srt.runtime_context import get_exec

    try:
        return get_exec().features.enable_decoder_swa_bounded_replay
    except ValueError:
        # Standalone pool/workspace tests can precede runtime publication.
        return False


def validate_ced_config(config):
    sources = list(config.kv_source_layer_ids)
    depth = config.num_hidden_layers
    if not sources or any(i < 0 or i >= depth for i in sources):
        raise ValueError("910B CED requires valid KV source layers")
    cut = max(sources) + 1
    if cut >= depth or not config.hc_pre_from_prev_sublayer:
        raise ValueError("910B CED requires late layers and the HcState model loop")
    if any(r not in (0, 1) for r in config.compress_ratios[cut:depth]):
        raise ValueError("910B CED late layers cannot own a new compressor")
    if getattr(config, "num_hash_layers", 0) > cut or any(
        i >= cut for i in config.engram_layer_ids
    ):
        raise ValueError("910B CED requires hash/Engram layers before the cut")
    if config.sliding_window != 128:
        raise ValueError("910B CED currently requires a 128-token SWA window")
    if config.candidate_source_layer_id not in sources:
        raise ValueError("910B CED requires a full-stage candidate KV source")
    captures = getattr(config, "dspark_target_layer_ids", ())
    if any(i < cut or i >= depth for i in captures):
        raise ValueError("910B CED DSpark capture layers must follow the KV cut")
    return cut


def ced_tail_window(config):
    """Keep the final SWA state plus every late layer's causal dependency halo.

    A late SWA layer extends the dependency by window-1 earlier tokens. Rows
    near the truncated boundary may be incomplete; they must never reach the
    final window or be published as reusable cache checkpoints.
    """
    late_layers = config.num_hidden_layers - validate_ced_config(config)
    return config.sliding_window + late_layers * (config.sliding_window - 1)


def validate_options(cfg):
    """NPU-specific restrictions, in addition to the unchanged upstream checks."""
    if cfg.enable_encoder_swa_bounded_replay:
        raise ValueError(
            "910B encoder SWA bounded replay requires the not-yet-integrated "
            "request-window attention ABI (M2/M3)"
        )
    if not cfg.enable_decoder_swa_bounded_replay:
        return
    from sglang.srt.model_executor.cuda_graph_config import Backend

    tp, ep = getattr(cfg, "tp_size", 1), getattr(cfg, "ep_size", 1)
    attn_dp = getattr(cfg, "attn_dp_size", 1)
    resident_dp = (
        tp == attn_dp == 8
        and ep in (1, 2, 4, 8)
        and os.environ.get("MOE_DSV41_NPU_EXPERTS") == "1"
        and getattr(cfg, "moe_a2a_backend", "none") == "none"
    )
    unsupported = (
        ("prefill graphs", cfg.cuda_graph_config.prefill.backend != Backend.DISABLED),
        (
            "attention TP, non-resident MoE parallelism, DP/CP/PP",
            any(
                getattr(cfg, k, 1) != 1
                for k in (
                    "dp_size",
                    "attn_cp_size",
                    "dcp_size",
                    "pp_size",
                )
            )
            or cfg.enable_prefill_cp
            or not ((tp == ep == attn_dp == 1) or resident_dp),
        ),
        ("PD disaggregation", cfg.disaggregation_mode != "null"),
        ("mixed prefill/decode", cfg.enable_mixed_chunk),
        ("LoRA", cfg.enable_lora),
        ("radix sessions", cfg.enable_session_radix_cache),
        ("external cache linker", cfg.enable_unified_cache_external_linker),
        ("hierarchical cache", getattr(cfg, "enable_hierarchical_cache", False)),
        ("unified memory", cfg.enable_unified_memory),
        ("TRT-LLM attention", getattr(cfg, "dsv4_attn_backend", "auto") == "trtllm"),
        (
            "full prompt hidden states",
            getattr(cfg, "enable_return_hidden_states", False)
            or getattr(cfg, "return_hidden_states_mode", None) == "full",
        ),
    )
    for name, active in unsupported:
        if active:
            raise ValueError(f"910B CED does not support {name} yet")
    if cfg.page_size != 128:
        raise ValueError("910B CED prefix caching requires page_size=128")
    if not cfg.chunked_prefill_size or cfg.chunked_prefill_size < 1:
        raise ValueError("910B CED requires a positive chunked-prefill-size")


@dataclass(frozen=True)
class TailRows:
    """The upstream LateLayerTail interface, using the qualified CED row mover."""

    token_indices: torch.Tensor
    positions: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: list[int]
    swa_out_cache_loc: torch.Tensor
    row_map: torch.Tensor
    movement: object
    contiguous_start: object = None
    scatter_indices: object = None
    real_rows_count: object = None

    def rows(self, tensor):
        if tensor is None:
            return None
        return self.movement.gather(tensor.contiguous(), self.row_map)

    real_rows = rows


class WindowCoverage:
    """Bounded host metadata tied to FULL *and* SWA physical ownership.

    A submitted prefill is published only after target forward and (for DSpark)
    draft injection both finish. Free/remap or another write invalidates it.
    Decode/verify do not publish additional boundaries in this first version;
    this can reduce cache hits but cannot admit an uncomputed late-layer row.
    """

    @torch.inference_mode(False)
    def __init__(self, capacity):
        self.swa = torch.full((capacity,), -1, dtype=torch.int64, device="cpu")

    def invalidate(self, full):
        self.swa[full.to(device="cpu", dtype=torch.int64)] = -1

    def publish(self, full, swa):
        full, swa = full.cpu().long(), swa.cpu().long()
        self.swa[full] = torch.where(swa > 0, swa, -1)

    def reusable_prefix(self, full, swa, *, page=128, window=128):
        full, swa = full.cpu().long(), swa.cpu().long()
        valid = (swa > 0) & (self.swa[full] == swa)
        # Each candidate's whole window must be computed, including after a
        # tree split inside a long, sparsely computed CED extend.
        ends = torch.arange(page, len(full) + 1, page, device="cpu")
        missing = torch.cat(
            (torch.zeros(1, dtype=torch.int64, device="cpu"), (~valid).cumsum(0))
        )
        complete = missing[ends] == missing[(ends - window).clamp_min(0)]
        usable = ends[complete]
        return int(usable[-1]) if usable.numel() else 0


def apply():
    from moe_ascend_npu.patches.dsv41_weights import enabled

    if not enabled():
        return
    from sglang.srt.arg_groups import deepseek_v4_hook as hooks
    from sglang.srt.arg_groups.overrides import model_config_of, resolving_view
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        get_server_return_hidden_states_mode,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models import deepseek_v4
    from sglang.srt.runtime_context import get_exec

    original_validate = hooks.validate_deepseek_v41_features
    if getattr(original_validate, "_dsv41_prefill", False):
        return

    @wraps(original_validate)
    def validate(args):
        cfg = resolving_view(args)
        if (
            cfg.device == "npu"
            and model_config_of(args).hf_config.model_type == "deepseek_v41"
        ):
            validate_options(cfg)
            if cfg.enable_decoder_swa_bounded_replay:
                validate_ced_config(model_config_of(args).hf_config)
                if getattr(cfg, "attn_dp_size", 1) > 1:
                    # The 910B eligibility checks above own decoder CED. Keep
                    # upstream's common V4.1 checks without its CUDA/HIP-only
                    # DP platform gate. Prefill graphs are already disabled,
                    # so this validation-only copy cannot lose resolutions.
                    checked = copy(args)
                    checked._resolved_overrides = [
                        *(getattr(args, "_resolved_overrides", None) or ()),
                        (
                            "910B decoder CED validation",
                            {"enable_decoder_swa_bounded_replay": False},
                        ),
                    ]
                    return original_validate(checked)
        return original_validate(args)

    from moe_ascend_npu.patches.dsv41_aux import apply as apply_aux

    apply_aux()
    original_forward = deepseek_v4.DeepseekV4ForCausalLM.forward
    original_scatter = deepseek_v4._scatter_tail_rows
    original_batch = ForwardBatch.init_new.__func__
    original_enter_dp = deepseek_v4.enter_late_layer_dp
    original_exit_dp = deepseek_v4.exit_late_layer_dp

    def enter_dp(fb, counts):
        saved = original_enter_dp(fb, counts)
        fb._dsv41_ced_saved_dp = saved
        return saved

    def exit_dp(fb, saved):
        original_exit_dp(fb, saved)
        fb._dsv41_ced_saved_dp = None

    @classmethod
    @wraps(original_batch)
    def init_batch(cls, batch, runner, *args, **kwargs):
        if (
            ced_enabled()
            and not runner.is_draft_worker
            and runner.model_config.hf_config.model_type == "deepseek_v41"
            and batch.forward_mode.is_extend_without_speculative()
            and max(
                batch.return_hidden_states_mode, get_server_return_hidden_states_mode()
            )
            == CaptureHiddenMode.FULL
        ):
            # DSpark's capture_hidden_mode=FULL override is internal. A user's
            # full-prompt request lives on ScheduleBatch and must still fail.
            raise ValueError(
                "910B CED cannot return hidden states of all prompt tokens"
            )
        return original_batch(cls, batch, runner, *args, **kwargs)

    def scatter_tail(tail, rows, num_tokens):
        if not isinstance(tail, TailRows):
            return original_scatter(tail, rows, num_tokens)
        output = rows.new_zeros((num_tokens, *rows.shape[1:]))
        return tail.movement.scatter(rows.contiguous(), tail.row_map, out=output)

    @wraps(original_forward)
    def forward_impl(model, input_ids, positions, forward_batch, *args, **kwargs):
        if not (
            model.config.model_type == "deepseek_v41"
            and get_exec().features.enable_decoder_swa_bounded_replay
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return original_forward(
                model, input_ids, positions, forward_batch, *args, **kwargs
            )
        backend = get_attn_backend()
        # The upstream loop restores metadata on normal return. Enclose the
        # *whole* forward so failures in a layer, head or logits processor also
        # invalidate the request and restore every temporarily narrowed view.
        try:
            model.model._check_late_layer_tail_readers(forward_batch)
            result = original_forward(
                model, input_ids, positions, forward_batch, *args, **kwargs
            )
            if not model.capture_aux_hidden_states:
                backend.publish_ced_prefill()
            return result
        except BaseException:
            backend.invalidate_ced_requests()
            raise
        finally:
            saved_dp = getattr(forward_batch, "_dsv41_ced_saved_dp", None)
            if saved_dp is not None:
                exit_dp(forward_batch, saved_dp)
            backend.restore_late_layer_tail(forward_batch)

    @wraps(original_forward)
    def forward(model, input_ids, positions, forward_batch, *args, **kwargs):
        from moe_ascend_npu.patches.dsv41_mhc import prefill_fusions

        fuse_outputs = (
            model.config.model_type == "deepseek_v41"
            and input_ids.device.type == "npu"
            and forward_batch.forward_mode.is_extend_without_speculative()
            and (
                # FULL DSpark capture fuses residual mean and packing into
                # an independent per-forward output.
                (
                    model.capture_aux_hidden_states
                    and model.model.dspark_layers_to_capture is not None
                )
                or (
                    not model.capture_aux_hidden_states
                    and forward_batch.capture_hidden_mode == CaptureHiddenMode.NULL
                )
            )
        )
        with prefill_fusions(fuse_outputs):
            return forward_impl(
                model, input_ids, positions, forward_batch, *args, **kwargs
            )

    # Publish only once the worker has injected all three real draft KV stages.
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    original_prefill = DSparkWorkerV2._forward_prefill

    @wraps(original_prefill)
    def prefill(worker, *args, **kwargs):
        backend = worker.model_runner.attn_backend
        if not getattr(backend, "ced_enabled", False):
            return original_prefill(worker, *args, **kwargs)
        try:
            result = original_prefill(worker, *args, **kwargs)
            backend.publish_ced_prefill()
            return result
        except BaseException:
            backend.invalidate_ced_requests()
            raise

    validate._dsv41_prefill = True
    hooks.validate_deepseek_v41_features = validate
    ForwardBatch.init_new = init_batch
    deepseek_v4.DeepseekV4ForCausalLM.forward = forward
    deepseek_v4._scatter_tail_rows = scatter_tail
    deepseek_v4.enter_late_layer_dp = enter_dp
    deepseek_v4.exit_late_layer_dp = exit_dp
    DSparkWorkerV2._forward_prefill = prefill

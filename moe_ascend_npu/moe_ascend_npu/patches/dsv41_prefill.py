"""Eager CED integration; no whole-model loading or compilation in forward.

The upstream model owns HcState selection and DSpark/logits row mapping. This
module supplies its tail interface and failure boundary for the 910B backend.
Encoder replay is merged into the normal prefill; cached main/index KV is read-only.
"""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from functools import wraps
from inspect import unwrap

import torch

CED_KEEP_TOKENS = 140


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
    """Approximate bounded replay, including DSpark's rollback allowance."""
    validate_ced_config(config)
    return CED_KEEP_TOKENS


def validate_options(cfg):
    """NPU-specific restrictions, in addition to the unchanged upstream checks."""
    if not (
        cfg.enable_decoder_swa_bounded_replay or cfg.enable_encoder_swa_bounded_replay
    ):
        return
    from sglang.srt.model_executor.cuda_graph_config import Backend

    tp, ep = getattr(cfg, "tp_size", 1), getattr(cfg, "ep_size", 1)
    attn_dp = getattr(cfg, "attn_dp_size", 1)
    resident_dp = (
        tp == 8
        and ((attn_dp == 8 and ep in (1, 2, 4, 8)) or (attn_dp == 4 and ep == 8))
        and os.environ.get("MOE_DSV41_NPU_EXPERTS") == "1"
        and getattr(cfg, "moe_a2a_backend", "none") == "none"
    )
    if cfg.enable_encoder_swa_bounded_replay and not (
        tp == ep == attn_dp == 1
        or (resident_dp and attn_dp == 4 and ep == 8)
    ):
        raise ValueError(
            "910B encoder replay requires single rank or attention DP4/TP2 + EP8"
        )
    unsupported = (
        ("prefill graphs", cfg.cuda_graph_config.prefill.backend != Backend.DISABLED),
        (
            "unqualified resident topology or DP/CP/PP",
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
    if not cfg.chunked_prefill_size or cfg.chunked_prefill_size < 256:
        raise ValueError("910B bounded replay requires chunked-prefill-size >= 256")


def merged_prefill(batch, runner):
    """A worker-only view: leave scheduler allocation/accounting unchanged.

    The scheduler already charges 128 replay rows on request admission. Cached
    locations are retained for reads; the backend projects/writes sources only
    for the original uncached suffix.
    """
    window = runner.token_to_kv_pool.request_window
    if (
        window is None
        or not batch.forward_mode.is_extend_without_speculative()
        or getattr(batch, "_dsv41_main_prefix", None) is not None
    ):
        return batch
    view = copy(batch)
    prefixes, counts, ids, locations, floors, history = [], [], [], [], [], []
    replayed = False
    offset = 0
    hasher = runner.model.model.engram_hasher
    history_size = hasher.max_ngram_size - 1 if hasher is not None else 0
    resets = batch.encoder_swa_reset
    requests = batch.req_pool_indices_cpu
    for i, (req, prefix, count) in enumerate(
        zip(batch.reqs, batch.prefix_lens, batch.extend_lens)
    ):
        reset = resets[i]
        start = max(0, prefix - 128) if reset else prefix
        if reset and prefix % 128:
            raise ValueError("SWA replay requires a page-aligned cached prefix")
        if start < prefix and (
            req.multimodal_inputs is not None
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
        ):
            raise ValueError("cached encoder SWA replay requires token-only text")
        request = int(requests[i])
        if reset:
            window.valid_starts[request] = start
        floors.append(window.valid_starts.get(request, 0))
        prefixes.append(start)
        counts.append(prefix - start + count)
        if start < prefix:
            replayed = True
            ids.append(
                torch.tensor(
                    req.full_untruncated_fill_ids[start:prefix],
                    dtype=torch.int64,
                    device=runner.device,
                )
            )
            # Replay queries read cache pages through req_to_token. They have
            # no write locations, including for DSpark's draft KV injection.
            locations.append(
                torch.full(
                    (prefix - start,), -1, dtype=torch.int64, device=runner.device
                )
            )
        locations.append(batch.out_cache_loc[offset : offset + count])
        ids.append(batch.input_ids[offset : offset + count])
        offset += count
        if history_size:
            h = list(
                req.full_untruncated_fill_ids[max(0, start - history_size) : start]
            )
            history.append([0] * (history_size - len(h)) + h)
    # Preserve the scheduler's resolved device suffix (including future IDs).
    # Only cached replay IDs need a new transfer on this forward stream.
    view.input_ids = torch.cat(ids) if replayed else batch.input_ids
    view.prefill_input_ids_cpu = None
    view.prefix_lens, view.extend_lens = prefixes, counts
    view.extend_num_tokens = sum(counts)
    view.out_cache_loc = torch.cat(locations) if replayed else batch.out_cache_loc
    view.extend_logprob_start_lens = [
        n + p - s
        for n, p, s in zip(batch.extend_logprob_start_lens, batch.prefix_lens, prefixes)
    ]
    view.engram_history = (
        torch.tensor(history, dtype=torch.int32, device=runner.device)
        if history_size
        else None
    )
    view._dsv41_main_prefix = list(batch.prefix_lens)
    view._dsv41_swa_floor = floors
    return view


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
            if cfg.enable_encoder_swa_bounded_replay or (
                cfg.enable_decoder_swa_bounded_replay
                and getattr(cfg, "attn_dp_size", 1) > 1
            ):
                # Eligibility is checked above; retain the other upstream
                # V4.1 checks without its CUDA-only bounded-replay gates.
                checked = copy(args)
                checked._resolved_overrides = [
                    *(getattr(args, "_resolved_overrides", None) or ()),
                    (
                        "910B bounded replay validation",
                        {
                            "enable_decoder_swa_bounded_replay": False,
                            "enable_encoder_swa_bounded_replay": False,
                        },
                    ),
                ]
                return original_validate(checked)
        return original_validate(args)

    from moe_ascend_npu.patches.dsv41_aux import apply as apply_aux

    apply_aux()
    original_forward = deepseek_v4.DeepseekV4ForCausalLM.forward
    original_scatter = deepseek_v4._scatter_tail_rows
    original_batch = ForwardBatch.init_new.__func__
    original_exit_dp = deepseek_v4.exit_late_layer_dp
    original_sync = ForwardBatch.prepare_mlp_sync_batch

    from moe_ascend_npu.patches.dsv41_prefill_parallel import (
        enter_staged_dp,
        late_layer_dp_counts,
        prepare_balanced_tail,
        prepare_replay_dp,
    )

    @wraps(original_sync)
    def prepare_sync(fb, runner):
        if runner.model_config.hf_config.model_type == "deepseek_v41":
            prepare_replay_dp(fb, runner)
        return original_sync(fb, runner)

    @dataclass
    class ReplayForwardBatch(ForwardBatch):
        # EagerRunner and its input registry use dataclasses.replace(). Only
        # declared fields survive those views; dynamic attributes are dropped.
        _dsv41_main_prefix: list[int] | None = None
        _dsv41_swa_floor: list[int] | None = None
        _dsv41_prompt_lengths: list[int] | None = None

    def enter_dp(fb, counts):
        saved = enter_staged_dp(fb, counts)
        fb._dsv41_ced_saved_dp = saved
        prepare_balanced_tail(fb, counts)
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
        batch_type = (
            ReplayForwardBatch
            if not runner.is_draft_worker
            and runner.model_config.hf_config.model_type == "deepseek_v41"
            and batch.forward_mode.is_extend_without_speculative()
            else cls
        )
        fb = original_batch(batch_type, batch, runner, *args, **kwargs)
        for name in ("_dsv41_main_prefix", "_dsv41_swa_floor"):
            setattr(fb, name, getattr(batch, name, None))
        fb._dsv41_prompt_lengths = [
            max(r.extend_end, len(r.origin_input_ids)) for r in batch.reqs
        ]
        return fb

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
        if backend.pool.request_window is not None:
            args = (merged_prefill(args[0], worker.model_runner), *args[1:])
        if not getattr(backend, "ced_enabled", False):
            return original_prefill(worker, *args, **kwargs)
        injector = worker._kv_injector
        previous = getattr(injector, "_dsv41_in_prefill", False)
        injector._dsv41_in_prefill = True
        try:
            result = original_prefill(worker, *args, **kwargs)
            backend.publish_ced_prefill()
            return result
        except BaseException:
            backend.invalidate_ced_requests()
            raise
        finally:
            injector._dsv41_in_prefill = previous

    validate._dsv41_prefill = True
    hooks.validate_deepseek_v41_features = validate
    ForwardBatch.init_new = init_batch
    ForwardBatch.prepare_mlp_sync_batch = prepare_sync
    deepseek_v4.DeepseekV4ForCausalLM.forward = forward
    deepseek_v4._scatter_tail_rows = scatter_tail
    deepseek_v4.enter_late_layer_dp = enter_dp
    deepseek_v4.exit_late_layer_dp = exit_dp
    deepseek_v4.late_layer_dp_counts = late_layer_dp_counts
    # AST fusions retain a private globals dictionary. Update the actual loop
    # and head as well as the module, including failure-restoration hooks.
    loop_globals = unwrap(
        deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev
    ).__globals__
    loop_globals.update(
        late_layer_dp_counts=late_layer_dp_counts,
        enter_late_layer_dp=enter_dp,
        exit_late_layer_dp=exit_dp,
    )
    head_globals = unwrap(deepseek_v4.DeepseekV4Model.forward).__globals__
    head_globals["_scatter_tail_rows"] = scatter_tail
    DSparkWorkerV2._forward_prefill = prefill
    _install_encoder_replay()
    from moe_ascend_npu.patches.dsv41_ced_chunk import install as install_ced_chunk

    install_ced_chunk()


def _install_encoder_replay():
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor import encoder_swa_replay
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    from sglang.srt.runtime_context import get_exec

    from moe_ascend_npu.patches.dsv41_window import install

    install()
    original_prepare = ScheduleBatch.prepare_for_extend
    original_worker = TpModelWorker.forward_batch_generation
    original_replay = encoder_swa_replay.run_encoder_swa_replay
    original_cap = Req._compute_max_prefix_len
    original_dummy = BaseRunner._dummy_run

    def prepare(batch):
        if not get_exec().features.enable_encoder_swa_bounded_replay:
            return original_prepare(batch)
        resets = [r.kv.req_pool_idx is None or r.is_retracted for r in batch.reqs]
        for req in batch.reqs:
            if req.return_logprob and req.logprob_start_len not in (
                -1,
                len(req.origin_input_ids),
            ):
                raise ValueError(
                    "encoder SWA replay cannot return cached prompt logprobs"
                )
        # The upstream guard also rejects cold multimodal requests. Only
        # cached replay needs that restriction; merged_prefill checks it.
        with get_exec().features.override(enable_encoder_swa_bounded_replay=False):
            result = original_prepare(batch)
        batch.encoder_swa_reset = resets
        return result

    def cap(req, length):
        limit = original_cap(req, length)
        if get_exec().features.enable_encoder_swa_bounded_replay:
            if any(
                getattr(req, name, None) is not None
                for name in (
                    "multimodal_inputs",
                    "input_embeds",
                    "positional_embed_overrides",
                )
            ):
                # Media/embedding replay needs its own prepared-input contract.
                # Keep these requests functional through ordinary cold prefill.
                return 0
            # Leave a complete decoder/draft window in the newly allocated suffix.
            limit = min(limit, max(0, length - CED_KEEP_TOKENS))
        return limit

    @wraps(original_worker)
    def worker_forward(worker, batch=None, *args, **kwargs):
        if (
            batch is not None
            and worker.model_runner.token_to_kv_pool.request_window is not None
        ):
            batch = merged_prefill(batch, worker.model_runner)
        return original_worker(worker, batch, *args, **kwargs)

    def replay(worker, batch):
        if worker.model_runner.token_to_kv_pool.request_window is None:
            return original_replay(worker, batch)
        # Already merged into this same model forward, including MoE collectives.

    @wraps(original_dummy)
    def dummy(runner, *args, **kwargs):
        if runner.model_runner.is_draft_worker:
            # The upstream dummy runner treats the target's global feature as
            # a draft request-window flag; DSpark's draft stays paged.
            with get_exec().features.override(enable_encoder_swa_bounded_replay=False):
                return original_dummy(runner, *args, **kwargs)
        return original_dummy(runner, *args, **kwargs)

    ScheduleBatch.prepare_for_extend = prepare
    Req._compute_max_prefix_len = cap
    TpModelWorker.forward_batch_generation = worker_forward
    encoder_swa_replay.run_encoder_swa_replay = replay
    BaseRunner._dummy_run = dummy

"""DSpark linear target verification with provisional C1/C2 state.

Verify writes tentative cache rows for causal attention, but never publishes
compressor state. The sampler subsequently commits exactly anchor+accepted
draft inputs; the sampled bonus has no KV/state entry until the next verify.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import wraps
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)


def _metadata(self, fb, in_capture=False):
    batch, rows = fb.batch_size, fb.input_ids.numel()
    info = fb.spec_info
    width = int(getattr(info, "draft_token_num", 6))
    if width != 6 or rows != batch * width:
        raise ValueError(
            "910B DSpark target verify requires six linear input rows per request"
        )
    if getattr(info, "ragged_verify_layout", None) is not None:
        raise ValueError(
            "910B DSpark target verify currently uses the static six-row schedule"
        )
    meta = self._bucket(batch, rows, "verify")
    if not hasattr(meta, "verify_sources"):
        meta.verify_sources = {}
        meta.verify_token_mask = torch.empty(rows, dtype=torch.bool, device=self.device)
        meta.verify_commit_lens = torch.empty(
            batch, dtype=torch.int32, device=self.device
        )
        meta.verify_generation = 0
        meta.verify_committed_generation = -1
    meta.verify_generation += 1
    # DFlashVerifyInput.live_seq_lens_cpu is the committed prefix. With the
    # ordinary backend interface, DSpark expands fb.seq_lens_cpu by verify_w
    # before ForwardBatch.init_new. Captured dummy requests use prefix zero.
    live = getattr(info, "live_seq_lens_cpu", None)
    lengths = fb.seq_lens_cpu[:batch].to(device="cpu", dtype=torch.int32)
    prefix = (
        live[:batch].to(device="cpu", dtype=torch.int64).clone()
        if live is not None
        else (lengths.long() - width).clamp_min(0)
    )
    if prefix.numel() < batch:
        prefix = torch.cat((prefix, prefix.new_zeros(batch - prefix.numel())))
    requests = fb.req_pool_indices[:batch].to(device="cpu", dtype=torch.int64)
    if self.invalid_requests.intersection(requests.tolist()):
        raise RuntimeError("V4.1 request state is invalid after a failed CED forward; release the request slot")
    dummy = requests == 0
    prefix[dummy] = 0
    if bool((prefix < 0).any()) or bool((prefix + width > self.max_seq).any()):
        raise ValueError(
            "DSpark verify window exceeds deployment page-table capacity"
        )
    for request, start in zip(requests.tolist(), prefix.tolist()):
        if request and start % 2 and self.request_prefixes.get(request) != start:
            raise ValueError(
                "odd target-verify prefix requires the committed C2 pending row"
            )
    total = (prefix + width).int()
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cpu") * width
    full_pages = self.req_pool.req_to_token[:, : self.max_seq : 128][
        fb.req_pool_indices[:batch].long()
    ]
    pages = (full_pages // 128).to(device="cpu", dtype=torch.int32).contiguous()
    swa_pages = (
        self.pool.translate_loc_from_full_to_swa(full_pages.long()) // 128
    ).int()

    def pad(value):
        return torch.cat((value, value.new_zeros((meta.b - batch, *value.shape[1:]))))

    meta.cu.copy_(torch.cat((cu, cu[-1:].expand(meta.b - batch))))
    meta.lengths.copy_(pad(total))
    state_ids = torch.where(
        dummy, self.pool.num_req_slots + torch.arange(batch, device="cpu"), requests
    )
    meta.requests.copy_(state_ids.int())
    meta.accepted.copy_(torch.where(dummy, 0, width).int())
    meta.starts.copy_(prefix)
    meta.table.copy_(pad(swa_pages))
    meta.compressed_table.copy_(pad(pages))
    # NPU replay_fb_view pads requests/input rows but retains the original
    # live out_cache_loc. Copy into the bucket's stable full-width storage.
    live_slots = fb.out_cache_loc[:rows].long()
    meta.full_slots.zero_()
    meta.full_slots[: live_slots.numel()].copy_(live_slots)
    meta.swa_slots.copy_(self.pool.translate_loc_from_full_to_swa(meta.full_slots))
    meta.verify_token_mask.copy_((~dummy).repeat_interleave(width))
    meta.verify_prefix_cpu = prefix
    meta.verify_requests_cpu = requests
    meta.verify_width = width
    for ratio in (1, 2):
        meta.cmp_lengths[ratio].copy_(pad(total // ratio))
        meta.residual[ratio].copy_(pad(total % ratio))
    for layer, plan in meta.plans.items():
        ratio = self.config.compress_ratios[layer]
        plan.update(cu, total // ratio, pages=pages, residual=total % ratio)
        plan._config.s2Size = self.max_seq // ratio
        plan._config.s1Size = plan._config.maxSeqlenQ = rows
    self.forward_metadata = self._dsv41_verify_meta = meta
    if self.ced_enabled:
        self.tail_forward_metadata = None
        self._ced_pending = None
        self.pool._dsv41_ced_coverage.invalidate(meta.full_slots)


def _record(self, layer, source):
    from deepseek_v4_1_kernels.ops import CompressorState, ProjectedCompressor

    meta, ratio = self.forward_metadata, layer.compress_ratio
    records = meta.verify_sources
    if layer.layer_id not in records:
        rows, batch = meta.rows, meta.batch
        allocate = lambda shape, dtype: torch.empty(
            shape, dtype=dtype, device=self.device
        )
        state = CompressorState.allocate(source.slots, device=self.device)
        records[layer.layer_id] = SimpleNamespace(
            source=source,
            shadow=ProjectedCompressor(ratio, source.gamma, state),
            kv=allocate((rows, 512), torch.bfloat16 if ratio == 1 else torch.float32),
            scores=allocate((rows, 512), torch.float32) if ratio == 2 else None,
            latent=allocate((rows, 512), torch.bfloat16),
            pooled=allocate((rows, 512), torch.float32),
            positions=allocate((rows,), torch.int64),
            rope=allocate((rows,), torch.int64),
            starts=allocate((batch,), torch.int64),
            committed_positions=allocate((rows,), torch.int64),
            committed_rope=allocate((rows,), torch.int64),
            status=allocate((batch,), torch.int32),
            provisional=None,
        )
    return records[layer.layer_id]


def _sources(self, *, layer, x, q_lora, positions, forward_batch):
    meta, ratio = self.forward_metadata, layer.compress_ratio
    if layer.compressor is not None:
        source = self._source(layer)
        record = _record(self, layer, source)
        # Copy only to a bucket-owned shadow. Rejected drafts never become the
        # next call's pending partner, including replayed all-reject verifies.
        record.shadow.state.pending.copy_(source.state.pending)
        record.shadow.state.committed_lengths.copy_(source.state.committed_lengths)
        record.shadow.state.committed_lengths[meta.requests.long()] = meta.starts
        kv, scores = layer.compressor.project(x)
        record.kv.copy_(kv)
        if scores is not None:
            record.scores.copy_(scores)
        prepared = record.shadow.prepare(
            record.kv,
            record.scores,
            meta.cu[: meta.batch + 1],
            meta.requests,
            out=record.latent,
            pooled=record.pooled,
            positions=record.positions,
            rope_positions=record.rope,
            starts=record.starts,
        )
        # Every tensor in this object has a stable bucket-owned address. It is
        # safe to retain across Graph replay and an intervening eager verify.
        record.provisional = replace(prepared, owner=source)
        slots = torch.where(
            (prepared.positions >= 0) & meta.verify_token_mask,
            meta.full_slots // ratio,
            -1,
        ).long()
        trig = self.position.gather_cos_sin(
            layer._dsv41_cos, layer._dsv41_sin, prepared.rope_positions
        )
        if layer.indexer is not None and layer.indexer.owns_k:
            index = layer.indexer
            key = index.k_norm(index.wk(prepared.latent))
            codes, scale = self.position.quantize_key(
                key.contiguous(), cos=trig.cos, sin=trig.sin
            )
            pool = self.pool.index_pools[ratio]
            local = self.pool.layer_mapping[layer.layer_id].compress_layer_id
            self.position.scatter_index(
                codes,
                scale,
                slots,
                pool.index_k_buffer[local].view(-1, 128),
                pool.index_scale_buffer[local].view(-1),
            )
        values = self.position.rope(prepared.latent, trig.cos, trig.sin)
        self.position.scatter_bf16(
            values, slots, self.pool.get_key_buffer(layer.layer_id).squeeze(2)
        )
    if layer.indexer is not None:
        index = layer.indexer
        query, _ = index.wq_b(q_lora)
        query = query.view(-1, 32, 128).contiguous()
        trig = self.position.gather_cos_sin(
            layer._dsv41_cos, layer._dsv41_sin, positions.long()
        )
        codes, qscale = self.position.quantize_query(query, cos=trig.cos, sin=trig.sin)
        weight, _ = index.weights_proj(x)
        weight = (weight.float() * index.head_weight_scale).half().contiguous()
        pool = self.pool.index_pools[ratio]
        local = self.pool.layer_mapping[layer.layer_id].compress_layer_id
        plan = meta.plans[layer.layer_id]
        indices, _ = plan.run(
            codes,
            pool.index_k_buffer[local].view(-1, 128 // ratio, 128),
            weight,
            qscale,
            pool.index_scale_buffer[local].view(-1, 128 // ratio),
            candidates=meta.candidates if plan.mode == 2 else None,
        )
        meta.indices[ratio].fill_(-1)
        meta.indices[ratio][: meta.rows, 0].copy_(indices)


def _commit(self, commit_lens, req_pool_indices=None):
    """Publish verified input prefix, including anchor and excluding bonus.

    Called after sampling and before the next model forward, outside capture.
    The sampler may pass only its live requests; captured padding gets zero.
    Returned status tensors can be checked at the scheduling boundary.
    """
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("DSpark acceptance commit runs outside target Graph capture")
    meta = getattr(self, "_dsv41_verify_meta", None)
    if meta is None:
        raise RuntimeError("no target-verify metadata is available to commit")
    if meta.verify_committed_generation == meta.verify_generation:
        raise RuntimeError("target-verify state was already committed")
    counts = commit_lens.detach().to(device="cpu", dtype=torch.int32).flatten()
    if counts.numel() > meta.batch or bool(
        ((counts < 0) | (counts > meta.verify_width)).any()
    ):
        raise ValueError(
            "commit_lens must count 0..6 verified inputs, never the sampled bonus"
        )
    accepted = torch.zeros(meta.batch, dtype=torch.int32, device="cpu")
    accepted[: counts.numel()] = counts
    accepted[meta.verify_requests_cpu == 0] = 0
    if req_pool_indices is not None:
        request_ids = (
            req_pool_indices.detach().to(device="cpu", dtype=torch.int64).flatten()
        )
        if not torch.equal(
            request_ids, meta.verify_requests_cpu[: request_ids.numel()]
        ):
            raise ValueError(
                "verify commit request order differs from the target forward"
            )
    meta.verify_commit_lens.copy_(accepted)
    statuses = {}
    for number, record in meta.verify_sources.items():
        record.source.state.committed_lengths[meta.requests.long()] = meta.starts
        _, _, status = record.source.commit(
            record.provisional,
            meta.verify_commit_lens,
            positions=record.committed_positions,
            rope_positions=record.committed_rope,
            status=record.status,
        )
        statuses[number] = status
    for request, prefix, count in zip(
        meta.verify_requests_cpu.tolist(),
        meta.verify_prefix_cpu.tolist(),
        accepted.tolist(),
    ):
        if request:
            self.request_prefixes[request] = prefix + count
    meta.verify_committed_generation = meta.verify_generation
    return statuses


def apply():
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend

    original_meta = DSV41AttentionBackend.init_forward_metadata_out_graph
    if getattr(original_meta, "_dsv41_target_verify", False):
        return
    original_sources = DSV41AttentionBackend.forward_low_ratio_sources

    @wraps(original_meta)
    def metadata(self, fb, in_capture=False):
        if fb.forward_mode.is_target_verify():
            return _metadata(self, fb, in_capture)
        return original_meta(self, fb, in_capture)

    @wraps(original_sources)
    def sources(self, *, layer, x, q_lora, positions, forward_batch):
        if forward_batch.forward_mode.is_target_verify():
            return _sources(
                self,
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
        return original_sources(
            self,
            layer=layer,
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
        )

    metadata._dsv41_target_verify = True
    DSV41AttentionBackend.init_forward_metadata_out_graph = metadata
    DSV41AttentionBackend.forward_low_ratio_sources = sources
    DSV41AttentionBackend.commit_after_verify = _commit
    logger.info(
        "V4.1/910B DSpark target verify: provisional C1/C2 and accepted-prefix commit"
    )

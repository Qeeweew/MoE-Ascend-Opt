"""Single-NPU V4.1 attention adapter over the independently built 910B ops.

Prefill uses scheduler metadata; verify materializes device metadata in Graph.
Buffers retain their addresses across replay; forward never reads the host.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

from deepseek_v4_1_kernels.paths import ROOT

logger = logging.getLogger(__name__)


class DSV41AttentionBackend(AttentionBackend):
    # Scheduler CPU lengths remain available for prefill. DSpark verify uses
    # device positions, so FutureMap must not pull a per-round CPU mirror.
    needs_cpu_seq_lens = False

    def __init__(self, runner):
        from deepseek_v4_1_kernels.ops import PositionQuant
        from deepseek_v4_1_kernels.runtime.ascendflow import default_runtime

        self.config = runner.model_config.hf_config
        self.pool = runner.token_to_kv_pool
        self.req_pool = runner.req_to_token_pool
        self.token_to_kv_pool = self.pool
        self.req_to_token_pool = self.req_pool
        self.device = torch.device(runner.device)
        if self.device.index is None:
            self.device = torch.device("npu", 0)
        self.data_type = self.kv_cache_dtype = torch.bfloat16
        self.runtime = default_runtime()
        self.position = PositionQuant(device=self.device)
        self.context_len = runner.model_config.context_len
        self.max_seq = ((self.context_len + 127) // 128) * 128
        self.page_columns = torch.arange(0, self.max_seq, 128, device=self.device)
        self.root = Path(
            os.environ.get(
                "DSV41_ATTENTION_DIR", ROOT / "build/sglang_dynamic_attention"
            )
        )
        self.shapes = sorted(
            (int(p.name.split("_")[0][1:]), int(p.name.split("_")[1][1:]), p)
            for p in self.root.glob("b*_t*")
            if p.is_dir()
        )
        if not self.shapes:
            raise RuntimeError("prebuild V4.1 attention with scripts/prepare_dsv41.py")
        self.buckets = {}
        self.operators = {}
        self.prefill_q = None
        self.prefill_tail_q = None
        self.sources = {}
        self.request_prefixes = {}
        self.pool.register_request_state_owner(self)
        self.forward_metadata = None
        self.low_ratio_prefill_graph = False
        self.tail_forward_metadata = None
        from moe_ascend_npu.patches.dsv41_prefill import ced_enabled

        self.ced_enabled = ced_enabled()
        self.ced = None
        self._tail_saved = None
        self._ced_pending = None
        self.invalid_requests = set()
        if self.ced_enabled:
            from deepseek_v4_1_kernels.ops import CED
            from moe_ascend_npu.patches.dsv41_prefill import validate_ced_config

            self.ced_cut = validate_ced_config(self.config)
            self.ced = CED(device=self.device)
            from sglang.srt.runtime_context import get_schedule

            capacity = min(
                get_schedule().chunked_prefill_size,
                max(b for b, _, _ in self.shapes) * 128,
            )
            if not any(t == capacity for _, t, _ in self.shapes):
                raise RuntimeError(
                    "prebuild CED tail buckets with prepare_dsv41.py --enable-decoder-swa-bounded-replay"
                )

    def clear_request_state(self, request):
        self.request_prefixes.pop(request, None)
        self.invalid_requests.discard(request)
        for source in self.sources.values():
            source.state.committed_lengths[request].zero_()
            source.state.pending[request].zero_()

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    @torch.inference_mode(False)
    def _bucket(self, batch, rows, decode):
        # Scheduler metadata can outlive the inference-mode scope that first
        # requested it (e.g. Graph capture followed by eager preparation).
        from deepseek_v4_1_kernels.ops import QLIPlan, SparseAttention, WindowAttention

        key = (batch, rows, decode)
        if key in self.buckets:
            return self.buckets[key]
        available = [(b, t, p) for b, t, p in self.shapes if b >= batch and t >= rows]
        if not available:
            raise RuntimeError(
                f"no precompiled V4.1 attention bucket for B={batch}, T={rows}"
            )
        b, t, path = min(available, key=lambda x: (x[1] * x[0], x[1], x[0]))
        if decode == "tail" and t > 2 * max(128, rows):
            raise RuntimeError(
                f"prebuild a bounded CED tail bucket for B={batch}, T={rows}; refusing T={t} padding"
            )
        eager = decode is False or decode == "tail"
        if eager:
            # Prefill runs eagerly. Retaining every actual (B, rows) shape
            # duplicates the 8192-token bucket and its QLI buffers indefinitely.
            # Decode/verify metadata owns captured addresses and stays pinned.
            for old_key in tuple(self.buckets):
                if old_key[2] == decode:
                    old = self.buckets.pop(old_key)
                    if self.forward_metadata is old:
                        self.forward_metadata = None
                    del old
        if path not in self.operators:
            # Like CUDA's backend-owned prefill workspace, compiled operators
            # must survive metadata changes. Recreating them also recreates AF
            # arenas that TorchRuntime retains until shutdown.
            self.operators[path] = SimpleNamespace(
                swa=WindowAttention(self.runtime, (path / "swa/swa_mla.so").resolve()),
                sparse={
                    r: SparseAttention(
                        self.runtime, (path / f"c{r}/sparse_mla.so").resolve()
                    )
                    for r in (1, 2)
                },
            )
        operators = self.operators[path]

        def empty(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        meta = SimpleNamespace(
            batch=batch,
            rows=rows,
            b=b,
            t=t,
            eager_prefill=eager,
            tail_prefill=decode == "tail",
            cu=empty((b + 1,), torch.int32),
            lengths=empty((b,), torch.int32),
            requests=empty((batch,), torch.int32),
            accepted=empty((batch,), torch.int32),
            table=empty((b, self.max_seq // 128), torch.int32),
            compressed_table=empty((b, self.max_seq // 128), torch.int32),
            cmp_lengths={r: empty((b,), torch.int32) for r in (1, 2)},
            residual={r: empty((b,), torch.int32) for r in (1, 2)},
            indices={
                r: torch.full((t, 1, 512), -1, dtype=torch.int32, device=self.device)
                for r in (1, 2)
            },
            window=empty((t, 1), torch.int32),
            swa_slots=empty((rows,), torch.int64),
            full_slots=empty((rows,), torch.int64),
            starts=empty((batch,), torch.int64),
            q=None,
            swa=operators.swa,
            sparse=operators.sparse,
            plans={},
            qli_plans={},
            candidates=None,
            late_layer_tail=None,
        )
        # QLI uses actual rows and requests. AF may pad its query grid; padded
        # rows have separate output storage and are never returned to the model.
        cu = torch.tensor([0] * batch + [rows], dtype=torch.int32, device="cpu")
        lengths = torch.full((batch,), rows, dtype=torch.int32, device="cpu")
        pages = torch.zeros(
            (batch, self.max_seq // 128), dtype=torch.int32, device="cpu"
        )
        for layer in self.config.index_source_layer_ids:
            if self.ced_enabled and decode is False and layer >= self.ced_cut:
                # These Indexer sources run only with the bounded tail metadata.
                continue
            r = self.config.compress_ratios[layer]
            mode = (
                "source"
                if layer == self.config.candidate_source_layer_id
                else "consumer"
                if layer > self.config.candidate_source_layer_id >= 0
                else "off"
            )
            # Indexer layers execute serially and already share meta.indices.
            # Their sequence metadata, schedule and scratch depend on ratio
            # and candidate mode, not the layer's weights or K cache.
            if (r, mode) not in meta.qli_plans:
                meta.qli_plans[r, mode] = QLIPlan(
                    cu,
                    lengths // r,
                    pages,
                    ratio=r,
                    residual=lengths % r,
                    page_size=128 // r,
                    candidate_mode=mode,
                    device=self.device,
                )
                plan = meta.qli_plans[r, mode]
                key_storage = self.pool.index_pools[r].index_k_buffer[0]
                plan.bind_metadata(
                    meta.cu[: batch + 1],
                    meta.cmp_lengths[r][:batch],
                    meta.compressed_table[:batch],
                    residual=meta.residual[r][:batch],
                    page_count=key_storage.numel() // ((128 // r) * 128),
                )
                plan._config.s2Size = self.max_seq // r
                plan._config.s1Size = plan._config.maxSeqlenQ = rows
            plan = meta.qli_plans[r, mode]
            meta.plans[layer] = plan
            if mode == "source":
                meta.candidates = plan.candidate_out
        self.buckets[key] = meta
        return meta

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        if fb.forward_mode.is_idle():
            return
        self.tail_forward_metadata = None
        self._ced_pending = None
        if not (
            fb.forward_mode.is_decode()
            or fb.forward_mode.is_extend_without_speculative()
        ):
            raise ValueError(
                "V4.1 910B integration currently accepts ordinary prefill/decode"
            )
        batch, rows = fb.batch_size, fb.input_ids.numel()
        meta = self._bucket(batch, rows, fb.forward_mode.is_decode())
        counts = (
            [1] * batch if fb.forward_mode.is_decode() else list(fb.extend_seq_lens_cpu)
        )
        lengths = fb.seq_lens_cpu[:batch].to(device="cpu", dtype=torch.int32)
        if bool(((lengths < 0) | (lengths > self.context_len)).any()):
            raise ValueError("V4.1 request exceeds deployment context capacity")
        requests = fb.req_pool_indices[:batch].to(device="cpu", dtype=torch.int64)
        if self.invalid_requests.intersection(requests.tolist()):
            raise RuntimeError(
                "V4.1 request state is invalid after a failed CED forward; release the request slot"
            )
        cu = torch.tensor([0] + counts, dtype=torch.int32, device="cpu").cumsum(0).int()
        if int(cu[-1]) != rows:
            raise ValueError(
                "V4.1 attention query rows disagree with scheduler metadata"
            )
        token_table = self.req_pool.req_to_token
        page_indices = (
            fb.req_pool_indices[:batch].long()[:, None] * token_table.shape[1]
            + self.page_columns[None, :]
        )
        full_pages = (
            token_table.view(-1).index_select(0, page_indices.flatten()).view(batch, -1)
        )
        pages = (full_pages // 128).int()
        # FULL and compressed pools share page IDs. SWA pages have a separate
        # allocator, so translate the first token of every FULL page.
        swa_pages = (
            self.pool.translate_loc_from_full_to_swa(full_pages.long()) // 128
        ).int()

        def pad(x, n):
            return torch.cat(
                (
                    x,
                    torch.zeros(
                        (n - x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device
                    ),
                )
            )

        meta.cu.copy_(torch.cat((cu, cu[-1:].expand(meta.b - batch))))
        meta.lengths.copy_(pad(lengths, meta.b))
        # NPU req pool reserves row zero for Graph padding. Give every padded
        # request a private state slot, and never commit its fabricated query.
        dummy = requests == 0
        for request, length, count in zip(requests.tolist(), lengths.tolist(), counts):
            if request == 0:
                continue
            start = length - count
            if start % 2 and self.request_prefixes.get(request) != start:
                # Speculative commits are device-only. An eager continuation
                # can inspect the existing source state at this rare boundary.
                pair_sources = [s for s in self.sources.values() if s.ratio == 2]
                if not pair_sources or any(
                    int(s.state.committed_lengths[request].item()) != start
                    for s in pair_sources
                ):
                    raise ValueError(
                        "an odd V4.1 continuation requires its committed C2 pending pair"
                    )
            self.request_prefixes[request] = length
        state_ids = torch.where(
            dummy, self.pool.num_req_slots + torch.arange(batch, device="cpu"), requests
        )
        meta.requests.copy_(state_ids.int())
        meta.accepted.copy_(
            torch.where(dummy, 0, torch.tensor(counts, dtype=torch.int32, device="cpu"))
        )
        meta.starts.copy_(
            lengths.long() - torch.tensor(counts, dtype=torch.int64, device="cpu")
        )
        meta.table.copy_(pad(swa_pages, meta.b))
        meta.compressed_table.copy_(pad(pages, meta.b))
        meta.full_slots.copy_(fb.out_cache_loc[:rows].long())
        meta.swa_slots.copy_(
            self.pool.translate_loc_from_full_to_swa(fb.out_cache_loc[:rows].long())
        )
        for r in (1, 2):
            meta.cmp_lengths[r].copy_(pad(lengths // r, meta.b))
            meta.residual[r].copy_(pad(lengths % r, meta.b))
        self.forward_metadata = meta
        if self.ced_enabled:
            # CPU coverage bookkeeping happens outside decode/verify capture.
            coverage = self.pool._dsv41_ced_coverage
            full_cpu = meta.full_slots.cpu()
            coverage.invalidate(full_cpu)
            if not fb.forward_mode.is_decode():
                self._init_tail_metadata(fb, meta, cu, counts, lengths)

    def _init_tail_metadata(self, fb, full, cu, counts, lengths):
        from deepseek_v4_1_kernels.ops.ced import tail_capacity
        from moe_ascend_npu.patches.dsv41_prefill import TailRows

        rows = tail_capacity(cu)
        mapping = self.ced.metadata(
            full.cu[: full.batch + 1].contiguous(), capacity=rows
        )
        tail = self._bucket(full.batch, rows, "tail")
        tail_counts = [min(n, 128) for n in counts]
        tail_cu = (
            torch.tensor([0] + tail_counts, dtype=torch.int32, device="cpu")
            .cumsum(0)
            .int()
        )
        tail.cu.copy_(torch.cat((tail_cu, tail_cu[-1:].expand(tail.b - tail.batch))))
        for name in ("lengths", "table", "compressed_table"):
            target = getattr(tail, name)
            target.zero_()
            target[: full.batch].copy_(getattr(full, name)[: full.batch])
        tail.requests.copy_(full.requests)
        tail.accepted.copy_(torch.tensor(tail_counts, dtype=torch.int32, device="cpu"))
        tail.accepted.masked_fill_(full.accepted == 0, 0)
        tail.starts.copy_(lengths.long() - torch.tensor(tail_counts, device="cpu"))
        self.ced.gather(full.full_slots, mapping.row_map, out=tail.full_slots)
        self.ced.gather(full.swa_slots, mapping.row_map, out=tail.swa_slots)
        for r in (1, 2):
            tail.cmp_lengths[r].copy_(full.cmp_lengths[r])
            tail.residual[r].copy_(full.residual[r])
        tail.window.zero_()
        floor_lengths = torch.cat(
            [
                torch.arange(1, n + 1, dtype=torch.int32, device="cpu")
                for n in tail_counts
            ]
        )
        tail.window[:rows, 0].copy_(floor_lengths)
        tail.late_layer_tail = TailRows(
            token_indices=mapping.row_map.long(),
            positions=self.ced.gather(
                fb.positions.long().contiguous(), mapping.row_map
            ),
            extend_seq_lens=mapping.tail_cu[1:] - mapping.tail_cu[:-1],
            extend_seq_lens_cpu=tail_counts,
            swa_out_cache_loc=tail.swa_slots,
            row_map=mapping.row_map,
            movement=self.ced,
        )
        self.tail_forward_metadata = tail
        # No device readback in the layer loop or the completion hooks.
        keep = torch.cat(
            [
                torch.arange(int(cu[i + 1]) - n, int(cu[i + 1]), device="cpu")
                for i, n in enumerate(tail_counts)
            ]
        )
        self._ced_pending = (full.full_slots.cpu()[keep], full.swa_slots.cpu()[keep])

    def enter_late_layer_tail(self, fb):
        if self._tail_saved is not None or self.tail_forward_metadata is None:
            raise RuntimeError("invalid CED full/tail metadata transition")
        full, tail = self.forward_metadata, self.tail_forward_metadata
        rows = tail.late_layer_tail
        for r in (1, 2):
            tail.indices[r].fill_(-1)
            self.ced.gather(
                full.indices[r], rows.row_map, out=tail.indices[r][: tail.rows]
            )
        if full.candidates is not None:
            self.ced.gather(full.candidates, rows.row_map, out=tail.candidates)
        # Preserve the exact original objects, including optional scalar tensors.
        updates = {
            "input_ids": rows.rows(fb.input_ids),
            "positions": rows.positions,
            "out_cache_loc": tail.full_slots,
            "extend_seq_lens": rows.extend_seq_lens,
            "extend_seq_lens_cpu": rows.extend_seq_lens_cpu,
            "extend_start_loc": tail.cu[: tail.batch],
            "extend_num_tokens": tail.rows,
            "global_num_token_non_padded_cpu": tail.rows,
        }
        for name in ("num_token_non_padded", "global_num_token_non_padded"):
            value = getattr(fb, name, None)
            if value is not None:
                updates[name] = value.new_tensor(tail.rows)
        saved = (full, {name: getattr(fb, name) for name in updates})
        self._tail_saved = saved
        for name, value in updates.items():
            setattr(fb, name, value)
        self.forward_metadata = tail
        return saved

    def exit_late_layer_tail(self, saved, fb):
        if self._tail_saved is not saved:
            raise RuntimeError("CED exit does not match its full metadata")
        self.restore_late_layer_tail(fb)

    def restore_late_layer_tail(self, fb):
        if self._tail_saved is not None:
            self.forward_metadata, fields = self._tail_saved
            for name, value in fields.items():
                setattr(fb, name, value)
            self._tail_saved = None

    def publish_ced_prefill(self):
        if self._ced_pending is not None:
            self.pool._dsv41_ced_coverage.publish(*self._ced_pending)
            self._ced_pending = None

    def invalidate_ced_requests(self):
        self._ced_pending = None
        if self.forward_metadata is not None:
            requests = self.forward_metadata.requests.cpu().tolist()
            self.invalid_requests.update(r for r in requests if r > 0)

    def get_swa_out_cache_loc(self, forward_batch):
        return self.forward_metadata.swa_slots

    def store_cache(self, *, layer_id, swa_k, forward_batch):
        self.position.scatter_bf16(
            swa_k.contiguous(),
            self.forward_metadata.swa_slots,
            self.pool.get_swa_buffer(layer_id).squeeze(2),
        )

    def _source(self, layer):
        from deepseek_v4_1_kernels.ops import CompressorState, ProjectedCompressor

        if layer.layer_id not in self.sources:
            state = CompressorState.allocate(
                self.pool.num_req_slots + max(b for b, _, _ in self.shapes),
                device=self.device,
            )
            gamma = layer.compressor.norm.weight.float().contiguous()
            self.sources[layer.layer_id] = ProjectedCompressor(
                layer.compress_ratio, gamma, state
            )
        return self.sources[layer.layer_id]

    def forward_low_ratio_sources(self, *, layer, x, q_lora, positions, forward_batch):
        meta, r = self.forward_metadata, layer.compress_ratio
        if meta.late_layer_tail is not None and layer.compressor is not None:
            raise RuntimeError(
                "CED late queries cannot advance source compressor state"
            )
        if layer.compressor is not None:
            source = self._source(layer)
            # The scheduler owns the committed prefix; warmup/capture do not
            # advance it. A Radix hit restores an even, 128-aligned prefix;
            # its complete C1/C2 rows are already retained with FULL pages and
            # no pending-pair payload is needed. Subsequent odd chunk/decode
            # boundaries use this request's committed pending pair.
            source.state.committed_lengths[meta.requests.long()] = meta.starts
            kv, scores = layer.compressor.project(x)
            prepared = source.prepare(
                kv.contiguous(),
                None if scores is None else scores.contiguous(),
                meta.cu[: meta.batch + 1],
                meta.requests,
            )
            completion, rope_positions, _status = source.commit(prepared, meta.accepted)
            slots = torch.where(completion >= 0, meta.full_slots // r, -1).long()
            trig = self.position.gather_cos_sin(
                layer._dsv41_cos, layer._dsv41_sin, rope_positions
            )
            if layer.indexer is not None and layer.indexer.owns_k:
                index = layer.indexer
                key = index.k_norm(index.wk(prepared.latent))
                codes, scale = self.position.quantize_key(
                    key.contiguous(), cos=trig.cos, sin=trig.sin
                )
                pool = self.pool.index_pools[r]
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
            q, _ = index.wq_b(q_lora)
            q = q.view(-1, 32, 128).contiguous()
            trig = self.position.gather_cos_sin(
                layer._dsv41_cos, layer._dsv41_sin, positions.long()
            )
            codes, qscale = self.position.quantize_query(q, cos=trig.cos, sin=trig.sin)
            weight, _ = index.weights_proj(x)
            weight = (weight.float() * index.head_weight_scale).half().contiguous()
            pool = self.pool.index_pools[r]
            local = self.pool.layer_mapping[layer.layer_id].compress_layer_id
            plan = meta.plans[layer.layer_id]
            indices, _ = plan.run(
                codes,
                pool.index_k_buffer[local].view(-1, 128 // r, 128),
                weight,
                qscale,
                pool.index_scale_buffer[local].view(-1, 128 // r),
                candidates=meta.candidates if plan.mode == 2 else None,
            )
            meta.indices[r].fill_(-1)
            meta.indices[r][: meta.rows, 0].copy_(indices)

    def forward(
        self, q, k, v, layer, forward_batch, *, compress_ratio, attn_sink, **kwargs
    ):
        m = self.forward_metadata
        if q.shape[0] == m.t:
            query = q.contiguous()
        else:
            # Only padded query grids need staging. A full 8192-token input
            # already has the artifact's shape; copying it wastes 512 MiB.
            if m.q is None:
                if m.eager_prefill:
                    name = "prefill_tail_q" if m.tail_prefill else "prefill_q"
                    staging = getattr(self, name)
                    if staging is None or staging.shape[0] < m.t:
                        staging = q.new_empty((m.t, 64, 512))
                        setattr(self, name, staging)
                    m.q = staging[: m.t]
                else:
                    m.q = q.new_empty((m.t, 64, 512))
                m.q.zero_()
            m.q[: q.shape[0]].copy_(q)
            query = m.q
        cache = self.pool.get_swa_buffer(layer.layer_id)
        sinks = attn_sink.contiguous()
        if compress_ratio == 0:
            out = m.swa(query, cache, m.table, m.cu, m.lengths, sinks, m.window)
        else:
            r = compress_ratio
            out = m.sparse[r](
                query,
                cache,
                self.pool.get_key_buffer(layer.layer_id),
                m.indices[r],
                m.table,
                m.compressed_table,
                m.cu,
                m.lengths,
                m.cmp_lengths[r],
                m.residual[r],
                m.window,
                sinks,
            )
        return out[: q.shape[0]]


def apply():
    from sglang.srt.layers.attention import attention_registry
    from sglang.srt.models.deepseek_v4 import MQALayer

    original = attention_registry.ATTENTION_BACKENDS["dsv4"]
    if getattr(original, "_dsv41_910b", False):
        return

    def create(runner):
        if getattr(runner.model_config.hf_config, "model_type", None) == "deepseek_v41":
            return DSV41AttentionBackend(runner)
        return original(runner)

    create._dsv41_910b = True
    attention_registry.ATTENTION_BACKENDS["dsv4"] = create
    init = MQALayer.__init__

    def init_layer(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.is_dsv41:
            # Complex frequency tables are load-time constants. No NPU complex
            # gathers or fake FP4 rounding are used on the BF16 cache path.
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

            cos, sin = Dsv4NpuRoPE.for_freqs(
                self.freqs_cis, self.rotary_emb
            )._contig_real_imag()
            self.register_buffer("_dsv41_cos", cos, persistent=False)
            self.register_buffer("_dsv41_sin", sin, persistent=False)

    MQALayer.__init__ = init_layer
    logger.info("V4.1 910B BF16 attention / INT8 Indexer backend installed")

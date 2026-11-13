"""910B V4.1 BF16 KV and INT8 Indexer pools using common layer ownership.

The model's C1/C2 storage remains addressed by ``full_loc // ratio``. It does
not allocate the legacy NPU C128 sidecar allocator or CUDA FP4 index buffers.
"""

from __future__ import annotations

import logging
import os
import weakref
from contextvars import ContextVar

import torch

logger = logging.getLogger(__name__)
_pool_is_draft = ContextVar("dsv41_pool_is_draft", default=False)


def apply():
    if os.environ.get("MOE_DSV41_910B") != "1":
        return
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.hardware_backend.npu.dsv4 import dsv4_allocator as allocator_module
    from sglang.srt.hardware_backend.npu.dsv4 import dsv4_memory_pool as module
    from sglang.srt.hardware_backend.npu.dsv4 import (
        dsv4_req_to_token_pool as req_module,
    )
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    if getattr(module.DSV4NPUTokenToKVPool, "_dsv41_910b", False):
        return
    original_pool = module.DSV4NPUTokenToKVPool
    original_allocator = allocator_module.DSV4NPUTokenToKVPoolAllocator

    class BF16KVPool(module.NPUDeepSeekV4SingleKVPool):
        def get_bytes_per_token(self):
            return (self.qk_nope_head_dim + self.qk_rope_head_dim) * 2

        def create_buffer(self, *, num_pages):
            if self.dtype != torch.bfloat16:
                raise ValueError("910B V4.1 attention KV requires BF16")
            dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            self.kv_cache_total_dim = dim
            self.bytes_per_page_padded = self.kernel_page_size * dim * 2
            # The FULL allocator reserves logical page 0. Compressed addresses
            # reserve the correspondingly divided local page as well.
            pages = (
                self.size + self.page_size + self.kernel_page_size - 1
            ) // self.kernel_page_size
            return torch.zeros(
                (pages, self.kernel_page_size, 1, dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

    class INT8IndexerPool(module.NPUDeepSeekV4IndexerPool):
        def _create_buffer(self):
            # Deliberately bypass both the common packed-CUDA allocation and
            # the old NPU implementation that allocated a redundant copy.
            kp = self._kernel_page_size
            pages = (self.size + self.page_size + kp - 1) // kp
            self.index_k_with_scale_buffer = None
            with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                self.index_k_buffer = [
                    torch.zeros(
                        (pages, kp, 1, self.index_head_dim),
                        dtype=torch.int8,
                        device=self.device,
                    )
                    for _ in range(self.layer_num)
                ]
                self.index_scale_buffer = [
                    torch.zeros(
                        (pages, kp, 1, 1), dtype=torch.float16, device=self.device
                    )
                    for _ in range(self.layer_num)
                ]

        def get_bytes_per_token(self):
            return self.index_head_dim + 2

        def contiguous_page_row_buffers(self):
            return [
                x.view(torch.uint8).flatten(1)
                for x in (*self.index_k_buffer, *self.index_scale_buffer)
            ]

        def get_index_k_with_scale_buffer(self, layer_id):
            raise RuntimeError(
                "910B Indexer uses separate INT8 K and FP16 scale buffers"
            )

    class DSV41NPUTokenToKVPool(original_pool):
        _dsv41_910b = True

        def __init__(self, *args, **kwargs):
            # The upstream NPU configurator omits this CUDA-base constructor
            # argument. Preserve the real builder role, especially under replay.
            kwargs.setdefault("is_draft_worker", _pool_is_draft.get())
            ratios = kwargs.get("compression_ratios")
            if ratios is None or not set(ratios).issubset({0, 1, 2}):
                raise ValueError("910B V4.1 cache integration serves ratios 0/1/2")
            if kwargs.get("dtype") != torch.bfloat16:
                raise ValueError("910B V4.1 KV cache must be BF16")
            # Retain common V4.1 source ownership, layer mapping, pair-state
            # sizing and request-window support; skip legacy C128 validation.
            self._dsv41_state_owners = weakref.WeakSet()
            self._dsv41_ced_coverage = None
            self.c128_page_size = 64
            DeepSeekV4TokenToKVPool.__init__(self, *args, **kwargs)
            from moe_ascend_npu.patches.dsv41_prefill import ced_enabled

            if (
                ced_enabled()
                and self.request_window is None
                and not kwargs["is_draft_worker"]
            ):
                from moe_ascend_npu.patches.dsv41_prefill import WindowCoverage

                self._dsv41_ced_coverage = WindowCoverage(
                    self.full_size + self.page_size
                )
            self.mem_usage = self.get_kv_size_bytes() / 2**30

        def register_request_state_owner(self, owner):
            self._dsv41_state_owners.add(owner)

        def clear_request_scoped_state(self, req_pool_idx):
            super().clear_request_scoped_state(req_pool_idx)
            # Native projected compressors use stable buffers owned by the
            # backend, separate from the upstream pair-state pool. Release both
            # together before this request slot can be handed to another prompt.
            for owner in self._dsv41_state_owners:
                owner.clear_request_state(req_pool_idx)

        def get_kv_size_bytes(self):
            buffers = []
            if self.swa_kv_pool is not None:
                buffers.extend(self.swa_kv_pool.kv_buffer)
            for pool in self.kv_pools.values():
                if pool is not None:
                    buffers.extend(pool.kv_buffer)
            for pool in self.index_pools.values():
                buffers.extend(pool.index_k_buffer)
                buffers.extend(pool.index_scale_buffer)
            for pool in self.compress_state_pools + self.indexer_compress_state_pools:
                if pool is not None:
                    buffers.append(pool.kv_score_buffer.kv_score)
            if self.request_window is not None:
                buffers.extend(self.request_window.state.kv_buffer)
                if self.request_window.workspace is not None:
                    buffers.extend(self.request_window.workspace.kv_buffer)
            # Source-layer sharing is already represented by one pool buffer;
            # deduplicate any remaining tensor views by their storage address.
            unique = {
                x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                for x in buffers
            }
            return sum(unique.values())

        def get_swa_buffer(self, layer_id, loc=None):
            if self.request_window is None:
                return super().get_swa_buffer(layer_id, loc)
            value = self.request_window.buffer(self._swa_local_layer_id(layer_id))
            return value if loc is None else value.flatten(0, 1)[loc]

        def get_swa_key_bytes_per_token(self):
            return (self.qk_nope_head_dim + self.qk_rope_head_dim) * 2

        def _make_kv_pool(
            self,
            *,
            size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size,
            **kwargs,
        ):
            return BF16KVPool(
                size,
                page_size,
                dtype,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                layer_num,
                device,
                enable_memory_saver,
                global_page_size=global_page_size,
                kernel_page_size=page_size,
            )

        def _make_indexer_pool(
            self,
            size,
            page_size,
            dtype,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            force_fp4=False,
            global_page_size=None,
        ):
            if force_fp4:
                ratio = (self.full_size + self.page_size) // size
                if ratio not in (1, 2):
                    raise ValueError(
                        f"unexpected V4.1 indexer allocation ratio {ratio}"
                    )
                # Align index and main-cache physical pages for FULL-page
                # ownership: C1=128 rows, C2=64 rows at page_size=128.
                page_size = self.page_size // ratio
            if page_size < 16 or page_size % 16:
                raise ValueError("INT8 QLI requires a page size divisible by 16")
            return INT8IndexerPool(
                size,
                page_size,
                dtype,
                index_head_dim,
                layer_num,
                device,
                enable_memory_saver,
                kernel_page_size=page_size,
                global_page_size=page_size,
                use_fp4_indexer=False,
            )

        def get_key_buffer(self, layer_id):
            self.wait_layer_transfer(layer_id)
            item = self.layer_mapping[layer_id]
            if item.compress_ratio == 0:
                return self.get_swa_buffer(layer_id)
            return item.compress_kv_pool.kv_buffer[item.compress_layer_id]

        def get_contiguous_buf_infos(self):
            buffers = []
            for ratio, pool in self.kv_pools.items():
                if pool is not None:
                    buffers.extend(pool.kv_buffer)
                index = self.index_pools.get(ratio)
                if index is not None:
                    buffers.extend(index.index_k_buffer)
                    buffers.extend(index.index_scale_buffer)
            return (
                [x.data_ptr() for x in buffers],
                [x.nbytes for x in buffers],
                [x[0].nbytes for x in buffers],
            )

        def set_compress_buffer(self, layer_id, loc, kv, kv_scale, from_indexer):
            item = self.layer_mapping[layer_id]
            if from_indexer:
                self.index_pools[item.compress_ratio].set_index_k_scale(
                    item.compress_layer_id, loc, kv, kv_scale
                )
                return
            target = item.compress_kv_pool.kv_buffer[item.compress_layer_id].flatten(
                0, 1
            )
            target[loc.long()] = kv.to(target.dtype).reshape(-1, 1, target.shape[-1])

    class DSV41NPUTokenToKVPoolAllocator(SWATokenToKVPoolAllocator):
        def __new__(cls, *args, **kwargs):
            pool = kwargs.get("kvcache", args[5] if len(args) > 5 else None)
            if not getattr(pool, "_dsv41_910b", False):
                return original_allocator(*args, **kwargs)
            return super().__new__(cls)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pool = self.get_kvcache()
            if pool.request_window is not None and not pool.needs_paged_swa_allocator:
                # Without DSpark no paged SWA storage is needed. The NPU
                # configurator does not pass req_to_token_pool here; its
                # registration below completes the existing ring accounting.
                self._swa_req_ring = True
                self._swa_ring_cost = pool.request_window.capacity

        def free(self, free_index=None, *, req=None, req_to_token_pool=None):
            if free_index is not None:
                super().free(free_index)
            if req is not None and req.kv.req_pool_idx is not None:
                self.get_kvcache().clear_request_scoped_state(int(req.kv.req_pool_idx))

        def _invalidate_ced(self, indices):
            coverage = self.get_kvcache()._dsv41_ced_coverage
            if coverage is not None:
                coverage.invalidate(indices)

        def clear_full_to_swa_mapping(self, full_indices):
            self._invalidate_ced(full_indices)
            return super().clear_full_to_swa_mapping(full_indices)

        def set_full_to_swa_mapping(self, full_indices, swa_indices):
            self._invalidate_ced(full_indices)
            return super().set_full_to_swa_mapping(full_indices, swa_indices)

        def free_full(self, free_index):
            self._invalidate_ced(free_index)
            return super().free_full(free_index)

        def clear(self):
            coverage = self.get_kvcache()._dsv41_ced_coverage
            if coverage is not None:
                coverage.swa.fill_(-1)
            return super().clear()

    module.DSV4NPUTokenToKVPool = DSV41NPUTokenToKVPool
    allocator_module.DSV4NPUTokenToKVPoolAllocator = DSV41NPUTokenToKVPoolAllocator

    class RequestStateCleanup:
        _dsv41_allocator = None

        def register_dsv4_allocator(self, allocator):
            self._dsv41_allocator = allocator
            if getattr(allocator, "swa_req_ring", False):
                allocator._req_to_token_pool = self
                allocator._size_swa = (
                    self.available_size() * allocator.swa_ring_cost_tokens
                )

        def free(self, req):
            if self._dsv41_allocator is not None:
                self._dsv41_allocator.free(req=req, req_to_token_pool=self)
            super().free(req)

    class DSV41NPUReqToTokenPool(RequestStateCleanup, ReqToTokenPool):
        pass

    class DSV41NPUDecodeReqToTokenPool(
        RequestStateCleanup, req_module.DecodeReqToTokenPool
    ):
        pass

    # Advertising an empty C128 sidecar makes upstream select a C128 component
    # and PD helpers even though V4.1 only has FULL-owned C1/C2 pages.
    req_module.DSV4NPUReqToTokenPool = DSV41NPUReqToTokenPool
    req_module.DSV4NPUDecodeReqToTokenPool = DSV41NPUDecodeReqToTokenPool
    _patch_planner()
    _patch_radix_components()
    logger.debug("V4.1 KV pools: BF16 PA_ND + INT8/FP16 Indexer, common SWA allocator")


def _patch_radix_components():
    from dataclasses import replace

    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    original_validator = SWAComponent.create_match_validator

    def validator(component, match_device_only=False):
        pool = component.cache.token_to_kv_pool_allocator.get_kvcache()
        if getattr(pool, "_dsv41_910b", False) and pool.request_window is not None:
            # Private target rings are rebuilt on admission. Paged SWA belongs
            # to DSpark's draft and must not cap the main/index KV match.
            return lambda node: not node.evicted
        return original_validator(component, match_device_only)

    SWAComponent.create_match_validator = validator

    original = UnifiedRadixCache.__init__
    original_match = UnifiedRadixCache.match_prefix
    original_fast = UnifiedRadixCache.supports_fast_match_prefix
    original_checkpoint = UnifiedRadixCache.checkpoint_into_tree

    def init(self, params):
        pool = params.token_to_kv_pool_allocator.get_kvcache()
        if getattr(pool, "_dsv41_910b", False) and 128 not in pool.compression_ratios:
            # The upstream factory detects the old NPU request pool's sidecar
            # attribute. C1/C2 addresses belong to FULL pages, and have no
            # independently allocated C128 retain/free component.
            params.tree_components = tuple(
                component
                for component in (params.tree_components or ())
                if component != ComponentType.C128
            )
            if params.component_registry_override:
                params.component_registry_override = {
                    component: implementation
                    for component, implementation in params.component_registry_override.items()
                    if component != ComponentType.C128
                }
            # FULL pages retain C1/C2 KV and INT8 Indexer rows at the same page
            # IDs; SWA retains the separately mapped window, including draft KV.
            # Matching/splitting at these 128-token boundaries is always C2
            # pair-aligned, so no request-local pending payload belongs to a node.
            if params.page_size != 128:
                raise ValueError("910B V4.1 prefix caching requires 128-token pages")
        original(self, params)

    UnifiedRadixCache.__init__ = init

    def match(self, params):
        result = original_match(self, params)
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if getattr(pool, "_dsv41_910b", False) and pool.request_window is not None:
            return result._replace(swa_branching_seqlen=None)
        coverage = getattr(pool, "_dsv41_ced_coverage", None)
        if coverage is None:
            return result
        initial = result.device_prefix_len
        while result.device_prefix_len:
            full = self.path_device_indices(result.last_device_node)[
                : result.device_prefix_len
            ]
            swa = pool.translate_loc_from_full_to_swa(full.long())
            bound = coverage.reusable_prefix(full, swa, page=self.page_size)
            if bound == result.device_prefix_len:
                break
            # Re-run the real tree walker, including split actions and all SWA
            # validators. Merely shortening a result would return the wrong
            # node/refcount/physical owners to scheduler and cache insertion.
            result = original_match(self, replace(params, key=params.key[:bound]))
        self.ced_rejected_prefix_tokens = (
            getattr(self, "ced_rejected_prefix_tokens", 0)
            + initial
            - result.device_prefix_len
        )
        # A FULL-only hit can advertise a repair boundary beyond its reusable
        # SWA prefix. CED recomputes only the prompt's trailing window and keeps
        # it private until finish; it cannot repair that earlier boundary.
        # Let final insertion use the complete owned prefix instead of
        # truncating it to an internal node with no live SWA window.
        return result._replace(swa_branching_seqlen=None)

    def fast(self):
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if getattr(pool, "_dsv41_ced_coverage", None) is not None or (
            getattr(pool, "_dsv41_910b", False) and pool.request_window is not None
        ):
            return False  # Fast tree matching would bypass the coverage check.
        return original_fast(self)

    def checkpoint(self, req, *, up_to, **kwargs):
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if getattr(pool, "_dsv41_ced_coverage", None) is not None:
            req.swa_branching_seqlen = None
        if (
            getattr(pool, "_dsv41_ced_coverage", None) is not None
            and not req.finished()
        ):
            # A cold re-prefill can overlap FULL nodes whose late SWA rows were
            # never computed. Inserting/rebinding an active request would then
            # exchange its private, computed window for those old SWA pages.
            # Publish at finish; use the upstream unpublished path meanwhile
            # to evict old private SWA pages and keep chunked memory bounded.
            self.advance_unpublished_req(req)
            return
        return original_checkpoint(self, req, up_to=up_to, **kwargs)

    # Internal checkpoint matching resolves FULL ownership after insertion; it
    # must return the node that owns the inserted prefix, even when that node
    # is unsuitable for admission of a different request's SWA window.
    UnifiedRadixCache.match_prefix = match
    UnifiedRadixCache.checkpoint_into_tree = checkpoint
    UnifiedRadixCache.supports_fast_match_prefix = fast


def _patch_planner():
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

    original_build = KVCacheConfigurator._build_dsv4_kv_pool

    def build(self, **kwargs):
        token = _pool_is_draft.set(self.is_draft_worker)
        try:
            return original_build(self, **kwargs)
        finally:
            _pool_is_draft.reset(token)

    KVCacheConfigurator._build_dsv4_kv_pool = build

    original = DSV4PoolConfigurator.__init__

    def init(self, kvc):
        original(self, kvc)
        config = kvc.model_config.hf_config
        if getattr(config, "model_type", None) != "deepseek_v41":
            return
        previous = self.kv_bytes
        self.kv_bytes = self.attn_head_dim * 2
        self.indexer_bytes_per_token = self.indexer_head_dim + 2
        self.low_ratio_index_bytes = self.indexer_head_dim + 2
        if self.encoder_replay:
            # Both the persistent ring and four temporary windows use BF16.
            slots = self.requested_max_running_requests_per_worker + 1
            capacity = (
                (
                    self.sliding_window_size
                    + self.online_c128_mtp_max_draft_tokens
                    + self.page_size
                    - 1
                )
                // self.page_size
            ) * self.page_size
            from sglang.srt.runtime_context import get_schedule

            scratch = (
                max(
                    get_schedule().chunked_prefill_size,
                    slots * max(128, self.online_c128_mtp_max_draft_tokens),
                )
                + slots * 128
                + self.page_size
            )
            self.request_window_bytes += (
                (slots * capacity + self.page_size) * self.num_layers_total
                + 4 * scratch
            ) * (self.kv_bytes - previous)
        self.bytes_per_swa_token = self._get_bytes_per_swa_token() * self._spec_infl
        self.bytes_per_full_token = self._get_bytes_per_full_token()
        # _get_bytes_per_full_token already sees the inflated SWA term; only
        # compressed coefficients need the speculative inflation at this point.
        if self._spec_infl != 1:
            compressed = sum(
                self._compressed_bytes_per_full_token(ratio) * len(layers)
                for ratio, layers in self.stage_owner_layers.items()
            )
            self.bytes_per_full_token += compressed * (self._spec_infl - 1)

    DSV4PoolConfigurator.__init__ = init

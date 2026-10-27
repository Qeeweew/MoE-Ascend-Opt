"""Construct real SGLang V4.1 pools/allocator and replay BF16/INT8 writes."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

os.environ["MOE_DSV41_910B"] = "1"


def main():
    from moe_ascend_npu.patches.dsv41_cache import apply
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    apply()
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
        DSV4NPUTokenToKVPoolAllocator,
    )
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
        DSV4NPUReqToTokenPool,
    )

    model = Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
    config = json.loads((model / "config.json").read_text())["text_config"]
    args = ServerArgs(
        model_path=str(model),
        device="npu",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        page_size=128,
        max_running_requests=6,
        max_total_tokens=2048,
        context_length=1024,
        chunked_prefill_size=128,
        language_model_only=True,
    )
    publish(args, role="scheduler")
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    actual_config = ModelConfig.from_server_args(args)
    planner = DSV4PoolConfigurator(
        SimpleNamespace(
            kv_cache_dtype_str="bfloat16",
            model_config=actual_config,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            pp_size=1,
            layer_info=SimpleNamespace(start_layer=0, end_layer=40),
            sliding_window_size=128,
            page_size=128,
            attn_dp_size=1,
        )
    )
    assert planner.kv_bytes == 1024
    assert planner.low_ratio_index_bytes == planner.indexer_bytes_per_token == 130
    assert planner._compressed_bytes_per_full_token(1) == 1154
    assert planner._compressed_bytes_per_full_token(2) == 577
    pool = DSV4NPUTokenToKVPool(
        max_num_reqs=6,
        num_req_slots=8,
        swa_size=2048,
        full_size=2048,
        c4_size=512,
        c128_size=16,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=128,
        swa_page_size=128,
        dtype=torch.bfloat16,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=40,
        device="npu:0",
        enable_memory_saver=False,
        compression_ratios=config["compress_ratios"],
        kv_source_layers=config["kv_source_layer_ids"],
    )
    allocator = DSV4NPUTokenToKVPoolAllocator(
        size=2048,
        size_swa=2048,
        page_size=128,
        dtype=torch.bfloat16,
        device="npu:0",
        kvcache=pool,
        need_sort=False,
    )
    req_pool = DSV4NPUReqToTokenPool(6, 1024, "npu:0", False)
    req_pool.register_dsv4_allocator(allocator)
    assert not hasattr(req_pool, "req_to_c128_sidecar")
    assert not hasattr(allocator, "c128_attn_allocator")
    assert set(pool.kv_pools) == {1, 2} and set(pool.index_pools) == {1, 2}
    assert pool.swa_kv_pool.kv_buffer[0].shape[1:] == (128, 1, 512)
    records = []
    for ratio in (1, 2):
        kv = pool.kv_pools[ratio]
        index = pool.index_pools[ratio]
        assert kv.kernel_page_size == index._kernel_page_size == 128 // ratio
        assert kv.get_bytes_per_token() == 1024 and index.get_bytes_per_token() == 130
        assert index.index_k_with_scale_buffer is None
        assert index.index_k_buffer[0].dtype == torch.int8
        assert index.index_scale_buffer[0].dtype == torch.float16
        assert all(buf.dtype == torch.bfloat16 for buf in kv.kv_buffer)
        records.append(
            {
                "ratio": ratio,
                "owner_layers": pool.sources_by_ratio[ratio],
                "kv_shape": list(kv.kv_buffer[0].shape),
                "index_shape": list(index.index_k_buffer[0].shape),
            }
        )
    # Source-layer sharing is the real model's mapping, including layers that
    # reuse a different layer's compressed KV.
    assert pool.get_key_buffer(2).data_ptr() == pool.get_key_buffer(7).data_ptr()
    assert pool.get_key_buffer(20).data_ptr() == pool.get_key_buffer(39).data_ptr()
    zero = torch.zeros(2, dtype=torch.int64, device="npu")
    lengths = torch.tensor([4, 2], dtype=torch.int64, device="npu")
    locations = allocator.alloc_extend(
        zero, zero.cpu(), lengths, lengths.cpu(), zero - 1, 6
    )
    assert isinstance(locations, torch.Tensor) and locations.numel() == 6
    assert bool((pool.translate_loc_from_full_to_swa(locations).cpu() > 0).all())
    # Capture writes to stable cache addresses; replay with changed data.
    loc = torch.tensor([128, 129, 130, 131, 132, 133], device="npu", dtype=torch.int64)
    value = torch.randn(6, 512, device="npu", dtype=torch.bfloat16)
    keys = torch.randint(-127, 127, (6, 128), device="npu", dtype=torch.int8)
    scales = torch.rand(6, 1, device="npu", dtype=torch.float16)
    stream = torch.npu.Stream()

    def store():
        pool.set_swa_buffer(2, loc, value)
        pool.set_compress_buffer(2, loc // 2, value, None, False)
        pool.set_compress_buffer(2, loc // 2, keys, scales, True)

    # Use distinct compressed locs: two tokens closing one pair produce one
    # write, so this direct store check uses even-spaced full addresses.
    loc.copy_(torch.arange(128, 140, 2, device="npu"))
    with torch.npu.stream(stream):
        store()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        store()
    for turn in range(3):
        value.normal_()
        keys.random_(-100, 100)
        scales.uniform_(0.1, 1)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            pool.get_swa_buffer(2).flatten(0, 1)[loc].squeeze(1), value
        )
        torch.testing.assert_close(
            pool.get_key_buffer(2).flatten(0, 1)[loc // 2].squeeze(1), value
        )
        torch.testing.assert_close(
            pool.get_compress_buffer(2, True).flatten(0, 1)[loc // 2].squeeze(1), keys
        )
        torch.testing.assert_close(
            pool.get_compress_dequant_scale_buffer(2, True)
            .flatten(0, 1)[loc // 2]
            .squeeze(1),
            scales,
        )
    allocated = sum(t.nbytes for p in pool.kv_pools.values() for t in p.kv_buffer)
    allocated += sum(t.nbytes for t in pool.swa_kv_pool.kv_buffer)
    allocated += sum(
        t.nbytes
        for p in pool.index_pools.values()
        for t in (*p.index_k_buffer, *p.index_scale_buffer)
    )
    pair_bytes = sum(
        p.kv_score_buffer.kv_score.nbytes
        for p in pool.compress_state_pools
        if p is not None
    )
    assert pool.get_kv_size_bytes() == allocated + pair_bytes
    assert pool.mem_usage == (allocated + pair_bytes) / 2**30
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.registry import TreeCacheBuildContext, create_tree_cache
    from sglang.srt.mem_cache.unified_cache.components import ComponentType

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=128,
        sliding_window_size=128,
    )
    cache = create_tree_cache(
        TreeCacheBuildContext(
            server_args=args,
            params=params,
            is_hybrid_swa=True,
            is_hybrid_ssm=False,
            enable_hierarchical_cache=False,
            disable_radix_cache=False,
            tp_worker=None,
            model_config=actual_config,
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            full_tokens_per_layer=2048,
        )
    )
    assert set(cache.components) == {ComponentType.FULL, ComponentType.SWA}
    assert (
        ComponentType.C128 not in params.component_registry_override
        if params.component_registry_override
        else True
    )
    key = RadixKey(list(range(256)))
    empty = cache.match_prefix(MatchPrefixParams(key=key))
    assert empty.device_prefix_len == 0
    before = allocator.full_available_size()
    zeros = torch.zeros(1, dtype=torch.int64, device="npu")
    lengths = zeros + 256
    full = allocator.alloc_extend(
        zeros, zeros.cpu(), lengths, lengths.cpu(), zeros - 1, 256
    )
    cache.insert(InsertParams(key=key, value=full))
    matched = cache.match_prefix(MatchPrefixParams(key=key))
    assert matched.device_prefix_len == 256
    torch.testing.assert_close(cache.path_device_indices(matched.last_device_node), full)
    evicted = cache.evict(EvictParams(num_tokens=256, swa_num_tokens=256))
    assert evicted.num_tokens_evicted == 256
    assert allocator.full_available_size() == before
    # Exercise the scheduler's request-pool cleanup callback as well as cache
    # eviction; neither path allocates, retains or releases a C128 sidecar.
    request = SimpleNamespace(
        kv=SimpleNamespace(holds_kv=True, req_pool_idx=req_pool.alloc_rows(1)[0])
    )
    req_pool.free(request)
    assert request.kv.req_pool_idx is None
    print(
        json.dumps(
            {
                "status": "passed",
                "pool_bytes_excluding_pair_state": allocated,
                "allocator_tokens": locations.cpu().tolist(),
                "graph_replays": 3,
                "planner_kv_bytes_per_row": planner.kv_bytes,
                "planner_index_bytes_per_row": planner.low_ratio_index_bytes,
                "pools": records,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()

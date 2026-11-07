"""Private BF16 SWA: variable prefill, accepted-prefix commit and Graph replay.

Bind one physical NPU and set MOE_DSV41_TEST_NPU=1 to run device tests.
"""

import os
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch


@unittest.skipUnless(
    os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires a mapped 910B"
)
class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from moe_ascend_npu.patches.dsv41_window import BF16RequestWindow

        torch.npu.set_device(0)
        torch.set_num_threads(1)
        cls.window_type = BF16RequestWindow

    def setUp(self):
        self.window = self.window_type(
            None,
            num_slots=5,
            layers=3,
            page_size=128,
            capacity=134,
            workspace_rows=4096,
        )

    def meta(self, counts, starts, requests):
        b = len(counts)

        def tensor(x, dtype=torch.int64):
            return torch.tensor(x, dtype=dtype, device="npu")

        return SimpleNamespace(
            batch=b,
            rows=sum(counts),
            starts=tensor(starts),
            requests=tensor(requests, torch.int32),
            lengths=tensor([s + c for s, c in zip(starts, counts)], torch.int32),
            accepted=tensor(counts, torch.int32),
            table=torch.zeros((b, 512), dtype=torch.int32, device="npu"),
            swa_slots=torch.empty(sum(counts), dtype=torch.int64, device="npu"),
        )

    def test_variable_prefill_and_uneven_page_boundaries(self):
        from deepseek_v4_1_kernels.ops import PositionQuant

        scatter = PositionQuant(device="npu:0")
        for counts, starts in (([1025, 141], [0, 32627]), ([3, 17], [1025, 32768])):
            meta = self.meta(counts, starts, [1, 2])
            floor = torch.tensor(
                starts if counts[0] > 1000 else [0, 32627], device="npu"
            )
            plan = self.window.prepare(meta, counts=counts, floors=floor)
            for layer in range(3):
                values = (
                    (plan.positions.float() + layer * 40000)
                    .bfloat16()[:, None]
                    .expand(-1, 512)
                    .contiguous()
                )
                cache = self.window.buffer(layer).view(-1, 512)
                scatter.scatter_bf16(values, meta.swa_slots, cache)
                self.window.commit(layer, values)
                # Resolve the same absolute page coordinates used by attention.
                pos = plan.positions
                loc = meta.table[plan.group, pos // 128].long() * 128 + pos % 128
                torch.testing.assert_close(cache[loc], values, rtol=0, atol=0)
                for i, (start, count) in enumerate(zip(starts, counts)):
                    keep = min(count, self.window.capacity)
                    p = torch.arange(start + count - keep, start + count, device="npu")
                    expected = (p.float() + layer * 40000).bfloat16()
                    torch.testing.assert_close(
                        self.window.ring[
                            layer,
                            (i + 1) * self.window.capacity + p % self.window.capacity,
                            0,
                        ],
                        expected,
                        rtol=0,
                        atol=0,
                    )
                    if counts[0] < 1000:
                        p = torch.arange(
                            max(start - 128, int(floor[i].cpu())), start, device="npu"
                        )
                        loc = meta.table[i, p // 128].long() * 128 + p % 128
                        expected = (p.float() + layer * 40000).bfloat16()
                        torch.testing.assert_close(
                            cache[loc, 0], expected, rtol=0, atol=0
                        )

    def test_attention_reads_staged_history_and_queries_with_absolute_positions(self):
        from deepseek_v4_1_kernels.ops import PositionQuant, WindowAttention

        attention = WindowAttention(heads=64)
        scatter = PositionQuant(device="npu:0")
        floors = [0, 32628]
        for counts, starts in (([257, 140], [0, 32628]), ([6, 6], [257, 32768])):
            meta = self.meta(counts, starts, [1, 2])
            plan = self.window.prepare(
                meta, counts=counts, floors=torch.tensor(floors, device="npu")
            )
            cache = self.window.buffer(0)
            values = (
                0.2 + plan.positions.float() / 65536 + plan.group * 0.1
            ).bfloat16()
            scatter.scatter_bf16(
                values[:, None].expand(-1, 512).contiguous(),
                meta.swa_slots,
                cache.squeeze(2),
            )
            q = torch.zeros((sum(counts), 64, 512), dtype=torch.bfloat16, device="npu")
            cu = (
                torch.tensor([0] + counts, dtype=torch.int32, device="npu")
                .cumsum(0)
                .int()
            )
            row_floor = torch.tensor(floors, device="npu")[plan.group]
            window = (
                (plan.positions - row_floor + 1)
                .clamp(1, 128)
                .int()[:, None]
                .contiguous()
            )
            output = attention(
                q,
                cache,
                meta.table,
                cu,
                meta.lengths,
                torch.zeros(64, device="npu"),
                window,
            )
            expected = []
            for i, (start, count) in enumerate(zip(starts, counts)):
                for pos in range(start, start + count):
                    visible = torch.arange(max(floors[i], pos - 127), pos + 1).float()
                    # Zero Q and zero sink give equal weights plus one sink term.
                    v = (0.2 + visible / 65536 + i * 0.1).bfloat16().double()
                    expected.append(float(v.sum() / (len(v) + 1)))
            expected = torch.tensor(expected).bfloat16()
            torch.testing.assert_close(
                output[:, 0, 0].cpu(), expected, rtol=0.008, atol=0.002
            )
            self.window.commit(0, values[:, None].expand(-1, 512).contiguous())

    def test_graph_commits_only_accepted_rows_and_replays_changed_counts(self):
        meta = self.meta([6, 6], [255, 32767], [1, 2])
        self.window.prepare(meta, width=6)
        meta.verify_commit_lens = torch.tensor([2, 0], dtype=torch.int32, device="npu")
        for layer in range(3):
            meta.ring_plan.pending[layer].fill_(layer + 1)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            self.window.commit_verify(meta)
        self.window.ring.zero_()
        graph.replay()
        torch.npu.synchronize()
        for layer in range(3):
            self.assertEqual(
                int(torch.count_nonzero(self.window.ring[layer, :, 0]).cpu()), 2
            )
            torch.testing.assert_close(
                self.window.ring[layer, torch.tensor([511, 256], device="npu"), 0],
                torch.full((2,), layer + 1, dtype=torch.bfloat16, device="npu"),
            )
        # Commit graph reads fresh device counts; all-reject and six-accept swap.
        self.window.ring.zero_()
        meta.verify_commit_lens.copy_(
            torch.tensor([0, 6], dtype=torch.int32, device="npu")
        )
        graph.replay()
        torch.npu.synchronize()
        self.assertEqual(int(torch.count_nonzero(self.window.ring[0, :, 0]).cpu()), 6)
        self.assertEqual(float(self.window.ring[:, 256:512].sum().cpu()), 0)

    def test_graph_metadata_replay_after_eager_forward_and_slot_reuse(self):
        meta = self.meta([6, 6], [255, 32767], [1, 2])
        self.window.prepare(meta, width=6)
        meta.verify_commit_lens = torch.tensor([3, 6], dtype=torch.int32, device="npu")
        meta.ring_plan.pending.fill_(7)
        addresses = {
            k: v.data_ptr()
            for k, v in vars(meta.ring_plan).items()
            if isinstance(v, torch.Tensor)
        }
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            self.window.prepare(meta, width=6)
            self.window.commit_verify(meta)
        meta.starts.copy_(torch.tensor([511, 600], device="npu"))
        meta.lengths.copy_((meta.starts + 6).int())
        meta.requests.copy_(torch.tensor([3, 1], dtype=torch.int32, device="npu"))
        self.window.prepare(meta, width=6)  # intervening eager verify
        self.window.ring.zero_()
        graph.replay()
        torch.npu.synchronize()
        self.assertEqual(
            addresses,
            {
                k: v.data_ptr()
                for k, v in vars(meta.ring_plan).items()
                if isinstance(v, torch.Tensor)
            },
        )
        self.assertEqual(int(torch.count_nonzero(self.window.ring[0, :, 0]).cpu()), 9)
        p = torch.arange(511, 514, device="npu")
        self.assertTrue(
            bool((self.window.ring[0, 3 * 256 + p % 256, 0] == 7).all().cpu())
        )
        self.assertEqual(float(self.window.ring[:, 2 * 256 : 3 * 256].sum().cpu()), 0)

    def test_replay_masks_previous_slot_owners_history(self):
        self.window.ring.fill_(99)
        meta = self.meta([140], [32628], [1])
        floor = torch.tensor([32628], device="npu")
        self.window.prepare(meta, counts=[140], floors=floor)
        cache = self.window.buffer(0).view(-1, 512)
        # No row before replay start is admitted from the old request's ring.
        self.assertTrue(bool((meta.ring_plan.history_src == -1).all().cpu()))
        self.assertEqual(float(cache.sum().cpu()), 0)

    def test_merged_replay_preserves_scheduler_batch_and_engram_predecessors(self):
        from array import array

        from moe_ascend_npu.patches.dsv41_prefill import merged_prefill
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        req = SimpleNamespace(
            full_untruncated_fill_ids=array("i", range(32768)),
            multimodal_inputs=None,
            input_embeds=None,
            positional_embed_overrides=None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[req],
            prefix_lens=[32512],
            extend_lens=[256],
            req_pool_indices_cpu=torch.tensor([1]),
            encoder_swa_reset=[True],
            input_ids=torch.arange(32512, 32768, device="npu"),
            out_cache_loc=torch.arange(128, 384, device="npu"),
            extend_logprob_start_lens=[256],
        )
        runner = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(request_window=self.window),
            model=SimpleNamespace(
                model=SimpleNamespace(engram_hasher=SimpleNamespace(max_ngram_size=4))
            ),
            device="npu:0",
        )
        view = merged_prefill(batch, runner)
        self.assertEqual(batch.prefix_lens, [32512])
        self.assertEqual(batch.out_cache_loc.numel(), 256)
        self.assertEqual(view.prefix_lens, [32384])
        self.assertEqual(view.extend_lens, [384])
        self.assertEqual(view._dsv41_main_prefix, [32512])
        self.assertIsNone(view.prefill_input_ids_cpu)
        self.assertEqual(view.input_ids.device.type, "npu")
        self.assertEqual(ForwardMode.EXTEND, view.forward_mode)
        torch.testing.assert_close(view.input_ids.cpu(), torch.arange(32384, 32768))
        self.assertTrue(bool((view.out_cache_loc[:128] == -1).all().cpu()))
        torch.testing.assert_close(view.out_cache_loc[128:], batch.out_cache_loc)
        torch.testing.assert_close(
            view.engram_history.cpu(),
            torch.tensor([[32381, 32382, 32383]], dtype=torch.int32),
        )
        self.assertIs(merged_prefill(view, runner), view)
        batch.input_ids[-1] = 1234  # resolved suffix can differ from CPU staging
        resolved = merged_prefill(batch, runner)
        self.assertEqual(int(resolved.input_ids[-1].cpu()), 1234)

    def test_real_backend_skips_cached_compressor_and_indexer_writes(self):
        from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
        from moe_ascend_npu.patches.dsv41_cache import apply
        from moe_ascend_npu.patches.dsv41_prefill import apply as apply_prefill
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        apply()
        apply_prefill()
        path = Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
        args = ServerArgs(
            model_path=str(path),
            device="npu",
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            max_running_requests=2,
            context_length=2048,
            page_size=128,
            chunked_prefill_size=2048,
            language_model_only=True,
            enable_encoder_swa_bounded_replay=True,
            enable_decoder_swa_bounded_replay=True,
        )
        publish(args, role="scheduler")
        config = ModelConfig.from_server_args(args).hf_config
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
            DSV4NPUTokenToKVPool,
        )
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
            DSV4NPUReqToTokenPool,
        )

        pool = DSV4NPUTokenToKVPool(
            max_num_reqs=2,
            num_req_slots=4,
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
            compression_ratios=config.compress_ratios,
            kv_source_layers=config.kv_source_layer_ids,
        )
        pool.register_mapping(torch.arange(2176, device="npu", dtype=torch.int64))
        req_pool = DSV4NPUReqToTokenPool(2, 2048, "npu:0", False)
        req_pool.req_to_token[1] = torch.arange(
            128, 2176, device="npu", dtype=torch.int32
        )
        backend = DSV41AttentionBackend(
            SimpleNamespace(
                model_config=SimpleNamespace(hf_config=config, context_len=2048),
                server_args=args,
                token_to_kv_pool=pool,
                req_to_token_pool=req_pool,
                device="npu:0",
            )
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(192, device="npu"),
            positions=torch.arange(192, device="npu"),
            req_pool_indices=torch.tensor([1], device="npu"),
            seq_lens=torch.tensor([192], device="npu"),
            seq_lens_cpu=torch.tensor([192]),
            seq_lens_sum=192,
            out_cache_loc=torch.cat(
                (
                    torch.full((128,), -1, device="npu"),
                    torch.arange(256, 320, device="npu"),
                )
            ),
            extend_seq_lens_cpu=[192],
        )
        fb._dsv41_main_prefix, fb._dsv41_swa_floor = [128], [0]
        fb._dsv41_prompt_lengths = [192]
        with patch.object(
            pool,
            "translate_loc_from_full_to_swa",
            side_effect=AssertionError("private-window prefill must not translate paged SWA"),
        ):
            backend.init_forward_metadata(fb)
        self.assertEqual(backend.forward_metadata.source_rows.numel(), 64)
        observed = []

        def project(x):
            observed.append(x.shape[0])
            return x.float(), torch.zeros_like(x, dtype=torch.float32)

        compressor = SimpleNamespace(
            norm=SimpleNamespace(weight=torch.ones(512, device="npu")), project=project
        )
        layer_id = next(
            i for i in config.kv_source_layer_ids if config.compress_ratios[i] == 2
        )
        index_layer = SimpleNamespace(
            owns_k=True,
            wk=lambda x: x[:, :128].contiguous(),
            k_norm=lambda x: x,
        )
        layer = SimpleNamespace(
            layer_id=layer_id,
            compress_ratio=2,
            compressor=compressor,
            indexer=index_layer,
            freqs_cis=torch.complex(torch.ones(2048, 32), torch.zeros(2048, 32)).npu(),
        )
        cached = pool.get_key_buffer(layer_id).view(-1, 512)
        cached.fill_(0.25)
        index_pool = pool.index_pools[2]
        local = pool.layer_mapping[layer_id].compress_layer_id
        index_pool.index_k_buffer[local].fill_(11)
        index_pool.index_scale_buffer[local].fill_(0.5)
        before = [
            v.clone()
            for v in (
                cached[64:128],
                index_pool.index_k_buffer[local].view(-1, 128)[64:128],
                index_pool.index_scale_buffer[local].view(-1)[64:128],
            )
        ]

        # This test exercises real K projection/scatter, while omitting QLI.
        # Stop at the Q branch after the real cache writes.
        def no_qli(x):
            raise NotImplementedError("QLI is outside this write-protection test")

        index_layer.wq_b = no_qli
        with self.assertRaisesRegex(NotImplementedError, "QLI is outside"):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.ones(192, 512, dtype=torch.bfloat16, device="npu"),
                q_lora=None,
                positions=fb.positions,
                forward_batch=fb,
            )
        torch.npu.synchronize()
        self.assertEqual(observed, [64])
        for actual, expected in zip(
            (
                cached[64:128],
                index_pool.index_k_buffer[local].view(-1, 128)[64:128],
                index_pool.index_scale_buffer[local].view(-1)[64:128],
            ),
            before,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(bool((cached[128:160] == 0.25).all().cpu()))
        self.assertEqual(
            int(backend.sources[layer_id].state.committed_lengths[1].cpu()), 192
        )
        # An odd merged query length is padded to attention TP2. The extra
        # metadata request must not index past the real request's replay data.
        from copy import copy

        from sglang.srt.layers.dp_attention import DpPaddingMode

        padded = copy(fb)
        padded.extend_seq_lens_cpu = [191]
        padded.seq_lens_cpu = torch.tensor([191])
        padded.dp_padding_mode = DpPaddingMode.SUM_LEN
        backend.clear_request_state(1)
        backend.init_forward_metadata(padded)
        full, tail = backend.forward_metadata, backend.tail_forward_metadata
        self.assertEqual(full.batch, 2)
        self.assertEqual(full.source_counts.tolist(), [63, 0])
        self.assertEqual(full.source_rows.numel(), 63)
        self.assertEqual(int(full.full_slots[-1].cpu()), -1)
        self.assertEqual(int(full.swa_slots[-1].cpu()), -1)
        self.assertEqual(int(tail.accepted[-1].cpu()), 0)
        self.assertEqual(tail.late_layer_tail.extend_seq_lens_cpu, [139])
        self.assertLess(int(tail.late_layer_tail.token_indices.max().cpu()), 191)
        cold = copy(fb)
        cold._dsv41_main_prefix = [0]
        backend.clear_request_state(1)
        backend.init_forward_metadata(cold)
        self.assertIsNone(backend.forward_metadata.source_rows)
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
            DSV4NPUTokenToKVPoolAllocator,
        )

        allocator = DSV4NPUTokenToKVPoolAllocator(
            size=2048,
            size_swa=0,
            page_size=128,
            dtype=torch.bfloat16,
            device="npu:0",
            kvcache=pool,
            need_sort=False,
        )
        req_pool.register_dsv4_allocator(allocator)
        zero = torch.zeros(1, dtype=torch.int64, device="npu")
        length = zero + 192
        loc = allocator.alloc_extend(
            zero, zero.cpu(), length, length.cpu(), zero - 1, 192
        )
        self.assertEqual(loc.numel(), 192)
        self.assertTrue(allocator.swa_req_ring)
        # Exercise the actual NPU builder, which omits the CUDA base's draft
        # constructor argument. Target-only encoder replay must not leak here.
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        builder = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=SimpleNamespace(
                window_size=128,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                index_head_dim=128,
            ),
            layer_info=SimpleNamespace(
                num_effective_layers=3, start_layer=0, end_layer=3
            ),
            pool_page_size=128,
            kv_cache_dtype=torch.bfloat16,
            device="npu:0",
        )
        draft_pool = KVCacheConfigurator._build_dsv4_kv_pool(
            builder,
            max_running_requests=2,
            full_max_total_num_tokens=2048,
            swa_max_total_num_tokens=2048,
            c4_max_total_num_tokens=0,
            c128_max_total_num_tokens=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            req_to_token_pool=req_pool,
        )
        self.assertIsNone(draft_pool.request_window)
        self.assertEqual(len(draft_pool.swa_kv_pool.kv_buffer), 3)
        from array import array

        from moe_ascend_npu.patches.dsv41_prefill import merged_prefill
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.mem_cache.kv_index_translator import KVIndexTranslator
        from sglang.srt.sampling.sampling_params import SamplingParams

        req = Req(
            "merged", "", array("q", range(192)), SamplingParams(max_new_tokens=8)
        )
        req.refresh_fill_ids()
        req.extend_end = 192
        batch = ScheduleBatch(
            reqs=[req],
            device="npu:0",
            model_config=ModelConfig.from_server_args(args),
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=[128],
            extend_lens=[64],
            extend_num_tokens=64,
            extend_logprob_start_lens=[64],
            encoder_swa_reset=[True],
            input_ids=torch.arange(128, 192, device="npu"),
            out_cache_loc=torch.arange(256, 320, device="npu"),
            req_pool_indices=torch.tensor([1], device="npu"),
            req_pool_indices_cpu=torch.tensor([1]),
            seq_lens=torch.tensor([192], device="npu"),
            seq_lens_cpu=torch.tensor([192]),
            orig_seq_lens=torch.tensor([192], device="npu"),
            seq_lens_sum=192,
            multimodal_inputs=[None],
        )
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=req_pool,
            device="npu:0",
            is_draft_worker=False,
            model_config=batch.model_config,
            model=SimpleNamespace(model=SimpleNamespace(engram_hasher=None)),
            lora_manager=None,
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            prefill_attention_backend_str="dsv4",
            kv_index_translator=KVIndexTranslator(
                req_to_token=req_pool.req_to_token,
                token_to_kv_pool_allocator=allocator,
                token_to_kv_pool=pool,
                page_size=128,
                device="npu:0",
            ),
        )
        view = merged_prefill(batch, runner)
        initialized = ForwardBatch.init_new(
            view, runner, return_hidden_states_before_norm=False
        )
        self.assertEqual(initialized._forward_num_tokens(), 192)
        self.assertEqual(batch.input_ids.numel(), 64)
        torch.testing.assert_close(initialized.positions.cpu(), torch.arange(192))
        from sglang.srt.model_executor.cuda_graph_buffer_registry import (
            build_eager_registry,
        )
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        eager = object.__new__(EagerRunner)
        eager._eager_registry = build_eager_registry(
            device="npu:0",
            max_bs=2,
            max_num_token=2048,
            cache_loc_dtype=torch.int64,
            enable_mamba_track=False,
            is_encoder_decoder=False,
        )
        loaded = eager.load_batch(initialized)
        self.assertEqual(loaded._dsv41_main_prefix, [128])
        self.assertEqual(loaded._dsv41_swa_floor, [0])
        self.assertEqual(loaded._dsv41_prompt_lengths, [192])
        backend.init_forward_metadata(loaded)
        self.assertEqual(backend.forward_metadata.source_rows.numel(), 64)
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        # DSpark retains a paged SWA allocator for the draft. Evict those rows
        # while retaining main KV: target admission must still hit the tree.
        pool.needs_paged_swa_allocator = True
        paged_allocator = DSV4NPUTokenToKVPoolAllocator(
            size=2048,
            size_swa=2048,
            page_size=128,
            dtype=torch.bfloat16,
            device="npu:0",
            kvcache=pool,
            need_sort=False,
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=paged_allocator,
                page_size=128,
                sliding_window_size=128,
                tree_components=(ComponentType.FULL, ComponentType.SWA),
            )
        )
        length = zero + 512
        full = paged_allocator.alloc_extend(
            zero, zero.cpu(), length, length.cpu(), zero - 1, 512
        )
        key = RadixKey(list(range(512)))
        cache.insert(InsertParams(key=key, value=full))
        cache.evict(EvictParams(num_tokens=0, swa_num_tokens=512))
        self.assertFalse(cache.supports_fast_match_prefix())
        result = cache.match_prefix(
            MatchPrefixParams(key=key[: req._compute_max_prefix_len(512)])
        )
        self.assertEqual(result.device_prefix_len, 256)
        self.assertIsNone(result.swa_branching_seqlen)
        backend.runtime.close()


if __name__ == "__main__":
    unittest.main()

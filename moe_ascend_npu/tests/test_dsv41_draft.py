"""Native bundled DSpark loader and full-block 910B draft attention.

Set MOE_DSV41_910B=1 MOE_DSV41_TEST_NPU=1; set MOE_DSV41_TEST_DRAFT_CHECKPOINT=1 for the
three-stage real MXFP4 checkpoint/Graph test (several GiB of CPU weights).
"""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


class DraftReplayMetadataTest(unittest.TestCase):
    def test_tp2_sink_uses_local_head_count(self):
        from sglang.srt.models.deepseek_v4_dspark import DSparkAttention

        for rank in (0, 1):
            layer = SimpleNamespace(
                attn_tp_size=2, attn_tp_rank=rank, n_local_heads=32, n_heads=64,
                attn_sink=torch.arange(64, dtype=torch.float32), _attn_sink_local=None,
            )
            sink = DSparkAttention._local_attn_sink(layer, kernel_num_heads=32)
            torch.testing.assert_close(sink, torch.arange(32, dtype=torch.float32) + rank * 32)

    def test_actual_replay_view_padded_requests_and_raw_cache_locations(self):
        from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            build_replay_fb_view,
        )

        backend = object.__new__(DSV41DraftBackend)
        backend.capacity, backend.window_capacity, backend.max_seq = 8, 256, 1024
        backend.device = torch.device("cpu")
        backend.page_columns = torch.arange(0, 1024, 128)
        mapping = torch.arange(9 * 1024, dtype=torch.int32).reshape(9, 1024)
        backend.req_pool = SimpleNamespace(req_to_token=mapping)
        backend.pool = SimpleNamespace(translate_loc_from_full_to_swa=lambda loc: loc + 128)
        meta = SimpleNamespace(cu=torch.zeros(9, dtype=torch.int32),
            lengths=torch.zeros(8, dtype=torch.int32), table=torch.zeros((8, 8), dtype=torch.int32),
            slots=torch.zeros(40, dtype=torch.int64), routed_rows=torch.zeros(1, dtype=torch.int32),
            full_slots=torch.zeros(40, dtype=torch.int64), requests=torch.zeros(8, dtype=torch.int64),
            prefix=torch.zeros(8, dtype=torch.int64))
        backend._bucket = lambda batch, rows: meta if (batch, rows) == (8, 40) else self.fail("wrong capture geometry")
        addresses = [tensor.data_ptr() for tensor in vars(meta).values()]
        for raw in (8, 1, 6, 0):
            for has_cpu_lengths in (True, False):
                with self.subTest(raw=raw, has_cpu_lengths=has_cpu_lengths):
                    prefix = torch.arange(raw, dtype=torch.int64) * 17 + 123
                    locations = torch.arange(raw * 5, dtype=torch.int64) + 1024
                    original = ForwardBatch(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=raw,
                        input_ids=torch.zeros(raw * 5, dtype=torch.int64),
                        req_pool_indices=torch.arange(1, raw + 1, dtype=torch.int32), seq_lens=prefix,
                        seq_lens_cpu=prefix + 5 if has_cpu_lengths else None,
                        seq_lens_sum=int((prefix + 5).sum()), out_cache_loc=locations)
                    # Mirror the real replay ABI: device tensors padded to eight
                    # requests; the CPU mirror and original cache slots stay raw.
                    buffers = SimpleNamespace(input_ids=torch.zeros(40, dtype=torch.int64),
                        positions=torch.cat(((prefix[:, None] + torch.arange(5)).flatten(),
                                             torch.zeros((8 - raw) * 5, dtype=torch.int64))),
                        req_pool_indices=torch.cat((original.req_pool_indices, torch.zeros(8 - raw, dtype=torch.int32))),
                        seq_lens=torch.cat((prefix, torch.full((8 - raw,), 5, dtype=torch.int64))),
                        seq_lens_cpu=prefix + 5, mamba_track_indices=None)
                    view = build_replay_fb_view(original, buffers, 8, raw, 40, None, 5,
                                                ForwardMode.TARGET_VERIFY, False)
                    self.assertEqual(view.out_cache_loc.numel(), raw * 5)
                    backend.init_forward_metadata(view)
                    torch.testing.assert_close(meta.lengths[:raw], (prefix + 5).int())
                    torch.testing.assert_close(meta.lengths[raw:], torch.zeros(8 - raw, dtype=torch.int32))
                    torch.testing.assert_close(meta.slots[:raw * 5], locations + 128)
                    torch.testing.assert_close(meta.slots[raw * 5:], torch.full((40 - raw * 5,), -1, dtype=torch.int64))
                    torch.testing.assert_close(meta.table[raw:], torch.zeros((8 - raw, 8), dtype=torch.int32))
                    torch.testing.assert_close(meta.cu, torch.arange(9, dtype=torch.int32) * 5)
                    self.assertEqual(addresses, [tensor.data_ptr() for tensor in vars(meta).values()
                                                 if isinstance(tensor, torch.Tensor)])
                    self.assertEqual(int(meta.routed_rows[0]), raw * 5)

        # Capture-time request zero is synthetic even when the geometry has no
        # num_padding. Its cache locations must never resolve to a real slot.
        view.req_pool_indices.zero_()
        view.num_padding = 0
        view.seq_lens_cpu = torch.full((8,), 5, dtype=torch.int64)
        view.out_cache_loc = torch.zeros(40, dtype=torch.int64)
        backend.init_forward_metadata_out_graph(view, in_capture=True)
        backend.init_forward_metadata_in_graph(view)
        self.assertTrue((meta.slots == -1).all())
        self.assertTrue((meta.lengths == 0).all())
        self.assertTrue((meta.table == 0).all())
        self.assertEqual(int(meta.routed_rows[0]), 0)


@unittest.skipUnless(os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires one mapped 910B and prebuilt draft kernels")
class DSparkDraftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from moe_ascend_npu.patches.dsv41_draft import apply

        torch.npu.set_device(0)
        torch.set_num_threads(1)
        apply()

    @staticmethod
    def runner():
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        caches = [torch.randn(65, 128, 1, 512, dtype=torch.bfloat16, device="npu") * 0.1 for _ in range(3)]
        req = torch.zeros((9, 1024), dtype=torch.int32, device="npu")
        for i in range(1, 9):
            req[i].copy_(torch.arange(1024, device="npu", dtype=torch.int32) + (1 + (i - 1) * 8) * 128)
        pool = SimpleNamespace(get_swa_buffer=lambda layer: caches[layer],
            translate_loc_from_full_to_swa=lambda loc: loc,
            full_to_swa_index_mapping=torch.arange(65 * 128, dtype=torch.int64, device="npu"),
            caches=caches)
        return SimpleNamespace(token_to_kv_pool=pool,
            server_args=SimpleNamespace(max_running_requests=8),
            req_to_token_pool=SimpleNamespace(req_to_token=req), is_draft_worker=True,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            model_config=SimpleNamespace(context_len=1024, hf_config=SimpleNamespace(model_type="deepseek_v41")))

    @staticmethod
    def batch(runner, count, generation=0):
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        request = torch.arange(1, count + 1, dtype=torch.int32, device="npu")
        prefix = (torch.arange(count, dtype=torch.int64, device="cpu") * 17 + 123 + generation * 3)
        positions = (prefix[:, None] + torch.arange(5, device="cpu")).reshape(-1).npu()
        loc = runner.req_to_token_pool.req_to_token[request.long()[:, None], (prefix[:, None] + torch.arange(5)).npu()].reshape(-1).long()
        return ForwardBatch(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=count,
            input_ids=torch.zeros(5 * count, device="npu", dtype=torch.int64),
            req_pool_indices=request, seq_lens=prefix.npu(),
            seq_lens_cpu=(prefix + 5), seq_lens_sum=int((prefix + 5).sum()),
            positions=positions, out_cache_loc=loc,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            spec_info=SimpleNamespace(draft_token_num=5))

    def test_noncausal_window_requests_1_to_8_and_graph(self):
        from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend, apply
        from sglang.srt.layers.attention import attention_registry

        from deepseek_v4_1_kernels.tests.references.draft import (
            oracle_attention,
            oracle_window,
        )

        runner = self.runner()
        apply()
        backend = attention_registry.ATTENTION_BACKENDS["dsv4"](runner)
        self.assertIsInstance(backend, DSV41DraftBackend)
        sinks = torch.randn(64, device="npu", dtype=torch.float32)
        layer = SimpleNamespace(layer_id=0)
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                fb = self.batch(runner, batch)
                backend.init_forward_metadata(fb)
                q = torch.randn(batch * 5, 64, 512, dtype=torch.bfloat16, device="npu")
                q[0].fill_(1)
                # A causal draft cannot read this future fifth row from row 0.
                runner.token_to_kv_pool.caches[0].view(-1, 512)[fb.out_cache_loc[4]].fill_(2)

                def execute():
                    # Replay refreshes fb within this subtest before each call.
                    backend.init_forward_metadata_in_graph(fb)  # noqa: B023
                    return backend.forward(q, q, q, layer, fb, attn_sink=sinks)  # noqa: B023

                def verify(result):
                    meta = backend.forward_metadata
                    with torch.device("cpu"):
                        window, visible = oracle_window(runner.token_to_kv_pool.caches[0].cpu(),
                            meta.table.cpu(), meta.cu.cpu(), meta.lengths.cpu(), 256)
                        expected = oracle_attention(q.cpu(), window, meta.cu.cpu(), visible, sinks.cpu())  # noqa: B023
                    torch.testing.assert_close(result.cpu().float(), expected.float(), rtol=0.02, atol=0.005)

                result = execute()
                verify(result)
                self.assertTrue((result[0].cpu().float() > 1.9).all())
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    execute()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    captured = execute()
                for generation in (1, 2):
                    fb = self.batch(runner, batch, generation)
                    backend.init_forward_metadata_out_graph(fb)
                    runner.token_to_kv_pool.caches[0].normal_(std=0.1)
                    q.normal_()
                    torch.npu.synchronize()
                    graph.replay()
                    torch.npu.synchronize()
                    verify(captured)

    def test_padded_replay_scatter_and_attention_graph(self):
        from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            build_replay_fb_view,
        )

        runner = self.runner()
        backend = DSV41DraftBackend(runner)
        capture_fb = self.batch(runner, 8)
        backend.init_forward_metadata(capture_fb)
        q = torch.randn(40, 64, 512, dtype=torch.bfloat16, device="npu") * 0.1
        kv = torch.randn(40, 512, dtype=torch.bfloat16, device="npu") * 0.1
        sinks = torch.randn(64, dtype=torch.float32, device="npu")
        layer = SimpleNamespace(layer_id=0)

        def execute():
            backend.init_forward_metadata_in_graph(capture_fb)
            backend.store_cache(layer_id=0, swa_k=kv, forward_batch=capture_fb)
            return backend.forward(q, kv, kv, layer, capture_fb, attn_sink=sinks)

        execute()
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            execute()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured = execute()
        meta = backend.forward_metadata
        addresses = [meta.cu.data_ptr(), meta.lengths.data_ptr(), meta.table.data_ptr(), meta.slots.data_ptr()]
        for generation, raw in enumerate((6, 1, 8), 1):
            with self.subTest(raw=raw):
                original = self.batch(runner, raw, generation)
                buffers = SimpleNamespace(
                    input_ids=torch.zeros(40, dtype=torch.int64, device="npu"),
                    positions=torch.zeros(40, dtype=torch.int64, device="npu"),
                    req_pool_indices=torch.cat((original.req_pool_indices, torch.zeros(8 - raw, dtype=torch.int32, device="npu"))),
                    seq_lens=torch.cat((original.seq_lens, torch.full((8 - raw,), 5, dtype=torch.int64, device="npu"))),
                    seq_lens_cpu=original.seq_lens_cpu, mamba_track_indices=None)
                view = build_replay_fb_view(original, buffers, 8, raw, 40, None, 5,
                                            ForwardMode.TARGET_VERIFY, False)
                backend.init_forward_metadata_out_graph(view)
                q.normal_(std=0.1)
                kv.normal_(std=0.1)
                cache = runner.token_to_kv_pool.caches[0]
                expected_cache = cache.clone()
                expected_cache.view(-1, 512)[original.out_cache_loc] = kv[:raw * 5]
                eager = execute().clone()
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(captured, eager, rtol=0, atol=0)
                torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
                self.assertTrue((captured[raw * 5:] == 0).all())
                self.assertTrue((meta.slots[raw * 5:] == -1).all())
                self.assertTrue((meta.lengths[raw:] == 0).all())
                self.assertEqual(addresses, [meta.cu.data_ptr(), meta.lengths.data_ptr(),
                                            meta.table.data_ptr(), meta.slots.data_ptr()])

    @unittest.skipUnless(os.environ.get("MOE_DSV41_TEST_DRAFT_CHECKPOINT") == "1", "loads all three real E128 CPU draft stages")
    def test_actual_three_stage_checkpoint_and_graph(self):
        import sys

        from moe_ascend_npu.patches import apply_patches
        from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend
        from safetensors import safe_open
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_loader.loader import DefaultModelLoader
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang.srt.runtime_context import get_parallel, publish
        from sglang.srt.server_args import ServerArgs

        root = Path(__file__).resolve().parents[2]
        native = Path(os.environ.get("NANOVLLM_LIBRARY_DIR", root / "Int8-gemm/build/repack_parallel2/lib"))
        sys.path.insert(0, str(native))
        import nanovllm_ext  # noqa: F401

        apply_patches()
        model_path = Path(os.environ.get("MOE_DSV41_MODEL", "/mnt/models/DeepSeek-V4.1-Flash-1017"))
        args = ServerArgs(model_path=str(model_path), device="npu", dtype="bfloat16", language_model_only=False,
                          disable_shared_experts_fusion=True)
        args.enable_moe_offload, args.moe_offload_quant_type = True, "mxfp4"
        publish(args, role="scheduler")
        config = ModelConfig(str(model_path), is_draft_model=True, speculative_algorithm="DSPARK",
                             dtype="bfloat16", language_model_only=False, context_length=1024).hf_config
        config.max_position_embeddings = 512
        self.assertEqual(config.compress_ratios, [0, 0, 0])
        self.assertEqual((config.n_routed_experts, config.num_experts_per_tok), (128, 3))
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        quant = Fp8Config(True, "dynamic", weight_block_size=[32, 32], scale_fmt="ue8m0", is_fp4_experts=True)
        quant._moe_dsv41_bf16_dense = True
        quant._moe_dsv41_is_draft = True
        with get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0,
                moe_tp_size=1, moe_tp_rank=0, moe_ep_size=1, moe_ep_rank=0,
                tp_group=None, attn_tp_group=None):
            with torch.device("npu:0"), set_default_torch_dtype(torch.bfloat16):
                model = DeepseekV4ForCausalLMDSpark(config, quant)
            self.assertEqual((model.num_stages, model.gamma, model.sample_from_anchor), (3, 5, True))
            self.assertFalse(model.uses_own_vocab_modules)
            self.assertIsNone(model.embed_tokens)
            index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
            keys = [key for key in index if key.startswith("mtp.")]

            def weights():
                for shard in sorted({index[key] for key in keys}):
                    with safe_open(model_path / shard, framework="pt", device="cpu") as source:
                        for key in source.keys():  # noqa: SIM118 -- safe_open is not an iterable mapping
                            if key.startswith("mtp."):
                                yield key, source.get_tensor(key)

            from moe_ascend_npu.patches.dsv41_checkpoint import ExpertCheckpoint
            from moe_ascend_npu.patches.mxfp4_offload import stream_experts_enabled
            model.load_weights(ExpertCheckpoint(model_path, draft=True) if stream_experts_enabled() else weights())
            DefaultModelLoader.postprocess_weights(model, torch.device("npu:0"))
            from moe_ascend_npu.patches.dsv41_w8a16 import enabled_for

            for stage in model.stages:
                self.assertEqual(stage.mlp.experts.quant_method.e, 128)
                dense_dtype = torch.int8 if enabled_for(quant) else torch.bfloat16
                shared_dtype = torch.int8 if enabled_for(quant, "mlp.shared_experts") else torch.bfloat16
                self.assertEqual(stage.self_attn.wq_a.weight.dtype, dense_dtype)
                self.assertEqual(stage.self_attn.wo_a.weight.dtype, dense_dtype)
                self.assertTrue(all(p.dtype == shared_dtype for p in stage.mlp.shared_experts.parameters()))
            runner = self.runner()
            backend = DSV41DraftBackend(runner)
            main = torch.randn(3, 3 * 5120, dtype=torch.bfloat16, device="npu")
            inject_positions = torch.tensor([127, 128, 129], dtype=torch.int64, device="npu")
            inject_slots = torch.tensor([127, -1, 129], dtype=torch.int64, device="npu")
            addresses = [value.data_ptr() for value in runner.token_to_kv_pool.caches]
            untouched = [value.view(-1, 512)[128].clone() for value in runner.token_to_kv_pool.caches]

            def inject():
                model.write_target_hidden_kv(main_hidden=main, swa_loc=inject_slots,
                    positions=inject_positions, pool=runner.token_to_kv_pool)

            inject()
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                inject()
            stream.synchronize()
            inject_graph = torch.npu.NPUGraph()
            with torch.npu.graph(inject_graph, stream=stream):
                inject()
            for _ in range(2):
                main.mul_(0.5)
                inject_positions.add_(1)
                torch.npu.synchronize()
                inject_graph.replay()
                torch.npu.synchronize()
                recorded = [value.clone() for value in runner.token_to_kv_pool.caches]
                inject()
                for actual, expected, skipped in zip(runner.token_to_kv_pool.caches, recorded, untouched):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(actual.view(-1, 512)[128], skipped, rtol=0, atol=0)
            self.assertEqual(addresses, [value.data_ptr() for value in runner.token_to_kv_pool.caches])
            fb = self.batch(runner, 1)
            backend.init_forward_metadata(fb)
            residual = torch.randn(5, 4, 5120, dtype=torch.bfloat16, device="npu")

            def execute():
                with forward_context(ForwardContext(backend)):
                    return model(fb.input_ids, fb.positions, fb, input_embeds=residual).hidden_states

            eager = execute()
            self.assertEqual(eager.shape, (5, 5120))
            self.assertTrue(torch.isfinite(eager).all())
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                execute()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                out = execute()
            for generation in (1, 2):
                residual.mul_(0.5)
                fb.positions.add_(1)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                expected = execute()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
            # Capture dummy requests can contain arbitrary/NaN hidden values.
            # No routed CPU expert may consume their nonfinite coefficients,
            # even when upstream publishes a non-padded geometry count.
            fb.req_pool_indices.zero_()
            fb.out_cache_loc.zero_()
            residual.fill_(float("nan"))
            backend.init_forward_metadata(fb)
            self.assertEqual(int(backend.forward_metadata.routed_rows.cpu()[0]), 0)
            execute()
            torch.npu.synchronize()
            dummy_graph = torch.npu.NPUGraph()
            with torch.npu.graph(dummy_graph, stream=stream):
                _dummy = execute()  # Keep captured output storage alive.
            dummy_graph.replay()
            torch.npu.synchronize()


if __name__ == "__main__":
    unittest.main()

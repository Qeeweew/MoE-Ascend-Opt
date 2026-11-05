"""CED local qualification, plus an explicit existing-server HTTP mode.

CPU: python -m unittest discover -s moe_ascend_npu/tests -p test_dsv41_prefill.py
NPU: additionally set MOE_DSV41_TEST_NPU=1, MOE_DSV41_910B=1 and map one card.
AscendFlow operators use JIT; native components must be built before device tests.
HTTP: --server-url http://127.0.0.1:31087 --report <result.json>
Use --server-policy baseline to check a server with CED disabled.
"""

import copy
import json
import os
import unittest
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from moe_ascend_npu.patches.dsv41_prefill import (
    WindowCoverage,
    ced_tail_window,
    validate_ced_config,
)

MODEL = Path(os.environ.get("MOE_DSV41_MODEL", "/mnt/models/DeepSeek-V4.1-Flash-1017"))


class Contracts(unittest.TestCase):
    def test_local_only_late_rows_on_nonzero_dp_rank(self):
        from moe_ascend_npu.patches.dsv41_prefill_parallel import late_layer_dp_counts

        parallel = SimpleNamespace(attn_dp_size=4, attn_tp_size=2, attn_dp_rank=3)
        for real_rows in (0, 257):
            with self.subTest(real_rows=real_rows):
                fb = SimpleNamespace(
                    global_num_tokens_padded_cpu=[257],
                    global_num_tokens_cpu=[257],
                    global_num_tokens_gpu=torch.tensor([257]),
                    global_num_token_non_padded_cpu=real_rows,
                    global_num_token_non_padded=torch.tensor(real_rows),
                )
                with (
                    patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                    patch("torch.npu.is_current_stream_capturing", return_value=False),
                ):
                    self.assertEqual(late_layer_dp_counts(fb, 140), [140])
                _, counts, real, scalar = fb._dsv41_ced_dp_inputs
                self.assertEqual(counts.tolist(), [140])
                self.assertEqual(real, min(real_rows, 140))
                self.assertEqual(scalar.item(), real)
                self.assertFalse(fb._dsv41_ced_skip_all)

    def test_explicit_feature_and_combination_gates(self):
        from moe_ascend_npu.patches.dsv41_prefill import validate_options
        from sglang.srt.model_executor.cuda_graph_config import Backend

        options = SimpleNamespace(
            enable_decoder_swa_bounded_replay=False, enable_encoder_swa_bounded_replay=False,
            cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(backend=Backend.DISABLED)),
            enable_prefill_cp=False, disaggregation_mode="null", enable_mixed_chunk=False,
            enable_lora=False, enable_session_radix_cache=False,
            enable_unified_cache_external_linker=False, enable_unified_memory=False, page_size=128,
            chunked_prefill_size=8192)
        validate_options(options)
        options.enable_decoder_swa_bounded_replay = True
        validate_options(options)
        options.enable_encoder_swa_bounded_replay = True
        validate_options(options)
        options.enable_encoder_swa_bounded_replay = False
        for name, value in (("tp_size", 2),
                            ("enable_lora", True), ("page_size", 64), ("enable_session_radix_cache", True)):
            invalid = copy.copy(options)
            setattr(invalid, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_options(invalid)

        parallel = copy.copy(options)
        parallel.tp_size = parallel.attn_dp_size = 8
        parallel.moe_a2a_backend = "none"
        with patch.dict(os.environ, MOE_DSV41_NPU_EXPERTS="1"):
            for ep in (1, 2, 4, 8):
                parallel.ep_size = ep
                validate_options(parallel)
            parallel.attn_dp_size, parallel.ep_size = 4, 8
            validate_options(parallel)
            parallel.enable_encoder_swa_bounded_replay = True
            validate_options(parallel)
            parallel.attn_dp_size = 8
            validate_options(parallel)
            parallel.attn_dp_size = 4
            for name, value in (("attn_dp_size", 2), ("ep_size", 4),
                                ("moe_a2a_backend", "deepep")):
                invalid = copy.copy(parallel)
                setattr(invalid, name, value)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    validate_options(invalid)
        with patch.dict(os.environ, MOE_DSV41_NPU_EXPERTS="0"), self.assertRaises(ValueError):
            validate_options(parallel)

    def test_cut_comes_from_checkpoint_ownership(self):
        config = SimpleNamespace(**json.loads((MODEL / "config.json").read_text())["text_config"])
        config.hc_pre_from_prev_sublayer = True
        self.assertEqual(validate_ced_config(config), 21)
        self.assertEqual(ced_tail_window(config), 140)
        for name, value in (("engram_layer_ids", [21]), ("dspark_target_layer_ids", [20, 38, 39]),
                            ("sliding_window", 64), ("hc_pre_from_prev_sublayer", False)):
            invalid = copy.copy(config)
            setattr(invalid, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_ced_config(invalid)
        config.kv_source_layer_ids = [2, 8, 14, 20, 24]
        self.assertEqual(validate_ced_config(config), 25)

    def test_physical_coverage_and_internal_splits(self):
        coverage = WindowCoverage(2048)
        full, swa = torch.arange(128, 640), torch.arange(768, 1280)
        # A 512-token CED extend only computed [384,512). FULL pages alone
        # cannot make the internal 128/256/384 boundaries reusable.
        coverage.publish(full[-128:], swa[-128:])
        self.assertEqual(coverage.reusable_prefix(full, swa), 512)
        self.assertEqual(coverage.reusable_prefix(full[:384], swa[:384]), 0)
        coverage.publish(full[:128], swa[:128])
        self.assertEqual(coverage.reusable_prefix(full[:384], swa[:384]), 128)
        swapped = swa.clone()
        swapped[-1] += 128
        self.assertEqual(coverage.reusable_prefix(full, swapped), 128)
        coverage.invalidate(full[:128])
        self.assertEqual(coverage.reusable_prefix(full[:384], swa[:384]), 0)
        self.assertEqual(coverage.swa.numel(), 2048)
        # 513 queries retain 140 late rows: page boundary 512 needs row384,
        # which is computed but lies just before the final 128 query rows.
        full, swa = torch.arange(128, 641), torch.arange(768, 1281)
        coverage = WindowCoverage(2048)
        coverage.publish(full[-140:], swa[-140:])
        self.assertEqual(coverage.reusable_prefix(full, swa), 512)

    def test_late_swa_dependency_halo_preserves_the_final_window(self):
        # A legal causal SWA can select the first position in its window.
        # This recurrence exposes the full dependency radius without relying
        # on any implementation of the NPU attention operator.
        window, layers = 128, 19
        halo = window + layers * (window - 1)
        initial = torch.arange(4096, dtype=torch.float64)[:, None] / 4096

        def layer(x):
            oldest = torch.cat((x[:1].expand(window - 1, -1), x[:1 - window]))
            return x + oldest * 0.5

        full, bounded, too_short = initial, initial[-halo:], initial[-window:]
        for _ in range(layers):
            full, bounded, too_short = (layer(x) for x in (full, bounded, too_short))
            torch.testing.assert_close(full[-window:], bounded[-window:], atol=0, rtol=0)
        self.assertGreater(float((full[-window:] - too_short).abs().max()), 1)


@unittest.skipUnless(os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires prebuilt kernels and one mapped 910B")
class CEDNPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
        from moe_ascend_npu.patches.dsv41_cache import apply as cache_apply
        from moe_ascend_npu.patches.dsv41_prefill import apply as prefill_apply
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        torch.set_num_threads(1)
        torch.npu.set_device(0)
        cache_apply()
        prefill_apply()
        cls.args = ServerArgs(
            model_path=str(MODEL), device="npu", dtype="bfloat16", kv_cache_dtype="bfloat16",
            page_size=128, context_length=1048576, max_running_requests=8,
            chunked_prefill_size=8192, language_model_only=True,
            enable_decoder_swa_bounded_replay=True,
        )
        publish(cls.args, role="scheduler")
        cls.config = ModelConfig.from_server_args(cls.args).hf_config
        cls.config.max_position_embeddings = 1024
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
            DSV4NPUTokenToKVPool,
        )
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
            DSV4NPUReqToTokenPool,
        )

        cls.pool = DSV4NPUTokenToKVPool(
            max_num_reqs=8, num_req_slots=10, swa_size=8192, full_size=8192,
            c4_size=2048, c128_size=64, c4_state_pool_size=0, c128_state_pool_size=0,
            page_size=128, swa_page_size=128, dtype=torch.bfloat16,
            c4_state_dtype=torch.float32, c128_state_dtype=torch.float32,
            qk_nope_head_dim=448, qk_rope_head_dim=64, indexer_head_dim=128,
            layer_num=40, device="npu:0", enable_memory_saver=False,
            compression_ratios=cls.config.compress_ratios, kv_source_layers=cls.config.kv_source_layer_ids,
        )
        cls.pool.register_mapping(torch.arange(8320, dtype=torch.int64, device="npu"))
        cls.requests = DSV4NPUReqToTokenPool(8, 1048576, "npu:0", False)
        for req in range(1, 9):
            # Metadata at high absolute positions needs no huge physical KV.
            cls.requests.req_to_token[req] = ((torch.arange(1048576, device="npu") + (req - 1) * 1024) % 8192 + 128)
        cls.backend = DSV41AttentionBackend(SimpleNamespace(
            model_config=SimpleNamespace(hf_config=cls.config, context_len=1048576),
            server_args=SimpleNamespace(tp_size=8, attn_dp_size=8, max_running_requests=8, chunked_prefill_size=8192, speculative_dspark_block_size=5),
            token_to_kv_pool=cls.pool, req_to_token_pool=cls.requests, device="npu:0"))

    @classmethod
    def tearDownClass(cls):
        torch.npu.synchronize()
        cls.backend.runtime.close()

    def test_tp_prefill_padding_has_private_state(self):
        from sglang.srt.layers.dp_attention import DpPaddingMode

        from deepseek_v4_1_kernels.ops import CompressorState, ProjectedCompressor

        backend = self.backend
        for tp, counts in ((2, [13]), (4, [13]), (4, [129]), (4, [127, 130])):
            for request in range(1, 9):
                backend.clear_request_state(request)
            fb = self.batch(counts)
            real = sum(counts)
            rows = (real + tp - 1) // tp * tp
            pad = rows - real
            fb.input_ids = torch.nn.functional.pad(fb.input_ids, (0, pad))
            fb.positions = torch.nn.functional.pad(fb.positions, (0, pad))
            fb.out_cache_loc = torch.nn.functional.pad(fb.out_cache_loc, (0, pad))
            fb.extend_num_tokens = rows
            fb.dp_padding_mode = DpPaddingMode.SUM_LEN
            backend.init_forward_metadata(fb)
            meta, tail = backend.forward_metadata, backend.tail_forward_metadata
            self.assertEqual(meta.batch, len(counts) + 1)
            self.assertEqual(meta.cu[-1].item(), rows)
            self.assertEqual(meta.lengths[-1].item(), 0)
            self.assertEqual(meta.accepted[-1].item(), 0)
            self.assertEqual(meta.starts[-1].item(), 0)
            self.assertTrue(bool((meta.full_slots[real:] == -1).all()))
            self.assertTrue(bool((meta.swa_slots[real:] == -1).all()))
            self.assertEqual(tail.accepted[-1].item(), 0)
            self.assertEqual(tail.starts[-1].item(), 0)
            state = CompressorState.allocate(
                backend.pool.num_req_slots + backend.batch_capacity + 1
            )
            source = ProjectedCompressor(2, torch.ones(512, device="npu"), state)
            prepared = source.prepare(
                torch.randn(rows, 512, device="npu"),
                torch.randn(rows, 512, device="npu"),
                meta.cu,
                meta.requests,
            )
            positions, _, status = source.commit(prepared, meta.accepted)
            self.assertTrue(bool((status == 0).all()))
            self.assertTrue(bool((positions[real:] == -1).all()))
            self.assertEqual(state.committed_lengths[meta.requests[-1]].item(), 0)
            self.assertTrue(bool((state.pending[meta.requests[-1]] == 0).all()))
            torch.testing.assert_close(
                state.committed_lengths[meta.requests[:-1].long()].cpu(),
                torch.tensor(counts, dtype=torch.int64),
            )


    def batch(self, counts, prefixes=None):
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )

        prefixes = [0] * len(counts) if prefixes is None else prefixes
        lengths = [p + n for p, n in zip(prefixes, counts)]
        positions = torch.cat([torch.arange(p, p + n, dtype=torch.int64) for p, n in zip(prefixes, counts)])
        slots = torch.cat([self.requests.req_to_token[i + 1, p:p + n]
                           for i, (p, n) in enumerate(zip(prefixes, counts))])
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND, batch_size=len(counts),
            input_ids=torch.arange(sum(counts), dtype=torch.int64, device="npu") + 3,
            positions=positions.npu(), req_pool_indices=torch.arange(1, len(counts) + 1, device="npu"),
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="npu"),
            seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32), seq_lens_sum=sum(lengths),
            out_cache_loc=slots, extend_seq_lens_cpu=list(counts),
        )

    def test_metadata_state_and_failure_restore(self):
        from moe_ascend_npu.patches.dsv41_projection import cached_rope, prime_rope
        from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcPending, HcState

        backend = self.backend
        angles = torch.arange(16384, device="npu")[:, None] * torch.linspace(
            0.001, 0.03, 32, device="npu"
        )[None, :]
        frequencies = torch.complex(angles.cos(), angles.sin())
        for counts in ([1], [6], [127], [128], [129], [257], [8192], [129, 6, 0, 257]):
            fb = self.batch(counts, [128] * len(counts))
            prime_rope((SimpleNamespace(freqs_cis=frequencies),), fb, fb.positions)
            full_rope = fb._dsv41_rope_memo
            fb.num_token_non_padded = torch.tensor(sum(counts), device="npu")
            fb.global_num_token_non_padded = fb.num_token_non_padded
            backend.init_forward_metadata(fb)
            full, tail = backend.forward_metadata, backend.tail_forward_metadata
            expected, floors, cu = [], [], [0]
            start = 0
            for n in counts:
                window = backend.ced_window
                expected.extend(range(start + max(0, n - window), start + n))
                floors.extend([0] * n if n <= window else range(1, window + 1))
                cu.append(cu[-1] + min(n, window))
                start += n
            torch.testing.assert_close(tail.late_layer_tail.token_indices.cpu(), torch.tensor(expected))
            torch.testing.assert_close(tail.cu[:len(cu)].cpu(), torch.tensor(cu, dtype=torch.int32))
            torch.testing.assert_close(tail.window[:len(expected), 0].cpu(), torch.tensor(floors, dtype=torch.int32))
            self.assertLessEqual(tail.rows, backend.ced_window * len(counts))
            self.assertEqual(backend._ced_pending[0].numel(), len(expected))
            torch.testing.assert_close(tail.lengths.cpu(), full.lengths.cpu())
            torch.testing.assert_close(tail.cmp_lengths[1].cpu(), full.cmp_lengths[1].cpu())
            original_fields = {name: getattr(fb, name) for name in ("input_ids", "positions", "out_cache_loc", "extend_seq_lens_cpu")}
            rows = sum(counts)
            residual = torch.randn(rows, 4, 16, device="npu", dtype=torch.bfloat16)
            pre = torch.randn(rows, 4, device="npu")
            normed = torch.randn(rows, 16, device="npu", dtype=torch.bfloat16)
            stats = (pre, pre + 1, pre + 2)
            state = HcState(residual, pre, HcNormed(normed), stats)
            selected = state.take_rows(tail.late_layer_tail.rows)
            for actual, source in ((selected.residual, residual), (selected.pre, pre),
                                   (selected.input.rows, normed), *zip(selected.stats, stats)):
                torch.testing.assert_close(actual.cpu(), source.cpu()[expected], atol=0, rtol=0)
            pending = HcState(HcPending(normed, residual, pre, pre + 1), pre)
            selected_pending = pending.take_rows(tail.late_layer_tail.rows)
            for actual, source in zip(selected_pending.streams, pending.streams):
                torch.testing.assert_close(actual.cpu(), source.cpu()[expected], atol=0, rtol=0)
            full.indices[1][:rows, 0, 0] = torch.arange(rows, device="npu")
            full.candidates.copy_(torch.arange(rows, device="npu", dtype=torch.int32)[:, None].expand(-1, 2048))
            saved = backend.enter_late_layer_tail(fb)
            self.assertIs(fb.num_token_non_padded, tail.fb_scalars["num_token_non_padded"])
            selected_rope = cached_rope(frequencies, fb.positions, fb)
            self.assertIs(selected_rope, fb._dsv41_rope_memo[id(frequencies)][1])
            for name in ("cos", "sin", "valid"):
                torch.testing.assert_close(
                    getattr(selected_rope, name).cpu(),
                    getattr(full_rope[id(frequencies)][1], name).cpu()[expected],
                    rtol=0, atol=0,
                )
            # A different position tensor must not reuse the narrowed memo.
            changed_positions = fb.positions + 1
            changed_rope = cached_rope(frequencies, changed_positions, fb)
            torch.testing.assert_close(
                changed_rope.cos.cpu(), frequencies.cpu()[changed_positions.cpu()].real,
                rtol=0, atol=0,
            )
            torch.testing.assert_close(tail.indices[1][:len(expected), 0, 0].cpu(), torch.tensor(expected, dtype=torch.int32))
            torch.testing.assert_close(tail.candidates[:, 0].cpu(), torch.tensor(expected, dtype=torch.int32))
            torch.testing.assert_close(fb.positions.cpu(), original_fields["positions"].cpu()[expected])
            backend.exit_late_layer_tail(saved, fb)
            self.assertIs(fb._dsv41_rope_memo, full_rope)
            for name, value in original_fields.items():
                self.assertIs(getattr(fb, name), value)
            self.assertIs(backend.forward_metadata, full)
            self.assertIsNone(backend._tail_saved)
            self.assertLessEqual(sum(k[2] is False for k in backend.buckets), 1)
            self.assertLessEqual(sum(k[2] == "tail" for k in backend.buckets), 1)

        # Failed partially written requests remain unusable until slot release.
        backend.enter_late_layer_tail(fb)
        backend.invalidate_ced_requests()
        backend.restore_late_layer_tail(fb)
        with self.assertRaisesRegex(RuntimeError, "invalid after a failed CED"):
            backend.init_forward_metadata(fb)
        for req in range(1, fb.batch_size + 1):
            backend.clear_request_state(req)
        backend.init_forward_metadata(fb)

        # Keep original absolute positions, independently of physical page IDs.
        for prefix in (0, 32768, 131072, 1048448):
            fb = self.batch([6], [prefix])
            backend.init_forward_metadata(fb)
            tail = backend.tail_forward_metadata
            torch.testing.assert_close(tail.late_layer_tail.positions.cpu(), torch.arange(prefix, prefix + 6))
            self.assertEqual(int(tail.lengths[0].cpu()), prefix + 6)

    def test_forward_exception_invalidates_and_restores(self):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        backend = self.backend
        fb = self.batch([129])
        backend.init_forward_metadata(fb)

        full = backend.forward_metadata
        original = fb.positions

        def fail_after_write(ids, batch, embeds):
            backend.enter_late_layer_tail(batch)
            backend.store_cache(layer_id=21, swa_k=torch.ones(backend.forward_metadata.rows, 512, device="npu", dtype=torch.bfloat16), forward_batch=batch)
            raise RuntimeError("injected failure after a partial tail store")

        model = SimpleNamespace(
            config=self.config, model=SimpleNamespace(_check_late_layer_tail_readers=lambda batch: None),
            prepare_language_model_inputs=fail_after_write, capture_aux_hidden_states=False)
        with forward_context(ForwardContext(attn_backend=backend)), self.assertRaisesRegex(RuntimeError, "injected failure"):
            DeepseekV4ForCausalLM.forward(model, fb.input_ids, fb.positions, fb)
        self.assertIs(backend.forward_metadata, full)
        self.assertIs(fb.positions, original)
        self.assertIsNone(backend._ced_pending)
        with self.assertRaisesRegex(RuntimeError, "invalid after a failed CED"):
            backend.init_forward_metadata(fb)
        self.pool.clear_request_scoped_state(1)
        backend.init_forward_metadata(fb)

    def test_prompt_readers_and_draft_alignment(self):
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4Model
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        requested = SimpleNamespace(forward_mode=ForwardMode.EXTEND, return_hidden_states_mode=CaptureHiddenMode.FULL)
        runner = SimpleNamespace(is_draft_worker=False, model_config=SimpleNamespace(hf_config=self.config))
        with self.assertRaisesRegex(ValueError, "all prompt tokens"):
            ForwardBatch.init_new(requested, runner, capture_hidden_mode=CaptureHiddenMode.FULL,
                                  return_hidden_states_before_norm=False)
        fb = self.batch([129])
        fb.return_logprob = True
        fb.extend_logprob_start_lens_cpu = [0]
        model = SimpleNamespace(dspark_layers_to_capture=[37, 38, 39])
        with self.assertRaisesRegex(ValueError, "logprobs of prompt tokens"):
            DeepseekV4Model._check_late_layer_tail_readers(model, fb)
        with self.assertRaisesRegex(ValueError, "aligned hidden"):
            DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(
                SimpleNamespace(config=self.config), main_hidden=torch.zeros(128, 3),
                swa_loc=torch.zeros(129, dtype=torch.int64), positions=torch.zeros(129, dtype=torch.int64), pool=None)

    def test_swa_floor_and_late_qli_sources(self):
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
        from sglang.srt.runtime_context import get_parallel

        from deepseek_v4_1_kernels.tests.references.attention import attention_oracle
        from deepseek_v4_1_kernels.tests.references.position_quant import (
            q_reference,
            rope_reference,
        )
        from deepseek_v4_1_kernels.tests.references.qli import compare, oracle

        torch.manual_seed(749)
        backend = self.backend
        fb = self.batch([129, 6], [128, 256])
        backend.init_forward_metadata(fb)
        full, tail = backend.forward_metadata, backend.tail_forward_metadata
        # Source 20 has published candidate blocks/topk over the *full* query.
        full.candidates.fill_(-1)
        full.candidates[:, :64].copy_(torch.arange(64, dtype=torch.int32, device="npu").expand(full.rows, -1))
        full.indices[1].fill_(-1)
        full.indices[1][:full.rows, 0, :128].copy_(torch.arange(128, dtype=torch.int32, device="npu").expand(full.rows, -1))
        source = self.pool.index_pools[1]
        local = self.pool.layer_mapping[20].compress_layer_id
        source.index_k_buffer[local].random_(-100, 100)
        source.index_scale_buffer[local].uniform_(.001, .1)
        compressed = self.pool.get_key_buffer(20)
        compressed.normal_(0, .1)
        source_before = [v.clone() for v in (source.index_k_buffer[local], source.index_scale_buffer[local], compressed)]
        saved = backend.enter_late_layer_tail(fb)
        count = tail.rows
        q = torch.randn(count, 64, 512, device="npu", dtype=torch.bfloat16)
        sinks = torch.randn(64, device="npu")
        cache = self.pool.get_swa_buffer(21)
        cache.normal_(0, .2)
        with torch.inference_mode():
            result = backend.forward(q, None, None, SimpleNamespace(layer_id=21), fb,
                                     compress_ratio=1, attn_sink=sinks)
        selected = [0, 1, 126, 127, 128, count - 1]
        expected = attention_oracle("c1", [q.cpu(), cache.cpu(), compressed.cpu(),
            tail.indices[1][:count].cpu(), tail.table[:2].cpu(), tail.compressed_table[:2].cpu(),
            tail.cu[:3].cpu(), tail.lengths[:2].cpu(), tail.cmp_lengths[1][:2].cpu(),
            tail.residual[1][:2].cpu(), tail.window[:count].cpu(), sinks.cpu()], token_indices=selected)
        torch.testing.assert_close(result.cpu()[selected], expected, atol=.008, rtol=.02)
        self.assertEqual(int(tail.window[0, 0].cpu()), 0)
        self.assertEqual(int(tail.window[128, 0].cpu()), 0)

        angle = torch.arange(1024).float()[:, None] * torch.linspace(.001, .03, 32)[None, :]
        cos, sin = angle.cos(), angle.sin()
        x = torch.randn(count, 5120, dtype=torch.bfloat16, device="npu")
        low = torch.randn(count, 1280, dtype=torch.bfloat16, device="npu")
        for number in (24, 28, 32, 36):
            with get_parallel().override(tp_size=1, tp_rank=0, tp_group=None,
                                        attn_tp_size=1, attn_tp_rank=0, attn_tp_group=None), torch.device("npu"):
                index = DeepseekV41Indexer(self.config, number, 512, None, f"test.{number}")
            with torch.no_grad():
                for param in index.parameters():
                    param.normal_(0, .01)
            layer = SimpleNamespace(layer_id=number, compress_ratio=1, compressor=None, indexer=index,
                                    freqs_cis=torch.complex(cos, sin).npu())
            with torch.inference_mode():
                raw_query = index.wq_b(low)[0].view(-1, 32, 128).cpu()
                weights = (index.weights_proj(x)[0].float() * index.head_weight_scale).half().cpu()
                backend.forward_low_ratio_sources(layer=layer, x=x, q_lora=low, positions=fb.positions, forward_batch=fb)
            rotated = rope_reference(raw_query, cos[fb.positions.cpu()], sin[fb.positions.cpu()])
            codes, scales = q_reference(rotated)
            plan = tail.plans[number]
            scores, valid, _ = oracle(codes, source.index_k_buffer[local].cpu().view(-1, 128, 128),
                weights, scales, source.index_scale_buffer[local].cpu().view(-1, 128),
                plan.pages.cpu(), tail.cu[:3].cpu().tolist(), tail.lengths[:2].cpu().tolist(), [0, 0], 1,
                mode="consumer", candidates=tail.candidates.cpu(), row_indices=selected)
            compare(plan.indices[selected], scores, valid)
            del index, layer
        for actual, before in zip((source.index_k_buffer[local], source.index_scale_buffer[local], compressed), source_before):
            torch.testing.assert_close(actual, before, atol=0, rtol=0)
        backend.exit_late_layer_tail(saved, fb)

    def test_prefill_fusions_keep_full_hidden_return_gate(self):
        from moe_ascend_npu.patches.dsv41_mhc import prefill_fusions_enabled
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        backend = SimpleNamespace(
            invalidate_ced_requests=lambda: None,
            restore_late_layer_tail=lambda fb: None,
        )
        for aux, mode, layers, expected in (
            (True, CaptureHiddenMode.FULL, [37, 38, 39], True),
            (False, CaptureHiddenMode.NULL, None, True),
            (False, CaptureHiddenMode.FULL, None, False),
            (True, CaptureHiddenMode.FULL, None, False),
        ):
            def prepare(ids, batch, embeds, expected=expected):
                self.assertEqual(prefill_fusions_enabled(), expected)
                raise RuntimeError("reuse gate probe")

            model = SimpleNamespace(
                config=self.config, capture_aux_hidden_states=aux,
                model=SimpleNamespace(dspark_layers_to_capture=layers,
                    _check_late_layer_tail_readers=lambda fb: None),
                prepare_language_model_inputs=prepare,
            )
            fb = self.batch([33])
            fb.capture_hidden_mode = mode
            with self.subTest(aux=aux, mode=mode, layers=layers), \
                 forward_context(ForwardContext(attn_backend=backend)), \
                 self.assertRaisesRegex(RuntimeError, "reuse gate probe"):
                DeepseekV4ForCausalLM.forward(model, fb.input_ids, fb.positions, fb)
            self.assertFalse(prefill_fusions_enabled())

    def test_real_layer_loop_and_vision_routing_rows(self):
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4Model, _scatter_tail_rows
        from sglang.srt.models.deepseek_v4_mhc import HcState
        from sglang.srt.runtime_context import get_parallel

        count = self.backend.ced_window + 129
        fb = self.batch([count, 6])
        # Already prepared multimodal routing IDs: selection must neither hash
        # them again nor discard an image marker in the second request's tail.
        fb.input_ids[-2] = self.config.image_token_id
        self.backend.init_forward_metadata(fb)
        rows = self.backend.tail_forward_metadata.late_layer_tail
        expected_rows = list(range(129, count)) + list(range(count, count + 6))
        ids = fb.input_ids.clone()
        residual = torch.arange(count + 6, device="npu", dtype=torch.bfloat16)[:, None, None].expand(-1, 4, 16).contiguous()
        seen = []

        def layer(number):
            def run(*, state, positions, input_ids, forward_batch, input_ids_global):
                expected = expected_rows if model.late_layer_start is not None and number >= 21 else list(range(count + 6))
                torch.testing.assert_close(input_ids.cpu(), ids.cpu()[expected], atol=0, rtol=0)
                self.assertEqual(state.residual.shape[0], len(expected))
                self.assertEqual(positions.numel(), len(expected))
                self.assertEqual(self.backend.forward_metadata.rows, len(expected))
                seen.append(number)
                return HcState(state.residual, state.pre)
            return SimpleNamespace(engram=None, forward_hc_pre_from_prev=run, hc_cfg=None)

        model = SimpleNamespace(
            pp_group=SimpleNamespace(world_size=1), engram_hasher=None, late_layer_start=21,
            start_layer=0, end_layer=40, dspark_layers_to_capture=[37, 38, 39],
            layers=[layer(i) for i in range(40)],
        )
        model._check_late_layer_tail_readers = lambda batch: DeepseekV4Model._check_late_layer_tail_readers(model, batch)
        for policy in ("full", "ced", "full"):
            aux = []
            seen.clear()
            with self.subTest(policy=policy), \
                 patch.object(model, "late_layer_start", 21 if policy == "ced" else None), \
                 forward_context(ForwardContext(attn_backend=self.backend)), get_parallel().override(
                    tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0, attn_dp_size=1,
                    tp_group=None, attn_tp_group=None):
                result, _, tail = DeepseekV4Model._forward_layers_hc_pre_from_prev(
                    model, fb.positions, residual, fb, ids, ids, True, aux)
            self.assertEqual(seen, list(range(40)))
            self.assertEqual(model.late_layer_start, 21)
            selected = expected_rows if policy == "ced" else list(range(count + 6))
            torch.testing.assert_close(result.cpu(), residual.cpu()[selected], atol=0, rtol=0)
            for hidden in aux:
                torch.testing.assert_close(hidden.cpu(), residual.cpu()[selected].mean(1), atol=0, rtol=0)
            if policy == "ced":
                self.assertIs(tail, rows)
                scattered = _scatter_tail_rows(tail, result, count + 6).cpu()
                torch.testing.assert_close(scattered[expected_rows], result.cpu(), atol=0, rtol=0)
                self.assertEqual(torch.count_nonzero(scattered[:129]), 0)
            else:
                self.assertIsNone(tail)
            self.assertIsNone(self.backend._tail_saved)

    def test_radix_split_rechecks_physical_window(self):
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
            DSV4NPUTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        allocator = DSV4NPUTokenToKVPoolAllocator(
            size=8192, size_swa=8192, page_size=128, dtype=torch.bfloat16,
            device="npu:0", kvcache=self.pool, need_sort=False)
        try:
            cache = UnifiedRadixCache(CacheInitParams(
                disable=False, req_to_token_pool=self.requests,
                token_to_kv_pool_allocator=allocator, page_size=128,
                sliding_window_size=128, tree_components=(ComponentType.FULL, ComponentType.SWA)))
            self.assertFalse(cache.supports_fast_match_prefix())
            zero = torch.zeros(1, dtype=torch.int64, device="npu")
            length = zero + 512
            full = allocator.alloc_extend(zero, zero.cpu(), length, length.cpu(), zero - 1, 512)
            swa = self.pool.translate_loc_from_full_to_swa(full)
            coverage = self.pool._dsv41_ced_coverage
            coverage.publish(full[-128:], swa[-128:])
            key = RadixKey(list(range(512)))
            cache.insert(InsertParams(key=key, value=full))
            match = cache.match_prefix(MatchPrefixParams(key=key))
            self.assertEqual(match.device_prefix_len, 512)
            torch.testing.assert_close(cache.path_device_indices(match.last_device_node), full)
            self.assertEqual(cache.match_prefix(MatchPrefixParams(key=key[:256])).device_prefix_len, 0)
            coverage.publish(full[:128], swa[:128])
            match = cache.match_prefix(MatchPrefixParams(key=key[:384]))
            self.assertEqual(match.device_prefix_len, 128)
            torch.testing.assert_close(cache.path_device_indices(match.last_device_node), full[:128])
            self.assertGreater(cache.ced_rejected_prefix_tokens, 0)
            cache.evict(EvictParams(num_tokens=512, swa_num_tokens=512))
            self.assertEqual(allocator.full_available_size(), 8192)
            self.assertTrue(bool((coverage.swa[full.cpu()] == -1).all()))
        finally:
            self.pool.register_mapping(torch.arange(8320, dtype=torch.int64, device="npu"))

    def test_request_checkpoint_preserves_private_window(self):
        from array import array

        from sglang.srt.hardware_backend.npu.dsv4.dsv4_allocator import (
            DSV4NPUTokenToKVPoolAllocator,
        )
        from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams

        allocator = DSV4NPUTokenToKVPoolAllocator(size=8192, size_swa=8192, page_size=128,
            dtype=torch.bfloat16, device="npu:0", kvcache=self.pool, need_sort=False)
        cache = UnifiedRadixCache(CacheInitParams(disable=False, req_to_token_pool=self.requests,
            token_to_kv_pool_allocator=allocator, page_size=128, sliding_window_size=128,
            tree_components=(ComponentType.FULL, ComponentType.SWA)))
        slots = []

        def request(name, ids):
            req = Req(name, "", array("q", ids), SamplingParams(max_new_tokens=8))
            req.refresh_fill_ids()
            req.extend_end = len(ids)
            slot = self.requests.alloc_rows(1)[0]
            slots.append(slot)
            req.kv.req_pool_idx = slot
            req.kv.kv_allocated_len = req.kv.kv_committed_len = len(ids)
            zero = torch.zeros(1, device="npu", dtype=torch.int64)
            length = zero + len(ids)
            full = allocator.alloc_extend(zero, zero.cpu(), length, length.cpu(), zero - 1, len(ids))
            full = full.long()
            self.requests.write((slot, slice(0, len(ids))), full)
            tail = min(128, len(ids))
            self.pool._dsv41_ced_coverage.publish(full[-tail:], self.pool.translate_loc_from_full_to_swa(full[-tail:]))
            return req, full

        try:
            seed, full = request("seed", list(range(512)))
            cache.checkpoint(seed, up_to=512)
            self.assertEqual(seed.kv.cache_protected_len, 0)
            # Unpublished chunks still release old SWA, preserving the current
            # window at its original physical addresses.
            self.assertGreater(allocator.swa_available_size(), 8192 - 512)
            swa = self.pool.translate_loc_from_full_to_swa(full[-128:]).clone()
            seed.finished_reason = FINISH_LENGTH(8)
            cache.checkpoint(seed, up_to=512)
            self.assertEqual(seed.kv.cache_protected_len, 512)
            torch.testing.assert_close(cache.path_device_indices(seed.last_node), full)
            cache.unlock(seed.lock)
            seed.lock = None
            self.requests.free(seed)

            # Admission excludes the last prompt token. Its FULL-only hit can
            # end at 384, whose SWA was evicted. CED must not advertise that
            # boundary as a repair checkpoint for the private recomputed tail.
            full_only = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(511)))))
            self.assertEqual(full_only.device_prefix_len, 0)
            self.assertIsNone(full_only.swa_branching_seqlen)
            repeated, _repeated_slots = request("repeated", list(range(512)))
            repeated.swa_branching_seqlen = full_only.swa_branching_seqlen
            cache.checkpoint(repeated, up_to=512)
            repeated.finished_reason = FINISH_LENGTH(8)
            cache.checkpoint(repeated, up_to=512)
            self.assertEqual(repeated.kv.cache_protected_len, 512)
            cache.unlock(repeated.lock)
            repeated.lock = None
            self.requests.free(repeated)

            ids = list(range(128)) + list(range(10000, 10008))
            miss = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", ids))))
            self.assertEqual(miss.device_prefix_len, 0)
            branch, own = request("branch", ids)
            branch.swa_branching_seqlen = miss.swa_branching_seqlen
            private = self.pool.translate_loc_from_full_to_swa(own).clone()
            cache.checkpoint(branch, up_to=len(ids))
            self.assertEqual(branch.kv.cache_protected_len, 0)
            torch.testing.assert_close(self.requests.req_to_token[branch.kv.req_pool_idx, :len(ids)].long(), own)
            torch.testing.assert_close(self.pool.translate_loc_from_full_to_swa(own), private)
            torch.testing.assert_close(self.pool.translate_loc_from_full_to_swa(full[-128:]), swa)
            branch.finished_reason = FINISH_LENGTH(8)
            cache.checkpoint(branch, up_to=len(ids))
            self.assertEqual(branch.kv.cache_protected_len, 128)
            cache.unlock(branch.lock)
            branch.lock = None
            # The final partial page still belongs to the finished request.
            allocator.free(own[128:])
            self.requests.free(branch)
            cache.evict(EvictParams(num_tokens=8192, swa_num_tokens=8192))
            self.assertEqual(allocator.full_available_size(), 8192)
        finally:
            self.pool.register_mapping(torch.arange(8320, dtype=torch.int64, device="npu"))
            for slot in slots:
                self.requests.req_to_token[slot] = ((torch.arange(1048576, device="npu") + (slot - 1) * 1024) % 8192 + 128)

    def test_decode_graph_survives_ced_metadata_switches(self):
        backend = self.backend
        pinned = backend._bucket(1, 6, True)
        pinned.cu[1:].fill_(6)
        pinned.lengths[0] = 6
        pinned.table[0, 0] = 1
        cache = self.pool.get_swa_buffer(0)
        cache.normal_(0, .1)
        query = torch.randn(6, 64, 512, device="npu", dtype=torch.bfloat16)
        sinks = torch.randn(64, device="npu")
        backend.forward_metadata = pinned
        layer = SimpleNamespace(layer_id=0)

        def forward():
            return backend.forward(query, None, None, layer, None, compress_ratio=0, attn_sink=sinks)

        with torch.inference_mode():
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                forward()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = forward()
            addresses = (pinned.cu.data_ptr(), pinned.table.data_ptr(), query.data_ptr())
            for counts in ([8192], [129, 6], [257], [8192]):
                fb = self.batch(counts)
                backend.init_forward_metadata(fb)
                saved = backend.enter_late_layer_tail(fb)
                backend.exit_late_layer_tail(saved, fb)
                query.normal_()
                graph.replay()
                torch.npu.synchronize()
                backend.forward_metadata = pinned
                torch.testing.assert_close(output, forward(), atol=0, rtol=0)
                self.assertEqual(addresses, (pinned.cu.data_ptr(), pinned.table.data_ptr(), query.data_ptr()))

    def test_checkpoint_mhc_mqa_tail_and_router(self):
        """Real 20/21 mHC + layer-21 Q/K/attention/output + router weights."""
        from moe_ascend_npu.patches.dsv41_mhc import cache_norm_weight
        from moe_ascend_npu.patches.dsv41_weights import prepare_weights
        from safetensors import safe_open
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models import deepseek_v4_mhc as mhc
        from sglang.srt.models.deepseek_v4 import MQALayer
        from sglang.srt.runtime_context import get_parallel

        from deepseek_v4_1_kernels.ops import Router

        index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]

        def tensor(key):
            with safe_open(MODEL / index[key], framework="pt", device="cpu") as checkpoint:
                return checkpoint.get_tensor(key)

        def dense(key):
            parts = [(key + suffix, tensor(key + suffix)) for suffix in (".weight", ".scale")]
            return dict(prepare_weights(parts))[key + ".weight"]

        cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)

        def hc(number, sublayer):
            prefix = f"layers.{number}."
            with torch.device("npu"):
                norm = RMSNorm(5120, eps=1e-20, weight_dtype=torch.bfloat16)
            norm.weight.data.copy_(tensor(prefix + sublayer + "_norm.weight"))
            cache_norm_weight(norm)
            fn, scale, base = [tensor(prefix + f"hc_{sublayer}_{key}").npu() for key in ("fn", "scale", "base")]
            return mhc.HcSubLayer(cfg, fn, scale, base, norm)

        previous, attn_hc, ffn_hc = hc(20, "ffn"), hc(21, "attn"), hc(21, "ffn")
        with get_parallel().override(tp_size=1, tp_rank=0, tp_group=None, attn_tp_size=1,
                                    attn_tp_rank=0, attn_tp_group=None), \
             torch.device("npu"), set_default_torch_dtype(torch.bfloat16):
            layer = MQALayer(self.config, 21, quant_config=None)
        for key in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            value = dense("layers.21.attn." + key)
            if layer.fuse_wqa_wkv and key in ("wq_a", "wkv"):
                target = layer.wqkv_a.weight[:1280] if key == "wq_a" else layer.wqkv_a.weight[1280:]
                target.data.copy_(value)
            else:
                parameter = getattr(layer, key).weight
                parameter.weight_loader(parameter, value)
        for key in ("q_norm", "kv_norm"):
            getattr(layer, key).weight.data.copy_(tensor("layers.21.attn." + key + ".weight"))
        layer.attn_sink.data.copy_(tensor("layers.21.attn.attn_sink"))
        gate = tensor("layers.21.ffn.gate.weight").bfloat16().npu()
        bias = tensor("layers.21.ffn.gate.bias").float().npu()
        router = Router()
        with torch.inference_mode(), forward_context(ForwardContext(attn_backend=self.backend)), get_parallel().override(
            tp_size=1, tp_rank=0, tp_group=None, attn_tp_size=1, attn_tp_rank=0, attn_dp_size=1, attn_tp_group=None,
        ):
            for count in (6, 257):
                fb = self.batch([count])
                self.backend.init_forward_metadata(fb)
                full = self.backend.forward_metadata
                full.indices[1].fill_(-1)
                full.indices[1][:count, 0, :min(count, 128)].copy_(torch.arange(min(count, 128), dtype=torch.int32, device="npu").expand(count, -1))
                full.candidates.fill_(-1)
                self.pool.get_key_buffer(20).normal_(0, .1)
                residual = torch.randn(count, 4, 5120, device="npu", dtype=torch.bfloat16)
                value = torch.randn(count, 5120, device="npu", dtype=torch.bfloat16) * .1
                state = mhc.run_moe_post(previous, value, residual, stats_stream=None, next=None, world_size=1)
                saved = self.backend.enter_late_layer_tail(fb)
                try:
                    state = state.take_rows(self.backend.tail_forward_metadata.late_layer_tail.rows)
                    x = mhc.combine(attn_hc, state)
                    self.assertTrue(bool(torch.isfinite(x).all()))
                    y = layer(x, fb.positions, fb)
                    self.assertTrue(bool(torch.isfinite(y).all()))
                    state = mhc.run_attn_post(attn_hc, y, state.residual, stats_stream=None, next=None, world_size=1)
                    x = mhc.combine(ffn_hc, state)
                    self.assertTrue(bool(torch.isfinite(x).all()))
                    logits = torch.nn.functional.linear(x, gate).float()
                    ids, weights = router(logits, bias)
                    self.assertTrue(bool(((ids >= 0) & (ids < 384)).all()))
                    self.assertTrue(bool(torch.isfinite(weights).all()))
                finally:
                    self.backend.exit_late_layer_tail(saved, fb)


def server_cases(url, report_path, policy="ced", chunk_size=32768):
    import importlib.util
    import math
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime

    from transformers import AutoTokenizer

    ced = policy == "ced"
    report = {"timestamp_utc": datetime.now(UTC).isoformat(), "url": url,
              "policy": f"CED {'enabled' if ced else 'disabled'}, encoder replay disabled; no off-policy numerical equivalence assertion",
              "cases": [], "status": "running"}

    def save():
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    def http(path, payload=None, timeout=900):
        request = urllib.request.Request(url.rstrip("/") + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if payload and payload.get("stream"):
                    final, first = None, None
                    for line in response:
                        if not line.startswith(b"data:"):
                            continue
                        body = line[5:].strip()
                        if body == b"[DONE]":
                            break
                        final = json.loads(body)
                        if "error" in final:
                            raise RuntimeError(final["error"])
                        if first is None and (final.get("output_ids") or final.get("text")):
                            first = time.monotonic() - start
                    if final is None:
                        raise RuntimeError("empty SSE response")
                    final["client_ttft_seconds"] = first
                    final["client_e2e_seconds"] = time.monotonic() - start
                    return final
                raw = response.read()
                if not raw:
                    return None
                return json.loads(raw) if "json" in response.headers.get("Content-Type", "") else raw.decode()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} {path}: {exc.read().decode()}") from exc

    info = http("/server_info")
    report["server_config"] = {k: info.get(k) for k in (
        "model_path", "device", "chunked_prefill_size", "mem_fraction_static", "max_running_requests",
        "enable_decoder_swa_bounded_replay", "enable_encoder_swa_bounded_replay",
        "speculative_algorithm", "cuda_graph_config", "disable_radix_cache", "internal_states")}
    assert info["enable_decoder_swa_bounded_replay"] == ced, f"server policy must be {policy}"
    assert not info["enable_encoder_swa_bounded_replay"], "encoder replay is not qualified here"
    assert info["chunked_prefill_size"] == chunk_size
    assert info["speculative_algorithm"] == "DSPARK"
    assert not info["disable_radix_cache"]

    spec = importlib.util.spec_from_file_location("dsv41_checkpoint_encoding", MODEL / "encoding/encoding.py")
    encoding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoding)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def prompt(text, length=None):
        encoded = encoding.encode_messages([{"role": "user", "content": text}], thinking_mode="chat")
        ids = tokenizer.encode(encoded, add_special_tokens=False)
        if length is not None:
            assert len(ids) <= length
            fill = tokenizer.encode(" note", add_special_tokens=False)
            assert len(fill) == 1
            ids[2:2] = fill * (length - len(ids))
        return ids

    def generate(name, ids, maximum=8, force=True):
        payload = {"input_ids": ids, "sampling_params": {"temperature": 0,
                   "max_new_tokens": maximum, "ignore_eos": force},
                   "stream": True, "return_logprob": True, "logprob_start_len": len(ids)}
        result = http("/generate", payload)
        record = {"name": name, "prompt_tokens": len(ids), "response": result}
        assert result.get("output_ids"), record
        assert len(result["output_ids"]) <= maximum, record
        assert result["meta_info"]["prompt_tokens"] == len(ids), record
        assert result["meta_info"]["finish_reason"]["type"] in ("length", "stop"), record
        assert all(math.isfinite(item[0]) for item in result["meta_info"]["output_token_logprobs"]), record
        print(json.dumps({"case": name, "input": len(ids), "cached": result["meta_info"].get("cached_tokens"),
                          "ttft": result["client_ttft_seconds"], "text": result.get("text")}, ensure_ascii=False), flush=True)
        return record

    try:
        http("/flush_cache")
        short = generate("short_arithmetic", prompt("What is 2+2? Answer only the number."), force=False)
        assert short["response"]["text"].strip() == "4", short
        report["cases"].append(short)
        save()
        # A page-aligned seed has one valid computed tail boundary. An internal
        # split at 128 is deliberately outside its late-layer coverage.
        http("/flush_cache")
        seed = prompt("Remember this note. Answer with OK.", 512)
        cases = [generate("aligned_seed_512", seed)]
        report["cases"].append(cases[-1])
        save()
        branch = seed + tokenizer.encode(" A new observation.", add_special_tokens=False)
        cases.append(generate("valid_boundary_512", branch))
        report["cases"].append(cases[-1])
        save()
        assert cases[-1]["response"]["meta_info"]["cached_tokens"] >= 512, cases[-1]
        internal = seed[:128] + tokenizer.encode(" This is a different observation.", add_special_tokens=False)
        cases.append(generate("uncomputed_internal_boundary_128", internal))
        report["cases"].append(cases[-1])
        cached = cases[-1]["response"]["meta_info"]["cached_tokens"]
        # Baseline also drops old SWA pages outside the retained tail: a FULL
        # split alone does not guarantee its old window remains available.
        assert cached == 0 if ced else cached in (0, 128), cases[-1]
        save()

        for concurrency in (6, 8):
            inputs = [prompt(f"Return only the digit {i}.", 257 + 17 * i) for i in range(concurrency)]
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(generate, f"concurrent_{concurrency}_{i}", ids, 8, False)
                           for i, ids in enumerate(inputs)]
                batch = [future.result() for future in futures]
            for i, case in enumerate(batch):
                case["submitted_concurrency"] = concurrency
                case["expected_digit"] = str(i)
                case["quality_smoke_matches"] = case["response"]["text"].strip() == str(i)
            report["cases"].extend(batch)
            save()
            assert all(case["quality_smoke_matches"] for case in batch), batch

        http("/flush_cache")
        long = prompt("Read the notes and answer with OK.", chunk_size + 1)
        cold = generate(f"cross_chunk_{chunk_size + 1}_cold", long, 4)
        hot = generate(f"cross_chunk_{chunk_size + 1}_hot", long, 4)
        assert hot["response"]["meta_info"]["cached_tokens"] == chunk_size, hot
        report["cases"].extend((cold, hot))
        report["same_chunk_policy_long_output_ids_equal"] = cold["response"]["output_ids"] == hot["response"]["output_ids"]
        assert report["same_chunk_policy_long_output_ids_equal"], (cold, hot)

        import base64
        import io

        from PIL import Image

        warmup_png = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="
        for name, color, text in (("startup_image_warmup_normal", "black", "Describe the image."),
                                  ("red_image", "red", "What color is this image? Answer with one color word."),
                                  ("black_chat_image_normal", "black", "Describe the image.")):
            http("/flush_cache")
            encoded = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(encoded, format="PNG")
            image = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
            payload = {"model": str(MODEL), "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": text}]}],
                "temperature": 0, "max_completion_tokens": 16, "chat_template_kwargs": {"thinking": False}}
            if name.startswith("startup_"):
                payload["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64," + warmup_png
                payload.pop("chat_template_kwargs")
                payload.pop("max_completion_tokens")
                payload["max_tokens"] = 8
            begin = time.monotonic()
            output = http("/v1/chat/completions", payload)
            report["cases"].append({"name": name, "response": output,
                                    "client_e2e_seconds": time.monotonic() - begin})
            print(json.dumps({"case": name, "message": output["choices"][0]["message"]}, ensure_ascii=False), flush=True)
            save()
            content = output["choices"][0]["message"]["content"].strip().lower()
            assert color in content, output
        report["limitations"] = "One process at the recorded policy; no off/on speedup or general quality claim. Submitted concurrency is not a captured batch-size measurement."
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        save()


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--server-url")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--server-policy", choices=("ced", "baseline"), default="ced")
    parser.add_argument("--chunked-prefill-size", type=int, default=32768)
    options, remaining = parser.parse_known_args()
    if options.server_url:
        server_cases(options.server_url, options.report, options.server_policy, options.chunked_prefill_size)
    else:
        unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)

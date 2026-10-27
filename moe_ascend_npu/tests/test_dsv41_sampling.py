"""Real SGLang prefill/DSpark sampling and accepted KV writes on one 910B.

This loads config.json only. The target model's logits/hidden states are test
inputs; acceptance, bonus, logprobs, cache-location planning and KV injection
use the actual serving interfaces. No CPU expert weights are loaded.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

import torch


@unittest.skipUnless(os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires one mapped 910B")
class ActualSamplingTest(unittest.TestCase):
    vocab, gamma, width = 129280, 5, 6

    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from sglang.srt.runtime_context import get_parallel, publish
        from sglang.srt.server_args import ServerArgs
        from moe_ascend_npu.patches.dsv41_dspark import apply

        torch.npu.set_device(0)
        torch.set_num_threads(1)
        args = ServerArgs(model_path=os.environ.get("MOE_DSV41_MODEL", "/mnt/models/DeepSeek-V4.1-Flash-1017"),
            device="npu", dtype="bfloat16", kv_cache_dtype="bfloat16",
            context_length=1024, chunked_prefill_size=128, max_running_requests=8,
            max_total_tokens=4096, language_model_only=True,
            disable_shared_experts_fusion=True, disable_radix_cache=True,
            speculative_algorithm="DSPARK", speculative_dspark_block_size=5)
        publish(args, role="scheduler")
        cls.parallel = get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1,
            attn_tp_rank=0, tp_group=SimpleNamespace(device_group=None))
        cls.parallel.__enter__()
        apply()

    @classmethod
    def tearDownClass(cls):
        cls.parallel.__exit__(None, None, None)

    def sampling_info(self, batch, mode):
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        return SamplingBatchInfo(temperatures=torch.ones((batch, 1), device="npu"),
            top_ps=torch.full((batch,), 0.9 if mode == "topk" else 1., device="npu"),
            top_ks=torch.full((batch,), 32 if mode == "topk" else self.vocab,
                             dtype=torch.int32, device="npu"),
            min_ps=torch.zeros(batch, device="npu"), is_all_greedy=mode == "greedy",
            is_any_greedy=mode in ("greedy", "mixed"), need_top_p_sampling=mode == "topk",
            need_top_k_sampling=mode == "topk", need_min_p_sampling=False,
            vocab_size=self.vocab, device="npu", max_top_k=32 if mode == "topk" else None)

    def test_prefill_actual_sampler_and_returned_logprobs(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.layers.sampler import Sampler

        sampler = Sampler()
        for batch in (1, 6, 8):
            for mode in ("greedy", "sample", "topk"):
                with self.subTest(batch=batch, mode=mode):
                    expected = torch.arange(batch, dtype=torch.int64) + 101
                    logits = torch.full((batch, self.vocab), -100., device="npu")
                    logits.scatter_(1, expected[:, None].npu(), 100.)
                    output = LogitsProcessorOutput(next_token_logits=logits.clone())
                    tokens = sampler(output, self.sampling_info(batch, mode), True,
                                     [3] * batch, [[101, 102]] * batch,
                                     torch.arange(batch, device="npu", dtype=torch.int64))
                    torch.testing.assert_close(tokens.cpu().long(), expected, rtol=0, atol=0)
                    torch.testing.assert_close(output.next_token_logprobs.cpu(), torch.zeros(batch), rtol=0, atol=1e-6)
                    self.assertTrue(torch.isfinite(output.next_token_logprobs).all())

    def test_target_accept_bonus_logprobs_cache_locations_and_inject(self):
        from deepseek_v4_1_kernels.ops import PositionQuant
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import BuildCommitInjectLayout
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.layers.logprob_processor import compute_spec_logprobs
        from sglang.srt.mem_cache.kv_loc_plan import IdSpace, KVLocPlan
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
        from sglang.srt.speculative.dspark_components.dspark_kv_inject import TargetHiddenKvInjector
        from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
        from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
        from sglang.srt.speculative.spec_tp_sync import SpecTpSync

        position = PositionQuant(device="npu:0")
        for batch in (1, 6, 8):
            for mode in ("greedy", "sample", "mixed", "topk"):
                with self.subTest(batch=batch, mode=mode):
                    # Every acceptance length 0..5 occurs at B6; B8 also repeats
                    # lengths. Peaked distributions give an exact sampled oracle.
                    desired = torch.arange(batch) % self.width
                    ids = torch.arange(batch * self.width).view(batch, self.width) + 100
                    predictions = torch.arange(batch * self.width).view(batch, self.width) + 1000
                    for row, count in enumerate(desired.tolist()):
                        predictions[row, :count] = ids[row, 1:count + 1]
                    logits = torch.full((batch * self.width, self.vocab), -100., device="npu")
                    logits.scatter_(1, predictions.reshape(-1, 1).npu(), 100.)
                    candidates = ids.npu()
                    prefix = torch.arange(batch, device="npu", dtype=torch.int64) + 10
                    requests = torch.arange(1, batch + 1, device="npu", dtype=torch.int32)
                    req_table = torch.arange((batch + 1) * 128, device="npu", dtype=torch.int32).view(batch + 1, 128)
                    slots = assign_extend_cache_locs_func(requests, req_table, prefix,
                        prefix + self.width, batch, self.width, "npu:0")
                    expected_slots = req_table[requests.long()[:, None], prefix[:, None] + torch.arange(self.width, device="npu")]
                    torch.testing.assert_close(slots.reshape(batch, self.width), expected_slots, rtol=0, atol=0)
                    mapping = torch.arange((batch + 1) * 128, device="npu", dtype=torch.int32) + 128
                    cache = torch.randn((batch + 2) * 128, 512, dtype=torch.bfloat16, device="npu")
                    pool = SimpleNamespace(full_to_swa_index_mapping=mapping,
                        translate_loc_from_full_to_swa=lambda loc: mapping[loc.long()],
                        set_swa_key_buffer_radix_fused_norm_rope=lambda **kw: None)
                    last = SimpleNamespace(committed=None, locations=None)

                    def write(*, main_hidden, swa_loc, positions, pool):
                        last.locations = swa_loc
                        position.scatter_bf16(main_hidden.contiguous(), swa_loc.long(), cache)

                    reader = SimpleNamespace(space=lambda kind: IdSpace(key="plain-draft"))
                    runner = SimpleNamespace(device="npu:0", req_to_token_pool=SimpleNamespace(req_to_token=req_table),
                        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v41")),
                        attn_backend=SimpleNamespace(commit_after_verify=lambda counts: setattr(last, "committed", counts.clone())))
                    draft_runner = SimpleNamespace(token_to_kv_pool=pool, kv_index_translator=reader)
                    injector = TargetHiddenKvInjector(draft_model=SimpleNamespace(write_target_hidden_kv=write),
                        draft_model_runner=draft_runner, model_runner=runner, device="npu:0",
                        verify_num_draft_tokens=self.width, block_pos_offsets=torch.arange(self.width, device="npu"))
                    executor = TargetVerifyExecutor(target_worker=SimpleNamespace(model_runner=runner),
                        gamma=self.gamma, verify_num_draft_tokens=self.width, model_runner=runner,
                        kv_injector=injector, tp_sync=SpecTpSync(SimpleNamespace(world_size=1)))
                    info = self.sampling_info(batch, mode)
                    block = DraftBlockResult(draft_tokens=candidates[:, 1:], corrected_logits=None,
                        greedy_mask=(torch.arange(batch, device="npu") % 2 == 0) if mode == "mixed" else
                                    torch.full((batch,), mode == "greedy", dtype=torch.bool, device="npu"),
                        temperatures=torch.ones(batch, device="npu"), greedy_draft=True)
                    result = executor.accept_and_finalize(folded_accept=False, bs=batch,
                        verify_ids_2d=candidates, target_logits=logits, draft_block=block,
                        sampling_info=info, draft_input=SimpleNamespace(max_top_k=32 if mode == "topk" else self.vocab,
                        uniform_top_k_value=32 if mode == "topk" else None), layout=None,
                        prefix_lens=prefix, draft_tokens=candidates[:, 1:])
                    torch.testing.assert_close(result.correct_len.cpu().int(), desired.int(), rtol=0, atol=0)
                    torch.testing.assert_close(result.bonus.cpu(), predictions[torch.arange(batch), desired], rtol=0, atol=0)
                    torch.testing.assert_close(result.commit_lens.cpu(), desired.int() + 1, rtol=0, atol=0)
                    torch.testing.assert_close(last.committed, result.commit_lens, rtol=0, atol=0)
                    torch.testing.assert_close(result.new_seq_lens.cpu(), prefix.cpu() + desired + 1, rtol=0, atol=0)
                    expected_tokens = torch.cat((ids[:, 1:], torch.zeros(batch, 1, dtype=torch.int64)), 1)
                    expected_tokens[torch.arange(batch), desired] = predictions[torch.arange(batch), desired]
                    torch.testing.assert_close(result.out_tokens.cpu(), expected_tokens, rtol=0, atol=0)
                    hidden = torch.randn(batch * self.width, 512, dtype=torch.bfloat16, device="npu")
                    output = LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)
                    schedule = SimpleNamespace(seq_lens=prefix, req_pool_indices=requests,
                        sampling_info=info, top_logprobs_nums=[2] * batch, token_ids_logprobs=[[101]] * batch)
                    compute_spec_logprobs(schedule, output, result.out_tokens.reshape(-1), chain_stride=self.width)
                    valid = torch.arange(self.width)[None, :] < (desired + 1)[:, None]
                    torch.testing.assert_close(output.next_token_logprobs.cpu()[valid], torch.zeros(int(valid.sum())), rtol=0, atol=1e-6)
                    self.assertTrue(torch.isfinite(output.next_token_logprobs).all())
                    plan = KVLocPlan(source=reader, req_pool_indices=requests, seq_lens=prefix,
                        seq_lens_cpu=prefix.cpu(), write_virtual=slots, read_extent=self.width)
                    window = VerifyWindow(positions_2d=prefix[:, None] + torch.arange(self.width, device="npu"),
                        verify_cache_loc=slots, verify_cache_loc_2d=slots.view(batch, self.width), kv_loc_plan=plan)
                    expected_cache = cache.clone()
                    kept = valid.reshape(-1).npu()
                    expected_cache[mapping[slots.long()][kept].long()] = hidden[kept]
                    executor.commit_hidden(batch=schedule, layout=None, hidden_strided=None,
                        verify_window=window, logits_output=output, commit_lens=result.commit_lens,
                        bs=batch, run_compact=False)
                    torch.npu.synchronize()
                    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
                    layout = BuildCommitInjectLayout.execute(req_pool_indices=requests,
                        req_to_token=req_table, prefix_lens=prefix,
                        block_pos_offsets=torch.arange(self.width, device="npu"),
                        full_to_swa_mapping=mapping, commit_lens=result.commit_lens, stride=self.width)
                    torch.testing.assert_close(last.locations, layout.swa_loc, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

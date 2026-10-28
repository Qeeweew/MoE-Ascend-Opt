"""Real DSpark static epilogue, C1/C2 state and three native draft KV writers.

Synthetic dense weights avoid loading a server. Acceptance and state references
are independent CPU formulas; updated inputs and disabled side effects replay
through the same graph. Bind one physical NPU through ASCEND_RT_VISIBLE_DEVICES.
"""

from dataclasses import replace
from types import MethodType, SimpleNamespace
import json
import os

import torch
import torch_npu


def main():
    os.environ["MOE_DSV41_910B"] = "1"
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    from deepseek_v4_1_kernels.ops import CompressorState, ProjectedCompressor
    from deepseek_v4_1_kernels.tests.references.compressor import oracle_commit
    from deepseek_v4_1_kernels.tests.references.position_quant import rope_reference
    from moe_ascend_npu.patches.dsv41_dspark import _install_verify_epilogue
    from moe_ascend_npu.patches.dsv41_verify import _commit
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
        TargetHiddenKvInjector,
    )
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync

    publish(
        ServerArgs(
            model_path="/mnt/models/DeepSeek-V4.1-Flash-1017",
            device="npu",
            cuda_graph_bs_decode=list(range(1, 9)),
            max_running_requests=8,
            context_length=1024,
            language_model_only=True,
        ),
        role="scheduler",
    )
    torch.manual_seed(492)
    batch, width, hidden, vocab = 8, 6, 32, 1024
    rows = batch * width
    req = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], device="npu")
    state_req = torch.where(req != 0, req, torch.arange(batch, device="npu") + 10).int()
    prefix = torch.arange(batch, device="npu").long()
    prefix[-1] = 0
    ids = torch.ones((batch, width), dtype=torch.int64, device="npu")
    positions = (prefix[:, None] + torch.arange(width, device="npu")).flatten()
    locations = (req[:, None] * 128 + positions.view(batch, width)).flatten()
    logits = torch.empty((rows, vocab), dtype=torch.float32, device="npu")
    main_hidden = torch.randn((rows, hidden), dtype=torch.bfloat16, device="npu")
    meta = SimpleNamespace(
        batch=batch,
        requests=state_req,
        verify_requests=req,
        starts=prefix,
        cu=torch.arange(batch + 1, dtype=torch.int32, device="npu") * width,
        verify_commit_lens=torch.zeros(batch, dtype=torch.int32, device="npu"),
        verify_sources={},
        verify_generation=0,
        verify_committed_generation=-1,
        verify_width=width,
    )
    for ratio in (1, 2):
        state = CompressorState.allocate(20)
        state.pending.normal_()
        state.committed_lengths[state_req.long()] = prefix
        source = ProjectedCompressor(ratio, torch.ones(512, device="npu"), state)
        shadow = ProjectedCompressor(ratio, source.gamma, CompressorState.allocate(20))
        kv = torch.randn(
            (rows, 512),
            device="npu",
            dtype=torch.bfloat16 if ratio == 1 else torch.float32,
        )
        scores = torch.randn_like(kv) if ratio == 2 else None
        prepared = shadow.prepare(kv, scores, meta.cu, state_req)
        meta.verify_sources[ratio] = SimpleNamespace(
            source=source,
            shadow=shadow,
            kv=kv,
            scores=scores,
            provisional=replace(prepared, owner=source),
            committed_positions=torch.empty(rows, dtype=torch.int64, device="npu"),
            committed_rope=torch.empty(rows, dtype=torch.int64, device="npu"),
            status=torch.empty(batch, dtype=torch.int32, device="npu"),
        )
    backend = SimpleNamespace(
        forward_metadata=meta, _dsv41_verify_meta=meta, device=torch.device("npu:0")
    )
    backend.commit_after_verify = MethodType(_commit, backend)
    caches = [
        torch.randn((9, 128, 1, 512), dtype=torch.bfloat16, device="npu")
        for _ in range(3)
    ]
    pool = SimpleNamespace(
        get_swa_buffer=lambda layer: caches[layer],
        set_swa_key_buffer_radix_fused_norm_rope=lambda: None,
        translate_loc_from_full_to_swa=lambda loc: loc,
        full_to_swa_index_mapping=torch.arange(
            9 * 128, dtype=torch.int64, device="npu"
        ),
    )
    projection = (
        torch.randn((hidden, hidden), dtype=torch.bfloat16, device="npu") * 0.05
    )
    angle = (
        torch.arange(128, device="npu")[:, None]
        * torch.linspace(0.001, 0.03, 32, device="npu")[None, :]
    )
    stages, weights = [], []
    for number in range(3):
        weight = torch.randn((512, hidden), dtype=torch.bfloat16, device="npu") * 0.05
        weights.append(weight)
        stages.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    layer_id=number,
                    _dsv41_cos=angle.cos(),
                    _dsv41_sin=angle.sin(),
                    wkv=lambda x, w=weight: (torch.nn.functional.linear(x, w), None),
                    kv_norm=lambda x: torch_npu.npu_rms_norm(
                        x, torch.ones(512, device="npu"), 1e-20
                    )[0],
                )
            )
        )
    draft = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41"),
        stages=stages,
        project_target_hidden=lambda x: torch.nn.functional.linear(x, projection),
    )
    draft.write_target_hidden_kv = MethodType(
        DeepseekV4ForCausalLMDSpark.write_target_hidden_kv, draft
    )
    runner = SimpleNamespace(
        attn_backend=backend,
        capture_tail_hooks=[],
        is_draft_worker=False,
        req_to_token_pool=SimpleNamespace(),
        device="npu:0",
    )
    draft_runner = SimpleNamespace(token_to_kv_pool=pool)
    injector = TargetHiddenKvInjector(
        draft_model=draft,
        draft_model_runner=draft_runner,
        model_runner=runner,
        device="npu:0",
        verify_num_draft_tokens=width,
        block_pos_offsets=torch.arange(width, device="npu"),
    )
    worker = SimpleNamespace(
        _hosts_draft=True,
        device="npu:0",
        _verify_executor=SimpleNamespace(_target_is_dsv41=True),
        _verify_epilogue=None,
        _verify_planner=SimpleNamespace(mode_value="static"),
        _decode_graph_allowed=True,
        _draft_is_moe=True,
        verify_num_draft_tokens=width,
        _tp_sync=SpecTpSync(SimpleNamespace(world_size=1)),
        _simulated_correct_len=None,
        draft_model=draft,
        draft_model_runner=draft_runner,
        model_runner=runner,
        _block_pos_offsets=torch.arange(width, device="npu"),
        _kv_injector=injector,
    )
    _install_verify_epilogue(worker)
    epilogue = worker._verify_epilogue
    assert epilogue is not None and epilogue.folds_commit
    epilogue.begin_static_step(batch, True)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=batch,
        input_ids=ids.flatten(),
        seq_lens=prefix,
        out_cache_loc=locations,
        positions=positions,
    )
    graph_runner = SimpleNamespace(model_runner=runner, ragged_verify_mode=False)
    output = LogitsProcessorOutput(next_token_logits=logits, hidden_states=main_hidden)

    def forward():
        for record in meta.verify_sources.values():
            p = record.provisional
            record.shadow.state.pending.copy_(record.source.state.pending)
            record.shadow.state.committed_lengths[meta.requests.long()] = meta.starts
            record.shadow.prepare(
                record.kv,
                record.scores,
                meta.cu,
                meta.requests,
                out=p.latent,
                pooled=p.pooled,
                positions=p.positions,
                rope_positions=p.rope_positions,
                starts=p.starts,
            )
        epilogue.capture_hook(graph_runner, output, fb, rows)

    def snapshot():
        return [
            (r.source.state.pending.clone(), r.source.state.committed_lengths.clone())
            for r in meta.verify_sources.values()
        ]

    def restore(saved):
        for record, (pending, lengths) in zip(meta.verify_sources.values(), saved):
            record.source.state.pending.copy_(pending)
            record.source.state.committed_lengths.copy_(lengths)

    saved = snapshot()
    logits.zero_()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    stream.synchronize()
    restore(saved)
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        forward()
    stream.synchronize()
    restore(saved)
    for turn in range(4):
        desired = (torch.arange(batch) + turn) % width
        candidates = torch.randint(2, 500, (batch, width))
        predictions = torch.full((batch, width), 999, dtype=torch.int64)
        for b in range(batch):
            predictions[b, : desired[b]] = candidates[b, 1 : desired[b] + 1]
        ids.copy_(candidates)
        logits.fill_(-10)
        logits.scatter_(1, predictions.reshape(-1, 1).npu(), 10)
        main_hidden.normal_()
        positions.copy_((prefix[:, None] + torch.arange(width, device="npu")).flatten())
        locations.copy_((req[:, None] * 128 + positions.view(batch, width)).flatten())
        before = snapshot()
        cache_before = [x.clone() for x in caches]
        meta.verify_generation += 1
        graph.replay()
        backend.commit_after_verify(
            epilogue.read_accept(batch).commit_lens, folded=True
        )
        torch.npu.synchronize()
        accepts = desired.int() + 1
        accepts[-1] = 0
        torch.testing.assert_close(
            epilogue.read_accept(batch).commit_lens.cpu(), accepts
        )
        for (ratio, record), (pending, lengths) in zip(
            meta.verify_sources.items(), before
        ):
            pending, lengths, _, _, status = oracle_commit(
                ratio,
                record.kv.cpu(),
                None if record.scores is None else record.scores.cpu(),
                pending.cpu(),
                lengths.cpu(),
                meta.cu.cpu(),
                state_req.cpu(),
                prefix.cpu(),
                accepts,
            )
            assert not status.any()
            torch.testing.assert_close(
                record.source.state.pending.cpu(), pending, atol=0, rtol=0
            )
            torch.testing.assert_close(
                record.source.state.committed_lengths.cpu(), lengths
            )
            assert not record.status.cpu().any()
        main = torch.nn.functional.linear(main_hidden.cpu(), projection.cpu())
        for cache, old, weight in zip(caches, cache_before, weights):
            kv = torch.nn.functional.linear(main, weight.cpu())
            normalized = (
                kv.float()
                * torch.rsqrt(kv.float().square().mean(-1, keepdim=True) + 1e-20)
            ).bfloat16()
            expected = rope_reference(
                normalized,
                angle.cos().cpu()[positions.cpu()],
                angle.sin().cpu()[positions.cpu()],
            )
            valid = (torch.arange(width)[None, :] < accepts[:, None]).flatten()
            old.view(-1, 512)[locations.cpu()[valid].npu()] = expected[valid].npu()
            torch.testing.assert_close(cache, old, atol=0.02, rtol=0.02)
        prefix.add_(accepts.npu())
    epilogue.begin_static_step(batch, False)
    before, cache_before = snapshot(), [x.clone() for x in caches]
    graph.replay()
    torch.npu.synchronize()
    for record, (pending, lengths) in zip(meta.verify_sources.values(), before):
        torch.testing.assert_close(record.source.state.pending, pending, rtol=0, atol=0)
        torch.testing.assert_close(
            record.source.state.committed_lengths, lengths, rtol=0, atol=0
        )
    for actual, old in zip(caches, cache_before):
        torch.testing.assert_close(actual, old, rtol=0, atol=0)
    # The asynchronous fallback reports bad device values without publishing
    # any state. Its caller can inspect status at an existing result boundary.
    meta.verify_generation += 1
    statuses = backend.commit_after_verify(
        torch.full((batch,), width + 1, dtype=torch.int32, device="npu")
    )
    torch.npu.synchronize()
    for status in statuses.values():
        torch.testing.assert_close(status.cpu()[:7], torch.ones(7, dtype=torch.int32))
        assert status.cpu()[-1] == 0
    for record, (pending, lengths) in zip(meta.verify_sources.values(), before):
        torch.testing.assert_close(record.source.state.pending, pending, rtol=0, atol=0)
        torch.testing.assert_close(
            record.source.state.committed_lengths, lengths, rtol=0, atol=0
        )
    print(
        json.dumps(
            {
                "status": "passed",
                "batch": batch,
                "rows": rows,
                "updated_input_replays": 4,
                "c1_c2_commit": True,
                "native_draft_kv_writers": 3,
                "disabled_side_effects": True,
                "invalid_device_accepts_rejected": True,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()

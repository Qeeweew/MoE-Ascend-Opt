"""Actual V4.1 cache/backend, independent CPU compressor/QLI/attention oracles.

Use one assigned physical NPU and dynamic B/T attention kernels.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.tests.references.attention import attention_oracle
from deepseek_v4_1_kernels.tests.references.compressor import (
    oracle_commit,
    oracle_prepare,
)
from deepseek_v4_1_kernels.tests.references.position_quant import (
    checked_k,
    k_reference,
    q_reference,
    rope_reference,
)
from deepseek_v4_1_kernels.tests.references.qli import compare as qli_compare
from deepseek_v4_1_kernels.tests.references.qli import oracle as qli_oracle


def workspace_case(config):
    """Actual backend/QLI allocations, variable eager rows and a pinned Graph.

    Loads configuration and precompiled operators only, without model weights
    or a production KV pool. Zero KV makes every attention output exactly zero.
    """
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    cache = torch.zeros((2, 128, 1, 512), dtype=torch.bfloat16, device="npu")
    pool = SimpleNamespace(
        request_window=None,
        register_request_state_owner=lambda owner: None,
        get_swa_buffer=lambda layer: cache,
        index_pools={
            r: SimpleNamespace(
                index_k_buffer=[
                    torch.empty((2, 128 // r, 128), dtype=torch.int8, device="npu")
                ]
            )
            for r in (1, 2)
        },
    )
    backend = DSV41AttentionBackend(
        SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config, context_len=32768),
            server_args=SimpleNamespace(
                tp_size=8,
                attn_dp_size=8,
                max_running_requests=8,
                chunked_prefill_size=32768,
                speculative_dspark_block_size=5,
            ),
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(),
            device="npu:0",
        )
    )
    # The full CED stage must not reserve 32K Indexer plans for late layers.
    backend.ced_enabled = True
    backend.ced_cut = max(config.kv_source_layer_ids) + 1
    full = backend._bucket(1, 32768, False)
    assert set(full.plans) == {
        i for i in config.index_source_layer_ids if i < backend.ced_cut
    }
    del full
    sinks = torch.zeros(64, device="npu")
    layer = SimpleNamespace(layer_id=0)
    query = torch.ones((8192, 64, 512), dtype=torch.bfloat16, device="npu")

    def metadata(rows, mode):
        meta = backend._bucket(1, rows, mode)
        meta.cu[1:].fill_(rows)
        meta.lengths[0] = 128
        backend.forward_metadata = meta
        return meta

    def forward(rows):
        return backend.forward(
            query[:rows], None, None, layer, None, compress_ratio=0, attn_sink=sinks
        )

    with torch.inference_mode():
        pinned = metadata(6, "verify")
        forward(6)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward(6)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            graph_output = forward(6)
        assert set(pinned.plans) == set(config.index_source_layer_ids)
        pinned_address = pinned.cu.data_ptr()
        metadata(129, False)
        forward(129)
        torch.npu.synchronize()
        samples = []
        arenas = None
        for rows in (8192, 8191, 8000, 7001, 6000, 4097, 2048, 1024, 257, 129, 8192):
            meta = metadata(rows, False)
            output = forward(rows)
            torch.npu.synchronize()
            assert int(torch.count_nonzero(output).cpu()) == 0
            assert meta.indices[1].shape[0] == rows
            assert meta.cu.numel() == 2
            assert meta.table.shape[0] == 1
            assert sum(key[2] is False for key in backend.buckets) == 1
            current_arenas = tuple(
                sorted(
                    (id(op.kernel), str(key), value.data_ptr(), value.numel())
                    for family in backend.operators.values()
                    for op in (family.swa, *family.sparse.values())
                    for key, value in op.kernel._workspaces.items()
                )
            )
            if arenas is None:
                arenas = current_arenas
            assert current_arenas == arenas, (
                "operator arenas accumulated across eager shapes"
            )
            samples.append(torch.npu.memory_allocated())
            del output
            backend.forward_metadata = pinned
            graph.replay()
            torch.npu.synchronize()
            assert pinned.cu.data_ptr() == pinned_address
            assert int(torch.count_nonzero(graph_output).cpu()) == 0
        assert max(samples) <= samples[0] + 32 * 2**20, (
            "live memory grew with shape history"
        )
        print(
            json.dumps(
                {
                    "status": "passed",
                    "workspace_only": True,
                    "prefill_chunk": 8192,
                    "eager_buckets": 1,
                    "live_memory_mib": [round(n / 2**20, 2) for n in samples],
                    "native_workspace_count": len(arenas),
                    "native_workspace_bytes": sum(item[3] for item in arenas),
                    "verify_graph_addresses_stable": True,
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actual-mqa",
        action="store_true",
        help="run real MQALayer.forward including Q/K/wo_a/wo_b",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="B8 target verify and accepted-prefix state",
    )
    parser.add_argument(
        "--workspace-only",
        action="store_true",
        help="no model weights: check bounded eager memory and pinned Graph addresses",
    )
    options = parser.parse_args()
    options.actual_mqa = options.actual_mqa or options.verify
    os.environ["MOE_DSV41_910B"] = "1"
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
    from moe_ascend_npu.patches.dsv41_attention import apply as attention_patch
    from moe_ascend_npu.patches.dsv41_cache import apply as cache_patch
    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
        DeepseekV41Compressor,
        DeepseekV41Indexer,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.server_args import ServerArgs

    cache_patch()
    attention_patch()
    if options.verify:
        from moe_ascend_npu.patches.dsv41_verify import apply as verify_patch

        verify_patch()
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool import (
        DSV4NPUReqToTokenPool,
    )

    model = Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
    config = DeepseekV41Config(**json.loads((model / "config.json").read_text()))
    if options.workspace_only:
        workspace_case(config)
        return
    # Keep all real model dimensions while bounding frequency-table allocation.
    config.max_position_embeddings = 1024
    pool_tokens = 8192 if options.verify else 4096
    max_requests = 8 if options.verify else 6
    args = ServerArgs(
        model_path=str(model),
        device="npu",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        page_size=128,
        max_running_requests=max_requests,
        max_total_tokens=pool_tokens,
        context_length=1024,
        chunked_prefill_size=128,
        language_model_only=True,
    )
    publish(args, role="scheduler")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(716)
    pool = DSV4NPUTokenToKVPool(
        max_num_reqs=max_requests,
        num_req_slots=max_requests + 2,
        swa_size=pool_tokens,
        full_size=pool_tokens,
        c4_size=pool_tokens // 4,
        c128_size=pool_tokens // 128,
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
    pool.register_mapping(
        torch.arange(pool_tokens + 128, dtype=torch.int64, device="npu")
    )
    req_pool = DSV4NPUReqToTokenPool(max_requests, 1024, "npu:0", False)
    requests = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 0] if options.verify else [1, 2],
        dtype=torch.int64,
        device="npu",
    )
    for req in range(1, max_requests + 1):
        first = 128 + (req - 1) * 1024
        req_pool.req_to_token[req] = torch.arange(first, first + 1024, device="npu")
    runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, context_len=1024),
        server_args=SimpleNamespace(
            tp_size=8,
            attn_dp_size=8,
            max_running_requests=max_requests,
            chunked_prefill_size=8192,
            speculative_dspark_block_size=5 if options.verify else None,
        ),
        token_to_kv_pool=pool,
        req_to_token_pool=req_pool,
        device="npu:0",
    )
    backend = DSV41AttentionBackend(runner)
    phases = []
    mqa_errors = []
    cpu_state = {}
    actual_index = {}
    actual_indices = {}
    layers = (
        []
        if options.actual_mqa
        else [
            SimpleNamespace(layer_id=0, compress_ratio=0, compressor=None, indexer=None)
        ]
    )
    # Distinct nontrivial trig rows catch pair-start versus pair-completion
    # position mistakes without sharing the kernel's RoPE implementation.
    angle = (
        torch.arange(1024).float()[:, None] * torch.linspace(0.001, 0.03, 32)[None, :]
    )
    cos, sin = angle.cos(), angle.sin()
    with get_parallel().override(
        tp_size=1,
        tp_rank=0,
        tp_group=None,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_tp_group=None,
    ):
        layer_ids = (
            (0, 2, 8, 20, 24, 28)
            if options.verify
            else (0, 2, 20, 24)
            if options.actual_mqa
            else (2, 20, 24)
        )
        for number in layer_ids:
            ratio = config.compress_ratios[number]
            if options.actual_mqa:
                from sglang.srt.model_loader.utils import set_default_torch_dtype
                from sglang.srt.models.deepseek_v4 import MQALayer

                with torch.device("npu"), set_default_torch_dtype(torch.bfloat16):
                    actual = MQALayer(config, number, quant_config=None)
                comp, index = actual.compressor, actual.indexer
                modules = (actual,)
            else:
                with torch.device("npu"):
                    comp = (
                        DeepseekV41Compressor(
                            config.hidden_size, 512, ratio, 1e-20, fused_compress=False
                        )
                        if number in config.kv_source_layer_ids
                        else None
                    )
                    index = DeepseekV41Indexer(
                        config, number, 512, None, f"test.{number}"
                    )
                modules = (comp, index)
            for module in modules:
                if module is not None:
                    with torch.no_grad():
                        for name, param in module.named_parameters():
                            if "norm.weight" in name:
                                param.fill_(1)
                            else:
                                param.normal_(0, 0.01)
            if comp is not None:
                from moe_ascend_npu.patches.dsv41_projection import prepare_compressor

                prepare_compressor(comp)
            if options.actual_mqa:
                layers.append(actual)
                if index is not None:
                    # Capture real BF16 projection handoffs. Integer QLI is
                    # checked exactly against those tensors; the complete MQA
                    # output still uses CPU projections below. This separates
                    # BF16 GEMM rounding from integer score/rank correctness.
                    index.wq_b.register_forward_hook(
                        lambda module, inputs, out, n=number: actual_index.__setitem__(
                            (n, "query"), out[0]
                        )
                    )
                    index.weights_proj.register_forward_hook(
                        lambda module, inputs, out, n=number: actual_index.__setitem__(
                            (n, "weight"), out[0]
                        )
                    )
                    if index.owns_k:
                        index.k_norm.register_forward_hook(
                            lambda module, inputs, out, n=number: (
                                actual_index.__setitem__((n, "key"), out)
                            )
                        )
            else:
                layers.append(
                    SimpleNamespace(
                        layer_id=number,
                        compress_ratio=ratio,
                        compressor=comp,
                        indexer=index,
                        freqs_cis=torch.complex(cos, sin).npu(),
                    )
                )
            if comp is not None:
                cpu_state[number] = (
                    torch.zeros(pool.num_req_slots, 2, 512),
                    torch.zeros(pool.num_req_slots, dtype=torch.int64),
                )

    def batch(lengths, counts, decode):
        positions = torch.cat(
            [torch.arange(n - c, n) for n, c in zip(lengths, counts)]
        ).long()
        slots = torch.cat(
            [
                req_pool.req_to_token[req, n - c : n]
                for req, n, c in zip(requests.cpu().tolist(), lengths, counts)
            ]
        )
        return ForwardBatch(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            batch_size=len(lengths),
            input_ids=torch.ones(sum(counts), dtype=torch.int64, device="npu"),
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="npu"),
            seq_lens_sum=sum(lengths),
            seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32),
            req_pool_indices=requests,
            extend_seq_lens_cpu=counts,
            out_cache_loc=slots,
            positions=positions.npu(),
        )

    def inputs(rows):
        return (
            torch.randn(rows, 5120).bfloat16().npu(),
            torch.randn(rows, 1280).bfloat16().npu(),
            torch.randn(rows, 64, 512).bfloat16().npu(),
            torch.randn(rows, 512).bfloat16().npu(),
        )

    sinks = torch.randn(64).npu()

    def run(fb, values):
        backend.init_forward_metadata_in_graph(fb)
        x, ql, q, main_k = values
        outputs = []
        with (
            forward_context(ForwardContext(attn_backend=backend)),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=None,
            ),
        ):
            for layer in layers:
                if options.actual_mqa:
                    outputs.append(layer(x, fb.positions, fb))
                else:
                    backend.store_cache(
                        layer_id=layer.layer_id, swa_k=main_k, forward_batch=fb
                    )
                    backend.forward_low_ratio_sources(
                        layer=layer,
                        x=x,
                        q_lora=ql,
                        positions=fb.positions,
                        forward_batch=fb,
                    )
                    outputs.append(
                        backend.forward(
                            q,
                            None,
                            None,
                            layer,
                            fb,
                            compress_ratio=layer.compress_ratio,
                            attn_sink=sinks,
                        )
                    )
                if layer.indexer is not None:
                    # Later layers reuse the same QLI output/workspace. Keep
                    # a per-layer snapshot for the independent CPU oracle.
                    actual_indices[layer.layer_id] = backend.forward_metadata.plans[
                        layer.layer_id
                    ].indices.clone()
        return outputs

    def check(label, fb, values, outputs, commit_lengths=None):
        x, ql, q, main_k = [v.cpu() for v in values]
        meta = backend.forward_metadata
        cu = meta.cu[: fb.batch_size + 1].cpu()
        lengths = meta.lengths[: fb.batch_size].cpu()
        slots = meta.full_slots.cpu()
        req = requests.cpu().int()
        counts = meta.accepted.cpu() if commit_lengths is None else commit_lengths.cpu()
        candidates = None
        for layer, output in zip(layers, outputs):
            r = layer.compress_ratio
            number = layer.layer_id
            index = layer.indexer
            rope_cos = layer.freqs_cis.cpu().real if options.actual_mqa else cos
            rope_sin = layer.freqs_cis.cpu().imag if options.actual_mqa else sin
            local_sinks = layer.attn_sink.cpu() if options.actual_mqa else sinks.cpu()
            if options.actual_mqa:

                def norm(v, w):
                    return (
                        v.float()
                        * torch.rsqrt(v.float().square().mean(-1, keepdim=True) + 1e-20)
                        * w.cpu().float()
                    ).bfloat16()

                def linear(v, w):
                    return torch.nn.functional.linear(
                        v.float(), w.cpu().float()
                    ).bfloat16()

                if layer.fuse_wqa_wkv:
                    low, raw_key = linear(x, layer.wqkv_a.weight).split(
                        (1280, 512), dim=-1
                    )
                else:
                    low = linear(x, layer.wq_a.weight)
                    raw_key = linear(x, layer.wkv.weight)
                ql = norm(low, layer.q_norm.weight)
                q = linear(ql, layer.wq_b.weight).view(-1, 64, 512)
                if layer.q_head_norm:
                    q = (
                        q.float()
                        * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 1e-20)
                    ).bfloat16()
                trig = (rope_cos[fb.positions.cpu()], rope_sin[fb.positions.cpu()])
                q = rope_reference(q, *trig)
                main_k = rope_reference(norm(raw_key, layer.kv_norm.weight), *trig)
            live_slots = slots > 0
            torch.testing.assert_close(
                pool.get_swa_buffer(number).cpu().view(-1, 512)[slots[live_slots]],
                main_k[live_slots],
                atol=0.015 if options.actual_mqa else 0,
                rtol=0.02 if options.actual_mqa else 0,
            )

            def check_attention(
                expected,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                layer=layer,
                output=output,
                number=number,
            ):
                if options.actual_mqa:
                    inverted = rope_reference(
                        expected,
                        rope_cos[fb.positions.cpu()],
                        -rope_sin[fb.positions.cpu()],
                    )
                    weight = layer.wo_a.weight.cpu().float().view(8, 1024, 4096)
                    grouped = torch.einsum(
                        "tgd,grd->tgr", inverted.float().view(-1, 8, 4096), weight
                    ).bfloat16()
                    expected = linear(grouped.flatten(1), layer.wo_b.weight)
                    delta = (output.cpu().float() - expected.float()).double()
                    error = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
                        expected.double()
                    ).clamp_min(1e-20)
                    mqa_errors.append(
                        {
                            "phase": label,
                            "layer": number,
                            "relative_l2": error.item(),
                            "max_abs": delta.abs().max().item(),
                        }
                    )
                    assert error < 0.015, (
                        label,
                        number,
                        "MQALayer relative L2",
                        error.item(),
                    )
                    torch.testing.assert_close(
                        output.cpu(), expected, atol=0.015, rtol=0.06
                    )
                else:
                    torch.testing.assert_close(
                        output.cpu(), expected, atol=0.008, rtol=0.02
                    )

            if r == 0:
                expected = attention_oracle(
                    "swa",
                    [
                        q,
                        pool.get_swa_buffer(number).cpu(),
                        meta.table[: fb.batch_size].cpu(),
                        cu,
                        lengths,
                        local_sinks,
                        meta.window[: len(q)].cpu(),
                    ],
                )
                check_attention(expected)
                continue
            if layer.compressor is not None:
                comp = layer.compressor
                kv = torch.nn.functional.linear(
                    x.float() if r == 2 else x,
                    comp.wkv.weight.cpu().float() if r == 2 else comp.wkv.weight.cpu(),
                )
                scores = (
                    torch.nn.functional.linear(
                        x.float(), comp.wgate.weight.cpu().float()
                    )
                    if r == 2
                    else None
                )
                pending, committed = cpu_state[number]
                # The scheduler-owned prefix is the only length authority.
                committed[req.long()] = meta.starts.cpu()
                latent, _, positions, rope_positions, starts = oracle_prepare(
                    r, kv, scores, comp.norm.weight.cpu(), pending, committed, cu, req
                )
                pending, committed, completion, _, status = oracle_commit(
                    r, kv, scores, pending, committed, cu, req, starts, counts
                )
                assert not status.any()
                cpu_state[number] = (pending, committed)
                safe = rope_positions.clamp_min(0)
                rotated = rope_reference(latent, rope_cos[safe], rope_sin[safe])
                written = (
                    positions if fb.forward_mode.is_target_verify() else completion
                )
                valid = written >= 0
                if fb.forward_mode.is_target_verify():
                    valid &= meta.verify_token_mask.cpu()
                physical = torch.where(valid, slots // r, -1)
                cache = pool.get_key_buffer(number).cpu().view(-1, 512)
                valid = physical >= 0
                torch.testing.assert_close(
                    cache[physical[valid]], rotated[valid], atol=0.02, rtol=0.02
                )
                key = torch.nn.functional.linear(latent, index.wk.weight.cpu())
                normed = (
                    key.float()
                    * torch.rsqrt(key.float().square().mean(-1, keepdim=True) + 1e-20)
                    * index.k_norm.weight.cpu().float()
                ).bfloat16()
                if options.actual_mqa:
                    actual_key = actual_index[(number, "key")].cpu()
                    torch.testing.assert_close(actual_key, normed, atol=0.02, rtol=0.02)
                    normed = actual_key
                key_rotated = rope_reference(normed, rope_cos[safe], rope_sin[safe])
                codes, scale = k_reference(key_rotated)
                item = pool.layer_mapping[number]
                ip = pool.index_pools[r]
                keys = ip.index_k_buffer[item.compress_layer_id].cpu().view(-1, 128)
                ks = ip.index_scale_buffer[item.compress_layer_id].cpu().view(-1)
                checked_k(keys[physical[valid]], codes[valid], key_rotated[valid])
                torch.testing.assert_close(
                    ks[physical[valid]], scale[valid].half(), atol=2e-5, rtol=0.002
                )
                native = backend.sources[number].state
                torch.testing.assert_close(
                    native.committed_lengths.cpu()[: len(committed)], committed
                )
                # Pending payload is meaningful only at odd committed lengths.
                odd = committed % 2 == 1
                torch.testing.assert_close(
                    native.pending.cpu()[: len(committed)][odd],
                    pending[odd],
                    atol=0.001,
                    rtol=0.001,
                )
            ip = pool.index_pools[r]
            local = pool.layer_mapping[number].compress_layer_id
            keys = ip.index_k_buffer[local].cpu().view(-1, 128 // r, 128)
            ks = ip.index_scale_buffer[local].cpu().view(-1, 128 // r)
            query = torch.nn.functional.linear(ql, index.wq_b.weight.cpu()).view(
                -1, 32, 128
            )
            if options.actual_mqa:
                query = actual_index[(number, "query")].cpu().view(-1, 32, 128)
            query = rope_reference(
                query, rope_cos[fb.positions.cpu()], rope_sin[fb.positions.cpu()]
            )
            qc, qs = q_reference(query)
            weight = (
                torch.nn.functional.linear(x, index.weights_proj.weight.cpu()).float()
                * index.head_weight_scale
            ).half()
            if options.actual_mqa:
                weight = (
                    actual_index[(number, "weight")].cpu().float()
                    * index.head_weight_scale
                ).half()
            plan = meta.plans[number]
            mode = (
                "consumer" if plan.mode == 2 else "source" if plan.mode == 1 else "off"
            )
            scores, valid, expected_candidates = qli_oracle(
                qc,
                keys,
                weight,
                qs,
                ks,
                plan.pages.cpu(),
                cu.tolist(),
                (lengths // r).tolist(),
                (lengths % r).tolist(),
                r,
                mode=mode,
                candidates=candidates,
            )
            qli_compare(actual_indices[number], scores, valid)
            if mode == "source":
                candidates = plan.candidate_out.cpu()
                torch.testing.assert_close(candidates, expected_candidates)
            args = [
                q,
                pool.get_swa_buffer(number).cpu(),
                pool.get_key_buffer(number).cpu(),
                actual_indices[number].cpu().unsqueeze(1),
                meta.table[: fb.batch_size].cpu(),
                meta.compressed_table[: fb.batch_size].cpu(),
                cu,
                lengths,
                lengths // r,
                lengths % r,
                meta.window[: len(q)].cpu(),
                local_sinks,
            ]
            check_attention(attention_oracle(f"c{r}", args))
        phases.append(label)
        print("PASS", label, flush=True)

    if options.verify:
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        with torch.inference_mode():
            seed = batch([1] * 8, [1] * 8, False)
            seed_values = inputs(8)
            backend.init_forward_metadata(seed)
            seeded = run(seed, seed_values)
            torch.npu.synchronize()
            check("verify-prefix-prefill", seed, seed_values, seeded)
            prefix = torch.ones(8, dtype=torch.int64)
            prefix[-1] = 0
            positions = (prefix[:, None] + torch.arange(6)[None, :]).flatten().npu()
            ids = torch.ones(48, dtype=torch.int64, device="npu")
            info = DFlashVerifyInput(
                draft_token=ids,
                positions=positions,
                draft_token_num=6,
                live_seq_lens_cpu=prefix,
            )
            fb = ForwardBatch(
                forward_mode=ForwardMode.TARGET_VERIFY,
                batch_size=8,
                input_ids=ids,
                req_pool_indices=requests,
                seq_lens=(prefix + 6).int().npu(),
                out_cache_loc=requests.new_zeros(48),
                seq_lens_sum=int((prefix + 6).sum()),
                seq_lens_cpu=(prefix + 6).int(),
                positions=positions,
                spec_info=info,
            )

            def update_verify():
                fb.seq_lens_cpu = (prefix + 6).int()
                fb.seq_lens.copy_(fb.seq_lens_cpu)
                fb.positions.copy_(
                    (prefix[:, None] + torch.arange(6)[None, :]).flatten()
                )
                fb.out_cache_loc.copy_(
                    torch.cat(
                        [
                            req_pool.req_to_token[request, start : start + 6]
                            if request
                            else requests.new_zeros(6)
                            for request, start in zip(
                                requests.cpu().tolist(), prefix.tolist()
                            )
                        ]
                    )
                )
                backend.init_forward_metadata(fb)

            update_verify()
            assert (
                backend.forward_metadata.plans[2] is backend.forward_metadata.plans[8]
            )
            assert (
                backend.forward_metadata.plans[24] is backend.forward_metadata.plans[28]
            )
            assert (
                backend.forward_metadata.plans[20]
                is not backend.forward_metadata.plans[24]
            )
            value = inputs(48)
            stream = torch.npu.Stream()

            def snapshot():
                return {
                    n: (s.state.pending.clone(), s.state.committed_lengths.clone())
                    for n, s in backend.sources.items()
                }

            def unchanged(before):
                for n, (pending, committed) in before.items():
                    torch.testing.assert_close(
                        backend.sources[n].state.pending, pending, atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        backend.sources[n].state.committed_lengths,
                        committed,
                        atol=0,
                        rtol=0,
                    )

            before = snapshot()
            with torch.npu.stream(stream):
                run(fb, value)
            stream.synchronize()
            unchanged(before)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                out = run(fb, value)
            addresses = {
                n: (p.kv.data_ptr(), p.latent.data_ptr(), p.starts.data_ptr())
                for n, p in backend.forward_metadata.verify_sources.items()
            }
            accept_cases = (
                [1, 1, 1, 1, 1, 1, 1, 0],
                [6, 6, 6, 6, 6, 6, 6, 0],
                [1, 2, 3, 4, 5, 6, 1, 0],
                [6, 5, 4, 3, 2, 1, 6, 0],
                [0, 1, 2, 3, 4, 5, 6, 0],
            )
            commit_graph = None
            for turn, counts in enumerate(accept_cases):
                for dst, src in zip(value, inputs(48)):
                    dst.copy_(src)
                update_verify()
                if turn % 2:
                    fb.seq_lens_cpu = None
                    info.live_seq_lens_cpu = None
                    backend.init_forward_metadata(fb)
                before = snapshot()
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                unchanged(before)
                accepted = torch.tensor(counts, dtype=torch.int32, device="npu")
                statuses = backend.commit_after_verify(accepted, requests)
                if commit_graph is None:
                    commit_graph = backend.forward_metadata.commit_graph
                assert backend.forward_metadata.commit_graph is commit_graph
                torch.npu.synchronize()
                assert all(
                    bool((status.cpu() == 0).all()) for status in statuses.values()
                )
                check(f"verify-graph-{turn}", fb, value, out, accepted)
                for n, p in backend.forward_metadata.verify_sources.items():
                    assert addresses[n] == (
                        p.kv.data_ptr(),
                        p.latent.data_ptr(),
                        p.starts.data_ptr(),
                    )
                prefix.add_(torch.tensor(counts, dtype=torch.int64))
                # Only six verified inputs can commit. The bonus sample has
                # never passed a target projection and must remain uncommitted.
                for source in backend.sources.values():
                    torch.testing.assert_close(
                        source.state.committed_lengths.cpu()[requests.cpu()], prefix
                    )
            # Real NPU replay_fb_view keeps raw live locations/spec metadata
            # while its query/request buffers retain the captured B8 grid.
            for dst, src in zip(value, inputs(48)):
                dst.copy_(src)
            update_verify()
            fb.out_cache_loc = fb.out_cache_loc[:42]
            fb.seq_lens_cpu[-1] = 1
            info.live_seq_lens_cpu = prefix[:7]
            backend.init_forward_metadata(fb)
            assert bool((backend.forward_metadata.full_slots[-6:].cpu() == 0).all())
            torch.testing.assert_close(backend.forward_metadata.starts.cpu(), prefix)
            # The capture/dummy path may have no explicit live mirror. The
            # expanded CPU end lengths must recover the same committed prefix.
            info.live_seq_lens_cpu = None
            backend.init_forward_metadata(fb)
            torch.testing.assert_close(backend.forward_metadata.starts.cpu(), prefix)
            before = snapshot()
            graph.replay()
            torch.npu.synchronize()
            unchanged(before)
            try:
                backend.commit_after_verify(
                    torch.full((7,), 7, dtype=torch.int32, device="cpu")
                )
                raise AssertionError(
                    "sampled bonus was accepted as a seventh verified input"
                )
            except ValueError:
                unchanged(before)
            accepted = torch.ones(7, dtype=torch.int32, device="npu")
            statuses = backend.commit_after_verify(accepted)
            torch.npu.synchronize()
            assert all(bool((status.cpu() == 0).all()) for status in statuses.values())
            padded = torch.cat((accepted.cpu(), torch.zeros(1, dtype=torch.int32)))
            check("verify-graph-raw-padding", fb, value, out, padded)
            print(
                json.dumps(
                    {
                        "status": "passed",
                        "target_verify": True,
                        "batch": 8,
                        "rows": 48,
                        "accepted_inputs": accept_cases,
                        "phases": phases,
                        "layers": list(layer_ids),
                        "max_relative_l2": max(v["relative_l2"] for v in mqa_errors),
                    }
                )
            )
        return

    with torch.inference_mode():
        fb = batch([3, 2], [3, 2], False)
        value = inputs(5)
        backend.init_forward_metadata(fb)
        out = run(fb, value)
        torch.npu.synchronize()
        check("prefill", fb, value, out)
        fb = batch([4, 3], [1, 1], True)
        value = inputs(2)
        backend.init_forward_metadata(fb)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            run(fb, value)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            out = run(fb, value)
        for turn in range(3):
            fresh = inputs(2)
            for dst, src in zip(value, fresh):
                dst.copy_(src)
            if turn:
                fb.seq_lens_cpu.add_(1)
                fb.positions.add_(1)
                if turn == 1:
                    # Move both requests' active logical page to spare physical
                    # pages. Copy verified prefixes and update the live table;
                    # the captured graph must not retain the old page IDs.
                    buffers = list(pool.swa_kv_pool.kv_buffer)
                    for p in pool.kv_pools.values():
                        buffers.extend(p.kv_buffer)
                    for p in pool.index_pools.values():
                        buffers.extend(p.index_k_buffer)
                        buffers.extend(p.index_scale_buffer)
                    for old, new in ((1, 17), (9, 25)):
                        for cache in buffers:
                            cache[new].copy_(cache[old])
                    for req, page in ((1, 17), (2, 25)):
                        req_pool.req_to_token[req, :128] = torch.arange(
                            page * 128, (page + 1) * 128, device="npu"
                        )
                fb.out_cache_loc = torch.stack(
                    [
                        req_pool.req_to_token[req, pos]
                        for req, pos in zip((1, 2), fb.positions)
                    ]
                )
            if turn:
                backend.init_forward_metadata(fb)
            graph.replay()
            torch.npu.synchronize()
            check(f"decode-graph-{turn}", fb, value, out)
        # Reuse the two-row capture with one real request and one reserved
        # scheduler dummy. Dummies must not advance real or slot-zero state.
        requests[1] = 0
        fb.seq_lens_cpu.copy_(torch.tensor([7, 1], dtype=torch.int32))
        fb.positions.copy_(torch.tensor([6, 0], dtype=torch.int64))
        fb.out_cache_loc = torch.stack(
            (req_pool.req_to_token[1, 6], requests.new_zeros(()))
        )
        for dst, src in zip(value, inputs(2)):
            dst.copy_(src)
        backend.init_forward_metadata(fb)
        graph.replay()
        torch.npu.synchronize()
        check("decode-graph-padding", fb, value, out)

        # An idle attention-DP rank replays the same collective graph with
        # captured query rows and an empty runtime out_cache_loc tensor.
        requests.zero_()
        fb.seq_lens_cpu.fill_(1)
        fb.positions.zero_()
        fb.out_cache_loc = requests.new_empty(0)
        caches = list(pool.swa_kv_pool.kv_buffer)
        for subpool in pool.kv_pools.values():
            caches.extend(subpool.kv_buffer)
        for subpool in pool.index_pools.values():
            caches.extend(subpool.index_k_buffer)
            caches.extend(subpool.index_scale_buffer)
        before_caches = [cache.clone() for cache in caches]
        before_states = [
            (
                source.state,
                source.state.pending[: pool.num_req_slots].clone(),
                source.state.committed_lengths[: pool.num_req_slots].clone(),
            )
            for source in backend.sources.values()
        ]
        backend.init_forward_metadata(fb)
        assert not backend.forward_metadata.accepted.any()
        assert (backend.forward_metadata.full_slots == -1).all()
        assert (backend.forward_metadata.swa_slots == -1).all()
        graph.replay()
        torch.npu.synchronize()
        for cache, before in zip(caches, before_caches):
            torch.testing.assert_close(
                cache.view(torch.uint8), before.view(torch.uint8), rtol=0, atol=0
            )
        for state, pending, lengths in before_states:
            torch.testing.assert_close(
                state.pending[: pool.num_req_slots], pending, rtol=0, atol=0
            )
            torch.testing.assert_close(
                state.committed_lengths[: pool.num_req_slots], lengths, rtol=0, atol=0
            )
        phases.append("decode-graph-idle-no-cache-or-request-mutation")

        requests.copy_(requests.new_tensor([1, 2]))
        fb.seq_lens_cpu.copy_(torch.tensor([8, 6], dtype=torch.int32))
        fb.positions.copy_(fb.positions.new_tensor([7, 5]))
        fb.out_cache_loc = torch.stack(
            [req_pool.req_to_token[req, pos] for req, pos in zip((1, 2), fb.positions)]
        )
        for dst, src in zip(value, inputs(2)):
            dst.copy_(src)
        backend.init_forward_metadata(fb)
        graph.replay()
        torch.npu.synchronize()
        check("decode-graph-reactivated", fb, value, out)
    print(
        json.dumps(
            {
                "status": "passed",
                "phases": phases,
                "layers": [0, 2, 20, 24],
                "actual_mqa": options.actual_mqa,
                "max_relative_l2": max(
                    (v["relative_l2"] for v in mqa_errors), default=0
                ),
                "mqa_errors": mqa_errors,
            }
        )
    )


if __name__ == "__main__":
    main()

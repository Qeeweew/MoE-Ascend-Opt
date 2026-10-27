"""Actual SGLang Engram interfaces, checkpoint rows and changed-input Graphs.

Run with MOE_DSV41_910B=1 and one assigned visible NPU. This test samples real
table rows instead of allocating the two full 188.8-GiB tables; full-table
registration is separately exercised by model loading.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from moe_ascend_npu.patches.dsv41_engram import apply


def checkpoint_rows(model, layer, rows):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    result = []
    for kind, columns in (("weight", 256), ("scale", 8)):
        key = f"layers.{layer}.engram.embed.{kind}"
        with (model / index[key]).open("rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(size))
            spec = header[key]
            assert spec["shape"][1] == columns
            base = 8 + size + spec["data_offsets"][0]
            data = bytearray()
            for row in rows:
                file.seek(base + row * columns)
                payload = file.read(columns)
                assert len(payload) == columns
                data.extend(payload)
        result.append(
            torch.frombuffer(data, dtype=torch.uint8).view(len(rows), columns)
        )
    return result


def decode(codes, scales):
    values = codes.view(torch.float8_e4m3fn).float()
    scale = torch.ldexp(torch.ones(scales.shape), scales.int() - 127)
    scale[scales == 255] = float("nan")
    return (values * scale.repeat_interleave(32, -1)).bfloat16()


def tables(model, records):
    from sglang.srt.layers.engram import EngramEmbedding
    from sglang.srt.runtime_context import get_parallel

    config = json.loads((model / "config.json").read_text())["text_config"]
    for layer, vocabulary in zip(
        config["engram_layer_ids"], config["engram_num_embeddings"]
    ):
        # Include addresses beyond 2 GiB and at the original table's final row.
        sampled = [
            0,
            1,
            31,
            32,
            8388609,
            vocabulary // 2,
            vocabulary - 2,
            vocabulary - 1,
        ]
        codes, scales = checkpoint_rows(model, layer, sampled)
        with (
            get_parallel().override(tp_size=1, tp_rank=0, tp_group=None),
            torch.device("npu:0"),
        ):
            embed = EngramEmbedding(len(sampled), 256, layer)
        codes_pointer, scales_pointer = embed.weight.data_ptr(), embed.scale.data_ptr()
        embed.weight.weight_loader(embed.weight, codes.view(torch.float8_e4m3fn))
        embed.scale.weight_loader(embed.scale, scales.view(torch.float8_e8m0fnu))
        embed.finish_load(f"sample layer {layer}")
        embed.to("npu", dtype=torch.bfloat16)
        assert embed.weight.device.type == embed.scale.device.type == "cpu"
        assert (
            embed.weight.data_ptr() == codes_pointer
            and embed.scale.data_ptr() == scales_pointer
        )
        expected_table = decode(codes, scales)
        ids = torch.arange(24, device="npu", dtype=torch.int64).reshape(1, 24) % len(
            sampled
        )
        torch.testing.assert_close(
            embed(ids).cpu(), expected_table[ids.cpu()], rtol=0, atol=0, equal_nan=True
        )
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            embed(ids)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = embed(ids)
        for turn in range(4):
            new_ids = (torch.arange(24).reshape(1, 24) + turn * 3) % len(sampled)
            ids.copy_(new_ids)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(
                output.cpu(), expected_table[new_ids], rtol=0, atol=0, equal_nan=True
            )
        records.append(
            {
                "kind": "checkpoint_host_table",
                "layer": layer,
                "source_rows": sampled,
                "stored_bytes": len(sampled) * 264,
                "graph_replays": 4,
                "status": "passed",
            }
        )
        del output, graph
        embed.host_table.close()


def make_hasher(arrays, device):
    from sglang.srt.layers.engram import EngramHasher

    obj = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(obj)
    obj.max_ngram_size, obj.pad_id = 4, arrays["pad_id"]
    obj.image_token_id = arrays["image_id"]
    for field in ("token_map", "multipliers", "primes", "offsets"):
        obj.register_buffer(
            field, torch.as_tensor(arrays[field], dtype=torch.int64), persistent=False
        )
    obj.history = None
    obj.init_history(8, device)
    return obj


def batch(mode, ids, slots, *, lengths=None, prefixes=None, block=None, outloc=None):
    requests = len(slots)
    if lengths is None:
        lengths = [block or 1] * requests
    prefixes = prefixes or [0] * requests
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefixes, lengths)])
    positions = torch.cat(
        (positions, torch.zeros(ids.numel() - positions.numel(), dtype=torch.int64))
    )
    return SimpleNamespace(
        forward_mode=mode,
        positions=positions.to(ids.device),
        req_pool_indices=torch.tensor(slots, dtype=torch.int32, device=ids.device),
        out_cache_loc=(
            torch.ones(ids.numel(), dtype=torch.int64, device=ids.device)
            if outloc is None
            else torch.tensor(outloc, dtype=torch.int64, device=ids.device)
        ),
        extend_seq_lens=torch.tensor(lengths, dtype=torch.int32, device=ids.device),
        extend_seq_lens_cpu=lengths,
        extend_start_loc=torch.tensor(
            starts[:-1], dtype=torch.int32, device=ids.device
        ),
        engram_history=None,
        spec_info=SimpleNamespace(draft_token_num=block),
    )


def hashing(model, records):
    from sglang.srt.managers.schedule_batch import ForwardMode

    from deepseek_v4_1_kernels.ops import HashParameters

    arrays = HashParameters.model_arrays(model)
    device, cpu = make_hasher(arrays, "npu:0"), make_hasher(arrays, "cpu")
    initial = torch.randint(0, 1000, (8, 3), dtype=torch.int32)
    cpu.history[:8].copy_(initial)
    device.history[:8].copy_(initial)
    for lengths, prefixes, slots in (
        ([2, 0, 4], [0, 2, 6], [0, 1, 2]),
        ([1, 5], [10, 20], [2, 4]),
    ):
        ids = torch.randint(0, 1000, (sum(lengths) + 2,), dtype=torch.int64)
        outloc = list(range(1, sum(lengths) + 1)) + [0, 0]
        c = batch(
            ForwardMode.EXTEND,
            ids,
            slots,
            lengths=lengths,
            prefixes=prefixes,
            outloc=outloc,
        )
        d = batch(
            ForwardMode.EXTEND,
            ids.npu(),
            slots,
            lengths=lengths,
            prefixes=prefixes,
            outloc=outloc,
        )
        supplied = torch.randint(0, 1000, (len(slots), 3), dtype=torch.int32)
        c.engram_history, d.engram_history = supplied, supplied.npu()
        torch.testing.assert_close(
            device(ids.npu(), d).cpu(), cpu(ids, c), rtol=0, atol=0
        )
        torch.testing.assert_close(
            device.history[:8].cpu(), cpu.history[:8], rtol=0, atol=0
        )
        records.append(
            {
                "kind": "hash_extend",
                "lengths": lengths,
                "padding_tokens": 2,
                "status": "passed",
            }
        )
    ids = torch.randint(0, 1000, (6,), dtype=torch.int64)
    slots = [0, 2, 4, 6, 0, 0]
    d = batch(
        ForwardMode.DECODE,
        ids.npu(),
        slots,
        prefixes=[9] * 6,
        outloc=[1, 2, 3, 4, 0, 0],
    )
    c = batch(
        ForwardMode.DECODE, ids, slots, prefixes=[9] * 6, outloc=[1, 2, 3, 4, 0, 0]
    )
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        device(ids.npu(), d)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    dids = ids.npu()
    with torch.npu.graph(graph, stream=stream):
        result = device(dids, d)
    cpu.history.copy_(device.history.cpu())
    for turn in range(5):
        ids = torch.randint(0, 1000, (6,), dtype=torch.int64)
        if turn == 2:
            ids[1] = arrays["image_id"]
        dids.copy_(ids)
        graph.replay()
        torch.npu.synchronize()
        # Upstream's CPU fallback leaves padded hash values unspecified. The
        # native kernel hashes PAD for inactive rows; compare live rows and
        # separately verify that padding never commits a live request slot.
        torch.testing.assert_close(result[:4].cpu(), cpu(ids, c)[:4], rtol=0, atol=0)
        torch.testing.assert_close(
            device.history[:8].cpu(), cpu.history[:8], rtol=0, atol=0
        )
    records.append(
        {
            "kind": "hash_decode_graph",
            "tokens": 6,
            "padding_tokens": 2,
            "graph_replays": 5,
            "status": "passed",
        }
    )
    del result, graph
    # Target verify reads every draft's predecessor but commits only accepted
    # prefixes afterwards, including the anchor and excluding the bonus.
    ids = torch.randint(0, 1000, (12,), dtype=torch.int64)
    c = batch(ForwardMode.TARGET_VERIFY, ids, [0, 2], prefixes=[12, 12], block=6)
    d = batch(ForwardMode.TARGET_VERIFY, ids.npu(), [0, 2], prefixes=[12, 12], block=6)
    torch.testing.assert_close(device(ids.npu(), d).cpu(), cpu(ids, c), rtol=0, atol=0)
    accepted = torch.tensor([1, 5], dtype=torch.int32)
    slots = torch.tensor([0, 2], dtype=torch.int32)
    cpu.commit_after_verify(ids.view(2, 6), slots, accepted)
    device.commit_after_verify(ids.npu().view(2, 6), slots.npu(), accepted.npu())
    torch.testing.assert_close(
        device.history[:8].cpu(), cpu.history[:8], rtol=0, atol=0
    )
    records.append(
        {
            "kind": "hash_verify_commit",
            "block": 6,
            "accepted": [1, 5],
            "status": "passed",
        }
    )


def gating(records):
    from sglang.srt.layers.engram import engram_gate

    from deepseek_v4_1_kernels.tests.references.engram_hash import oracle_gate

    x = torch.randn(6, 4, 5120).bfloat16()
    kv = torch.randn(6, 25600).bfloat16()
    qw, kw = torch.randn(4, 5120).bfloat16(), torch.randn(4, 5120).bfloat16()
    nx, nkv, nq, nk = (t.npu() for t in (x, kv, qw, kw))
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        engram_gate(nx, nkv, nq, nk, 1e-20, 1e-6)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = engram_gate(nx, nkv, nq, nk, 1e-20, 1e-6)
    for turn in range(4):
        x = torch.randn_like(x)
        kv = torch.randn_like(kv)
        nx.copy_(x)
        nkv.copy_(kv)
        graph.replay()
        torch.npu.synchronize()
        expected = oracle_gate(x, kv, qw, kw, torch.ones(6, dtype=torch.int32))
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0.015625)
    records.append(
        {
            "kind": "engram_gate_graph",
            "tokens": 6,
            "graph_replays": 4,
            "status": "passed",
        }
    )


def full_forward(model, records):
    """Real Engram.forward, real WKV/q/k checkpoint weights and host rows."""
    from safetensors import safe_open
    from sglang.srt.layers.engram import Engram, EngramLayout
    from sglang.srt.runtime_context import get_parallel

    from deepseek_v4_1_kernels.ops import FP8Weight
    from deepseek_v4_1_kernels.tests.references.engram_hash import oracle_gate

    config = SimpleNamespace(
        **json.loads((model / "config.json").read_text())["text_config"]
    )
    original = EngramLayout.from_config(config)
    # Preserve the model's hash-head and projection dimensions. Compact only
    # the table for this test, retaining original checkpoint rows verbatim.
    layout = EngramLayout(
        max_ngram_size=original.max_ngram_size,
        layer_ids=original.layer_ids,
        num_embeddings=(8, 8),
        primes=original.primes,
        n_heads=original.n_heads,
        head_dim=original.head_dim,
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            get_parallel().override(tp_size=1, tp_rank=0, tp_group=None),
            torch.device("npu:0"),
        ):
            module = Engram(config, 1, layout, quant_config=None)
    finally:
        torch.set_default_dtype(previous)
    codes, scales = checkpoint_rows(model, 1, list(range(8)))
    module.embed.weight.weight_loader(module.embed.weight, codes)
    module.embed.scale.weight_loader(module.embed.scale, scales)
    module.embed.finish_load("full forward sampled layer 1")
    converter = FP8Weight()
    converter.load_safetensors(
        model, "layers.1.engram.wkv.weight", out=module.wkv.weight.data
    )
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for name in ("q_weight", "k_weight"):
        key = f"layers.1.engram.{name}"
        with safe_open(model / index[key], framework="pt", device="cpu") as checkpoint:
            getattr(module, name).data.copy_(checkpoint.get_tensor(key))
    cpu_weight = module.wkv.weight.cpu().float()
    cpu_q, cpu_k = module.q_weight.cpu(), module.k_weight.cpu()
    decoded = decode(codes, scales)
    ids = torch.randint(0, 8, (6, 24), device="npu", dtype=torch.int64)
    hidden = torch.randn((6, 4, 5120), device="npu", dtype=torch.bfloat16)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        module(hidden, ids)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = module(hidden, ids)
    for _ in range(3):
        ids.random_(0, 8)
        hidden.normal_()
        graph.replay()
        torch.npu.synchronize()
        embedded = decoded[ids.cpu()].flatten(-2)
        kv = torch.nn.functional.linear(embedded.float(), cpu_weight).bfloat16()
        expected = oracle_gate(
            hidden.cpu(), kv, cpu_q, cpu_k, torch.ones(6, dtype=torch.int32)
        )
        # GEMM accumulation orders differ. Keep the output error relative to
        # the signal, while individual host decode/hash contracts are exact.
        difference = (result.cpu().float() - expected.float()).abs()
        normalized = difference.norm() / expected.float().norm().clamp_min(1e-10)
        assert normalized < 0.008, (float(normalized), float(difference.max()))
    records.append(
        {
            "kind": "sglang_engram_forward_checkpoint_graph",
            "tokens": 6,
            "graph_replays": 3,
            "relative_l2": float(normalized),
            "status": "passed",
        }
    )
    del result, graph
    module.embed.host_table.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ["MOE_DSV41_910B"] = "1"
    torch.set_num_threads(1)
    apply()
    records = []
    tables(args.model, records)
    hashing(args.model, records)
    gating(records)
    full_forward(args.model, records)
    report = {"status": "passed", "full_table_registered": False, "cases": records}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Projected C1/C2 -> Index K / BF16 KV publication -> QLI -> BF16 MLA.

This is an operator integration test, not a SGLang backend or speculative
scheduler. Physical slots and length metadata are explicit scheduler inputs.
Synthetic trig caches are explicit operator inputs: no model theta/YaRN policy
is inferred. --cpu-only checks the fixtures and independent formulas without
initializing an NPU. No compilation is performed by this test.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from deepseek_v4_1_kernels.paths import ROOT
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
    scatter_reference,
)
from deepseek_v4_1_kernels.tests.references.qli import compare as compare_indices
from deepseek_v4_1_kernels.tests.references.qli import oracle as qli_oracle

T = 6
SLOT = 2


def gather_reference(cos, sin, positions, slots=None):
    valid = (positions >= 0) & (positions < len(cos))
    c, s = torch.ones(len(positions), 32), torch.zeros(len(positions), 32)
    c[valid], s[valid] = cos[positions[valid]], sin[positions[valid]]
    safe = torch.where(valid, slots, -1) if slots is not None else None
    return c, s, valid.int(), safe


def physical_slots(positions, table, page_size):
    result = torch.full_like(positions, -1)
    for row, position in enumerate(positions.tolist()):
        if position >= 0:
            result[row] = (
                int(table[0, position // page_size]) * page_size + position % page_size
            )
    return result


def scenario(ratio, start, seed, *, accepted=T, baseline=None):
    """All histories use the same physical layout for index and main long KV."""
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g)

    page_size = 128 // ratio
    table = torch.roll(torch.arange(32, dtype=torch.int32), 7).reshape(1, 32)
    swa_table = torch.arange(31, -1, -1, dtype=torch.int32).reshape(1, 32)
    positions = torch.arange(start, start + T, dtype=torch.int64)
    completion = positions.clone()
    if ratio == 2:
        completion[positions % 2 == 0] = -1
    logical = torch.where(completion >= 0, completion // ratio, -1)
    # Frequencies, phases and amplitude are arbitrary declared test inputs.
    # They deliberately distinguish adjacent positions; they are not a model
    # rotary-embedding generator or an interpretation of checkpoint config.
    frequency = torch.linspace(0.071, 1.131, 32, dtype=torch.float64)
    phase = (
        torch.arange(4096, dtype=torch.float64)[:, None] * frequency
        + frequency.square()
    )
    cos, sin = (phase.cos() * 1.07).float(), (phase.sin() * 1.07).float()
    weight = torch.zeros(128, 512, dtype=torch.bfloat16)
    for column in range(128):
        weight[column, column] = 1
        weight[column, 128 + column] = 0.5
        weight[column, 256 + column] = -0.25
        weight[column, 384 + column] = 0.125
    if baseline is None:
        pending = randn(4, 2, 512)
        lengths = torch.tensor([5, 9, start, 11], dtype=torch.int64)
        swa = (randn(32, 128, 512) * 0.3).bfloat16()
        cmp = (randn(32, page_size, 512) * 0.3).bfloat16()
        ki = torch.randint(
            -127, 128, (32, page_size, 128), generator=g, dtype=torch.int8
        )
        ks = (torch.rand(32, page_size, generator=g) * 0.02 + 0.001).half()
    else:
        pending, lengths, swa, cmp, ki, ks = (x.clone() for x in baseline)
        assert int(lengths[SLOT]) == start
    return dict(
        ratio=ratio,
        start=start,
        seed=seed,
        pending=pending,
        lengths=lengths,
        kv=randn(T, 512).to(torch.bfloat16 if ratio == 1 else torch.float32),
        scores=randn(T, 512) * 3 if ratio == 2 else None,
        gamma=(torch.arange(512) % 3 * 0.125 + 0.875).float(),
        norm_weight=(torch.arange(128) % 3 * 0.125 + 0.875).bfloat16(),
        index_weight=weight,
        cos=cos,
        sin=sin,
        positions=positions,
        slots=physical_slots(logical, table, page_size),
        swa_slots=physical_slots(positions, swa_table, 128),
        q=(randn(T, 64, 512) * 0.6).bfloat16(),
        iq=(randn(T, 32, 128) * 0.6).bfloat16(),
        swa_values=(randn(T, 512) * 0.3).bfloat16(),
        weights=(torch.rand(T, 32, generator=g) * 0.5 + 0.1).half(),
        swa=swa,
        cmp=cmp,
        ki=ki,
        ks=ks,
        table=table,
        swa_table=swa_table,
        cu=torch.tensor([0, T], dtype=torch.int32),
        ids=torch.tensor([SLOT], dtype=torch.int32),
        accepted=torch.tensor([accepted], dtype=torch.int32),
        length=torch.tensor([start + T], dtype=torch.int32),
        cmplen=torch.tensor([(start + T) // ratio], dtype=torch.int32),
        residual=torch.tensor([(start + T) % ratio], dtype=torch.int32),
        window=torch.zeros(T, 1, dtype=torch.int32),
        sinks=randn(64),
    )


def reference(c, *, full=True):
    prepared = oracle_prepare(
        c["ratio"],
        c["kv"],
        c["scores"],
        c["gamma"],
        c["pending"],
        c["lengths"],
        c["cu"],
        c["ids"],
    )
    latent, pool, completion, rope_positions, starts = prepared
    committed = oracle_commit(
        c["ratio"],
        c["kv"],
        c["scores"],
        c["pending"],
        c["lengths"],
        c["cu"],
        c["ids"],
        starts,
        c["accepted"],
    )
    pending, lengths, accepted_positions, accepted_rope, status = committed
    trig = gather_reference(c["cos"], c["sin"], accepted_rope, c["slots"])
    # wk and k_norm consume normalized *pre-RoPE* compressor latent.
    projected = (latent.float() @ c["index_weight"].float().T).bfloat16()
    normal = (
        projected.float()
        * torch.rsqrt(projected.float().square().mean(-1, keepdim=True) + 1e-20)
        * c["norm_weight"].float()
    ).bfloat16()
    key = rope_reference(normal, *trig[:2])
    codes, scales = k_reference(key)
    long_kv = rope_reference(latent, *trig[:2])
    cmp = scatter_reference(c["cmp"], long_kv, trig[3])
    ki = scatter_reference(c["ki"], codes, trig[3])
    ks = scatter_reference(c["ks"][..., None], scales.half()[:, None], trig[3]).squeeze(
        -1
    )
    out = dict(
        latent=latent,
        pool=pool,
        completion=completion,
        rope_positions=rope_positions,
        starts=starts,
        pending=pending,
        lengths=lengths,
        accepted_positions=accepted_positions,
        accepted_rope=accepted_rope,
        status=status,
        trig=trig,
        projected=projected,
        normal=normal,
        key=key,
        codes=codes,
        scales=scales,
        long_kv=long_kv,
        cmp=cmp,
        ki=ki,
        ks=ks,
        swa=c["swa"].clone(),
    )
    if not full:
        return out
    assert int(c["accepted"][0]) == T, (
        "formal-cache attention fixture requires all six accepted"
    )
    qt = gather_reference(c["cos"], c["sin"], c["positions"])
    iq = rope_reference(c["iq"], *qt[:2])
    qcodes, qscales = q_reference(iq)
    query = rope_reference(c["q"], *qt[:2])
    swa_values = rope_reference(c["swa_values"], *qt[:2])
    swa = scatter_reference(c["swa"], swa_values, c["swa_slots"])
    scores, valid, _ = qli_oracle(
        qcodes,
        ki,
        c["weights"],
        qscales,
        ks,
        c["table"],
        c["cu"].tolist(),
        c["cmplen"].tolist(),
        c["residual"].tolist(),
        c["ratio"],
    )
    indices = torch.full((T, 512), -1, dtype=torch.int32)
    for row, count in enumerate(valid):
        indices[row, : min(512, count)] = (
            scores[row][:count].argsort(descending=True, stable=True)[:512].int()
        )
    args = [
        query,
        swa.unsqueeze(2),
        cmp.unsqueeze(2),
        indices.view(T, 1, 512),
        c["swa_table"],
        c["table"],
        c["cu"],
        c["length"],
        c["cmplen"],
        c["residual"],
        c["window"],
        c["sinks"],
    ]
    attention = attention_oracle("c" + str(c["ratio"]), args)
    out.update(
        qtrig=qt,
        iq=iq,
        qcodes=qcodes,
        qscales=qscales,
        query=query,
        swa_values=swa_values,
        swa=swa,
        indices=indices,
        attention=attention,
        inverse=rope_reference(attention, *qt[:2], inverse=True),
    )
    return out


def baseline(r):
    return [r[x] for x in ("pending", "lengths", "swa", "cmp", "ki", "ks")]


def cpu_checks(records):
    for ratio in (1, 2):
        for start in (127, 258):
            c = scenario(ratio, start, 3100 + start + ratio)
            r = reference(c)
            live = r["completion"] >= 0
            assert torch.equal(
                r["rope_positions"][live], r["completion"][live] - ratio + 1
            )
            assert torch.equal(
                r["trig"][3][~live], torch.full_like(r["trig"][3][~live], -1)
            )
            if ratio == 2:
                assert bool((r["rope_positions"][live] % 2 == 0).all())
                wrong = gather_reference(c["cos"], c["sin"], r["accepted_positions"])
                wrong_key = rope_reference(r["normal"], *wrong[:2])
                assert (
                    float(
                        (wrong_key[live].float() - r["key"][live].float()).abs().max()
                    )
                    > 0.1
                )
            wrong_projected = (
                r["long_kv"].float() @ c["index_weight"].float().T
            ).bfloat16()
            assert (
                float(
                    (wrong_projected[live].float() - r["projected"][live].float())
                    .abs()
                    .max()
                )
                > 0.1
            )
            assert torch.isfinite(r["inverse"]).all()
            records.append(
                {
                    "case": f"C{ratio}/start{start}/CPU-formulas-and-order-sensitivity",
                    "status": "passed",
                }
            )
    history = None
    start = 126
    prior_rejected_completion = None
    for step, keep in enumerate((0, 1, 1, 3, 1, 6)):
        c = scenario(2, start, 6000 + step, accepted=keep, baseline=history)
        r = reference(c, full=False)
        if keep == 0 or (keep == 1 and start % 2 == 0):
            for key in ("cmp", "ki", "ks"):
                assert torch.equal(r[key], c[key]), (
                    "incomplete/rejected rows must not publish"
                )
        if step in (2, 4):
            # A bonus at the odd position completes the previously accepted
            # even token. Rejected proposal values from the prior verify differ.
            assert start % 2 and int(r["accepted_positions"][0]) == start
            assert int(r["accepted_rope"][0]) == start - 1
            assert not torch.equal(r["latent"][0], prior_rejected_completion)
        rejected = [row for row in range(keep, T) if int(r["completion"][row]) >= 0]
        prior_rejected_completion = r["latent"][rejected[0]] if rejected else None
        history = baseline(r)
        start += keep
        records.append(
            {"case": f"C2/CPU-transaction{step}/accept{keep}", "status": "passed"}
        )


class Chain:
    """Caller-owned stable storage. All launch-time outputs are preallocated."""

    def __init__(self, runtime, ratio, args):
        from deepseek_v4_1_kernels.ops.attention import SparseAttention
        from deepseek_v4_1_kernels.ops.compressor import (
            CompressorState,
            ProjectedCompressor,
        )
        from deepseek_v4_1_kernels.ops.elementwise import RMSNorm
        from deepseek_v4_1_kernels.ops.position_quant import PositionQuant, RopeTables
        from deepseek_v4_1_kernels.ops.projection import DenseProjection, repack_linear
        from deepseek_v4_1_kernels.ops.qli import QLIPlan

        self.ratio = ratio
        self.repack = repack_linear
        c = scenario(ratio, 127, 1)
        self.d = {
            name: value.npu()
            for name, value in c.items()
            if isinstance(value, torch.Tensor)
        }
        if ratio == 1:
            self.d["scores"] = None
        self.state = CompressorState(self.d["pending"], self.d["lengths"])
        self.compressor = ProjectedCompressor(
            ratio,
            self.d["gamma"],
            self.state,
            library=args.native / "libdsv41_kernels.so",
        )
        self.position = PositionQuant(device="npu:0", library_dir=args.native)
        self.projection = DenseProjection(runtime, args.index_projection)
        assert (
            self.projection.columns == 128 and self.projection.dtype == torch.bfloat16
        )
        self.norm = RMSNorm(runtime, args.index_norm)
        self.attention = SparseAttention(
            runtime, args.artifacts / f"c{ratio}" / "sparse_mla.so"
        )
        self.indexer = QLIPlan(
            [0, T],
            c["cmplen"],
            c["table"],
            ratio=ratio,
            residual=c["residual"],
            page_size=128 // ratio,
            library_dir=args.native,
        )
        self.packed_weight = repack_linear(c["index_weight"]).npu()

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device="npu")

        self.o = {
            name: empty(shape, dtype)
            for name, shape, dtype in (
                ("latent", (T, 512), torch.bfloat16),
                ("pool", (T, 512), torch.float32),
                ("completion", (T,), torch.int64),
                ("rope_positions", (T,), torch.int64),
                ("starts", (1,), torch.int64),
                ("accepted_positions", (T,), torch.int64),
                ("accepted_rope", (T,), torch.int64),
                ("status", (1,), torch.int32),
                ("projected", (T, 128), torch.bfloat16),
                ("normal", (T, 128), torch.bfloat16),
                ("key", (T, 128), torch.bfloat16),
                ("codes", (T, 128), torch.int8),
                ("scales", (T,), torch.float32),
                ("long_kv", (T, 512), torch.bfloat16),
                ("qcodes", (T, 32, 128), torch.int8),
                ("qscales", (T, 32), torch.float16),
                ("query", (T, 64, 512), torch.bfloat16),
                ("swa_values", (T, 512), torch.bfloat16),
                ("attention", (T, 64, 512), torch.bfloat16),
                ("inverse", (T, 64, 512), torch.bfloat16),
            )
        }

        def trig(with_slots):
            return RopeTables(
                empty((T, 32), torch.float32),
                empty((T, 32), torch.float32),
                empty((T,), torch.int32),
                empty((T,), torch.int64) if with_slots else None,
            )

        self.trig, self.qtrig = trig(True), trig(False)
        self.attention_args = [
            self.o["query"],
            self.d["swa"].unsqueeze(2),
            self.d["cmp"].unsqueeze(2),
            self.indexer.indices.view(T, 1, 512),
            self.d["swa_table"],
            self.d["table"],
            self.d["cu"],
            self.d["length"],
            self.d["cmplen"],
            self.d["residual"],
            self.d["window"],
            self.d["sinks"],
        ]

    def load(self, c):
        for name, dst in self.d.items():
            if dst is not None:
                dst.copy_(c[name])
        self.packed_weight.copy_(self.repack(c["index_weight"]))
        self.indexer.update([0, T], c["cmplen"], residual=c["residual"])

    def publish(self):
        d, o = self.d, self.o
        p = self.compressor.prepare(
            d["kv"],
            d["scores"],
            d["cu"],
            d["ids"],
            out=o["latent"],
            pooled=o["pool"],
            positions=o["completion"],
            rope_positions=o["rope_positions"],
            starts=o["starts"],
        )
        self.compressor.commit(
            p,
            d["accepted"],
            positions=o["accepted_positions"],
            rope_positions=o["accepted_rope"],
            status=o["status"],
        )
        self.position.gather_cos_sin(
            d["cos"], d["sin"], o["accepted_rope"], slots=d["slots"], out=self.trig
        )
        self.projection(o["latent"], self.packed_weight, out=o["projected"])
        self.norm(o["projected"], d["norm_weight"], out=o["normal"])
        self.position.rope(o["normal"], self.trig.cos, self.trig.sin, out=o["key"])
        self.position.quantize_key(o["key"], out=o["codes"], scale_out=o["scales"])
        self.position.scatter_index(
            o["codes"], o["scales"], self.trig.slots, d["ki"], d["ks"]
        )
        self.position.rope(o["latent"], self.trig.cos, self.trig.sin, out=o["long_kv"])
        self.position.scatter_bf16(o["long_kv"], self.trig.slots, d["cmp"])

    def full(self):
        self.publish()
        d, o = self.d, self.o
        self.position.gather_cos_sin(d["cos"], d["sin"], d["positions"], out=self.qtrig)
        self.position.quantize_query(
            d["iq"],
            cos=self.qtrig.cos,
            sin=self.qtrig.sin,
            out=o["qcodes"],
            scale_out=o["qscales"],
        )
        self.position.rope(
            d["swa_values"], self.qtrig.cos, self.qtrig.sin, out=o["swa_values"]
        )
        self.position.scatter_bf16(o["swa_values"], d["swa_slots"], d["swa"])
        self.position.rope(d["q"], self.qtrig.cos, self.qtrig.sin, out=o["query"])
        self.indexer.run(o["qcodes"], d["ki"], d["weights"], o["qscales"], d["ks"])
        self.attention(*self.attention_args, out=o["attention"])
        self.position.rope(
            o["attention"],
            self.qtrig.cos,
            self.qtrig.sin,
            inverse=True,
            out=o["inverse"],
        )

    def addresses(self):
        tensors = [x for x in self.d.values() if isinstance(x, torch.Tensor)]
        tensors += list(self.o.values()) + [
            self.packed_weight,
            self.indexer.indices,
            self.indexer.workspace,
        ]
        tensors += [x for x in (*self.trig, *self.qtrig) if x is not None]
        return [x.data_ptr() for x in tensors]


def check(chain, c, label, records, *, full):
    r = reference(c, full=full)
    got = {name: tensor.cpu() for name, tensor in chain.o.items()}
    d = {name: tensor.cpu() for name, tensor in chain.d.items() if tensor is not None}
    for name in (
        "completion",
        "rope_positions",
        "starts",
        "accepted_positions",
        "accepted_rope",
        "status",
    ):
        assert torch.equal(got[name], r[name]), label + "/" + name
    assert torch.equal(d["pending"], r["pending"]), label + "/exact-pending"
    assert torch.equal(d["lengths"], r["lengths"]), label + "/committed-lengths"
    torch.testing.assert_close(got["pool"], r["pool"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        got["latent"].float(), r["latent"].float(), atol=0.0001, rtol=0.008
    )
    for actual, expected in zip(chain.trig, r["trig"]):
        assert torch.equal(actual.cpu(), expected), (
            label + "/accepted-trig-or-safe-slot"
        )
    # Stage-local checks separate propagation through BF16 handoffs from bugs
    # in each consumer. No CPU result is ever fed back into the NPU chain.
    projection = (got["latent"].float() @ c["index_weight"].float().T).bfloat16()
    torch.testing.assert_close(
        got["projected"].float(), projection.float(), atol=0.0001, rtol=0.008
    )
    normal = (
        got["projected"].float()
        * torch.rsqrt(got["projected"].float().square().mean(-1, keepdim=True) + 1e-20)
        * c["norm_weight"].float()
    ).bfloat16()
    torch.testing.assert_close(
        got["normal"].float(), normal.float(), atol=0.0001, rtol=0.008
    )
    expected_key = rope_reference(got["normal"], *r["trig"][:2])
    assert torch.equal(got["key"], expected_key), label + "/K-RoPE"
    codes, scales = k_reference(expected_key)
    checked_k(got["codes"], codes, expected_key)
    assert torch.equal(got["scales"], scales), label + "/FP32-K-scale"
    long_kv = rope_reference(got["latent"], *r["trig"][:2])
    assert torch.equal(got["long_kv"], long_kv), label + "/main-KV-RoPE"
    safe = r["trig"][3]
    assert torch.equal(d["cmp"], scatter_reference(c["cmp"], long_kv, safe)), (
        label + "/BF16-cache-publication"
    )
    assert torch.equal(d["ki"], scatter_reference(c["ki"], got["codes"], safe)), (
        label + "/INT8-cache-publication"
    )
    expected_scales = scatter_reference(
        c["ks"][..., None], got["scales"].half()[:, None], safe
    ).squeeze(-1)
    assert torch.equal(d["ks"], expected_scales), (
        label + "/FP16-scale-cache-publication"
    )
    record = {
        "case": label,
        "status": "passed",
        "compressor_bf16_mismatches": int((got["latent"] != r["latent"]).sum()),
    }
    if full:
        assert torch.equal(got["qcodes"], r["qcodes"]), label + "/Q-code"
        assert torch.equal(got["qscales"], r["qscales"]), label + "/FP16-Q-scale"
        assert torch.equal(got["query"], r["query"]), label + "/main-Q-RoPE"
        assert torch.equal(d["swa"], r["swa"]), label + "/SWA-publication"
        scores, valid, _ = qli_oracle(
            got["qcodes"],
            d["ki"],
            c["weights"],
            got["qscales"],
            d["ks"],
            c["table"],
            [0, T],
            c["cmplen"].tolist(),
            c["residual"].tolist(),
            c["ratio"],
        )
        compare_indices(chain.indexer.indices, scores, valid)
        args = [x.cpu() for x in chain.attention_args]
        expected_attention = attention_oracle(f"c{c['ratio']}", args)
        torch.testing.assert_close(
            got["attention"].float(), expected_attention.float(), atol=0.005, rtol=0.02
        )
        expected_inverse = rope_reference(
            got["attention"], *r["qtrig"][:2], inverse=True
        )
        assert torch.equal(got["inverse"], expected_inverse), label + "/inverse-RoPE"
        # Independent complete CPU pipeline, including its own QLI selection.
        # These contexts have <512 visible compressed rows, so all visible keys
        # participate regardless of possible last-bit rank exchanges.
        torch.testing.assert_close(
            got["inverse"].float(), r["inverse"].float(), atol=0.01, rtol=0.03
        )
        rel = float(
            (got["inverse"].float() - r["inverse"].float()).norm()
            / r["inverse"].float().norm()
        )
        assert rel < 0.01, (label, "independent complete-chain relative L2", rel)
        record.update(
            independent_chain_rel_l2=rel,
            attention_max_abs=float(
                (got["attention"].float() - expected_attention.float()).abs().max()
            ),
        )
    records.append(record)
    print(json.dumps(record), flush=True)
    return r


def device_checks(args, records):
    from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime

    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    with TorchRuntime() as runtime:
        for ratio in (1, 2):
            chain = Chain(runtime, ratio, args)
            stream = torch.npu.Stream()

            def launch(c, *, graph=None, full=True):
                chain.load(c)
                torch.npu.synchronize()
                with torch.npu.stream(stream):
                    if graph is None:
                        (chain.full if full else chain.publish)()
                    else:
                        graph.replay()
                stream.synchronize()

            warm = scenario(ratio, 127, 8080 + ratio)
            for _ in range(2):
                launch(warm)
            check(chain, warm, f"C{ratio}/start127/eager", records, full=True)
            # Capture at the largest sequence capacity used by these replays;
            # device lengths may then shrink and grow within that capacity.
            # Host launch scalars themselves are fixed by NPU Graph capture.
            chain.load(scenario(ratio, 258, 8085 + ratio))
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                chain.full()
            addresses = chain.addresses()
            for generation, start in enumerate((258, 127)):
                c = scenario(ratio, start, 8100 + ratio + generation)
                launch(c, graph=graph)
                assert chain.addresses() == addresses, "Graph storage changed"
                check(
                    chain,
                    c,
                    f"C{ratio}/start{start}/graph{generation}",
                    records,
                    full=True,
                )
            del graph
            if ratio != 2:
                continue
            # Formal-cache commit/publication only. Provisional verify attention
            # needs a separate visibility/layout and is deliberately not claimed.
            first = scenario(2, 126, 9000, accepted=0)
            for _ in range(2):
                launch(first, full=False)
            chain.load(first)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                chain.publish()
            addresses = chain.addresses()
            history = None
            start = 126
            for step, keep in enumerate((0, 1, 1, 3, 1, 6)):
                c = scenario(2, start, 9000 + step, accepted=keep, baseline=history)
                launch(c, graph=graph, full=False)
                assert chain.addresses() == addresses
                r = check(
                    chain,
                    c,
                    f"C2/accepted-prefix/graph{step}/accept{keep}",
                    records,
                    full=False,
                )
                # Carry actual device-produced caches forward, while the state
                # and expected commit remain independently verified above.
                history = baseline(r)
                for i, name in enumerate(("swa", "cmp", "ki", "ks"), start=2):
                    history[i] = chain.d[name].cpu()
                start += keep
            del graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--physical", type=int, default=6)
    parser.add_argument("--native", type=Path, default=ROOT / "build/native")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/af")
    parser.add_argument(
        "--index-projection",
        type=Path,
        default=ROOT / "build/integration-projection-index/dense_projection.so",
    )
    parser.add_argument(
        "--index-norm",
        type=Path,
        default=ROOT / "build/integration-rms-index/rms_norm.so",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/integration/compressor_attention_chain.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    records = []
    cpu_checks(records)
    if not args.cpu_only:
        device_checks(args, records)
    report = {
        "status": "cpu-reference-passed" if args.cpu_only else "passed",
        "physical_device": None if args.cpu_only else args.physical,
        "scope": "independent operator chain; explicit scheduler slots/lengths and synthetic trig cache",
        "cases": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "cases": len(records),
                "report": str(args.report),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

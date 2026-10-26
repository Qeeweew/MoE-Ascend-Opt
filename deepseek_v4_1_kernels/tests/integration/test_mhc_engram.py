"""Standalone cross-operator streams/Graph qualification, with CPU oracles.

No SGLang import, framework device fallback, or compilation occurs in this test.
The mHC sublayer is the shared-expert branch; routed CPU MoE is not exercised.
Engram uses small, independently valid synthetic hash tables, never checkpoint
hash IDs reduced modulo an unrelated allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

# Some installed Torch bootstrap hooks eagerly establish a device context.
# Check exclusive availability before importing them, so our own context is
# not mistaken for an unrelated process. Importing oracle helpers stays read-only.
_INITIAL_HEALTH = (
    subprocess.check_output(["npu-smi", "info"], text=True)
    if __name__ == "__main__"
    else None
)

import numpy as np
import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.ops.ced import CED, TailMetadata
from deepseek_v4_1_kernels.ops.elementwise import ClippedSwiGLU
from deepseek_v4_1_kernels.ops.engram import EngramTable, HostBuffer
from deepseek_v4_1_kernels.ops.engram_ops import EngramOps, HashParameters
from deepseek_v4_1_kernels.ops.mhc import MHC
from deepseek_v4_1_kernels.ops.projection import (
    DenseProjection,
    SharedMLP,
    repack_linear,
)
from deepseek_v4_1_kernels.ops.router import Router
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.engram import check as check_engram_bits
from deepseek_v4_1_kernels.tests.references.engram import reference as gather_reference
from deepseek_v4_1_kernels.tests.references.engram_hash import (
    oracle_commit,
    oracle_gate,
    oracle_hash,
)
from deepseek_v4_1_kernels.tests.references.mhc import (
    check_bf16,
    check_coeff,
    combine_reference,
    post_reference,
    stats_reference,
)
from deepseek_v4_1_kernels.tests.references.projection import (
    independent_mlp,
    shared_reference_checks,
)
from deepseek_v4_1_kernels.tests.references.router import compare as router_compare
from deepseek_v4_1_kernels.tests.references.router import reference as router_reference


def addresses(tensors):
    return [t.data_ptr() for t in tensors]


def relative(actual, expected):
    got, ref = actual.cpu().double(), expected.double()
    return ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def mhc_inputs(rows):
    return {
        "residual": torch.randn(rows, 4, 5120).bfloat16(),
        "fn": torch.randn(24, 20480) * 0.007,
        "scale": torch.randn(3) * 0.3,
        "base": torch.randn(24) * 0.2,
        "previous": torch.rand(rows, 4),
        "norm": torch.rand(5120) * 0.6 + 0.7,
        "final_norm": torch.rand(5120) * 0.6 + 0.7,
        "bias": torch.randn(384) * 0.2,
    }


def serial_combine_reference(residual, previous, weight):
    """Independent FP32 scalar-order collapse, then the BF16 handoff."""
    residual = residual.float()
    mixed = residual[:, 0] * previous[:, 0, None]
    for stream in range(1, 4):
        mixed = mixed + residual[:, stream] * previous[:, stream, None]
    rounded = mixed.bfloat16().float()
    return (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-20) * weight
    ).bfloat16()


def check_collapse(actual, residual, previous, weight):
    # A four-term FP32 dot has several legitimate summation orders. Declare
    # the sequential scalar-order oracle up front, not as a retry on failure;
    # retain the original per-element tolerance and aggregate bounds to BOTH
    # independent einsum oracles. A BF16 collapse midpoint can make normalized
    # values differ by more than one final-output ULP near cancellation.
    serial = serial_combine_reference(residual, previous, weight)
    ref64 = combine_reference(residual, previous, weight)
    ref32 = combine_reference(residual, previous, weight, torch.float32)
    check_bf16(actual, ref64, fp32=serial)
    error32 = relative(actual, ref32)
    assert error32 < 5e-4, ("FP32 einsum collapse aggregate", error32)
    return {
        "serial_fp32": relative(actual, serial),
        "einsum_fp32": error32,
        "einsum_fp64": relative(actual, ref64),
    }


def run_mhc(runtime, options, records):
    mhc = MHC(
        runtime,
        options.mhc_artifacts,
        native_library=options.native / "libdsv41_mhc.so",
    )
    up = DenseProjection(runtime, options.projections / "dense-up/dense_projection.so")
    down = DenseProjection(
        runtime, options.projections / "dense-down/dense_projection.so"
    )
    gate_proj = DenseProjection(runtime, options.router_projection)
    swiglu = ClippedSwiGLU(runtime, options.swiglu)
    router = Router(library_dir=options.native)
    wg, wu = [(torch.randn(2304, 5120) * 0.02).bfloat16() for _ in range(2)]
    wd = (torch.randn(5120, 2304) * 0.02).bfloat16()
    wr = (torch.randn(384, 5120) * 0.005).bfloat16()
    packed_router = repack_linear(wr).npu()
    mlp = SharedMLP(
        up,
        up,
        down,
        swiglu,
        repack_linear(wg).npu(),
        repack_linear(wu).npu(),
        repack_linear(wd).npu(),
    )
    for rows in options.rows:
        cpu = mhc_inputs(rows)
        dev = {key: value.npu() for key, value in cpu.items()}
        ws = mhc.workspace(dev["residual"])
        normalized = torch.empty(rows, 5120, dtype=torch.bfloat16, device="npu")
        scratch = {
            key: torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
            for key, width in (
                ("gate", 2304),
                ("up", 2304),
                ("activation", 2304),
                ("out", 5120),
            )
        }
        logits = torch.empty(rows, 384, dtype=torch.float32, device="npu")
        ids = torch.empty(rows, 6, dtype=torch.int32, device="npu")
        weights = torch.empty(rows, 6, dtype=torch.float32, device="npu")
        live = torch.tensor([rows], dtype=torch.int32, device="npu")
        updated = torch.empty_like(dev["residual"])
        head = torch.empty_like(normalized)
        tracked = [
            *dev.values(),
            ws.partial,
            *ws.triplet,
            normalized,
            *scratch.values(),
            logits,
            ids,
            weights,
            live,
            updated,
            head,
            packed_router,
            mlp.gate_weight,
            mlp.up_weight,
            mlp.down_weight,
        ]
        pointers = addresses(tracked)

        def chain():
            result = mhc.pre(
                dev["residual"],
                dev["fn"],
                dev["scale"],
                dev["base"],
                dev["norm"],
                dev["previous"],
                workspace=ws,
                out=normalized,
            )
            mlp(result.input, **scratch)
            gate_proj(result.input, packed_router, out=logits)
            router(
                logits, dev["bias"], valid_rows=live, ids_out=ids, weights_out=weights
            )
            mhc.post(
                scratch["out"],
                dev["residual"],
                result.triplet.post,
                result.triplet.comb,
                out=updated,
            )
            mhc.head(updated, result.triplet.pre, dev["final_norm"], out=head)

        def check(label, valid):
            coeff = stats_reference(
                cpu["residual"], cpu["fn"], cpu["scale"], cpu["base"]
            )
            check_coeff(ws.triplet, coeff)
            normalization_errors = check_collapse(
                normalized, cpu["residual"], cpu["previous"], cpu["norm"]
            )
            # Per-stage GEMM rounding envelopes and two fully independent MLP chains.
            shared_reference_checks(
                scratch, normalized.cpu(), wg, wu, wd, label + "/shared", records
            )
            projected = normalized.cpu().float() @ wr.float().T
            torch.testing.assert_close(logits.cpu(), projected, rtol=3e-5, atol=3e-5)
            router_compare(
                ids, weights, router_reference(logits.cpu(), cpu["bias"], live=valid)
            )
            router_compare(
                ids, weights, router_reference(projected, cpu["bias"], live=valid)
            )
            post_ref = post_reference(
                scratch["out"].cpu(),
                cpu["residual"],
                ws.triplet.post.cpu(),
                ws.triplet.comb.cpu(),
                torch.float32,
            )
            check_bf16(updated, post_ref)
            head_errors = check_collapse(
                head, updated.cpu(), ws.triplet.pre.cpu(), cpu["final_norm"]
            )
            # Independent complete chain: no intermediate is sourced from device.
            full_errors = []
            for dtype in (torch.float32, torch.float64):
                norm_ref = combine_reference(
                    cpu["residual"], cpu["previous"], cpu["norm"], dtype
                )
                shared_ref = independent_mlp(norm_ref, wg, wu, wd, dtype)
                triplet_ref = stats_reference(
                    cpu["residual"], cpu["fn"], cpu["scale"], cpu["base"], dtype
                )
                residual_ref = post_reference(
                    shared_ref,
                    cpu["residual"],
                    triplet_ref.post,
                    triplet_ref.comb,
                    dtype,
                )
                final_ref = combine_reference(
                    residual_ref, triplet_ref.pre, cpu["final_norm"], dtype
                )
                error = relative(head, final_ref)
                assert error < 0.005, (label, dtype, "independent full chain", error)
                full_errors.append(error)
            assert pointers == addresses(tracked)
            record = {
                "case": label,
                "rows": rows,
                "valid_rows": valid,
                "status": "passed",
                "full_chain_rel_l2_fp32_fp64": full_errors,
                "normalization_rel_l2": normalization_errors,
                "head_handoff_rel_l2": head_errors,
                "stable_addresses": True,
                "cpu_routed_experts": False,
            }
            records.append(record)
            print(json.dumps(record), flush=True)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(2):
                chain()
        stream.synchronize()
        check(f"mhc-shared-router/M{rows}/eager", rows)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            chain()
        for generation, valid in enumerate((max(0, rows - 1), rows)):
            cpu = mhc_inputs(rows)
            for key, value in cpu.items():
                dev[key].copy_(value)
            live.fill_(valid)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            check(f"mhc-shared-router/M{rows}/graph{generation}", valid)
        del graph


def synthetic_parameters():
    primes = [
        p for p in range(17, 300) if all(p % d for d in range(2, int(p**0.5) + 1))
    ][:48]
    primes = np.array(primes, dtype=np.int64).reshape(2, 3, 8)
    offsets = np.cumsum(
        np.c_[np.zeros(2, dtype=np.int64), primes.reshape(2, 24)[:, :-1]], axis=1
    )
    return {
        "token_map": np.arange(257) % 113,
        "multipliers": np.array(
            [[13, 101, 717, 1397], [99, 32769, 65537, 131071]], dtype=np.int64
        ),
        "primes": primes,
        "offsets": offsets,
        "pad_id": 2,
        "image_id": 256,
    }


def sparse_projection_weight():
    """Full actual-shape BF16 GEMM with an independently evaluable sparse W.

    Each output has two nonzero power-of-two coefficients. This keeps the
    CPU oracle small without changing the dense device GEMM or its layout.
    """
    columns = torch.arange(25600)
    first = (columns * 29) % 6144
    second = (first + 137) % 6144
    a = torch.where(columns % 2 == 0, 0.125, -0.125)
    b = torch.where(columns % 3 == 0, -0.0625, 0.0625)
    packed = torch.zeros(1, 6144, 25600, dtype=torch.bfloat16)
    packed[0, first, columns] = a.bfloat16()
    packed[0, second, columns] = b.bfloat16()
    return packed, (first, second, a, b)


def sparse_projection_reference(embedding, specification):
    x = embedding.flatten(1).float()
    first, second, a, b = specification
    return (x[:, first] * a + x[:, second] * b).bfloat16()


def engram_inputs(generation, history):
    counts = ([6, 2, 1], [1, 6, 2], [2, 1, 6])[generation % 3]
    cu = torch.tensor([0, *np.cumsum(counts)], dtype=torch.int32)
    slots = torch.tensor(
        ([2, 0, 1], [1, 2, 0], [0, 1, 2])[generation % 3], dtype=torch.int32
    )
    ids = torch.arange(9, dtype=torch.int32) + 10 + 20 * generation
    positions = torch.cat(
        [torch.arange(10 + generation, 10 + generation + n) for n in counts]
    ).long()
    accepted = torch.tensor(
        [min(n, a) for n, a in zip(counts, (2, 0, 1))], dtype=torch.int32
    )
    active = (torch.arange(9) % 4 != generation % 4).int()
    return {
        "ids": ids,
        "positions": positions,
        "cu": cu,
        "slots": slots,
        "history": history.clone(),
        "active": active,
        "accepted": accepted,
        "hidden": torch.randn(9, 4, 5120).bfloat16(),
        "qw": torch.randn(4, 5120).bfloat16() * 0.5,
        "kw": torch.randn(4, 5120).bfloat16() * 0.5,
    }


def run_engram(runtime, options, records):
    op = EngramOps(library=options.native / "libdsv41_engram_ops.so")
    projection = DenseProjection(runtime, options.engram_projection)
    ced = CED(library_dir=options.native)
    p = synthetic_parameters()
    params = HashParameters(**p)
    packed_cpu, specification = sparse_projection_weight()
    packed = packed_cpu.npu()
    del packed_cpu
    history = torch.zeros(3, 8, dtype=torch.int32)
    history[:, :3] = torch.arange(9).reshape(3, 3) + 100
    cpu = engram_inputs(0, history)
    dev = {key: value.npu() for key, value in cpu.items()}
    hashes = torch.empty(2, 9, 24, dtype=torch.int64, device="npu")
    embeddings = [
        torch.empty(9, 24, 256, dtype=torch.bfloat16, device="npu") for _ in range(2)
    ]
    flat_embeddings = [value.view(9, 6144) for value in embeddings]
    kv = [torch.empty(9, 25600, dtype=torch.bfloat16, device="npu") for _ in range(2)]
    outputs = [torch.empty_like(dev["hidden"]) for _ in range(2)]
    metadata = TailMetadata(
        torch.empty(9, dtype=torch.int32, device="npu"),
        torch.empty(4, dtype=torch.int32, device="npu"),
        torch.empty(9, dtype=torch.int32, device="npu"),
        torch.empty(1, dtype=torch.int32, device="npu"),
    )
    tails = torch.empty_like(outputs[0])
    tracked = [
        *dev.values(),
        hashes,
        *embeddings,
        *kv,
        *outputs,
        *metadata,
        tails,
        packed,
        params.token_map,
        params.multipliers,
        params.primes,
        params.offsets,
    ]
    pointers = addresses(tracked)
    with ExitStack() as owners:
        tables, buffers = [], []
        for layer in range(2):
            vocab = int(p["primes"][layer].sum())
            codes = owners.enter_context(HostBuffer((vocab, 256)))
            scales = owners.enter_context(HostBuffer((vocab, 8)))
            buffers.append((codes, scales))
            tables.append(
                EngramTable(
                    codes, scales, library=options.native / "libdsv41_engram.so"
                )
            )
        host_addresses = [
            (value.tensor.data_ptr(), value.device_pointer)
            for pair in buffers
            for value in pair
        ]

        def refresh_tables():
            for codes, scales in buffers:
                codes.tensor.copy_(
                    torch.randint(16, 88, codes.tensor.shape, dtype=torch.uint8)
                    + 128 * torch.randint(0, 2, codes.tensor.shape, dtype=torch.uint8)
                )
                scales.tensor.copy_(
                    torch.randint(124, 129, scales.tensor.shape, dtype=torch.uint8)
                )

        def chain(commit=True):
            op.hash(
                *(
                    dev[key]
                    for key in ("ids", "positions", "cu", "slots", "history", "active")
                ),
                params,
                out=hashes,
            )
            for layer in range(2):
                tables[layer].gather(hashes[layer], out=embeddings[layer])
                projection(flat_embeddings[layer], packed, out=kv[layer])
                op.gate(
                    dev["hidden"],
                    kv[layer],
                    dev["qw"],
                    dev["kw"],
                    dev["active"],
                    out=outputs[layer],
                )
            ced.metadata(dev["cu"], window=3, capacity=9, out=metadata)
            ced.gather(outputs[0], metadata.row_map, out=tails)
            if commit:
                op.commit(
                    *(dev[key] for key in ("ids", "cu", "slots", "accepted", "history"))
                )

        def check(label):
            hashes_ref = oracle_hash(
                *(
                    cpu[key]
                    for key in ("ids", "positions", "cu", "slots", "history", "active")
                ),
                p,
            )
            torch.testing.assert_close(hashes.cpu(), hashes_ref, rtol=0, atol=0)
            gate_errors = []
            for layer in range(2):
                codes, scales = buffers[layer]
                assert (
                    hashes_ref[layer].min() >= 0
                    and hashes_ref[layer].max() < tables[layer].vocab
                )
                gathered = gather_reference(
                    codes.tensor, scales.tensor, hashes_ref[layer]
                )
                check_engram_bits(embeddings[layer], gathered)
                projected = sparse_projection_reference(gathered, specification)
                check_engram_bits(kv[layer], projected)
                expected = oracle_gate(
                    cpu["hidden"], projected, cpu["qw"], cpu["kw"], cpu["active"]
                )
                torch.testing.assert_close(
                    outputs[layer].cpu().float(),
                    expected.float(),
                    atol=0.001,
                    rtol=0.008,
                )
                assert torch.equal(
                    outputs[layer].cpu()[~cpu["active"].bool()],
                    cpu["hidden"][~cpu["active"].bool()],
                )
                gate_errors.append(relative(outputs[layer], expected))
            history_ref = oracle_commit(
                *(cpu[key] for key in ("ids", "cu", "slots", "accepted", "history"))
            )
            torch.testing.assert_close(
                dev["history"].cpu(), history_ref, rtol=0, atol=0
            )
            # Distinct rejected suffix and distinct bonus ensure these are
            # observable assertions, rather than merely naming the contract.
            bonus = 240 + len(records) % 10
            for batch, slot in enumerate(cpu["slots"].tolist()):
                begin, end = map(int, cpu["cu"][batch : batch + 2])
                accepted = int(cpu["accepted"][batch])
                assert bonus not in history_ref[slot, :3].tolist()
                if accepted < end - begin:
                    rejected = cpu["ids"][begin + accepted : end].tolist()
                    assert not set(rejected).intersection(
                        history_ref[slot, :3].tolist()
                    )
            row_map = []
            tail_cu = [0]
            requests = []
            for batch, (begin, end) in enumerate(zip(cpu["cu"][:-1], cpu["cu"][1:])):
                rows = list(range(max(int(begin), int(end) - 3), int(end)))
                row_map.extend(rows)
                requests.extend([batch] * len(rows))
                tail_cu.append(len(row_map))
            live = len(row_map)
            torch.testing.assert_close(
                metadata.row_map.cpu(),
                torch.tensor(row_map + [-1] * (9 - live), dtype=torch.int32),
            )
            torch.testing.assert_close(
                metadata.request_ids.cpu(),
                torch.tensor(requests + [-1] * (9 - live), dtype=torch.int32),
            )
            torch.testing.assert_close(
                metadata.tail_cu.cpu(), torch.tensor(tail_cu, dtype=torch.int32)
            )
            assert metadata.live_count.cpu().item() == live
            expected_tail = torch.zeros_like(cpu["hidden"])
            expected_tail[:live] = outputs[0].cpu()[row_map]
            torch.testing.assert_close(tails.cpu(), expected_tail, rtol=0, atol=0)
            assert pointers == addresses(tracked)
            assert host_addresses == [
                (value.tensor.data_ptr(), value.device_pointer)
                for pair in buffers
                for value in pair
            ]
            record = {
                "case": label,
                "status": "passed",
                "rows": 9,
                "layers": 2,
                "registered_host_tables": True,
                "synthetic_table_rows": [table.vocab for table in tables],
                "hash_modulo_afterward": False,
                "full_shape_wkv": [6144, 25600],
                "gate_rel_l2": gate_errors,
                "accepted": cpu["accepted"].tolist(),
                "bonus_and_rejected_excluded": True,
                "ced_tail_rows": live,
                "stable_addresses": True,
            }
            records.append(record)
            print(json.dumps(record), flush=True)
            return history_ref

        refresh_tables()
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(2):
                chain(commit=False)
            chain()
        stream.synchronize()
        history = check("engram-host-wkv-gate-ced/eager")
        # Capture executes commit once. Restore the intended accepted history
        # in place before each replay, retaining the same registered owners.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            chain()
        for generation in range(1, 4):
            cpu = engram_inputs(generation, history)
            for key, value in cpu.items():
                dev[key].copy_(value)
            torch.npu.synchronize()
            refresh_tables()
            graph.replay()
            torch.npu.synchronize()
            history = check(f"engram-host-wkv-gate-ced/graph{generation}")
        del graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=2)
    parser.add_argument(
        "--health-snapshot",
        type=Path,
        help="npu-smi snapshot taken before Python startup hooks",
    )
    parser.add_argument("--only", choices=("all", "mhc", "engram"), default="all")
    parser.add_argument("--rows", type=int, nargs="+", default=(1, 6, 33, 257))
    parser.add_argument("--native", type=Path, default=ROOT / "build/native")
    parser.add_argument("--mhc-artifacts", type=Path, default=ROOT / "build/af")
    parser.add_argument(
        "--projections", type=Path, default=ROOT / "build/tests/projection"
    )
    parser.add_argument(
        "--swiglu",
        type=Path,
        default=ROOT / "build/af/clipped_swiglu/clipped_swiglu.so",
    )
    parser.add_argument(
        "--router-projection",
        type=Path,
        default=ROOT / "build/integration-projection-router/dense_projection.so",
    )
    parser.add_argument(
        "--engram-projection",
        type=Path,
        default=ROOT / "build/integration-projection-engram/dense_projection.so",
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/integration/mhc_engram.json"
    )
    options = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(options.physical)
    assert all(rows > 0 for rows in options.rows)
    if options.health_snapshot is not None:
        if not 0 <= time.time() - options.health_snapshot.stat().st_mtime <= 30:
            raise ValueError(
                "external preflight snapshot must be less than30 seconds old"
            )
        health = options.health_snapshot.read_text()
    else:
        health = _INITIAL_HEALTH or subprocess.check_output(
            ["npu-smi", "info"], text=True
        )
    assert health.count("OK") >= 8, health
    assert f"No running processes found in NPU {options.physical}" in health, health
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(20261027)
    records = []
    with TorchRuntime() as runtime:
        if options.only in ("all", "mhc"):
            run_mhc(runtime, options, records)
        if options.only in ("all", "engram"):
            run_engram(runtime, options, records)
    artifact_paths = []
    if options.only in ("all", "mhc"):
        artifact_paths.extend(
            [
                options.native / "libdsv41_mhc.so",
                options.native / "libdsv41_router.so",
                options.router_projection,
                options.swiglu,
                options.projections / "dense-up/dense_projection.so",
                options.projections / "dense-down/dense_projection.so",
            ]
        )
        artifact_paths.extend(
            options.mhc_artifacts / f"{entry}/{entry}.so"
            for entry in ("mhc_project", "mhc_combine_norm", "mhc_post")
        )
    if options.only in ("all", "engram"):
        artifact_paths.extend(
            [
                options.native / f"libdsv41_{entry}.so"
                for entry in ("engram", "engram_ops", "ced")
            ]
        )
        artifact_paths.append(options.engram_projection)
    artifacts = [
        {
            "path": str(path),
            "resolved": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in artifact_paths
    ]
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(
        json.dumps(
            {
                "status": "passed",
                "physical_device": options.physical,
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "scope": "standalone synthetic cross-operator qualification, no full-model wiring",
                "artifacts": artifacts,
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS {len(records)} records; {options.report}", flush=True)


if __name__ == "__main__":
    main()

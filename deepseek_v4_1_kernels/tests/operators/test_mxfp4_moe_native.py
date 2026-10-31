"""Independent numerical and Graph acceptance for the experimental native GEMM.

The default CPU checks never initialize an NPU. Device checks require an
explicit immutable library and ASCEND_RT_VISIBLE_DEVICES in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.native.mxfp4_moe.format import pack_expert, pack_experts
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
    fixture,
    weight,
)


def decode_packed_for_test(packed, scales, k, n):
    """Emulate documented physical layout; do not call the device decoder."""
    bn = 128 if n % 128 == 0 else 64
    raw = packed.view(np.uint8).reshape(n // bn, k // 16, bn // 16, 16, 8)
    ranks = np.empty((n // bn, k // 16, bn // 16, 16, 16), np.int16)
    ranks[..., 0::2] = raw & 15
    ranks[..., 1::2] = raw >> 4
    ranks[ranks >= 8] -= 16
    values = ranks.astype(np.float16)
    absolute = np.abs(values).view(np.int16)
    bits = values.view(np.int16) + np.maximum(absolute - 0x4400, 0)
    decoded = bits.astype(np.int16).view(np.float16)
    matrix = decoded.transpose(0, 2, 3, 1, 4).reshape(n, k)
    scale = scales.reshape(n // bn, k // 32, bn).transpose(0, 2, 1).reshape(n, k // 32)
    return (matrix * scale.repeat(32, axis=1)).astype(np.float16)


def test_format_cpu():
    for n, k in ((64, 32), (64, 288), (128, 320), (576, 5120)):
        codes, exponents = fixture(2, n, k)
        for c, s in zip(codes, exponents):
            p, s2 = pack_expert(c, s)
            assert p.nbytes == k * n // 2
            assert s2.nbytes == k * n // 16
            np.testing.assert_array_equal(
                decode_packed_for_test(p, s2, k, n), weight(c, s, k)
            )
    # Exercise all accepted E8M0 values and all E2M1 codes, including signed 0.
    for exponent in range(104, 144):
        codes = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
        scales = np.full((64, 16), exponent, np.uint8)
        with np.errstate(over="ignore", invalid="ignore"):
            packed, s2 = pack_expert(codes, scales)
            np.testing.assert_array_equal(
                decode_packed_for_test(packed, s2, 512, 64), weight(codes, scales, 512)
            )
    for exponent in (0, 103, 144, 255):
        try:
            pack_expert(
                np.zeros((64, 16), np.uint8), np.full((64, 1), exponent, np.uint8)
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid exponent {exponent} accepted")


def test_vector_reference_cpu():
    # Validate Gather broadcast offsets and the distributed K reduction with
    # a deliberately different, dense checkpoint E2M1 formula as the oracle.
    index = np.arange(8192)
    scale_index = (index // 512) * 16 + (index // 16) % 16
    input_index = (index // 256) * 16 + index % 16
    for width in (16, 32, 64, 128):
        built = np.empty(8192, np.int32)
        built[:256] = (np.arange(256) >> 4) << 1
        length = 256
        while length < width * 16:
            built[length : length * 2] = built[:length] + length // 8
            length *= 2
        built[width * 16 : width * 32] = built[: width * 16]
        length = width * 32
        while length < len(built):
            built[length : length * 2] = built[:length] + length // 16
            length *= 2
        expected_offsets = ((index // (width * 32)) * width + (index // 16) % width) * 2
        np.testing.assert_array_equal(built, expected_offsets)
        built[:16] = np.arange(16) * 2
        length = 16
        while length < width * 16:
            built[length : length * 2] = built[:length]
            length *= 2
        while length < len(built):
            built[length : length * 2] = built[:length] + length // width * 2
            length *= 2
        np.testing.assert_array_equal(
            built, ((index // (width * 16)) * 16 + index % 16) * 2
        )
    for k in (32, 288, 512, 576, 5120):
        codes, exponents = fixture(1, 64, k)
        p, s = pack_expert(codes[0], exponents[0])
        dense = decode_packed_for_test(p, s, k, 64)
        x = (np.random.default_rng(k).normal(size=k) * 0.25).astype(np.float16)
        accumulator = np.zeros(8192, np.float32)
        for begin in range(0, k, 512):
            width = min(512, k - begin)
            # The native NZ order traverses K16, N16, innerK16.
            tile = (
                dense[:16, begin : begin + width]
                .reshape(16, width // 16, 16)
                .transpose(1, 0, 2)
                .reshape(-1)
            )
            activation = x[begin : begin + width][input_index[: len(tile)]]
            accumulator[: len(tile)] += tile.astype(np.float32) * activation.astype(
                np.float32
            )
        for length in (4096, 2048, 1024, 512, 256):
            accumulator[:length] += accumulator[length : 2 * length]
        actual = accumulator[:256].reshape(16, 16).sum(axis=1).astype(np.float16)
        expected = (
            weight(codes[0], exponents[0], k)[:16].astype(np.float64)
            @ x.astype(np.float64)
        ).astype(np.float16)
        np.testing.assert_allclose(actual, expected, rtol=0.002, atol=0.002)
        # Each N scale is repeated over exactly the two matching K16 planes.
        expanded = np.arange(512 // 32 * 16)[scale_index]
        np.testing.assert_array_equal(
            expanded.reshape(32, 16, 16)[:, :, 0] // 16,
            np.arange(32)[:, None].repeat(16, axis=1) // 2,
        )


def test_scale_broadcast_cpu():
    for width in (16, 32, 64, 128):
        for k in (32, 96, 256, 288, 512):
            scales = np.arange(k // 32 * width, dtype=np.float16).reshape(-1, width)
            # Independent dense [N,K] per32 scaling, then physical NZ order.
            expected = (
                scales.T.repeat(32, axis=1)
                .reshape(width, k // 16, 16)
                .transpose(1, 0, 2)
                .reshape(-1)
            )
            for micro in (4096, 8192):
                actual = np.empty(k * width, np.float16)
                for begin in range(0, len(actual), micro):
                    count = min(micro, len(actual) - begin)
                    source = scales.reshape(-1)[begin // 32 : (begin + count) // 32]
                    repeated = np.empty(count // 16, np.float16).reshape(-1, 2, width)
                    repeated[:, 0] = source.reshape(-1, width)
                    repeated[:, 1] = source.reshape(-1, width)
                    actual[begin : begin + count] = repeated.reshape(-1).repeat(16)
                np.testing.assert_array_equal(actual, expected)


def test_binding_cpu():
    """Exercise the FFI mode/workspace boundary without importing real Torch."""
    import types
    from unittest.mock import patch

    from deepseek_v4_1_kernels.native.mxfp4_moe.interface import (
        NativeMXFP4,
        _features_from_bits,
    )

    allocations, calls = [], []
    half, int32, int64 = object(), object(), object()

    class Tensor:
        device = "npu:0"

        def __init__(self, shape, dtype=half):
            self.shape, self.dtype, self.ndim = shape, dtype, len(shape)

        def is_contiguous(self):
            return True

        def numel(self):
            return int(np.prod(self.shape))

        def data_ptr(self):
            return id(self)

        def new_empty(self, count):
            tensor = Tensor((count,))
            allocations.append(tensor)
            return tensor

    npu = types.SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        current_stream=lambda device: types.SimpleNamespace(npu_stream=0),
    )
    torch = types.SimpleNamespace(float16=half, int32=int32, int64=int64, npu=npu)
    native = NativeMXFP4.__new__(NativeMXFP4)
    native.device, native.cube = "npu:0", 2
    native.gemm = lambda *args: calls.append(args)
    for invalid_bits in (8, 9, 12, 13):
        try:
            _features_from_bits(invalid_bits)
        except RuntimeError:
            pass
        else:
            raise AssertionError("auto capability accepted without wide capability")
    for bits, k, n, bm, bn, raw_bn, bytes_per_core in (
        (0, 5120, 256, 0, None, 128, 131072),
        (1, 5120, 256, 0, None, 128, 131072),
        (0, 5120, 256, 0, 256, 256, 131072),
        (2, 5120, 256, 0, None, 128, 131072),
        (3, 5120, 256, 0, None, 128, 131072),
        (7, 5120, 256, 0, None, 128, 131072),
        (10, 5120, 256, 0, None, 0, 262144),
        (11, 5120, 256, 0, None, 0, 262144),
        (15, 5120, 256, 0, None, 0, 262144),
        (11, 5120, 256, 64, None, 0, 262144),
        (11, 5120, 256, 0, 128, 128, 131072),
        (11, 5120, 256, 0, 256, 256, 262144),
        (11, 288, 256, 0, None, 128, 147456),
        (11, 5120, 576, 0, None, 64, 131072),
        (11, 5120, 256, 1, None, 128, 131072),
    ):
        native.features = _features_from_bits(bits)
        x, out = Tensor((528, k)), Tensor((528, n))
        packed, scales = Tensor((2, k * n // 8), int32), Tensor((2, k * n // 32))
        metadata = Tensor((12,), int64)
        with patch.dict("sys.modules", torch=torch):
            launch = native.bind(
                x, packed, scales, metadata, out=out, block_m=bm, block_n=bn
            )
            assert launch.workspace.numel() * 2 == native.cube * bytes_per_core
            assert launch.auto_block_n == (raw_bn == 0)
            count = len(allocations)
            launch()
            launch()
            assert len(allocations) == count
            assert calls[-1][2] == calls[-2][2] == raw_bn
            assert [p.value for p in calls[-1][3:9]] == [
                p.value for p in calls[-2][3:9]
            ]
            if raw_bn == 0:
                try:
                    native.bind(
                        x, packed, scales, metadata, out=out, workspace=Tensor((1,))
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError("undersized auto workspace accepted")
                with patch.object(
                    npu, "is_current_stream_capturing", return_value=True
                ):
                    prepared = native.bind(
                        x, packed, scales, metadata, out=out, workspace=launch.workspace
                    )
                    prepared()
                    try:
                        native.bind(x, packed, scales, metadata, out=out)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("auto workspace allocated during capture")


def _metadata(experts, segments):
    metadata = np.zeros(4 + experts * 4, np.int64)
    metadata[:4] = len(segments), sum(rows for _, _, rows in segments), 0, 1
    for index, (expert, begin, rows) in enumerate(segments):
        metadata[4 + index * 4 : 8 + index * 4] = expert, begin, rows, 0
    return metadata


def _reference(x, codes, scales, segments, n):
    output = np.full((len(x), n), -199, np.float16)
    for expert, begin, rows in segments:
        w = weight(codes[expert], scales[expert], x.shape[1])
        output[begin : begin + rows] = (
            x[begin : begin + rows].astype(np.float64) @ w.astype(np.float64).T
        ).astype(np.float16)
    return output


def test_large_device(native, topologies):
    """Full BM256 tiles, multi-M tiles and changing Graph metadata at real K/N.

    Sampled FP64 reference rows include both sides of each M256 boundary and
    the final one-row tail. The entire unused output capacity is checked.
    """
    import torch

    records = []
    for tp in topologies:
        for k, n in ((5120, 4608 // tp), (2304 // tp, 5120)):
            e, live, capacity = 2, 1026, 1040
            codes, exponents = fixture(e, n, k, seed=k + n)
            p, s = pack_experts(zip(codes, exponents), count=e, k=k, n=n)
            x = (
                np.random.default_rng(k + n).normal(size=(capacity, k)) * 0.125
            ).astype(np.float16)
            tx, tp_, ts = [torch.from_numpy(a).npu() for a in (x, p, s)]
            segments = [(1, 0, 513), (0, 513, 513)]
            metadata = torch.from_numpy(_metadata(e, segments)).npu()
            out = torch.full((capacity, n), -199, device="npu", dtype=torch.float16)
            sample = np.array([0, 255, 256, 511, 512, 513, 768, 769, 1024, 1025])
            expected = np.empty((len(sample), n), np.float16)
            for expert, begin, rows in segments:
                selected = np.flatnonzero((sample >= begin) & (sample < begin + rows))
                w = weight(codes[expert], exponents[expert], k)
                expected[selected] = (
                    x[sample[selected]].astype(np.float64) @ w.astype(np.float64).T
                ).astype(np.float16)
            for bm in (0, 128, 256):
                print(f"large K={k} N={n} rows/expert=513 BM={bm}", flush=True)
                launch = native.bind(tx, tp_, ts, metadata, out=out, block_m=bm)
                out.fill_(-199)
                launch()
                torch.npu.synchronize()
                actual = out[sample].cpu().numpy()
                np.testing.assert_allclose(actual, expected, rtol=0.004, atol=0.03)
                np.testing.assert_array_equal(
                    out[live:].cpu().numpy(),
                    np.full((capacity - live, n), -199, np.float16),
                )
                records.append(
                    dict(
                        k=k,
                        n=n,
                        bm=bm,
                        rows_per_expert=513,
                        checked_rows=sample.tolist(),
                        max_abs=float(
                            np.max(np.abs(actual.astype(np.float32) - expected))
                        ),
                    )
                )
            # The final binding is BM256. Capture automatic selection separately,
            # then change both metadata and inputs without replacing any pointer.
            launch = native.bind(tx, tp_, ts, metadata, out=out)
            launch()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                launch()
            out.fill_(-199)
            graph.replay()
            torch.npu.synchronize()
            np.testing.assert_allclose(
                out[sample].cpu().numpy(), expected, rtol=0.004, atol=0.03
            )
            np.testing.assert_array_equal(
                out[live:].cpu().numpy(),
                np.full((capacity - live, n), -199, np.float16),
            )
            for rows in (6, 1):
                metadata.copy_(torch.from_numpy(_metadata(e, [(0, 0, rows)])))
                changed = (x * -0.5).astype(np.float16)
                tx.copy_(torch.from_numpy(changed))
                out.fill_(-199)
                graph.replay()
                torch.npu.synchronize()
                w = weight(codes[0], exponents[0], k)
                small_expected = (
                    changed[:rows].astype(np.float64) @ w.astype(np.float64).T
                ).astype(np.float16)
                np.testing.assert_allclose(
                    out[:rows].cpu().numpy(), small_expected, rtol=0.004, atol=0.03
                )
                np.testing.assert_array_equal(
                    out[rows:].cpu().numpy(),
                    np.full((capacity - rows, n), -199, np.float16),
                )
            del launch, graph, tx, tp_, ts, out, metadata
    return dict(
        cases=records,
        graph_replays_per_shape=3,
        reference="sampled rows at every M256 boundary",
        peak_allocated_bytes=torch.npu.max_memory_allocated(),
    )


def test_activation_device(native, *, quick=False):
    """Full FP64 reference, grouped-row/column tails, changing Graph and no-op."""
    import torch

    records = []
    dimensions = (288,) if quick else (32, 288, 576, 1152, 2304, 6144, 6176)
    for d in dimensions:
        capacity, live = 1040, 1026
        gu = (
            np.random.default_rng(d).normal(0, 12, (capacity, 2 * d)).astype(np.float16)
        )
        extremes = np.array(
            [-65504, -100, -80, -40, -10, -0.0, 0.0, 0.1, 10, 100, 65504], np.float16
        )
        gu[0, : len(extremes)] = extremes
        gu[0, d : d + len(extremes)] = extremes[::-1]
        source = torch.from_numpy(gu).npu()
        out = torch.full((capacity, d), -199, device="npu", dtype=torch.float16)
        metadata = torch.from_numpy(_metadata(1, [(0, 0, live)])).npu()
        launch = native.bind_swiglu(source, metadata, out=out)

        def verify(result, values, rows):
            gate = np.minimum(values[:rows, :d].astype(np.float64), 10)
            up = np.clip(values[:rows, d:].astype(np.float64), -10, 10)
            with np.errstate(over="ignore"):
                expected = (gate / (1 + np.exp(-gate)) * up).astype(np.float16)
            np.testing.assert_allclose(
                result[:rows].cpu().numpy(), expected, rtol=0.001, atol=0.001
            )
            np.testing.assert_array_equal(
                result[rows:].cpu().numpy(),
                np.full((capacity - rows, d), -199, np.float16),
            )

        print(f"activation D={d} rows={live}", flush=True)
        launch()
        torch.npu.synchronize()
        verify(out, gu, live)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
        changed = (gu * -0.5).astype(np.float16)
        for rows in (6, 1, 0, live):
            metadata.copy_(
                torch.from_numpy(_metadata(1, [(0, 0, rows)] if rows else []))
            )
            source.copy_(torch.from_numpy(changed))
            out.fill_(-199)
            graph.replay()
            torch.npu.synchronize()
            verify(out, changed, rows)
        bad = _metadata(1, [(0, 0, 6)])
        bad[2] = 1
        metadata.copy_(torch.from_numpy(bad))
        out.fill_(-199)
        graph.replay()
        torch.npu.synchronize()
        np.testing.assert_array_equal(
            out.cpu().numpy(), np.full((capacity, d), -199, np.float16)
        )
        ends = torch.tensor([0, 6], device="npu", dtype=torch.int64)
        group_launch = native.bind_swiglu(source, ends, out=out, metadata=False)
        group_launch()
        torch.npu.synchronize()
        verify(out, changed, 6)
        records.append(
            dict(
                d=d,
                eager_rows=live,
                graph_rows=[6, 1, 0, live],
                error_status_noop=True,
                group_list_rows=6,
            )
        )
        del graph, launch, group_launch, source, out, metadata, ends
    return dict(
        cases=records,
        graph_replays_per_shape=5,
        reference="full output FP64",
        peak_allocated_bytes=torch.npu.max_memory_allocated(),
    )


def test_bn256_graph_device(native, *, quick=False):
    """Explicit BN256 with full M tiles, changing BM, and a real K288 tail."""
    import torch

    records = []
    for k in (288,) if quick else (288, 5120):
        e, n, capacity = 2, 256, 272
        codes, scales = fixture(e, n, k, seed=k)
        p, s = pack_experts(zip(codes, scales), count=e, k=k, n=n)
        x = (np.random.default_rng(k).normal(size=(capacity, k)) * 0.125).astype(
            np.float16
        )
        tx, tp, ts = [torch.from_numpy(a).npu() for a in (x, p, s)]
        out = torch.full((capacity, n), -199, device="npu", dtype=torch.float16)
        metadata = torch.from_numpy(_metadata(e, [(0, 0, 257)])).npu()
        launch = native.bind(tx, tp, ts, metadata, out=out, block_n=256)
        launch()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
        changed = (x * -0.5).astype(np.float16)
        for rows in (1, 6, 33, 65, 129, 257, 0):
            segments = [(1, 0, rows)] if rows else []
            metadata.copy_(torch.from_numpy(_metadata(e, segments)))
            tx.copy_(torch.from_numpy(changed))
            out.fill_(-199)
            graph.replay()
            torch.npu.synchronize()
            expected = _reference(changed, codes, scales, segments, n)
            actual = out.cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=0.004, atol=0.03)
            np.testing.assert_array_equal(actual[rows:], expected[rows:])
        records.append(
            dict(k=k, n=n, block_n=256, graph_rows=[1, 6, 33, 65, 129, 257, 0])
        )
        del launch, graph, tx, tp, ts, out, metadata
    return dict(cases=records, graph_replays=7 * len(records))


def test_auto_bn_device(native):
    """Graph crosses automatic BN256/128 thresholds without pointer changes."""
    if "auto_bn256" not in native.features:
        return dict(enabled=False)
    import torch

    records = []
    for k, metadata_mode in ((5120, True), (2304, True), (288, True), (5120, False)):
        e, n, capacity = 2, 256, 528
        codes, scales = fixture(e, n, k, seed=k + 71)
        p, s = pack_experts(zip(codes, scales), count=e, k=k, n=n)
        x = (np.random.default_rng(k + 71).normal(size=(capacity, k)) * 0.125).astype(
            np.float16
        )
        tx, tp, ts = [torch.from_numpy(a).npu() for a in (x, p, s)]
        initial = (
            _metadata(e, [(0, 0, 65)])
            if metadata_mode
            else np.array([65, 65], np.int64)
        )
        routing = torch.from_numpy(initial).npu()
        out = torch.full((capacity, n), -199, device="npu", dtype=torch.float16)
        launch = native.bind(tx, tp, ts, routing, out=out, metadata=metadata_mode)
        assert launch.auto_block_n == (k % 256 == 0)
        if launch.auto_block_n:
            assert launch.workspace.numel() * 2 == native.cube * 262144
        workspace_pointer = launch.workspace.data_ptr()
        launch()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
        for index, rows in enumerate((1, 6, 33, 65, 129, 257, 513, 0)):
            expert = index % 2
            segments = [(expert, 0, rows)] if rows else []
            values = (
                _metadata(e, segments)
                if metadata_mode
                else np.array([rows if expert == 0 else 0, rows], np.int64)
            )
            changed = (x * (-0.5 if index % 2 else 0.5)).astype(np.float16)
            tx.copy_(torch.from_numpy(changed))
            routing.copy_(torch.from_numpy(values))
            out.fill_(-199)
            graph.replay()
            torch.npu.synchronize()
            actual = out.cpu().numpy()
            expected = _reference(changed, codes, scales, segments, n)
            np.testing.assert_allclose(actual, expected, rtol=0.004, atol=0.03)
            np.testing.assert_array_equal(actual[rows:], expected[rows:])
            assert launch.workspace.data_ptr() == workspace_pointer
        if metadata_mode:
            bad = _metadata(e, [(0, 0, 6)])
            bad[2] = 1
            routing.copy_(torch.from_numpy(bad))
            out.fill_(-199)
            graph.replay()
            torch.npu.synchronize()
            np.testing.assert_array_equal(
                out.cpu().numpy(), np.full((capacity, n), -199, np.float16)
            )
        records.append(
            dict(
                k=k,
                n=n,
                metadata=metadata_mode,
                graph_rows=[1, 6, 33, 65, 129, 257, 513, 0],
                automatic_bn=launch.auto_block_n,
            )
        )
        del launch, graph, tx, tp, ts, routing, out
    return dict(enabled=True, cases=records, graph_replays=35)


def test_device(
    library,
    *,
    quick=False,
    topologies=(8, 4, 2, 1),
    large_only=False,
    activation_only=False,
    full_suite=False,
):
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise RuntimeError(
            "device acceptance requires explicit ASCEND_RT_VISIBLE_DEVICES=<physical NPU>"
        )
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.native.mxfp4_moe.interface import NativeMXFP4

    torch.npu.set_device(0)
    native = NativeMXFP4(library)
    if activation_only:
        return test_activation_device(native, quick=quick)
    if large_only:
        return test_large_device(native, topologies)
    records = []
    started = time.monotonic()
    shapes = [(288, 64), (320, 128), (512, 256)]
    if not quick:
        shapes += [(5120, 4608 // tp) for tp in topologies]
        shapes += [(2304 // tp, 5120) for tp in topologies]
    for k, n in shapes:
        e, capacity = 3, 83
        codes, scales = fixture(e, n, k)
        p, s = pack_experts(zip(codes, scales), count=e, k=k, n=n)
        rng = np.random.default_rng(k + n)
        x = (rng.normal(size=(capacity, k)) * 0.25).astype(np.float16)
        segments = [(2, 0, 3), (0, 3, 67)]
        reference = _reference(x, codes, scales, segments, n)
        tensors = [torch.from_numpy(a).npu() for a in (x, p, s, _metadata(e, segments))]
        out = torch.full((capacity, n), -199, device="npu", dtype=torch.float16)
        for bn in (64,) if n % 128 else (128,) if n % 256 else (128, 256):
            for bm in (0, 1, 16, 32, 64, 128, 256):
                if bn == 256 and bm == 256:
                    continue
                launch = native.bind(*tensors, out=out, block_m=bm, block_n=bn)
                out.fill_(-199)
                print(f"eager K={k} N={n} BM={bm} BN={bn}", flush=True)
                launch()
                torch.npu.synchronize()
                actual = out.cpu().numpy()
                np.testing.assert_array_equal(actual[70:], reference[70:])
                np.testing.assert_allclose(
                    actual[:70], reference[:70], rtol=0.004, atol=0.03
                )
                records.append(
                    dict(
                        k=k,
                        n=n,
                        bm=bm,
                        bn=bn,
                        max_abs=float(
                            np.max(
                                np.abs(actual[:70].astype(np.float32) - reference[:70])
                            )
                        ),
                    )
                )
        # GroupList includes an empty expert and a partial final output tile.
        ends = [3, 3, 70]
        group_segments = [(0, 0, 3), (2, 3, 67)]
        group_reference = _reference(x, codes, scales, group_segments, n)
        group_list = torch.tensor(ends, device="npu", dtype=torch.int64)
        launch = native.bind(*tensors[:3], group_list, out=out, metadata=False)
        out.fill_(-199)
        launch()
        torch.npu.synchronize()
        np.testing.assert_allclose(
            out.cpu().numpy(), group_reference, rtol=0.004, atol=0.03
        )
        del launch, tensors, out

    # Metadata mutation changes active experts, true row counts and selected BM
    # while captured pointers stay fixed. Test canary capacity after every replay.
    e, k, n, capacity = 3, 288, 128, 600
    codes, scales = fixture(e, n, k)
    p, s = pack_experts(zip(codes, scales), count=e, k=k, n=n)
    x = (np.random.default_rng(91).normal(size=(capacity, k)) * 0.25).astype(np.float16)
    tx, tp, ts = [torch.from_numpy(a).npu() for a in (x, p, s)]
    metadata = torch.from_numpy(_metadata(e, [(0, 0, 1)])).npu()
    out = torch.full((capacity, n), -199, device="npu", dtype=torch.float16)
    launch = native.bind(tx, tp, ts, metadata, out=out)
    launch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    for segments in (
        [(2, 0, 1)],
        [(1, 0, 33)],
        [(0, 0, 129)],
        [(2, 0, 300)],
        [(0, 0, 2), (1, 2, 6), (2, 8, 3)],
        [],
    ):
        metadata.copy_(torch.from_numpy(_metadata(e, segments)))
        out.fill_(-199)
        graph.replay()
        torch.npu.synchronize()
        expected = _reference(x, codes, scales, segments, n)
        actual = out.cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0.004, atol=0.03)
        live = sum(rows for _, _, rows in segments)
        np.testing.assert_array_equal(actual[live:], expected[live:])
    # An error status is a strict no-op, without consuming any Cube/AIV events.
    bad = _metadata(e, [(0, 0, 5)])
    bad[2] = 1
    metadata.copy_(torch.from_numpy(bad))
    out.fill_(-199)
    graph.replay()
    torch.npu.synchronize()
    assert bool(torch.all(out.cpu() == -199))

    # The experimental vector path is explicit after v08. It needs its own
    # replay qualification now that automatic selection stays on Cube.
    metadata.copy_(torch.from_numpy(_metadata(e, [(0, 0, 1)])))
    vector = native.bind(tx, tp, ts, metadata, out=out, block_m=1)
    vector()
    torch.npu.synchronize()
    vector_graph = torch.npu.NPUGraph()
    with torch.npu.graph(vector_graph):
        vector()
    changed_x = (x * -0.5).astype(np.float16)
    for segments in ([(0, 0, 1)], [(2, 0, 6)], []):
        metadata.copy_(torch.from_numpy(_metadata(e, segments)))
        tx.copy_(torch.from_numpy(changed_x))
        out.fill_(-199)
        vector_graph.replay()
        torch.npu.synchronize()
        np.testing.assert_allclose(
            out.cpu().numpy(),
            _reference(changed_x, codes, scales, segments, n),
            rtol=0.004,
            atol=0.03,
        )

    # Exact V4.1 SwiGLU semantics and FP16 handoff, including capacity tail.
    gu = np.random.default_rng(7).normal(0, 12, (600, 576)).astype(np.float16)
    gu_t = torch.from_numpy(gu).npu()
    act_t = torch.full((600, 288), -199, device="npu", dtype=torch.float16)
    metadata.copy_(torch.from_numpy(_metadata(e, [(0, 0, 6)])))
    act = native.bind_swiglu(gu_t, metadata, out=act_t)
    act()
    torch.npu.synchronize()
    gate = np.minimum(gu[:6, :288].astype(np.float64), 10)
    up = np.clip(gu[:6, 288:].astype(np.float64), -10, 10)
    expected = (gate / (1 + np.exp(-gate)) * up).astype(np.float16)
    np.testing.assert_allclose(
        act_t[:6].cpu().numpy(), expected, rtol=0.001, atol=0.001
    )
    np.testing.assert_array_equal(
        act_t[6:].cpu().numpy(), np.full((594, 288), -199, np.float16)
    )
    act_graph = torch.npu.NPUGraph()
    with torch.npu.graph(act_graph):
        act()
    act_graph.replay()
    torch.npu.synchronize()
    np.testing.assert_allclose(
        act_t[:6].cpu().numpy(), expected, rtol=0.001, atol=0.001
    )
    wide_graph = test_bn256_graph_device(native, quick=quick)
    result = dict(
        cases=records,
        graph_metadata_replays=7,
        explicit_vector_graph_replays=3,
        explicit_bn256_graph_replays=wide_graph,
        activation=True,
        seconds=time.monotonic() - started,
        peak_allocated_bytes=torch.npu.max_memory_allocated(),
    )
    if full_suite:
        result["automatic_bn_graph"] = test_auto_bn_device(native)
        result["activation_dimensions"] = test_activation_device(native)
        result["large"] = test_large_device(native, topologies)
        result["seconds"] = time.monotonic() - started
        result["peak_allocated_bytes"] = torch.npu.max_memory_allocated()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--topologies", type=int, nargs="+", choices=(1, 2, 4, 8), default=[8, 4, 2, 1]
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--large-only", action="store_true")
    selection.add_argument("--activation-only", action="store_true")
    selection.add_argument(
        "--full-suite",
        action="store_true",
        help="full GEMM/tail/Graph, all activation dimensions and large tiles in one process",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.full_suite and args.quick:
        parser.error("--full-suite excludes --quick")
    test_format_cpu()
    test_vector_reference_cpu()
    test_scale_broadcast_cpu()
    test_binding_cpu()
    result = dict(
        cpu_format=True,
        cpu_vector_broadcast_and_k_reduction=True,
        cpu_regular_scale_broadcast=True,
        cpu_capability_workspace_binding=True,
    )
    if args.library is not None:
        result["device"] = test_device(
            args.library,
            quick=args.quick,
            topologies=args.topologies,
            large_only=args.large_only,
            activation_only=args.activation_only,
            full_suite=args.full_suite,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

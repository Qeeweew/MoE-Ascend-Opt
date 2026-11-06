"""Matched FP16/byte-scale native GEMM, exact outputs and balanced Graph timing."""

import argparse
import json
import os
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=48)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--nodes", type=int, default=10)
    args = parser.parse_args()
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(args.physical)
    assert os.environ["ASCEND_DEVICE_ID"] == "0"
    assert args.samples > 0 and args.samples % 2 == 0 and args.nodes > 0
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.ops import NativeGroupedGemm
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import mxfp4_fp16_scales_enabled
    from deepseek_v4_1_kernels.paths import native_library_path
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture

    torch.set_num_threads(1)
    if not mxfp4_fp16_scales_enabled():
        raise RuntimeError(
            "FP16/byte comparison requires a reference library built with "
            "--enable-mxfp4-fp16-scales; select it with DSV41_NATIVE_DIR"
        )
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    records = []
    report = dict(
        library=str(native_library_path()),
        scale_encoding="sign-tagged FP16 high byte",
        records=records,
        timing="NPU events, serial bound GEMM Graph nodes; 512MiB eviction before replay",
        included="GEMM and Graph dispatch",
        excluded="packing, transfers, eviction, routing, activation, HCCL",
    )
    eviction = torch.empty(512 * 1024**2, dtype=torch.uint8, device="npu:0")

    # Each query selects one group. Expected output is S/2 itself, including
    # every supported subnormal and the largest finite power of two.
    k, n = 1280, 64
    exponent = np.broadcast_to(np.arange(104, 144, dtype=np.uint8), (n, 40)).copy()
    codes = np.full((n, k // 2), 0x11, dtype=np.uint8)
    for bm in (16, 128, 256):
        op = NativeGroupedGemm(k, n, experts=1, block_m=bm)
        pk = op.params["PANEL_K"]
        p, s = pack_experts(
            [(codes, exponent)], n=n, k=k, count=1, panel_k=pk, compact_scales=True
        )
        xh = np.zeros((40, k), dtype=np.float16)
        xh[np.arange(40), np.arange(40) * 32] = 1
        x, p, s = (torch.from_numpy(v).npu() for v in (xh, p, s))
        metadata = torch.tensor(
            [1, 40, 0, 1, 0, 0, 40, 0], dtype=torch.int64, device="npu:0"
        )
        actual = op(x, p, s, metadata).cpu().numpy()
        expected = np.broadcast_to(
            np.ldexp(np.ones((40, 1)), np.arange(104, 144)[:, None] - 128), (40, n)
        ).astype(np.float16)
        np.testing.assert_array_equal(actual, expected)
    report["all_40_exponents_all_bm"] = True

    for k, n in ((5120, 4608), (2304, 5120), (5120, 576), (288, 5120)):
        e = args.experts
        op = NativeGroupedGemm(k, n, experts=e)
        c, ex = fixture(1, n, k)
        ph, sh = pack_experts(
            zip(c, ex),
            n=n,
            k=k,
            count=1,
            panel_k=op.params["PANEL_K"],
            block_n=op.params["PACK_N"],
        )
        # Independent encoding from actual FP16 bits, rather than the
        # startup converter's checkpoint exponent arithmetic.
        tagged = np.where(
            sh < 2**-14, -sh.astype(np.float64) * 1024, sh
        ).astype(np.float16)
        compact = (tagged.view(np.uint16) >> 8).astype(np.uint8)
        compact = compact.reshape(-1, 2, 16).transpose(0, 2, 1).reshape(sh.shape).copy()
        p, s16, s8 = [
            torch.from_numpy(v).npu().expand(e, -1).contiguous()
            for v in (ph, sh, compact)
        ]
        for m in (1, 6, 16, 64, 512):
            x = torch.randn((e * m, k), dtype=torch.float16, device="npu:0") * 0.125
            entries = [e, e * m, 0, 1]
            for expert in range(e):
                entries.extend([expert, expert * m, m, 0])
            metadata = torch.tensor(entries, device="npu:0", dtype=torch.int64)
            outputs = [x.new_empty((len(x), n)) for _ in range(2)]
            stream.wait_stream(torch.npu.current_stream())
            calls, graphs = [], []
            for s, out in zip((s16, s8), outputs):
                with torch.npu.stream(stream):
                    call = op.bind(
                        x, p, s, metadata, out=out, max_expert_rows=m, mean_expert_rows=m
                    )
                    call()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(args.nodes):
                        call()
                calls.append(call)
                graphs.append(graph)
            for graph in graphs:
                graph.replay()
            torch.npu.synchronize()
            assert torch.equal(*outputs), (k, n, m)
            samples = [[], []]
            for sample in range(args.samples):
                for index in (0, 1) if sample % 2 == 0 else (1, 0):
                    with torch.npu.stream(stream):
                        eviction.fill_(sample)
                        start, stop = (
                            torch.npu.Event(enable_timing=True) for _ in range(2)
                        )
                        start.record(stream)
                        graphs[index].replay()
                        stop.record(stream)
                    stop.synchronize()
                    samples[index].append(start.elapsed_time(stop) * 1000 / args.nodes)
            times = [statistics.median(v) for v in samples]
            record = dict(
                k=k,
                n=n,
                experts=e,
                rows_per_expert=m,
                bm=calls[0].block_m,
                fp16_us=times[0],
                byte_us=times[1],
                speedup=times[0] / times[1],
                samples_us=samples,
                exact=True,
                scale_bytes=[s16.nbytes, s8.nbytes],
            )
            records.append(record)
            print(
                {key: value for key, value in record.items() if key != "samples_us"},
                flush=True,
            )
            (args.output / "result.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            del calls, graphs
    report["status"] = "passed"
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

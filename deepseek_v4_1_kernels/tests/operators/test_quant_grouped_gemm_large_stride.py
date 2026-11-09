"""ND2NZ uint16 source-stride boundary, exact sparse oracle and Graph updates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def run(args):
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(args.physical)
    assert os.environ["ASCEND_DEVICE_ID"] == "0"
    args.output.mkdir(parents=True, exist_ok=False)
    from deepseek_v4_1_kernels.runtime.health import health_snapshot
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.tests.support.quant_weights import matched_weights
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeGroupedGemm, geometry

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    n, experts, capacity = 64, 3, 269
    counts_cases = ([1, 6, 17], [0, 0, 263], [129, 1, 127], [0, 0, 0])
    records = []
    for rejected_k in (65536, 65568):
        try:
            geometry(rejected_k, n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"host accepted ND2NZ source stride K={rejected_k}")
    for k in (65504,):
        policy = geometry(k, n)
        ph, sh, decoded = matched_weights(n, k, policy["PANEL_K"], policy["PACK_N"])
        packed = torch.from_numpy(ph).npu().expand(experts, -1).contiguous()
        x = torch.empty((capacity, k), dtype=torch.float16, device="npu")
        storage = x.new_full((capacity * n + 512,), 123)
        out = storage[256:-256].view(capacity, n)
        routing = torch.zeros(4 * (experts + 1), dtype=torch.int64, device="npu")
        for fmt in ("mxfp4", "int4"):
            scale = sh
            if fmt == "mxfp4":
                tagged = np.where(sh < 2**-14, -sh.astype(np.float64) * 1024, sh).astype(np.float16)
                scale = (tagged.view(np.uint16) >> 8).astype(np.uint8)
                scale = scale.reshape(-1, 2, 16).transpose(0, 2, 1).reshape(sh.shape).copy()
            scales = torch.from_numpy(scale).npu().expand(experts, -1).contiguous()
            for bm in (16, 128, 256):
                op = NativeGroupedGemm(k, n, experts=experts, weight_format=fmt, block_m=bm)
                invoke = op.bind(x, packed, scales, routing, out=out)
                x.zero_()
                invoke()
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    invoke()
                pointers = [v.data_ptr() for v in (x, packed, scales, routing, out)]
                for generation, counts in enumerate(counts_cases):
                    table = np.full(4 * (experts + 1), -1, dtype=np.int64)
                    total = sum(counts)
                    table[:4] = [sum(v > 0 for v in counts), total, 0, 1]
                    begin, slot = 0, 4
                    for expert, count in enumerate(counts):
                        if count:
                            table[slot:slot+4] = [expert, begin, count, 0]
                            slot += 4
                        begin += count
                    routing.copy_(torch.from_numpy(table))
                    # Each row reads a different K coordinate, including the
                    # first and final group. A second nonzero crosses panels;
                    # both coefficients are exact powers of two.
                    columns = (np.arange(capacity) * 257 + generation * 31) % k
                    columns[0], columns[1] = 0, k - 1
                    other = (columns + k // 2) % k
                    source = np.zeros((capacity, k), dtype=np.float16)
                    sign = -1 if generation % 2 else 1
                    source[np.arange(capacity), columns] = sign
                    source[np.arange(capacity), other] = sign * 0.5
                    x.copy_(torch.from_numpy(source))
                    expected = np.full((capacity, n), 123, dtype=np.float16)
                    expected[:total] = (sign * (decoded[fmt][:, columns[:total]].T.astype(np.float64)
                        + 0.5 * decoded[fmt][:, other[:total]].T.astype(np.float64))).astype(np.float16)
                    for mode, call in (("eager", invoke), ("graph", graph.replay)):
                        out.fill_(123)
                        call()
                        torch.npu.synchronize()
                        # MMAD's positive-zero accumulator may canonicalize
                        # an exact negative zero; all numeric values must be exact.
                        np.testing.assert_array_equal(out.cpu().numpy(), expected,
                            err_msg=f"K={k} format={fmt} BM={bm} generation={generation} {mode}")
                        assert bool((storage[:256] == 123).all())
                        assert bool((storage[-256:] == 123).all())
                        assert pointers == [v.data_ptr() for v in (x, packed, scales, routing, out)]
                        records.append(dict(k=k, format=fmt, bm=bm, generation=generation, mode=mode, rows=total))
                del graph, invoke, op
        print(f"PASS large stride K={k}", flush=True)
    report = dict(status="passed", health=health, checks=len(records), records=records)
    (args.output / "device.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="passed", checks=len(records))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())

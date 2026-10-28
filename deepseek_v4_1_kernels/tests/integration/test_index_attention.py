"""Primary-agent review: native QLI -> AscendFlow C1/C2, eager and Graph.

No CPU transfer or tensor allocation occurs between the two device operators.
The CPU oracles below are used only after the combined launch has completed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.ops.attention import SparseAttention
from deepseek_v4_1_kernels.ops.qli import QLIPlan
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.tests.references.attention import (
    attention_data,
    attention_oracle,
)
from deepseek_v4_1_kernels.tests.references.qli import compare as compare_indices
from deepseek_v4_1_kernels.tests.references.qli import oracle as qli_oracle


def check(mode, indexer, index_inputs, attention_args, output, label, records):
    cpu_index = [x.cpu() for x in index_inputs]
    scores, valid, _ = qli_oracle(
        *cpu_index,
        indexer._pages_cpu,
        indexer._cu_cpu.tolist(),
        indexer._lengths_cpu.tolist(),
        indexer._residual_cpu.tolist(),
        indexer.ratio,
    )
    compare_indices(indexer.indices, scores, valid)
    cpu_attention = [x.cpu() for x in attention_args]
    expected = attention_oracle(mode, cpu_attention).float()
    actual = output.cpu().float()
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)
    record = {
        "case": label,
        "status": "passed",
        "max_abs": (actual - expected).abs().max().item(),
    }
    records.append(record)
    print(json.dumps(record), flush=True)


def run(mode, native, artifacts, records):
    ratio = 1 if mode == "c1" else 2
    args = attention_data(mode, 1, 6, 4096, "full", [6])
    # Use exactly the same compressed physical-page mapping for Indexer and MLA.
    table, lengths, residual = args[5], args[8], args[9]
    indexer = QLIPlan(
        [0, 6],
        lengths,
        table,
        ratio=ratio,
        residual=residual,
        page_size=128 // ratio,
        library_dir=native,
    )
    qi = torch.randint(-128, 128, (6, 32, 128), dtype=torch.int8)
    ki = torch.randint(-128, 128, (32, 128 // ratio, 128), dtype=torch.int8)
    weights = (torch.rand(6, 32) * 0.5 + 0.1).half()
    qs = (torch.rand(6, 32) * 0.02 + 0.001).half()
    ks = (torch.rand(32, 128 // ratio) * 0.02 + 0.001).half()
    index_inputs = [x.npu() for x in (qi, ki, weights, qs, ks)]
    device_args = [x.npu() for x in args]
    device_args[3] = indexer.indices.view(6, 1, 512)
    output = torch.empty_like(device_args[0])
    stream = torch.npu.Stream()
    with TorchRuntime() as runtime:
        attention = SparseAttention(runtime, artifacts / mode / "sparse_mla.so")

        def chain():
            indexer.run(*index_inputs)
            attention(*device_args, out=output)

        with torch.npu.stream(stream):
            for _ in range(2):
                chain()
        stream.synchronize()
        check(
            mode, indexer, index_inputs, device_args, output, f"{mode}/eager", records
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            chain()
        addresses = [x.data_ptr() for x in index_inputs + device_args + [output]]
        for generation, length in enumerate((129, 4095)):
            # Change Q, Indexer K/scales, main BF16 caches and scheduler data.
            # Both kernel launches continue sharing the captured index buffer.
            index_inputs[0].copy_(torch.randint(-128, 128, qi.shape, dtype=torch.int8))
            index_inputs[1].copy_(torch.randint(-128, 128, ki.shape, dtype=torch.int8))
            index_inputs[4].copy_((torch.rand_like(ks) * 0.02 + 0.001).half())
            fresh = attention_data(mode, 1, 6, 4096, "mixed", [6])
            fresh[4].copy_(args[4])
            fresh[5].copy_(table)
            fresh[7].fill_(length)
            fresh[8].fill_(length // ratio)
            fresh[9].fill_(length % ratio)
            if generation == 0:
                fresh[10].fill_(7)
            for pos, (dst, src) in enumerate(zip(device_args, fresh)):
                if pos != 3:
                    dst.copy_(src)
            indexer.update([0, 6], [length // ratio], residual=[length % ratio])
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            assert addresses == [
                x.data_ptr() for x in index_inputs + device_args + [output]
            ]
            check(
                mode,
                indexer,
                index_inputs,
                device_args,
                output,
                f"{mode}/graph{generation}",
                records,
            )
        # Destroy Graph while its runtime, plans, arenas and inputs are alive.
        del graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=6)
    parser.add_argument("--native", type=Path, default=ROOT / "build/native")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "build/af")
    options = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(options.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(747)
    records = []
    for mode in ("c1", "c2"):
        run(mode, options.native, options.artifacts, records)
    directory = ROOT / "runs/integration"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chain.json").write_text(
        json.dumps(
            {"physical_device": options.physical, "status": "passed", "cases": records},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Real DeepSeek expert MoE, synthetic BF16 activations, complete TP sum."""
import argparse
import json
from pathlib import Path
import struct

import torch
from test_mxfp4_moe import load_library, make_engine, reference, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    load_library(args.library)
    weight_map = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}

    def read(name):
        path = args.model / weight_map[name]
        if path not in headers:
            with path.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                headers[path] = (8 + length, json.loads(stream.read(length)))
        base, header = headers[path]
        tensor = header[name]
        assert tensor["dtype"] in ("I8", "U8", "F8_E8M0")
        lo, hi = tensor["data_offsets"]
        with path.open("rb") as stream:
            stream.seek(base + lo)
            data = bytearray(stream.read(hi - lo))
        return torch.frombuffer(data, dtype=torch.uint8).reshape(tensor["shape"])

    weights = []
    for expert in (0, 1, 2):
        matrices = []
        for proj in ("w1", "w3", "w2"):
            stem = f"layers.0.ffn.experts.{expert}.{proj}"
            matrices.extend((read(stem + ".weight"), read(stem + ".scale")))
        weights.append(matrices)
    h, inter = weights[0][0].shape[1] * 2, weights[0][0].shape[0]
    rng = torch.Generator().manual_seed(20261026)
    for m in (1, 8, 33):
        x = torch.randn(m, h, generator=rng).bfloat16()
        ids = torch.tensor([[0, 1, 2]], dtype=torch.int32).expand(m, -1).contiguous()
        route = torch.rand(m, 3, generator=rng)
        route /= route.sum(-1, keepdim=True)
        expected = reference(x.float(), ids, route, weights)
        for tp in (1, 2, 4, 8):
            result = torch.zeros(m, h)
            for rank in range(tp):
                result += make_engine(weights, h, inter, tp, rank, nodes=(rank,), threads=2).forward(x, ids, route)
            relative = compare(result, expected, f"real MoE M={m} TP={tp}")
            print(f"PASS real MoE M={m} TP={tp} relative_l2={relative:.6g}", flush=True)


if __name__ == "__main__":
    main()

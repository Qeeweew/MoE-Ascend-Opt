"""Real DeepSeek expert MoE, synthetic BF16 activations, CPU-internal TP sum."""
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
    parser.add_argument("--stream", action="store_true", help="also validate the production bounded checkpoint reader")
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
    if args.stream:
        from itertools import islice
        import os
        from unittest.mock import patch
        from types import SimpleNamespace
        from moe_ascend_npu.patches.dsv41_checkpoint import ExpertCheckpoint
        from moe_ascend_npu.patches.mxfp4_offload import MXFP4OffloadMethod

        with patch.dict(os.environ, {"MOE_DSV41_910B": "1", "MOE_DSV41_STREAM_EXPERTS": "1"}):
            method = MXFP4OffloadMethod(cpu_tp_size=4)
            layer = torch.nn.Module()
            method.create_weights(layer, 3, h, inter, torch.bfloat16)
            method.create_moe_runner(layer, SimpleNamespace(activation="silu", is_gated=True,
                apply_router_weight_on_input=False, swiglu_limit=10.))
            reader = ExpertCheckpoint(args.model)
            for name, tensor in islice(reader, 18):
                parts = name.split(".")
                expert, shard, kind = int(parts[4]), parts[5], parts[6]
                n = ("w1", "w3", "w2").index(shard) * 2 + int(kind == "scale")
                torch.testing.assert_close(tensor, weights[expert][n], rtol=0, atol=0)
                param_name = ("w2" if shard == "w2" else "w13") + ("_weight_scale_inv" if kind == "scale" else "_weight")
                method.weight_loader(getattr(layer, param_name), tensor, param_name, shard, expert)
            method.process_weights_after_loading(layer)
            baseline = make_engine(weights, h, inter, tp=4, threads=20)
            assert baseline.packed_bytes() == method.handle.packed_bytes()
            for rows in (1, 6, 33):
                x = torch.randn(rows, h).bfloat16()
                ids = torch.arange(3, dtype=torch.int32)[None].expand(rows, -1).contiguous()
                route = torch.rand(rows, 3)
                torch.testing.assert_close(method.handle.forward(x, ids, route), baseline.forward(x, ids, route), rtol=0, atol=0)
            print(f"PASS real streaming: raw input={method.staging_peak_bytes} bytes/expert, packed={method.handle.packed_bytes()} bytes, bitwise output M=1/6/33", flush=True)
    rng = torch.Generator().manual_seed(20261026)
    for m in (1, 5, 6, 7, 8, 33):
        x = torch.randn(m, h, generator=rng).bfloat16()
        ids = torch.tensor([[0, 1, 2]], dtype=torch.int32).expand(m, -1).contiguous()
        route = torch.rand(m, 3, generator=rng)
        route /= route.sum(-1, keepdim=True)
        expected = reference(x.float(), ids, route, weights)
        for tp in (1, 2, 4, 8):
            result = make_engine(weights, h, inter, tp=tp, threads=2).forward(x, ids, route)
            relative = compare(result, expected, f"real MoE M={m} TP={tp}")
            print(f"PASS real MoE M={m} TP={tp} relative_l2={relative:.6g}", flush=True)


if __name__ == "__main__":
    main()

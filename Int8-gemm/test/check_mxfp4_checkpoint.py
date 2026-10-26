"""Validate real checkpoint FP4 bytes/scales using the standalone C++ oracle.

python Int8-gemm/test/check_mxfp4_checkpoint.py /mnt/models/DeepSeek-V4.1-Flash-1017
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("/tmp/moe-mxfp4-gemm/test_mxfp4_gemm"))
    parser.add_argument("--expert", action="append", help="e.g. layers.0:0 or mtp.2:36")
    args = parser.parse_args()
    weight_map = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}

    def read(name):
        shard = args.model / weight_map[name]
        if shard not in headers:
            with shard.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                headers[shard] = (8 + length, json.loads(stream.read(length)))
        start, header = headers[shard]
        tensor = header[name]
        assert tensor["dtype"] in ("I8", "U8", "F8_E8M0"), tensor
        lo, hi = tensor["data_offsets"]
        with shard.open("rb") as stream:
            stream.seek(start + lo)
            data = stream.read(hi - lo)
        assert len(data) == hi - lo
        return tensor["shape"], data

    with tempfile.TemporaryDirectory(prefix="mxfp4-checkpoint-") as tmp:
        for expert in args.expert or ["layers.0:0", "layers.20:0", "mtp.2:36"]:
            layer, number = expert.split(":")
            for projection in ("w1", "w3", "w2"):
                stem = f"{layer}.ffn.experts.{int(number)}.{projection}"
                (n, k_half), weights = read(stem + ".weight")
                scale_shape, scales = read(stem + ".scale")
                assert scale_shape == [n, k_half // 16]
                w_path, s_path = Path(tmp) / "weights.bin", Path(tmp) / "scales.bin"
                w_path.write_bytes(weights)
                s_path.write_bytes(scales)
                print(stem, flush=True)
                subprocess.run([str(args.binary), str(n), str(k_half * 2), str(w_path), str(s_path)], check=True)


if __name__ == "__main__":
    main()

"""Cold-cache device preparation must reuse binaries across request extents."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", nargs="+", help="limit preparation to these components")
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    cache = Path(os.environ["DSV41_JIT_CACHE_DIR"]).resolve()

    def artifacts():
        return {str(p.parent.relative_to(cache)) for p in cache.glob("cache/*/.committed")}

    assert not artifacts(), "use an empty task-specific JIT cache to prove reuse"
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.runtime.native import load_library

    torch.npu.set_device(0)
    load_library()
    properties = torch.npu.get_device_properties(0)
    workers = properties.vector_core_num
    cube = properties.cube_core_num
    records = []

    def pair(component, first, second):
        if args.components and component not in args.components:
            return
        before = artifacts()
        started = time.monotonic()
        operation = getattr(torch.ops.dsv41, "precompile_" + component)
        operation(**first)
        prepared = artifacts()
        assert prepared > before, (component, "first configuration produced no new artifact")
        operation(**{**first, **second})
        after = artifacts()
        assert after == prepared, (component, "request extent created a new binary", after - prepared)
        record = dict(component=component, first=first, changed=second,
                      artifacts=sorted(prepared - before), seconds=time.monotonic() - started)
        records.append(record)
        print(json.dumps(record), flush=True)

    for operation in ("rms_norm", "swiglu"):
        pair("elementwise", dict(operation=operation, rows=1, width=256, workers=workers), dict(rows=6))
    pair("engram", dict(rows=1, vocab=128, width=256, workers=workers), dict(rows=6))
    for commit in (False, True):
        pair("compressor", dict(ratio=2, width=128, slots=72, workers=workers,
                                batches=1, tokens=6, commit=commit), dict(batches=8, tokens=48))
    for prepare in (False, True):
        pair("dspark_schedule", dict(rows=1, gamma=6, columns=5, workers=workers, prepare=prepare),
             dict(rows=17))
    pair("ced", dict(stage="metadata", batch=1, capacity=16), dict(batch=8, capacity=96))
    pair("ced", dict(stage="copy", map_rows=6, source_rows=128, output_rows=6,
                     row_bytes=256, workers=workers), dict(map_rows=48, output_rows=48))
    pair("moe_routes", dict(stage="partition", workers=workers, slots=6, first=0, experts=48),
         dict(slots=48, first=336))
    for stage in ("gather", "combine"):
        pair("moe_routes", dict(stage=stage, workers=workers, rows=1, hidden=256, topk=6),
             dict(rows=6))
    pair("router", dict(rows=1, experts=384, topk=6, workers=workers, dp_stride=1),
         dict(rows=6, dp_stride=6))
    pair("page_metadata", dict(request_rows=72, context=4096, mapping_size=8192,
                               page_rows=128, window_rows=128, workers=workers, batch=1, block=6),
         dict(batch=8))
    pair("engram_ops", dict(stage="hash", rows=1, batch=1, workers=workers,
                            history_rows=72, vocab=128, layers=4, history_tokens=4, heads=2),
         dict(rows=6, batch=6))
    pair("engram_ops", dict(stage="commit", rows=1, batch=1, workers=workers,
                            history_rows=72, history_tokens=4), dict(rows=6, batch=6))
    pair("engram_ops", dict(stage="gate", rows=1, workers=workers, width=256, branches=4),
         dict(rows=6))
    pair("position_quant", dict(operation=0, rows=16, worker_budget=workers, heads=16,
                                dim=128, rotary_dim=64, has_trig=True), dict(rows=32))
    pair("position_quant", dict(operation=1, rows=1, worker_budget=workers, heads=16,
                                dim=128, rotary_dim=64, mode=1), dict(rows=6))
    pair("projection", dict(rows=1, k=256, n=256, groups=1, grouped=False, fp32=False,
                            tile_rows=16, tile_columns=128, panel_columns=128,
                            dot_columns=64, workers=cube), dict(rows=6))
    pair("attention", dict(tokens=1, heads=16, width=128, batch=1, columns=32,
                           page_rows=128, window_rows=128, workers=cube), dict(tokens=6, batch=3))
    pair("qli", dict(rows=1, batch=1, heads=16, depth=128, topk=128, mode=3,
                     page_rows=128, page_columns=8, key_page_stride=16384,
                     scale_page_stride=128, ratio=1, score_workers=cube), dict(rows=6, batch=3))
    for stage in ("project_vector", "stats", "combine", "mean"):
        pair("mhc", dict(stage=stage, rows=1, branches=4, width=5120), dict(rows=6))
    pair("w8a8", dict(rows=42, k=512, n=512, weight_batches=1, group_size=256,
                      nz=False, bm=48, bn=256, pack=2, dataflow="blocked",
                      quant_rows=32, gemm_workers=cube), dict(rows=96))

    # Bind goes through the real tensor interface as well as the explicit
    # preparation APIs. Different runtime broadcast extents share BM48 above.
    from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group
    before = artifacts()
    weight = torch.ones(512, 512, dtype=torch.int8, device="npu")
    scales = torch.full((2, 512), 128, dtype=torch.float16, device="npu")
    for rows in ((40, 42, 48) if not args.components or "w8a8" in args.components else ()):
        x = torch.ones(rows, 512, dtype=torch.bfloat16, device="npu")
        prepared = W8A8Group(group_size=256).bind(x, weight, scales)
        prepared()
        torch.npu.synchronize()
        torch.testing.assert_close(prepared.output.cpu().float(), torch.full((rows, 512), 512.),
                                   rtol=0.008, atol=0.)
        assert artifacts() == before, "real bind missed the explicitly prepared plan"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(status="passed", physical=args.physical,
                                          artifacts=len(artifacts()), pairs=records), indent=2) + "\n")


if __name__ == "__main__":
    main()

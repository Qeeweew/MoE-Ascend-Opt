"""Fused routing -> actual streamed MXFP4 MoE and SGLang adapter; no server."""

import argparse
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.ops.router import Router
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.mxfp4_prefill import StreamedMXFP4MoE
from deepseek_v4_1_kernels.tests.references.mxfp4_prefill import reference
from deepseek_v4_1_kernels.tests.support.mxfp4 import check, weights
from moe_ascend_npu.patches.dsv41_moe import _forward
from moe_ascend_npu.patches.mxfp4_offload import MXFP4OffloadMethod


class Gate(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(384, hidden, device="npu") * 0.05)
        self.e_score_correction_bias = torch.full((384,), -100.0, device="npu")
        self.e_score_correction_bias[:7] = 100.0

    def forward(self, x, allocator=None):
        return torch.nn.functional.linear(x.float(), self.weight)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--library-dir", type=Path, default=ROOT / "build/native")
    a = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(a.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(7128)
    importlib.import_module("nanovllm_ext")
    h, i = 256, 384
    experts = weights(7, h, i)
    engine = torch.classes.nanovllm.MXFP4MoE(384, h, i, 4, [], 2, 10.0, True)
    for e, w in enumerate(experts):
        engine.load_expert(e, *w)
    runner = StreamedMXFP4MoE(engine, h, i, 384, tile_rows=64)
    router = Router(library_dir=a.library_dir)
    method = MXFP4OffloadMethod(cpu_tp_size=4)
    method.handle = engine
    method.npu_prefill = runner
    method.npu_prefill_min_tokens = 1
    gate = Gate(h)
    shared = torch.nn.Linear(h, h, bias=False, dtype=torch.bfloat16, device="npu")
    # Match the shared-expert adapter weight/dtype contract in this fixture.
    shared.gate_up_proj = SimpleNamespace(weight=shared.weight, quant_method=None)
    shared.down_proj = SimpleNamespace(weight=shared.weight, quant_method=None)
    moe = SimpleNamespace(
        tp_size=1,
        moe_ep_size=1,
        _enable_a2a_moe=False,
        num_fused_shared_experts=0,
        _fuse_shared_experts_inside_sbo=False,
        is_hash=False,
        gate=gate,
        shared_experts=shared,
        _dsv41_router=router,
        experts=SimpleNamespace(quant_method=method),
        routed_scaling_factor=1.5,
        config=SimpleNamespace(image_token_id=128819),
        _shared_expert_tp1=True,
        _forward_shared_experts=lambda x, allocator: shared(x),
    )
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(), torch.npu.stream(stream):
        for rows in (1, 6, 33, 129, 1025):
            x = torch.randn(rows, h, device="npu", dtype=torch.bfloat16)
            live = torch.tensor(
                [rows - 1 if rows > 6 else rows], dtype=torch.int32, device="npu"
            )
            fb = SimpleNamespace(
                moe_num_token_non_padded=lambda live=live: live,
                forward_mode=SimpleNamespace(
                    is_extend_without_speculative=lambda: True
                ),
            )
            plan = router.route(gate(x), gate.e_score_correction_bias, valid_rows=live)
            routed = runner.finish(
                runner.start(x, plan.ids, plan.weights, routing_plan=plan)
            )
            baseline = runner(x, plan.ids, plan.weights)
            assert torch.equal(routed, baseline), (
                f"bucket mapping changed MoE result, M={rows}"
            )
            expected = reference(x.cpu(), plan.ids.cpu(), plan.weights.cpu(), experts)
            check(routed, expected, f"fused route -> MXFP4 M={rows}")
            # The actual SGLang patch must consume the native plan, without Torch sort.
            with patch(
                "torch.sort", side_effect=AssertionError("unexpected route sort")
            ):
                actual = _forward(moe, x, fb, None, None, None, False, False)
            assert torch.equal(actual, baseline + shared(x)), (
                f"SGLang fused path M={rows}"
            )
            print(
                f"PASS SGLang gate/router/shared/routed chain without sort M={rows}",
                flush=True,
            )
    stream.synchronize()
    print("PASS fused routing/MXFP4/SGLang adapter chain", flush=True)


if __name__ == "__main__":
    main()

"""Exercise automatic format selection, shared BF16, streaming and callback Graph in a real SGLang layer."""
import argparse
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
import nanovllm_ext

from test_quarot_moe import decode, fixtures, projection, quantize, reference
from moe_ascend_npu.integrations.sglang import install
from sglang.srt.hardware_backend.npu.dsv41.linear import SharedW8A8Method
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import ServerArgs


def shared_reference(x, gate_weight, down_weight):
    gu = projection(quantize(x, False), gate_weight)
    gate, up = gu.chunk(2, dim=1)
    mid = (torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)).bfloat16()
    return projection(quantize(mid, True), down_weight)


def check():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = ServerArgs.from_cli_args(parser.parse_args([
        "--model-path", "/mnt/models/DeepSeek-V4.1-Flash-1017-quarot-int4-g32",
        "--device", "npu", "--enable-moe-offload", "--disable-shared-experts-fusion",
    ]))
    publish(args, role="scheduler")
    cfg = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=256, moe_intermediate_size=256, n_routed_experts=384,
        n_shared_experts=1, routed_scaling_factor=1.5, hidden_act="silu", topk_method="noaux_tc",
        num_experts_per_tok=6, norm_topk_prob=True, n_group=1, topk_group=1, scoring_func="sqrtsoftplus",
        swiglu_limit=10., router_fp32=True, vocab_size=129280,
    )
    quant = SimpleNamespace(
        is_fp4_experts=True, _dsv41_g32=True, get_name=lambda: "fp8",
        get_quant_method=lambda layer, prefix: (
            SharedW8A8Method(interleaved=prefix.endswith(".down_proj"))
            if "shared_experts." in prefix else UnquantizedLinearMethod()
        ),
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("npu"):
            layer = DeepseekV2MoE(cfg, 0, quant_config=quant, is_deepseek_v4=True)
    finally:
        torch.set_default_dtype(previous)
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    draft_config = SimpleNamespace(**{**vars(quant), "_dsv41_g32": False, "_dsv41_is_draft": True})
    draft = FusedMoE(3, 256, 256, 0, top_k=3, params_dtype=torch.bfloat16,
                     quant_config=draft_config, swiglu_limit=10.)
    assert draft.quant_method.weight_format == "mxfp4"
    method = layer.experts.quant_method
    assert method.weight_format == "quarot_g32"
    parts = list(fixtures(256, 256))
    for e in range(384):
        for j, (w, s) in enumerate(zip(parts[e % 2][::2], parts[e % 2][1::2])):
            shard = ("w1", "w3", "w2")[j]
            prefix = "w2" if j == 2 else "w13"
            for kind, t in (("_weight", w), ("_weight_scale_inv", s)):
                method.weight_loader(getattr(layer.experts, prefix + kind), t, prefix + kind, shard, e)
    method.process_weights_after_loading(layer.experts)
    gen = torch.Generator().manual_seed(7821)
    shared = []
    with torch.no_grad():
        layer.gate.weight.copy_(torch.randn(384, 256, generator=gen) * .01)
        layer.gate.e_score_correction_bias.copy_(torch.randn(384, generator=gen) * .01)
        for proj in (layer.shared_experts.gate_up_proj, layer.shared_experts.down_proj):
            weight = torch.randint(-10, 11, proj.weight.shape, generator=gen, dtype=torch.int8)
            proj.weight.copy_(weight)
            proj.weight_scale_inv.fill_(.003)
            shared.append((weight.double(), proj.weight_scale_inv.cpu().flatten()))
            proj.quant_method.process_weights_after_loading(proj)
    decoded = [decode(p) for p in parts]
    batch = SimpleNamespace(moe_num_token_non_padded=lambda: None,
                            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True))
    for m in (1, 33):
        x = torch.randn(m, 256, generator=gen).bfloat16().npu()
        with torch.inference_mode(), patch.object(method, "start", wraps=method.start) as routed, \
                patch.object(method.npu_prefill, "start", wraps=method.npu_prefill.start) as streamed:
            pieces = layer(x, batch, return_moe_output=True)
            assert streamed.call_count == int(m >= 32)
            topk = routed.call_args.args[1]
            expected = reference(
                x.cpu(),
                topk.topk_ids.cpu() % 2,
                topk.topk_weights.cpu(),
                decoded,
                fp32_mid=bool(streamed.call_count),
            )
            for actual, ref in ((pieces.routed, expected), (pieces.shared, shared_reference(x.cpu(), *shared))):
                assert actual.dtype == torch.bfloat16
                oracle = ref.bfloat16().float()
                rel = (actual.cpu().float() - oracle).norm() / oracle.norm()
                assert rel < .005, (m, rel)
        print(f"PASS SGLang G32 shared and routed BF16 M={m}, streamed={bool(streamed.call_count)}", flush=True)
        if m == 1:
            with torch.inference_mode():
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    layer(x, batch)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    output = layer(x, batch)
                x.neg_()
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                assert torch.equal(output.cpu(), layer(x, batch).cpu())
            print("PASS G32 shared + routed BF16 Graph replay", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    install()
    with patch.dict(os.environ, MOE_CPU_OFFLOAD_NPU_PREFILL="1", DSV41_NPU_PREFILL_MIN_TOKENS="32",
                    DSV41_NPU_PREFILL_TILE_ROWS="32", DSV41_NPU_PREFILL_TRANSFER_SLOTS="2"), \
            get_parallel().override(moe_tp_size=1, moe_tp_rank=0, moe_ep_size=1, moe_ep_rank=0,
                                    tp_size=1, tp_rank=0, tp_group=None):
        check()

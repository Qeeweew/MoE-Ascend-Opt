"""Exercise the real patch's checkpoint loader/TP slices without a full model."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from test_mxfp4_moe import load_library, make_weights, reference, compare
from moe_ascend_npu.patches.mxfp4_offload import MXFP4OffloadMethod, MXFP4CPUDispatcher, is_mxfp4_config


def load_weights(method, layer, weights):
    for e, tensors in enumerate(weights):
        for projection, (w, s) in enumerate(zip(tensors[0::2], tensors[1::2])):
            shard = ("w1", "w3", "w2")[projection]
            prefix = "w13" if projection < 2 else "w2"
            method.weight_loader(getattr(layer, prefix + "_weight"), w.view(torch.int8), prefix + "_weight", shard, e)
            method.weight_loader(getattr(layer, prefix + "_weight_scale_inv"), s.view(torch.float8_e8m0fnu), prefix + "_weight_scale_inv", shard, e)
    method.process_weights_after_loading(layer)


def actual_layer(library, weights, x, ids, routing):
    """Use upstream constructor/dispatch/apply/combine, with real runtime args."""
    sys.path.insert(0, str(library.resolve().parent))
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from moe_ascend_npu.patches import apply_patches

    apply_patches()
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = ServerArgs.from_cli_args(parser.parse_args([
        "--model-path", "/mnt/models/DeepSeek-V4.1-Flash-1017", "--device", "npu",
        "--enable-moe-offload", "--moe-offload-quant-type", "mxfp4",
    ]))
    assert args.enable_moe_offload and args.moe_offload_quant_type == "mxfp4"
    publish(args, role="scheduler")
    config = SimpleNamespace(is_fp4_experts=True, get_name=lambda: "fp8")
    # This explicit method must be overridden before create_weights, and the
    # original quant_config must remain installed for nonexpert model layers.
    for tp in (1, 2, 4, 8):
        result = torch.zeros_like(x, dtype=torch.float32)
        for rank in range(tp):
            with get_parallel().override(moe_tp_size=tp, moe_tp_rank=rank, moe_ep_size=1,
                    moe_ep_rank=0, tp_size=tp, tp_rank=rank, attn_tp_size=tp, tp_group=None):
                layer = FusedMoE(3, 64, 256, 0, top_k=3, params_dtype=torch.bfloat16,
                    quant_config=config, quant_method=object(), swiglu_limit=10.)
                assert isinstance(layer.quant_method, MXFP4OffloadMethod)
                assert layer.quant_config is config
                assert layer.should_fuse_routed_scaling_factor_in_topk
                load_weights(layer.quant_method, layer, weights)
                assert isinstance(layer.dispatcher, MXFP4CPUDispatcher)
                topk = StandardTopKOutput(routing, ids, None)
                result += layer(x, topk).float()
        compare(result, reference(x.float(), ids, routing, weights), f"upstream FusedMoE TP={tp}")
    # Also exercise the actual layer through its graph-safe NPU bridge.
    torch.npu.set_device(0)
    with get_parallel().override(moe_tp_size=1, moe_tp_rank=0, moe_ep_size=1,
            moe_ep_rank=0, tp_size=1, tp_rank=0, tp_group=None):
        layer = FusedMoE(3, 64, 256, 0, top_k=3, params_dtype=torch.bfloat16,
            quant_config=config, swiglu_limit=10.)
        load_weights(layer.quant_method, layer, weights)
        second = FusedMoE(3, 64, 256, 1, top_k=3, params_dtype=torch.bfloat16,
            quant_config=config, swiglu_limit=10.)
        load_weights(second.quant_method, second, weights)
        nx, ni, nw = x.npu(), ids.npu(), routing.npu()
        topk = StandardTopKOutput(nw, ni, None)
        expected = reference(x.float(), ids, routing, weights)
        compare(layer(nx, topk).cpu(), expected, "upstream FusedMoE NPU")
        compare(second(nx, topk).cpu(), expected, "shared callback manager across layers")
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            layer(nx, topk)
            second(nx, topk)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = layer(nx, topk)
            second_output = second(nx, topk)
        for _ in range(2):
            nw.copy_(nw * .5)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            compare(output.cpu(), reference(x.float(), ids, nw.cpu(), weights), "upstream FusedMoE NPU graph")
            compare(second_output.cpu(), reference(x.float(), ids, nw.cpu(), weights), "second layer NPU graph")
    print("PASS upstream FusedMoE constructor/CLI/dispatch/combine, TP=1/2/4/8, NPU eager + Graph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    load_library(args.library)
    weights = make_weights(e=3, h=64, i=256)
    rng = torch.Generator().manual_seed(98)
    x = torch.randn(17, 64, generator=rng).bfloat16()
    ids = torch.randint(0, 3, (17, 3), dtype=torch.int32, generator=rng)
    routing = torch.rand(17, 3, generator=rng)
    for tp in (1, 2, 4, 8):
        result = torch.zeros_like(x, dtype=torch.float32)
        for rank in range(tp):
            method = MXFP4OffloadMethod()
            layer = torch.nn.Module()
            layer.moe_tp_rank, layer.moe_tp_size, layer.moe_ep_size = rank, tp, 1
            method.create_weights(layer, 3, 64, 256 // tp, torch.bfloat16, moe_intermediate_size=256)
            method.create_moe_runner(layer, SimpleNamespace(activation="silu", is_gated=True,
                apply_router_weight_on_input=False, swiglu_limit=10.))
            load_weights(method, layer, weights)
            assert layer.w13_weight.numel() == 0 and layer.w2_weight.numel() == 0
            dispatch = SimpleNamespace(hidden_states=x, topk_output=SimpleNamespace(topk_ids=ids, topk_weights=routing))
            result += method.apply(layer, dispatch).hidden_states.float()
        compare(result, reference(x.float(), ids, routing, weights), f"SGLang patch TP={tp}")
    assert is_mxfp4_config(SimpleNamespace(is_fp4_experts=True))
    print("PASS SGLang checkpoint loader: raw E8M0 bytes, gate/up order, TP=1/2/4/8, rank partials, released raw copies")
    if args.library and "nanovllm_ext" in args.library.name:
        actual_layer(args.library, weights, x, ids, routing)


if __name__ == "__main__":
    main()

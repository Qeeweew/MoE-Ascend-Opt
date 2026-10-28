"""Exercise the real patch's checkpoint loader/CPU TP without a full model."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, enumerate as threads
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_mxfp4_moe import load_library, make_weights, reference, compare
from moe_ascend_npu.patches.mxfp4_offload import MXFP4OffloadMethod, MXFP4CPUDispatcher, is_mxfp4_config


def indexed_stream(weights, x, ids, routing):
    """Real indexed reader + native repack, with cross-shard weights-first input."""
    from safetensors.torch import save_file
    from moe_ascend_npu.patches.dsv41_checkpoint import ExpertCheckpoint

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
        "MOE_DSV41_910B": "1", "MOE_DSV41_STREAM_EXPERTS": "1"
    }):
        root = Path(tmp)
        shards = [{}, {}]
        original = {}
        for expert, pieces in enumerate(weights):
            for n, value in enumerate(pieces):
                name = f"layers.0.ffn.experts.{expert}.{('w1', 'w3', 'w2')[n // 2]}.{('weight', 'scale')[n % 2]}"
                shards[n % 2][name] = value
                original[name] = value
        shards[0]["norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        shards[0]["layers.0.engram.embed.weight"] = torch.arange(64, dtype=torch.uint8)
        index = {}
        for n, tensors in enumerate(shards):
            file = f"shard{n}.safetensors"
            save_file(tensors, root / file)
            index.update({name: file for name in tensors})
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        reader = ExpertCheckpoint(root)
        method = MXFP4OffloadMethod(cpu_tp_size=4)
        layer = torch.nn.Module()
        method.create_weights(layer, 3, 64, 256, torch.bfloat16)
        assert all(p.numel() == 0 for p in layer.parameters()), "raw expert storage was allocated"
        method.create_moe_runner(layer, SimpleNamespace(activation="silu", is_gated=True,
            apply_router_weight_on_input=False, swiglu_limit=10.))
        for name, tensor in reader:
            if name == "norm.weight":
                continue
            if ".engram.embed." in name:
                assert not getattr(tensor, "_sglang_runai_streamer_tensor", False)
                owned_engram = tensor
                continue
            torch.testing.assert_close(tensor, original[name].view(torch.uint8), rtol=0, atol=0)
            parts = name.split(".")
            expert, shard, kind = int(parts[4]), parts[5], parts[6]
            param_name = ("w2" if shard == "w2" else "w13") + ("_weight_scale_inv" if kind == "scale" else "_weight")
            method.weight_loader(getattr(layer, param_name), tensor, param_name, shard, expert)
            assert len(method._pending) <= 5
        method.process_weights_after_loading(layer)
        assert method._pending_expert is None and not method._pending
        assert reader.peak_expert_bytes == sum(t.numel() for t in weights[0])
        assert method.staging_peak_bytes == reader.peak_expert_bytes
        # Ordinary mmap inputs remain valid after the reader closes, so the
        # upstream executor can copy the two Engram table pairs asynchronously.
        torch.testing.assert_close(owned_engram, torch.arange(64, dtype=torch.uint8))
        bounded = ExpertCheckpoint(root)
        read_expert = bounded._read_expert
        started = []
        lookahead_ready = Event()

        def record_read(prefix):
            started.append(prefix)
            values = read_expert(prefix)
            if len(started) == 2:
                lookahead_ready.set()
            return values

        with patch.object(bounded, "_read_expert", side_effect=record_read):
            source = iter(bounded)
            next(source)
            assert lookahead_ready.wait(5), "next expert was not prefetched"
            assert len(started) == 2, "reader ran beyond its two-expert input bound"
            source.close()
            assert not any(t.name.startswith("dsv41-input") for t in threads()), "reader did not join on close"

        failed = ExpertCheckpoint(root)
        read_expert = failed._read_expert

        def fail_second(prefix):
            if prefix.endswith(".1"):
                raise OSError("checkpoint read failed")
            return read_expert(prefix)

        with patch.object(failed, "_read_expert", side_effect=fail_second):
            source = iter(failed)
            for _ in range(6):
                next(source)
            try:
                next(source)
            except OSError as error:
                assert str(error) == "checkpoint read failed"
            else:
                raise AssertionError("prefetch error was swallowed")
            assert not any(t.name.startswith("dsv41-input") for t in threads()), "reader did not join on error"
        dispatch = SimpleNamespace(hidden_states=x, topk_output=SimpleNamespace(topk_ids=ids, topk_weights=routing))
        result = method.apply(layer, dispatch).hidden_states.float()
        compare(result, reference(x.float(), ids, routing, weights), "indexed streaming CPU_TP=4")
        print(f"PASS indexed streaming: packed={method.handle.packed_bytes()} bytes, <=2 expert inputs, zero raw parameters, close/error joined")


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
    for cpu_tp in (1, 2, 4, 8):
        with get_parallel().override(moe_tp_size=1, moe_tp_rank=0, moe_ep_size=1,
                moe_ep_rank=0, tp_size=1, tp_rank=0, tp_group=None):
            layer = FusedMoE(3, 64, 256, 0, top_k=3, params_dtype=torch.bfloat16,
                quant_config=config, quant_method=object(), swiglu_limit=10.)
            assert isinstance(layer.quant_method, MXFP4OffloadMethod)
            assert layer.quant_config is config
            assert layer.should_fuse_routed_scaling_factor_in_topk
            layer.quant_method.cpu_tp_size = cpu_tp
            load_weights(layer.quant_method, layer, weights)
            assert isinstance(layer.dispatcher, MXFP4CPUDispatcher)
            topk = StandardTopKOutput(routing, ids, None)
            result = layer(x, topk).float()
        compare(result, reference(x.float(), ids, routing, weights), f"upstream FusedMoE CPU_TP={cpu_tp}")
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
        method = layer.quant_method
        captured = len(method.contexts)
        queued = []
        rng = torch.Generator().manual_seed(20261028)
        with torch.npu.stream(stream):
            for rows in (33, 1, 257, 6, 19, 5, 17):
                host_x = torch.randn(rows, 64, generator=rng).bfloat16()
                host_ids = torch.randint(0, 3, (rows, 3), dtype=torch.int32, generator=rng)
                host_routes = torch.rand(rows, 3, generator=rng)
                routes = SimpleNamespace(topk_ids=host_ids.npu(), topk_weights=host_routes.npu())
                ticket = method.start(host_x.npu(), routes)
                result = method.finish(ticket)
                queued.append((result, host_x, host_ids, host_routes))
                assert len(method.contexts) == captured, "eager shapes polluted the pinned Graph cache"
                assert len(method.eager_contexts) <= 2, "pinned inputs accumulated across row counts"
        stream.synchronize()
        # Isolate the bridge/lifetime contract with bit-exact synchronous CPU
        # results. Independent numerical references are checked above; BF16
        # midpoint differences are unrelated to callback context retirement.
        for result, host_x, host_ids, host_routes in queued:
            expected = method.handle.forward(host_x, host_ids, host_routes).to(result.dtype)
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        graph.replay()
        torch.npu.synchronize()
        compare(output.cpu(), reference(x.float(), ids, nw.cpu(), weights), "Graph survived eager context replacement")
        print("PASS bridge: variable eager row counts bounded, callback events drained, captured Graph replay preserved", flush=True)
    print("PASS upstream FusedMoE constructor/CLI/dispatch/combine, CPU TP=1/2/4/8, single-NPU eager + Graph")


def npu_prefill_method():
    from deepseek_v4_1_kernels.runtime.mxfp4_prefill import PrefillTicket
    from deepseek_v4_1_kernels.tests.references.mxfp4_prefill import reference as bf16_reference

    with patch.dict(os.environ, {"MOE_DSV41_NPU_PREFILL": "1", "MOE_DSV41_910B": "1",
            "MOE_DSV41_STREAM_EXPERTS": "1", "DSV41_NPU_PREFILL_MIN_TOKENS": "8",
            "DSV41_NPU_PREFILL_TILE_ROWS": "64"}):
        method=MXFP4OffloadMethod(cpu_tp_size=4)
        method.threads_per_node=2
        layer=torch.nn.Module()
        method.create_weights(layer,3,256,384,torch.bfloat16)
        method.create_moe_runner(layer,SimpleNamespace(activation="silu",is_gated=True,
            apply_router_weight_on_input=False,swiglu_limit=10.))
        weights=make_weights(e=3,h=256,i=384)
        load_weights(method,layer,weights)
        assert method.npu_prefill is not None
        with patch.object(method.npu_prefill,"start",wraps=method.npu_prefill.start) as submit:
            for rows,enabled in ((6,True),(33,False),(33,True)):
                x=torch.randn(rows,256).bfloat16()
                ids=torch.randint(0,3,(rows,6),dtype=torch.int32)
                route=torch.rand(rows,6)/6
                topk=SimpleNamespace(topk_ids=ids.npu(),topk_weights=route.npu())
                ticket=method.start(x.npu(),topk,npu_prefill=enabled)
                streamed=enabled and rows>=8
                assert isinstance(ticket,PrefillTicket)==streamed
                expected=(bf16_reference(x,ids,route,weights) if streamed
                          else reference(x.float(),ids,route,weights))
                compare(method.finish(ticket).cpu(),expected,f"prefill selector M={rows} flag={enabled}")
            assert submit.call_count==1
            x=torch.randn(8,256).bfloat16();ids=torch.randint(0,3,(8,6),dtype=torch.int32);route=torch.rand(8,6)/6
            dx=x.npu();topk=SimpleNamespace(topk_ids=ids.npu(),topk_weights=route.npu())
            method.finish(method.start(dx,topk))  # Prepare the CPU callback context.
            torch.npu.synchronize()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                ticket=method.start(dx,topk,npu_prefill=True)
                assert isinstance(ticket,tuple)
                output=method.finish(ticket)
            for _ in range(2):
                x=torch.randn_like(x);dx.copy_(x)
                graph.replay()
                compare(output.cpu(),reference(x.float(),ids,route,weights),"prefill flag preserves CPU Graph replay")
            assert submit.call_count==1
    print("PASS streamed prefill loader/selector, small/CED/decode CPU fallback, capture and replay",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--npu-prefill", action="store_true", help="also qualify the streamed prefill method and CPU Graph fallback")
    args = parser.parse_args()
    torch.set_num_threads(1)
    load_library(args.library)
    weights = make_weights(e=3, h=64, i=256)
    rng = torch.Generator().manual_seed(98)
    x = torch.randn(17, 64, generator=rng).bfloat16()
    ids = torch.randint(0, 3, (17, 3), dtype=torch.int32, generator=rng)
    routing = torch.rand(17, 3, generator=rng)
    indexed_stream(weights, x, ids, routing)
    for cpu_tp in (1, 2, 4, 8):
        method = MXFP4OffloadMethod(cpu_tp_size=cpu_tp)
        layer = torch.nn.Module()
        layer.moe_tp_rank, layer.moe_tp_size, layer.moe_ep_size = 0, 1, 1
        method.create_weights(layer, 3, 64, 256, torch.bfloat16, moe_intermediate_size=256)
        method.create_moe_runner(layer, SimpleNamespace(activation="silu", is_gated=True,
            apply_router_weight_on_input=False, swiglu_limit=10.))
        load_weights(method, layer, weights)
        assert layer.w13_weight.numel() == 0 and layer.w2_weight.numel() == 0
        dispatch = SimpleNamespace(hidden_states=x, topk_output=SimpleNamespace(topk_ids=ids, topk_weights=routing))
        result = method.apply(layer, dispatch).hidden_states.float()
        compare(result, reference(x.float(), ids, routing, weights), f"SGLang patch CPU_TP={cpu_tp}")
    assert is_mxfp4_config(SimpleNamespace(is_fp4_experts=True))
    print("PASS SGLang checkpoint loader: raw E8M0 bytes, gate/up order, CPU TP=1/2/4/8, full CPU reduction, released raw copies")
    if args.library and "nanovllm_ext" in args.library.name:
        actual_layer(args.library, weights, x, ids, routing)
    if args.npu_prefill:
        npu_prefill_method()


if __name__ == "__main__":
    main()

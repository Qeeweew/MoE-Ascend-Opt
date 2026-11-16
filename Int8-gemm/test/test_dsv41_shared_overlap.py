"""Real SGLang V4.1 MoE scheduling, BF16 shared MLP and packed CPU experts.

Run on one assigned NPU. Defaults use small synthetic matrices, but retain the
real 384/top6 router, per32 CPU quantization and CPU NUMA TP=4/80 workers.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch_npu

from test_mxfp4_moe import make_weights, reference, compare, load_library
from test_mxfp4_sglang import load_weights


def accepted_fallback_graph(layer, packed, hidden, rng):
    """EP1 without the optional SGLang count uses live backend accepted rows."""
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    x_cpu=torch.randn(6,hidden,generator=rng).bfloat16()
    x=x_cpu.npu()
    accepted=torch.ones(6,dtype=torch.int32,device="npu")
    backend=SimpleNamespace(forward_metadata=SimpleNamespace(accepted=accepted))
    batch=SimpleNamespace(moe_num_token_non_padded=lambda:None)
    observed={}
    method=layer.experts.quant_method
    original_start=method.start

    def start(value,topk):
        # These are the exact stable tensors consumed by the native D2H bridge.
        observed["ids"]=topk.topk_ids
        observed["weights"]=topk.topk_weights
        return original_start(value,topk)

    method.start=start
    stream=torch.npu.Stream()
    try:
        with torch.inference_mode(),forward_context(ForwardContext(attn_backend=backend)):
            with torch.npu.stream(stream):
                layer(x,batch)
            stream.synchronize()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                pieces=layer(x,batch,return_moe_output=True)
                total=pieces.routed+pieces.shared
            cases=([1,1,1,1,1,1],[1,1,0,0,0,0],[0,0,0,0,0,0],[2,1,0,0,0,0])
            for values in cases:
                valid_count=sum(values)
                x_cpu=torch.randn(6,hidden,generator=rng).bfloat16()
                x.copy_(x_cpu)
                accepted.copy_(torch.tensor(values,dtype=torch.int32))
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                ids,weights=observed["ids"].cpu(),observed["weights"].cpu()
                routed,shared=pieces.routed.cpu(),pieces.shared.cpu()
                assert bool((ids[valid_count:]==-1).all()), "padding reached CPU with a real expert id"
                assert bool((weights[valid_count:]==0).all()), "padding route weight is nonzero"
                assert bool((routed[valid_count:]==0).all()), "padding read CPU experts or contributed output"
                torch.testing.assert_close(total.cpu()[valid_count:],shared[valid_count:],atol=0,rtol=0)
                if valid_count<6:
                    assert bool((shared[valid_count:]!=0).any()), "shared-only check is vacuous"
                compare(routed,reference(x_cpu.float(),ids,weights,packed),
                        f"EP1 accepted fallback Graph valid={valid_count}")
            print("PASS EP1 ForwardContext accepted fallback: Graph valid=6/2/0/3, CPU ids=-1, routed=0, shared-only padding",flush=True)
    finally:
        method.start=original_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 33])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    sys.path.insert(0, str(args.library.resolve().parent))
    load_library(args.library)

    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from moe_ascend_npu.integrations.sglang import install
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    install()
    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    server_args = ServerArgs.from_cli_args(p.parse_args([
        "--model-path", "/mnt/models/DeepSeek-V4.1-Flash-1017", "--device", "npu",
        "--enable-moe-offload", "--moe-offload-quant-type", "mxfp4",
        "--disable-shared-experts-fusion",
    ]))
    publish(server_args, role="scheduler")
    config = SimpleNamespace(
        model_type="deepseek_v41", hidden_size=args.hidden,
        moe_intermediate_size=args.intermediate, n_routed_experts=384,
        n_shared_experts=1, routed_scaling_factor=1.5, hidden_act="silu",
        topk_method="noaux_tc", num_experts_per_tok=6, norm_topk_prob=True,
        n_group=1, topk_group=1, scoring_func="sqrtsoftplus", swiglu_limit=10.,
        router_fp32=True, vocab_size=129280,
    )
    quant_config = SimpleNamespace(is_fp4_experts=True, get_name=lambda: "fp8",
        get_quant_method=lambda *a, **kw: UnquantizedLinearMethod())
    rng = torch.Generator().manual_seed(7721)
    results = []
    with get_parallel().override(moe_tp_size=1, moe_tp_rank=0, moe_ep_size=1,
            moe_ep_rank=0, tp_size=1, tp_rank=0, tp_group=None):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("npu"):
                layer = DeepseekV2MoE(config, 0, quant_config=quant_config,
                                      is_deepseek_v4=True)
        finally:
            torch.set_default_dtype(previous_dtype)
        with torch.no_grad():
            layer.gate.weight.copy_(torch.randn(384, args.hidden, generator=rng) * .02)
            layer.gate.e_score_correction_bias.copy_(torch.randn(384, generator=rng) * .01)
            for p in layer.shared_experts.parameters():
                p.copy_(torch.randn(p.shape, generator=rng) * .02)
        packed = make_weights(e=384, h=args.hidden, i=args.intermediate)
        load_weights(layer.experts.quant_method, layer.experts, packed)
        assert all(p.device.type == "cpu" for p in layer.experts.parameters())
        # Verify the actual postprocessing staging hook never transfers packed
        # expert parameters to the device (the matrices have already been freed).
        from sglang.srt.model_loader import loader
        with loader.device_loading_context(layer.experts, torch.device("npu")):
            assert all(p.device.type == "cpu" for p in layer.experts.parameters())
        for m in args.tokens:
            x_cpu = torch.randn(m, args.hidden, generator=rng).bfloat16()
            x = x_cpu.npu()
            valid = torch.tensor(m, dtype=torch.int32, device="npu")
            batch = SimpleNamespace(moe_num_token_non_padded=lambda: valid)
            with torch.inference_mode():
                eager = layer(x, batch)
                torch.npu.synchronize()
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    layer(x, batch)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    output = layer(x, batch)
                for replay in range(3):
                    x_cpu = torch.randn(m, args.hidden, generator=rng).bfloat16()
                    x.copy_(x_cpu)
                    valid_count = m if replay != 2 else max(0, m - 1)
                    valid.fill_(valid_count)
                    torch.npu.synchronize()
                    graph.replay()
                    torch.npu.synchronize()
                    logits = torch.nn.functional.linear(x_cpu.float(), layer.gate.weight.cpu())
                    scores = torch.sqrt(torch.log1p(torch.exp(logits)))
                    ids = torch.topk(scores + layer.gate.e_score_correction_bias.cpu(), 6, dim=-1).indices.int()
                    weights = scores.gather(1, ids.long())
                    weights = weights / (weights.sum(1, keepdim=True) + 1e-20) * 1.5
                    ids[valid_count:] = -1
                    weights[valid_count:] = 0
                    cpu = reference(x_cpu.float(), ids, weights, packed)
                    gu = torch.nn.functional.linear(x_cpu, layer.shared_experts.gate_up_proj.weight.cpu())
                    gate, up = gu.chunk(2, -1)
                    activation = (torch.nn.functional.silu(gate.float().clamp(max=10.))
                                  * up.float().clamp(-10., 10.)).bfloat16()
                    shared = torch.nn.functional.linear(activation, layer.shared_experts.down_proj.weight.cpu())
                    compare(output.cpu(), cpu.bfloat16().float() + shared.float(),
                            f"SGLang V4.1 MoE M={m} Graph={replay}")
                    if replay == 0:
                        pieces = layer(x, batch, return_moe_output=True)
                        compare(pieces.get_merged().cpu(), cpu.bfloat16().float() + shared.float(),
                                f"SGLang V4.1 MoE M={m} return_moe_output")
                        pieces = layer(x, batch, leave_output_sum=True)
                        compare(pieces.get_merged().cpu(), cpu.bfloat16().float() + shared.float(),
                                f"SGLang V4.1 MoE M={m} leave_output_sum")
                        compare(layer(x, batch, skip_shared_experts=True).cpu(), cpu,
                                f"SGLang V4.1 MoE M={m} skip_shared_experts")
                # Stable replay timing includes routing, D2H, activation
                # quantization, CPU GEMMs/reduction, shared MLP and H2D.
                valid.fill_(m)
                for _ in range(3): graph.replay()
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(10): graph.replay()
                torch.npu.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 100
                contexts = layer.experts.quant_method.bridge.contexts
                key = (0, int(stream.npu_stream), m, 6, torch.bfloat16)
                stamps = contexts[key].timing()
                submit, compute_start, compute_end, join = stamps
                row = {"tokens": m, "graph_ms": elapsed_ms,
                       "cpu_compute_ms": (compute_end-compute_start)/1e6,
                       "shared_stream_region_ms": (join-submit)/1e6,
                       "cpu_shared_region_intersection_ms": max(0,min(compute_end,join)-max(compute_start,submit))/1e6,
                       "timestamps_ns": stamps}
                route_ids = torch.topk(scores + layer.gate.e_score_correction_bias.cpu(), 6, dim=-1).indices
                _, counts = route_ids.flatten().unique(return_counts=True)
                row.update(route_slots=m*6, unique_experts=counts.numel(),
                           max_expert_rows=int(counts.max()) if counts.numel() else 0)
                results.append(row)
                print(json.dumps(row), flush=True)
                if args.profile:
                    previous = set(args.profile.glob("*/ASCEND_PROFILER_OUTPUT/trace_view.json"))
                    # Native steady_clock is CLOCK_MONOTONIC on this platform.
                    # CANN exports trace timestamps on CLOCK_REALTIME.
                    clock_offset = time.time_ns() - time.monotonic_ns()
                    with torch_npu.profiler.profile(
                        activities=[torch_npu.profiler.ProfilerActivity.CPU,
                                    torch_npu.profiler.ProfilerActivity.NPU],
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.profile)),
                        record_shapes=True) as prof:
                        graph.replay()
                        torch.npu.synchronize()
                        prof.step()
                    stamps = contexts[key].timing()
                    row["profile_timestamps_ns"] = stamps
                    cpu_start = (stamps[1] + clock_offset) / 1000
                    cpu_end = (stamps[2] + clock_offset) / 1000
                    traces = set(args.profile.glob("*/ASCEND_PROFILER_OUTPUT/trace_view.json")) - previous
                    for path in traces:
                        trace = json.loads(path.read_text())
                        events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
                        matmuls = sorted((e for e in events if "MatMulV2" in e.get("name", "")), key=lambda e: float(e["ts"]))
                        swiglu = [e for e in events if e.get("name") == "ClippedSwiglu"]
                        assert len(matmuls) == 3 and len(swiglu) == 1, "missing actual NPU shared kernels"
                        shared_events = [matmuls[1], swiglu[0], matmuls[2]]
                        overlap_us = sum(min(float(e["dur"]), max(0,
                            min(cpu_end, float(e["ts"])+float(e["dur"]))
                            - max(cpu_start, float(e["ts"])))) for e in shared_events)
                        duration_us = sum(float(e["dur"]) for e in shared_events)
                        row["shared_kernel_us"] = duration_us
                        row["shared_kernel_cpu_overlap_us"] = overlap_us
                        row["shared_kernel_overlap_fraction"] = overlap_us / duration_us
                        events.append({"name":"MXFP4 CPU routed MoE", "cat":"cpu_moe",
                            "ph":"X", "ts":cpu_start,"dur":cpu_end-cpu_start,
                            "pid":os.getpid(),"tid":1})
                        enriched = path.with_name("trace_with_cpu.json")
                        enriched.write_text(json.dumps(trace))
                        row["trace"] = str(enriched)
                        print(json.dumps({"tokens":m, "shared_kernel_us":duration_us,
                            "shared_kernel_cpu_overlap_us":overlap_us}), flush=True)
        accepted_fallback_graph(layer,packed,args.hidden,rng)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"cpu_tp":4,"workers_per_numa":20,
            "hidden":args.hidden,"intermediate":args.intermediate,"results":results}, indent=2)+"\n")
    print("PASS real SGLang DeepseekV2MoE V4.1 eager + changed-input Graph + bias-only selection + exactly-once routed scale + shared add")


if __name__ == "__main__":
    main()

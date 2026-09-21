"""Opt-in, untimed validation using real captured decode tensors.

Retaining tensors and synchronizing changes timing. These runs are explicitly
excluded from serving throughput results. Branch times are isolated compute
times on observed inputs/routes, not a claim of profiler-measured overlap.
"""
import json
import statistics
import time
import torch

RECORDS={}
SAMPLED=set()

def record(method,x,ids,weights,slots,misses,output):
    # Captured snapshot copies preserve the values before downstream in-place
    # operations or graph-pool reuse. This instrumentation is diagnostic only.
    RECORDS[method.layer_idx,int(x.shape[0])]=(method,*(tensor.clone() for tensor in
                                                   (x,ids,weights,slots,misses,output)))

def after_forward(runner,batch,is_prefill):
    if is_prefill:return
    from moe_ascend_npu.cache import get_expert_cache_manager
    manager=get_expert_cache_manager()
    controller=getattr(manager,'_revision_controller',None)
    if controller is None or not controller.measurement_started or controller.flushed:return
    step=controller.step
    key=(str(controller.trace),step)
    if not step or step%128 or key in SAMPLED:return
    SAMPLED.add(key)
    B=next(size for size in [1,2,4,8] if size>=int(batch.batch_size))
    torch.npu.synchronize()
    rows=[]
    for layer in sorted(manager.sources):
        method,x,ids,weights,slots,misses,output=RECORDS[layer,B]
        cpu_x=x.cpu();cpu_ids=misses.cpu();cpu_w=weights.cpu()
        times=[]
        for repeat in range(4):
            start=time.perf_counter_ns()
            cpu=torch.ops.nanovllm.moe_forward(cpu_x,cpu_ids,cpu_w,method.moe_infer_handle)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if repeat:times.append(elapsed)
        npu_times=[]
        for repeat in range(4):
            start=torch.npu.Event(enable_timing=True);end=torch.npu.Event(enable_timing=True)
            start.record()
            npu=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(
                x,manager.w13_cache,manager.s13_cache,manager.w2_cache,manager.s2_cache,slots,weights)
            end.record();end.synchronize()
            if repeat:npu_times.append(start.elapsed_time(end))
        expected=(npu+cpu.to(x.device)).float()
        relative=float((output.float()-expected).norm()/expected.norm().clamp_min(1e-12))
        all_cpu=torch.ops.nanovllm.moe_forward(cpu_x,ids.cpu(),cpu_w,method.moe_infer_handle).float()
        relative_all_cpu=float((output.float().cpu()-all_cpu).norm()/all_cpu.norm().clamp_min(1e-12))
        valid=int(batch.batch_size)
        layer_row={'layer':layer,'batch_bucket':B,'valid_tokens':valid,
                   'miss_routes':int((cpu_ids[:valid]>=0).sum()),'routes':valid*ids.shape[1],
                   'cpu_compute_ms':statistics.median(times),'cpu_compute_samples_ms':times,
                   'npu_compute_ms':statistics.median(npu_times),'npu_compute_samples_ms':npu_times,
                   'replay_vs_same_partition_relative_l2':relative,
                   'replay_vs_all_cpu_relative_l2':relative_all_cpu}
        rows.append(layer_row)
        if relative>0.02 or not torch.isfinite(expected).all():
            path=controller.trace.with_name('replay_diagnostic_failure.json')
            path.write_text(json.dumps({'step':step,'layer':layer_row},indent=2))
            raise AssertionError(f'Replay mismatch layer={layer} step={step}: {relative}')
    payload={'step':step,'actual_batch':int(batch.batch_size),'swaps':controller.swaps,
             'timing_scope':'Isolated compute on real captured tensors; serving timings excluded',
             'layers':rows}
    with controller.trace.with_name('replay_diagnostics.jsonl').open('a') as f:
        f.write(json.dumps(payload)+'\n')

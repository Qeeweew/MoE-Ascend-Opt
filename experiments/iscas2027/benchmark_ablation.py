#!/usr/bin/env python3
"""Graph-based, paired Vector-fusion / CPU-overlap ablations.

Run in moe-ascend. All four schedules use identical weights, inputs and routes.
Synthetic inputs are explicitly identified; these are not task-quality scores.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch_npu
import nanovllm_ext
from cpu_topology import snapshot as cpu_snapshot
from moe_ascend_npu.kernels import ensure_kernels_loaded

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'moe_ascend_npu/tests'))
from benchmark_cpu_npu_overlap import make_cpu_handle

def metrics(a,b):
    a,b=a.float(),b.float()
    delta=a-b
    return {'max_abs':delta.abs().max().item(),
            'relative_l2':(delta.norm()/b.norm().clamp_min(1e-12)).item(),
            'cosine':torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()}

def unfused(x,cache,ids,weights):
    w13,s13,w2,s2=cache
    h=torch.ops.moe_ascend_npu.grouped_gemv_w4a16_moe(x,w13,s13,ids)
    h=torch_npu.npu_swiglu(h,dim=-1)
    out=torch.ops.moe_ascend_npu.grouped_gemv_w4a16_moe(h,w2,s2,ids)
    return (out.view(x.shape[0],ids.shape[1],x.shape[1]).float()*weights.unsqueeze(-1)).sum(1).to(x.dtype)

def official_grouped(x,cache,ids,weights,row_idx):
    """Built-in routing + grouped antiquant matmuls, with symmetric weights."""
    w13,s13,w2,s2=cache
    routed,expanded_row,expanded_expert=torch_npu.npu_moe_init_routing(
        x,row_idx=row_idx,expert_idx=ids,active_num=x.shape[0])
    counts=torch_npu.npu_moe_compute_expert_tokens(expanded_expert,w13.shape[0]).to(torch.int64)
    h=torch_npu.npu_grouped_matmul(x=[routed],weight=[w13],antiquant_scale=[s13],
        split_item=2,group_list_type=0,group_type=0,group_list=counts,output_dtype=x.dtype)[0]
    h=torch_npu.npu_swiglu(h)
    h=torch_npu.npu_grouped_matmul(x=[h],weight=[w2],antiquant_scale=[s2],
        split_item=2,group_list_type=0,group_type=0,group_list=counts,output_dtype=x.dtype)[0]
    return torch_npu.npu_moe_finalize_routing(h,skip1=None,skip2=None,bias=None,
        scales=weights.to(x.dtype),expanded_src_to_dst_row=expanded_row,export_for_source_row=ids)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['qwen3','minimax'],required=True)
    p.add_argument('--batches',nargs='+',type=int,default=[1,4,8])
    p.add_argument('--hits',nargs='+',type=int,default=[0,2,4,6,8])
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--variants',type=int,default=8)
    p.add_argument('--out',required=True)
    p.add_argument('--kernel-only',action='store_true')
    p.add_argument('--official',action='store_true')
    args=p.parse_args()
    assert os.environ.get('NANOVLLM_TP_SIZE')=='4', 'All publication CPU experiments use exactly four NUMA nodes'
    assert os.environ.get('NANOVLLM_TP_THREADS_PER_NODE')=='20'
    torch.set_num_threads(1)
    torch.manual_seed(20260919);np.random.seed(20260919);random.seed(20260919)
    torch.npu.set_device(0);ensure_kernels_loaded()
    E,H,I=(128,2048,768) if args.model=='qwen3' else (256,3072,1536)
    dtype=torch.bfloat16;device='npu:0';topk=8
    handle=make_cpu_handle(E,H,I,dtype)
    cache=[torch.empty(s,dtype=d,device=device) for s,d in [
        ((E,H,2*I//8),torch.int32),((E,H//32,2*I),dtype),
        ((E,I,H//8),torch.int32),((E,I//32,H),dtype)]]
    for e in range(E):
        src=handle.export_expert_npu_layout(e)
        for dst,w in zip(cache,src):dst[e].copy_(w)
    torch.npu.synchronize()
    print(f'WEIGHTS_READY model={args.model} E={E} H={H} I={I}',flush=True)
    payload={'settings':vars(args),'shape':{'E':E,'H':H,'I':I,'topk':topk},
             'protocol_revision':'v3-pinned-external-buffers-verified-replay',
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'dtype':'bfloat16','weights':'same CPU Q4 store exported bit-preservingly to NPU',
             'input_distribution':'seeded Gaussian; synthetic routes without within-token duplicate experts',
             'torch':torch.__version__,'torch_npu':torch_npu.__version__,
             'cpu_tp':os.environ.get('NANOVLLM_TP_SIZE'),'cpu_numa_nodes':[0,1,2,3],
             'cpu_threads_per_node':os.environ.get('NANOVLLM_TP_THREADS_PER_NODE'),
             'kernel':[],'execution':[],'correctness':[]}
    managers={}
    def ensure_manager():
        stream=int(torch_npu.npu.current_stream().npu_stream)
        if stream not in managers:managers[stream]=torch.classes.nanovllm.NpuCallbackManager(stream,0)
    ensure_manager()
    keep=[]
    def capture(fn):
        fn();torch.npu.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g):
            ensure_manager();out=fn()
        torch.npu.synchronize()
        for _ in range(3):g.replay()
        torch.npu.synchronize()
        keep.append((g,out))
        return g,out
    def measure(g,divisor):
        # One synchronization around a whole block; includes graph launch and
        # callbacks, excludes compilation/capture and device profiler overhead.
        torch.npu.synchronize();start=time.perf_counter()
        for _ in range(args.iterations):g.replay()
        torch.npu.synchronize()
        return (time.perf_counter()-start)*1e6/(args.iterations*divisor)
    def persist():
        if payload['execution']:
            payload['cpu_topology']=cpu_snapshot()
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        Path(args.out).write_text(json.dumps(payload,indent=2)+'\n')
    for batch in args.batches:
        variants=[]
        for v in range(args.variants):
            x=torch.randn(batch,H,dtype=dtype,device=device)
            ids=torch.stack([torch.randperm(E,device=device)[:topk] for _ in range(batch)]).to(torch.int32)
            weights=torch.softmax(torch.randn(batch,topk,device=device),dim=-1)
            variants.append((x,ids,weights))
        keep.append(variants)
        funcs={'unfused_vector':lambda x,ids,w:unfused(x,cache,ids,w),
               'fused_vector':lambda x,ids,w:torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*cache,ids,w)}
        if args.official:
            row_idx=torch.arange(batch*topk,dtype=torch.int32,device=device).view(topk,-1).t().contiguous()
            keep.append(row_idx)
            funcs['official_grouped']=lambda x,ids,w:official_grouped(x,cache,ids,w,row_idx)
        x,ids,w=variants[0]
        ref=funcs['fused_vector'](x,ids,w);other=funcs['unfused_vector'](x,ids,w)
        torch.npu.synchronize()
        m=metrics(other,ref)
        payload['correctness'].append({'batch':batch,'comparison':'unfused_vs_fused','metrics':m})
        assert m['relative_l2']<0.05, f'Unfused mismatch {m}'
        if args.official:
            official=funcs['official_grouped'](x,ids,w);torch.npu.synchronize()
            m=metrics(official,ref)
            payload['correctness'].append({'batch':batch,'comparison':'official_vs_fused','metrics':m})
            assert m['relative_l2']<0.05,f'Official reference mismatch {m}'
        graphs={}
        for name,fn in funcs.items():
            def fnmany(fn=fn):
                out=None
                for case in variants:out=fn(*case)
                return out
            graph,output=capture(fnmany)
            expected=fn(*variants[-1]).detach().cpu()
            snapshots=[]
            for _ in range(3):
                graph.replay();torch.npu.synchronize()
                snapshots.append(output.detach().cpu())
            replay_error=max(metrics(s,expected)['relative_l2'] for s in snapshots)
            replay_noise=max(metrics(s,snapshots[0])['relative_l2'] for s in snapshots[1:])
            assert replay_error<0.05 and replay_noise<0.01,(name,replay_error,replay_noise)
            payload.setdefault('replay_validation',[]).append({'batch':batch,'mode':name,
                'relative_l2_vs_eager':replay_error,'same_graph_relative_l2':replay_noise})
            graphs[name]=graph
        vals={n:[] for n in graphs}
        for repeat in range(args.repeats):
            names=list(graphs);random.shuffle(names)
            for n in names:vals[n].append(measure(graphs[n],len(variants)))
        row={'batch':batch,'times_us':vals}
        payload['kernel'].append(row);print('KERNEL '+json.dumps(row),flush=True);persist()

        if args.kernel_only:continue

        for hits in args.hits:
            cases=[]
            for x,ids,w in variants:
                ni=ids.clone();ni[:,hits:]=-1
                ci=ids.clone();ci[:,:hits]=-1
                cases.append((x,ids,w,ni,ci))
            keep.append(cases)
            graphs={};outs={};contexts=[]
            for fused in [False,True]:
                for overlap in [False,True]:
                    name=('fused' if fused else 'unfused')+('_async' if overlap else '_serial')
                    contexts_mode=[torch.classes.nanovllm.MoEGraphContext(handle,batch,topk,1) for _ in cases]
                    cpu_outs=[torch.empty((batch,H),dtype=dtype,device=device) for _ in cases]
                    contexts.extend(contexts_mode)
                    def run(fused=fused,overlap=overlap,ctxs=contexts_mode,co=cpu_outs):
                        out=None
                        for idx,(x,ids,w,ni,ci) in enumerate(cases):
                            torch.ops.nanovllm.moe_forward_npu_graph_partial_start(x,ci,ids,w,handle,ctxs[idx],False)
                            if not overlap:torch.ops.nanovllm.moe_forward_npu_graph_partial_wait_out(co[idx],ctxs[idx])
                            n=funcs['fused_vector' if fused else 'unfused_vector'](x,ni,w)
                            if overlap:torch.ops.nanovllm.moe_forward_npu_graph_partial_wait_out(co[idx],ctxs[idx])
                            out=n+co[idx]
                        return out
                    # Graph-external destination tensors must stay alive:
                    # callbacks store their addresses, and NPUGraph does not
                    # by itself prevent the allocator from reusing them.
                    keep.append((contexts_mode,cpu_outs,run))
                    g,out=capture(run);graphs[name]=g;outs[name]=out
            torch.npu.synchronize()
            for fused in [False,True]:
                stem='fused' if fused else 'unfused'
                a=outs[stem+'_async'].detach().cpu();b=outs[stem+'_serial'].detach().cpu()
                m=metrics(a,b)
                # BF16 atomic/reduction order is not bitwise deterministic.
                # Measure same-graph replay variation independently and require
                # schedule error below 1%, rather than assuming exact equality.
                snapshots=[]
                for _ in range(3):
                    graphs[stem+'_serial'].replay();torch.npu.synchronize()
                    snapshots.append(outs[stem+'_serial'].detach().cpu())
                replay_noise=max(metrics(t,snapshots[0])['relative_l2'] for t in snapshots[1:])
                m['same_graph_replay_relative_l2']=replay_noise
                assert replay_noise<0.01,f'Same-graph replay changes output {m}'
                assert m['relative_l2']<0.01,f'Schedule changes output beyond BF16 tolerance {m}'
                payload['correctness'].append({'batch':batch,'hits':hits,'comparison':stem+'_async_vs_serial','metrics':m})
            # Identical complete quantized weights, changing execution precision
            # only for the routes sent to CPU; report error instead of lossless.
            x,ids,w,ni,ci=cases[-1]
            full=funcs['fused_vector'](x,ids,w);torch.npu.synchronize()
            m=metrics(outs['fused_async'],full)
            assert np.isfinite(m['relative_l2']) and m['relative_l2']<0.08,m
            payload['correctness'].append({'batch':batch,'hits':hits,'comparison':'mixed_vs_all_npu','metrics':m})
            vals={n:[] for n in graphs}
            for repeat in range(args.repeats):
                names=list(graphs);random.shuffle(names)
                for n in names:vals[n].append(measure(graphs[n],len(cases)))
            row={'batch':batch,'hits':hits,'times_us':vals}
            payload['execution'].append(row);print('EXECUTION '+json.dumps(row),flush=True);persist()
            # Keep graph host contexts alive until graph destruction.
            keep.append(contexts)
    persist();print('COMPLETE',flush=True)
    torch.npu.synchronize()
    managers.clear()

if __name__=='__main__':main()

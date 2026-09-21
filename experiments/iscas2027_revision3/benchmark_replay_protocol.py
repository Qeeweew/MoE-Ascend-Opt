"""Matched graph/eager expert-layer execution with an identical update trace.

This is a mechanism microbenchmark, not whole-model serving. It uses MiniMax
per-expert dimensions and 32 experts to bound setup memory. Every window has
the same eight exchanges, sixteen invocations, and four resident routes/token.
Eager uses EXACTLY the graph-compatible CPU start/wait operators and NPU MLP.
"""
import hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch,torch_npu,nanovllm_ext
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'moe_ascend_npu/tests'))
from benchmark_cpu_npu_overlap import make_cpu_handle
from moe_ascend_npu.cache import ExpertCacheConfig,ExpertCacheManager
from moe_ascend_npu.revision_policy import Controller
from moe_ascend_npu.kernels import ensure_kernels_loaded
from cpu_topology import snapshot

assert os.environ['NANOVLLM_TP_SIZE']=='4'
assert os.environ['NANOVLLM_TP_THREADS_PER_NODE']=='20'
for key in ['AKMOE_SEED_PROFILE','AKMOE_CONTROL_PATH','AKMOE_START_FLAG','AKMOE_FINISH_FLAG']:
    os.environ.pop(key,None)
os.environ.update(AKMOE_POLICY='static',AKMOE_HOST_READY_EXPERTS='32',
                  AKMOE_METRICS_PATH=str(BASE/'results/protocol_micro_controller.jsonl'))
torch.set_num_threads(1);torch.manual_seed(20260922)
torch.npu.set_device(0);ensure_kernels_loaded()
E,H,I=32,3072,1536
handle=make_cpu_handle(E,H,I,torch.bfloat16)
manager=ExpertCacheManager(ExpertCacheConfig(size=16,swap_per_update=8))
manager.register_layer(0,handle,E,H,I,torch.bfloat16)
manager.ensure_allocated();manager.initialize_uniform()
controller=Controller(manager)
full=tuple(t.to('npu:0') for t in controller.host_ready)
callbacks={}
def ensure_callback():
    stream=int(torch.npu.current_stream().npu_stream)
    if stream not in callbacks:callbacks[stream]=torch.classes.nanovllm.NpuCallbackManager(stream,0)
ensure_callback()
initial=sorted(e for l,e in manager.owner_slot)
trace=[];resident=set(initial);rng=np.random.default_rng(20260922)
for window in range(8):
    old=sorted(resident)[:8];new=sorted(set(range(E))-resident)[:8]
    resident.difference_update(old);resident.update(new)
    trace.append({'pairs':list(zip(new,old)),'resident':sorted(resident),
                  'absent':sorted(set(range(E))-resident)})
result={'scope':__doc__,'shape':{'E':E,'H':H,'I':I,'topk':8,'active_slots':16,'spare_slots':8},
        'updates_per_block':8,'replays_per_update':16,'blocks':5,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'modes':['graph_async','eager_async','graph_serial'],'cpu_topology':snapshot(os.getpid()),
        'trace':trace,'batches':[]}
keep=[];path=BASE/'results/protocol_micro.json'
def persist():path.write_text(json.dumps(result,indent=2))
persist();print('PROTOCOL_WEIGHTS_READY',flush=True)
for B in [1,4,8]:
    inputs=[]
    for window in trace:
        variants=[]
        for j in range(8):
            ids=torch.tensor([np.concatenate([rng.choice(window['resident'],4,replace=False),
                              rng.choice(window['absent'],4,replace=False)]) for _ in range(B)],dtype=torch.int32,device='npu:0')
            x=torch.randn(B,H,dtype=torch.bfloat16,device='npu:0')
            weights=torch.softmax(torch.randn(B,8,device='npu:0'),-1)
            variants.append((x,ids,weights))
        inputs.append(variants)
    shared=[torch.empty_like(t) for t in inputs[0][0]]
    x,ids,weights=shared
    modes={}
    for mode in ['graph_async','eager_async','graph_serial']:
        ctx=torch.classes.nanovllm.MoEGraphContext(handle,B,8,1)
        cpu_out=torch.empty_like(x)
        def forward(ctx=ctx,cpu_out=cpu_out,serial=mode=='graph_serial'):
            ensure_callback()
            slots=manager.slot_table[0].gather(0,ids.flatten().long()).view_as(ids)
            misses=torch.where(slots>=0,torch.full_like(ids,-1),ids)
            torch.ops.nanovllm.moe_forward_npu_graph_partial_start(x,misses,ids,weights,handle,ctx,True)
            if serial:torch.ops.nanovllm.moe_forward_npu_graph_partial_wait_out(cpu_out,ctx)
            npu=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*controller.tensors()[1:],slots,weights)
            if not serial:torch.ops.nanovllm.moe_forward_npu_graph_partial_wait_out(cpu_out,ctx)
            return npu+cpu_out
        for dest,src in zip(shared,inputs[0][0]):dest.copy_(src)
        forward();torch.npu.synchronize()
        if mode.startswith('graph'):
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph):out=forward()
            graph.replay();torch.npu.synchronize()
            modes[mode]={'run':graph.replay,'out':out,'graph':graph,'forward':forward}
        else:modes[mode]={'run':forward,'forward':forward}
        keep.append((ctx,cpu_out,forward))
    measurements=[];outputs={}
    for block in range(5):
        names=list(modes);random.Random(20260922+block).shuffle(names)
        for mode in names:
            controller.restore_initial();handle.set_valid_tokens(B)
            times=[];updates=[];errors=[];out=None
            for wi,window in enumerate(trace):
                torch.npu.synchronize();started=time.perf_counter_ns()
                record={};controller.publish(window['pairs'],record)
                for iteration in range(16):
                    for dest,src in zip(shared,inputs[wi][iteration%8]):dest.copy_(src,non_blocking=True)
                    out=modes[mode]['run']()
                torch.npu.synchronize()
                times.append((time.perf_counter_ns()-started)/1e6)
                updates.append(record)
                if mode.startswith('graph'):out=modes[mode]['out']
                expected=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*full,ids,weights)
                torch.npu.synchronize()
                error=float((out.float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-12))
                assert error<0.035,(B,block,mode,wi,error)
                errors.append(error)
                key=(block,wi)
                if key not in outputs:outputs[key]=out.detach().cpu()
                else:
                    ref=outputs[key];delta=float((out.float().cpu()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12))
                    assert delta<0.01,(B,mode,'schedule mismatch',delta)
            row={'block':block,'mode':mode,'window_ms':times,'updates':updates,
                 'amortized_call_ms':sum(times)/(8*16),'max_reference_relative_l2':max(errors)}
            measurements.append(row)
            print('PROTOCOL_BLOCK',B,block,mode,row['amortized_call_ms'],flush=True)
    result['batches'].append({'batch':B,'measurements':measurements})
    persist();keep.append((modes,shared,inputs,outputs))
result['status']='passed';persist()
torch.npu.synchronize()
callbacks.clear()
print('PROTOCOL_MICRO_COMPLETE',flush=True)

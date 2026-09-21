"""Policy boundaries plus real graph replay after repeated slot replacement."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import torch_npu
import nanovllm_ext

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'moe_ascend_npu/tests'))
from benchmark_cpu_npu_overlap import make_cpu_handle
from moe_ascend_npu.cache import ExpertCacheConfig,ExpertCacheManager
from moe_ascend_npu.revision_policy import Controller,select_exchanges
from moe_ascend_npu.kernels import ensure_kernels_loaded

assert select_exchanges([1.,1.05],{0},{}) == []
assert select_exchanges([1.,2.,3.,4.],{0,1},{3:2}) == [(2,0)]
assert len(select_exchanges(np.arange(32),set(range(16)),{})) == 8
assert os.environ['NANOVLLM_TP_SIZE']=='4'
torch.set_num_threads(1);torch.manual_seed(20260921)
torch.npu.set_device(0);ensure_kernels_loaded()
os.environ.update(AKMOE_POLICY='dynamic',AKMOE_METRICS_PATH=str(BASE/'results/revision_smoke.jsonl'))
E,H,I=24,256,256
handle=make_cpu_handle(E,H,I,torch.bfloat16)
manager=ExpertCacheManager(ExpertCacheConfig(size=8,swap_per_update=8))
manager.register_layer(0,handle,E,H,I,torch.bfloat16)
manager.ensure_allocated();manager.initialize_uniform()
controller=Controller(manager)
full=[torch.stack([handle.export_expert_npu_layout(e)[j] for e in range(E)]).to('npu:0') for j in range(4)]
callbacks={}
def ensure_callback():
    stream=int(torch.npu.current_stream().npu_stream)
    if stream not in callbacks:
        callbacks[stream]=torch.classes.nanovllm.NpuCallbackManager(stream,0)
errors=[];keep=[]
for B in [1,4,8]:
    x=torch.randn(B,H,dtype=torch.bfloat16,device='npu:0')
    ids=torch.stack([torch.randperm(E,device='npu:0')[:8] for _ in range(B)]).int()
    weights=torch.softmax(torch.randn(B,8,device='npu:0'),-1)
    ctx=torch.classes.nanovllm.MoEGraphContext(handle,B,8,1)
    cpu_out=torch.empty_like(x)
    def forward():
        ensure_callback()
        slots=manager.slot_table[0].gather(0,ids.flatten().long()).view_as(ids)
        misses=torch.where(slots>=0,torch.full_like(ids,-1),ids)
        torch.ops.nanovllm.moe_forward_npu_graph_partial_start(x,misses,ids,weights,handle,ctx,True)
        npu=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*controller.tensors()[1:],slots,weights)
        torch.ops.nanovllm.moe_forward_npu_graph_partial_wait_out(cpu_out,ctx)
        return npu+cpu_out
    forward();torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph): output=forward()
    torch.npu.synchronize()
    for iteration in range(12):
        resident=sorted(e for l,e in manager.owner_slot)
        absent=sorted(set(range(E))-set(resident))
        controller.publish(list(zip(absent[:8],resident[:8])),{})
        ids.copy_(torch.stack([torch.randperm(E,device='npu:0')[:8] for _ in range(B)]).int())
        handle.reset_routing_stats();handle.set_valid_tokens(B if B<8 else 7)
        graph.replay();torch.npu.synchronize()
        stats=handle.take_routing_stats()
        assert int(stats[-3])==(B if B<8 else 7)*8
        expected=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*full,ids,weights)
        torch.npu.synchronize()
        error=float((output.float()-expected.float()).norm()/expected.float().norm())
        assert error<0.035,(B,iteration,error)
        assert manager.slot_table.data_ptr()==controller.addresses[0]
        table=manager.slot_table.cpu()
        assert int((table>=0).sum())==8
        for owner,slot in manager.owner_slot.items(): assert int(table[owner])==slot
        errors.append({'batch':B,'iteration':iteration,'relative_l2':error})
    controller.restore_initial()
    assert manager.owner_slot==controller.initial_owner_slot
    assert controller.cooldown=={} and controller.step==0
    assert not controller.counts.any()
    graph.replay();torch.npu.synchronize()
    expected=torch.ops.moe_ascend_npu.fused_moe_w4a16_cached(x,*full,ids,weights)
    torch.npu.synchronize()
    reset_error=float((output.float()-expected.float()).norm()/expected.float().norm())
    assert reset_error<0.035
    controller.mode='static';controller.maintenance_tokens=32
    controller.finish_flag=str(BASE/f'results/token_window_b{B}.finish')
    Path(controller.finish_flag).unlink(missing_ok=True)
    for step in range(40):
        manager._revision_from_graph=True
        controller.before(B)
        graph.replay();torch.npu.synchronize()
    assert controller.window==((40-1)*B)//32,(B,controller.window)
    Path(controller.finish_flag).touch()
    controller.before(B)
    assert controller.total_routes==40*B*8,(B,controller.total_routes)
    assert controller.graph_replays==40 and controller.eager_steps==0
    assert controller.swaps==0
    controller.restore_initial();controller.finish_flag=None;controller.maintenance_tokens=0
    assert controller.pending_tokens==controller.prior_valid_tokens==0
    keep.append((graph,output,ctx,cpu_out,x,ids,weights))
(BASE/'results/revision_smoke.json').write_text(json.dumps({'status':'passed',
    'graph_captures':3,'replays':159,'replacement_replay_checks':39,'token_schedule_replays':120,'replacements':288,'independent_state_resets':3,
    'fixed_addresses':controller.addresses,'errors':errors,'padding_counter_verified':True,'token_window_and_final_flush_verified':True},indent=2))
print('REVISION_SMOKE_PASSED',max(r['relative_l2'] for r in errors),flush=True)
torch.npu.synchronize()
callbacks.clear()

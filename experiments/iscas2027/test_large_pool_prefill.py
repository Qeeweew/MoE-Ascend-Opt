#!/usr/bin/env python3
"""Regression for sparse global slot IDs beyond the grouped-op expert limit."""
import hashlib,json,os
from pathlib import Path
from reference_devices import inventory
raw,healthy,busy=inventory()
assert 6 in healthy-busy and os.environ['ASCEND_RT_VISIBLE_DEVICES']=='6'
assert os.environ['NANOVLLM_TP_SIZE']=='4' and os.environ['NANOVLLM_TP_THREADS_PER_NODE']=='20'
import torch,torch_npu
from benchmark_ablation import make_cpu_handle,official_grouped,metrics
from moe_ascend_npu.patches.expert_cache_method import _npu_grouped_moe_cached_hits
from cpu_topology import snapshot
torch.set_num_threads(1);torch.manual_seed(20260919);torch.npu.set_device(0)
E,H,I,B,K=16,256,256,32,8
h=make_cpu_handle(E,H,I,torch.bfloat16)
compact=[torch.stack([h.export_expert_npu_layout(e)[j] for e in range(E)]).to('npu:0') for j in range(4)]
placement=torch.linspace(0,4095,E,device='npu:0').to(torch.int64)
pool=[torch.empty((4096,*t.shape[1:]),dtype=t.dtype,device=t.device) for t in compact]
for a,b in zip(pool,compact):a.index_copy_(0,placement,b)
x=torch.randn(B,H,dtype=torch.bfloat16,device='npu:0')
ids=torch.stack([torch.randperm(E,device='npu:0')[:K] for _ in range(B)]).to(torch.int32)
w=torch.softmax(torch.randn(B,K,device='npu:0'),-1)
slots=placement[ids.long()].to(torch.int32)
ri=torch.arange(B*K,dtype=torch.int32,device='npu:0').view(K,-1).t().contiguous()
ref=official_grouped(x,compact,ids,w,ri)
got=_npu_grouped_moe_cached_hits(x,slots,w,*pool)
cpu=torch.ops.nanovllm.moe_forward(x.cpu(),ids.cpu(),w.cpu(),h).to('npu:0')
torch.npu.synchronize()
m=metrics(got,ref);c=metrics(cpu,ref)
assert m['relative_l2']<0.01 and c['relative_l2']<0.03
out=Path(__file__).parent/'results/phase_integration'
(out/'large_pool_prefill.json').write_text(json.dumps({'status':'passed','slots':4096,
    'resident_experts':16,'slot_max':int(slots.max()),'cached_vs_reference':m,'cpu_vs_reference':c,
    'cpu_topology':snapshot(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
print('LARGE_POOL_PREFILL_PASSED',m,c,flush=True)

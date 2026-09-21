#!/usr/bin/env python3
"""Correctness-only prefill partition probe on a separate idle NPU."""
import hashlib,json,os,sys,time
from pathlib import Path
from reference_devices import inventory
raw,healthy,busy=inventory()
assert 6 in healthy-busy, 'Diagnostic device is occupied'
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='6'
assert os.environ['NANOVLLM_TP_SIZE']=='4'
assert os.environ['NANOVLLM_TP_THREADS_PER_NODE']=='20'
import torch,torch_npu,nanovllm_ext
from benchmark_ablation import official_grouped,metrics
from cpu_topology import snapshot
from moe_ascend_npu.patches.expert_cache_method import _npu_grouped_moe_cached_hits
from benchmark_cpu_npu_overlap import make_cpu_handle
torch.set_num_threads(1);torch.manual_seed(20260919)
torch.npu.set_device(0)
import numpy as np
np.random.seed(20260919)
E,H,I,K=16,3072,1536,8
h=make_cpu_handle(E,H,I,torch.bfloat16)
cache=[torch.stack([h.export_expert_npu_layout(e)[j] for e in range(E)]).to('npu:0') for j in range(4)]
rows=[]
for B in [1,8,32,128]:
    x=torch.randn(B,H,dtype=torch.bfloat16,device='npu:0')
    ids=torch.stack([torch.randperm(E,device='npu:0')[:K] for _ in range(B)]).to(torch.int32)
    w=torch.softmax(torch.randn(B,K,device='npu:0'),-1)
    ri=torch.arange(B*K,dtype=torch.int32,device='npu:0').view(K,-1).t().contiguous()
    full=official_grouped(x,cache,ids,w,ri)
    slots=torch.where(ids<8,ids,-1)
    hit=_npu_grouped_moe_cached_hits(x,slots,w,*cache)
    hit_ref=official_grouped(x,cache,ids,w*(ids<8),ri)
    cpu_ids=torch.where(ids<8,-1,ids)
    cpu=torch.ops.nanovllm.moe_forward(x.cpu(),cpu_ids.cpu(),w.cpu(),h).to('npu:0')
    allcpu=torch.ops.nanovllm.moe_forward(x.cpu(),ids.cpu(),w.cpu(),h).to('npu:0')
    torch.npu.synchronize()
    row={'batch':B,'cached_hits_vs_masked_full':metrics(hit,hit_ref),
         'partition_vs_full':metrics(hit+cpu,full),'all_cpu_vs_full':metrics(allcpu,full)}
    rows.append(row);print(json.dumps(row),flush=True)
out=Path(__file__).parent/'results/diagnostics/prefill_partition_probe'
out.mkdir(parents=True,exist_ok=True)
(out/'result.json').write_text(json.dumps({'purpose':'correctness only; no latency measurements',
    'physical_npu':6,'cpu_topology':snapshot(),
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'inventory_before':raw,'rows':rows,'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')

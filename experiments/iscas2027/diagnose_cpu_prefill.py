#!/usr/bin/env python3
"""Correctness-only batching/route-partition probe, fixed four NUMA nodes."""
import hashlib, json, os
from pathlib import Path
import numpy as np
import torch
import nanovllm_ext
from cpu_topology import snapshot

assert os.environ['NANOVLLM_TP_SIZE']=='4'
assert os.environ['NANOVLLM_TP_THREADS_PER_NODE']=='20'
torch.set_num_threads(1)
torch.manual_seed(20260919)
rng=np.random.default_rng(20260919)
E,H,I,K=16,3072,1536,8
def weights(n,k):
    q=torch.from_numpy(rng.integers(0,2**32,size=(E,n,k//8),dtype=np.uint32))
    s=(torch.rand(E,n,k//32)/np.sqrt(k)).to(torch.bfloat16)
    return q,s.contiguous()
q13,s13=weights(2*I,H);q2,s2=weights(H,I)
h=torch.classes.nanovllm.MoEInfer(E,H,I,1)
h.store_quantized_repack(q13,s13,q2,s2)
def metric(a,b):
    a=a.float();b=b.float()
    return {'relative_l2':float((a-b).norm()/b.norm().clamp_min(1e-12)),
            'max_abs':float((a-b).abs().max()),'finite':bool(torch.isfinite(a).all())}
rows=[]
for B in [1,8,32,128]:
    x=torch.randn(B,H,dtype=torch.bfloat16)
    ids=torch.stack([torch.randperm(E)[:K] for _ in range(B)]).to(torch.int32)
    w=torch.softmax(torch.randn(B,K),-1)
    batched=torch.ops.nanovllm.moe_forward(x,ids,w,h)
    single=torch.cat([torch.ops.nanovllm.moe_forward(x[i:i+1],ids[i:i+1],w[i:i+1],h) for i in range(B)])
    left=ids.clone();left[:,4:]=-1
    right=ids.clone();right[:,:4]=-1
    a=torch.ops.nanovllm.moe_forward(x,left,w,h)
    b=torch.ops.nanovllm.moe_forward(x,right,w,h)
    row={'batch':B,'batched_vs_single':metric(batched,single),'partition_vs_full':metric(a+b,batched)}
    rows.append(row);print(json.dumps(row),flush=True)
out=Path(__file__).parent/'results/diagnostics/cpu_prefill_probe'
out.mkdir(parents=True,exist_ok=True)
(out/'result.json').write_text(json.dumps({'purpose':'correctness only; no latency measurements',
    'binary_sha256':hashlib.sha256(Path(nanovllm_ext.__file__).read_bytes()).hexdigest(),
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'shape':{'E':E,'H':H,'I':I,'topk':K},'rows':rows,'cpu_topology':snapshot()},indent=2)+'\n')

#!/usr/bin/env python3
"""Batch-one CPU route scheduling, exactly four NUMA nodes, paired controls."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import nanovllm_ext
from cpu_topology import snapshot

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['decode','generic','installed'],required=True)
    p.add_argument('--trial',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert os.environ['NANOVLLM_TP_SIZE']=='4' and os.environ['NANOVLLM_TP_THREADS_PER_NODE']=='20'
    assert os.environ['ISCAS_CPU_SCHEDULE']==('generic' if a.mode=='generic' else 'decode')
    isolated='cpu_schedule_build/src' in str(nanovllm_ext.__file__)
    assert isolated==(a.mode!='installed'),nanovllm_ext.__file__
    torch.set_num_threads(1);torch.manual_seed(20260919);rng=np.random.default_rng(20260919)
    E,H,I,K=256,3072,1536,8
    def weights(rows,cols):
        q=torch.from_numpy(rng.integers(0,2**32,size=(E,rows,cols//8),dtype=np.uint32))
        d=(torch.rand(E,rows,cols//32)/np.sqrt(cols)).to(torch.bfloat16)
        return q,d.contiguous()
    q13,s13=weights(2*I,H);q2,s2=weights(H,I)
    handle=torch.classes.nanovllm.MoEInfer(E,H,I,1)
    handle.store_quantized_repack(q13,s13,q2,s2)
    del q13,s13,q2,s2
    torch.manual_seed(20260919+a.trial);order_rng=random.Random(20260919+a.trial)
    variants=[]
    for _ in range(32):
        x=torch.randn(1,H,dtype=torch.bfloat16)
        ids=torch.randperm(E)[:K].view(1,K).to(torch.int32)
        w=torch.softmax(torch.randn(1,K),dim=-1)
        variants.append((x,ids,w))
    cases={n:[(x,torch.cat([ids[:,:n],torch.full((1,K-n),-1,dtype=torch.int32)],dim=1).contiguous(),w) for x,ids,w in variants] for n in [1,2,4,8]}
    def call(case):return torch.ops.nanovllm.moe_forward(*case,handle)
    zero=call((variants[0][0],torch.full((1,K),-1,dtype=torch.int32),variants[0][2]))
    assert torch.count_nonzero(zero)==0
    for cs in cases.values():
        for c in cs:
            for _ in range(5):call(c)
    affinity=snapshot()
    outputs=np.stack([call(c).float().numpy() for cs in cases.values() for c in cs])
    assert np.isfinite(outputs).all()
    samples={n:[] for n in cases}
    for block in range(5):
        order=list(cases);order_rng.shuffle(order)
        for n in order:
            start=time.perf_counter_ns()
            for _ in range(30):
                for c in cases[n]:call(c)
            samples[n].append((time.perf_counter_ns()-start)/1000/(30*32))
    np.save(a.out/'outputs.npy',outputs)
    input_hash=hashlib.sha256(b''.join(t.view(torch.uint8).numpy().tobytes() for c in variants for t in c)).hexdigest()
    d={'mode':a.mode,'trial':a.trial,'shape':{'E':E,'H':H,'I':I,'topk':K,'batch':1},
       'cpu_tp':4,'workers_per_node':20,'cpu_topology':affinity,'route_counts':[1,2,4,8],
       'seed':20260919,'variants':32,'repeats':5,'iterations':30,'times_us':samples,
       'input_sha256':input_hash,'weights_seed':20260919,'input_distribution':'seeded Gaussian, distinct expert IDs within token',
       'measurement':'synchronous CPU API wall time, including routing/quantization/reduction, excluding setup and warmup',
       'binary_path':str(nanovllm_ext.__file__),'binary_sha256':sha(nanovllm_ext.__file__),
       'script_sha256':sha(__file__),'pid':os.getpid(),'zero_route_output_is_zero':True}
    (a.out/'data.json').write_text(json.dumps(d,indent=2)+'\n')
    print(a.mode,a.trial,{n:float(np.median(v)) for n,v in samples.items()},flush=True)

if __name__=='__main__':main()

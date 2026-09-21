#!/usr/bin/env python3
"""Paired, fresh-process MiniMax serving experiment on one Ascend 910B.

Owns only the process groups it starts. No upstream source is modified.
Dataset contents stay on the server; result files contain IDs and measurements.
"""
import argparse, asyncio, hashlib, json, os, random, signal, socket
import subprocess, sys, time
from pathlib import Path
import aiohttp
import numpy as np
import requests
from transformers import AutoTokenizer
from cpu_topology import snapshot as cpu_snapshot

ROOT=Path(__file__).resolve().parents[2]
MODEL='/mnt/models/MiniMax-M2.5-AWQ-4bit'
DATA='/home/xwj/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json'
SEED=20260919

def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def prepare(out):
    tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
    raw=json.loads(Path(DATA).read_text())
    rng=random.Random(SEED);rng.shuffle(raw)
    rows=[];seen=set()
    for rec in raw:
        turns=rec.get('conversations',[])
        if len(turns)<2:continue
        text=turns[0].get('value','')
        digest=hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:continue
        ids=tok.encode(text,add_special_tokens=False)
        if len(ids)<256:continue
        seen.add(digest)
        rows.append({'source_id':rec.get('id'), 'sha256':digest,'input_ids':ids[:256]})
        if len(rows)==16+3*32:break
    assert len(rows)==112
    write(out/'workload_ids.json',[{k:v for k,v in r.items() if k!='input_ids'} for r in rows])
    return rows[:16],[rows[16+i*32:16+(i+1)*32] for i in range(3)]

async def batch_request(base,rows,concurrency,outlen):
    sem=asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        async def one(index,row):
            async with sem:
                start=time.perf_counter();first=None;last=None;count=0;chunks=[];answer=''
                body={'input_ids':row['input_ids'], 'stream':True,
                      'sampling_params':{'temperature':0,'max_new_tokens':outlen,'ignore_eos':True}}
                async with session.post(base+'/generate',json=body) as resp:
                    if resp.status!=200:raise RuntimeError((resp.status,(await resp.text())[:500]))
                    async for line in resp.content:
                        line=line.decode().strip()
                        if not line.startswith('data:'):continue
                        data=line[5:].strip()
                        if data=='[DONE]':break
                        obj=json.loads(data)
                        meta=obj.get('meta_info',{})
                        n=meta.get('completion_tokens',0)
                        now=time.perf_counter()
                        if n>count:
                            if first is None:first=now
                            elif last is not None:chunks.append({'dt_ms':(now-last)*1000,'tokens':n-count})
                            last=now;count=n
                        answer=obj.get('text',answer)
                end=time.perf_counter()
                if count!=outlen or first is None:raise RuntimeError(f'Incomplete request {index}: {count}/{outlen}')
                return {'index':index,'source_sha256':row['sha256'],'input_tokens':256,
                        'output_tokens':count,'ttft_ms':(first-start)*1000,
                        'e2e_ms':(end-start)*1000,'tpot_ms':(last-first)*1000/(count-1),
                        'stream_chunks':chunks,'output_sha256':hashlib.sha256(answer.encode()).hexdigest()}
        start=time.perf_counter()
        details=await asyncio.gather(*(one(i,r) for i,r in enumerate(rows)))
        elapsed=time.perf_counter()-start
    result={'concurrency':concurrency,'completed':len(details),'duration_s':elapsed,
            'output_tokens':sum(r['output_tokens'] for r in details),
            'output_throughput':sum(r['output_tokens'] for r in details)/elapsed,
            'request_details':details}
    for name in ['ttft_ms','tpot_ms','e2e_ms']:
        a=[r[name] for r in details]
        result['mean_'+name]=float(np.mean(a));result['p99_'+name]=float(np.percentile(a,99))
    # These are streaming inter-chunk times, not claimed to be per-token ITL.
    gaps=[c['dt_ms'] for r in details for c in r['stream_chunks']]
    result['p99_stream_gap_ms']=float(np.percentile(gaps,99)) if gaps else None
    return result

def stop_owned(proc):
    if proc is None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=15)

def main():
    from integration_env import configure
    p=argparse.ArgumentParser()
    p.add_argument('--out',default=str(ROOT/'experiments/iscas2027/results/serving'))
    p.add_argument('--trials',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--modes',nargs='+',default=['cpu','layer','cache'])
    p.add_argument('--port',type=int,default=31127)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    warm,trials=prepare(out)
    env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES='0',NANOVLLM_TP_SIZE='4',
           NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='20')
    env.pop('MOE_ASCEND_NPU_DISABLE',None)
    integration=configure(env)
    manifest={'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'server_seed':SEED,'workload_seed':SEED,'model':MODEL,'cpu_workers':80,'cpu_tp':4,'cpu_numa_nodes':[0,1,2,3],
              'npu_cards':1,'kv_tokens':8192,'input_tokens':256,'output_tokens':128,
              'requests_per_cell':32,'calibration_requests':16,'calibration_output_tokens':64,
              'expert_capacity':{'cpu':0,'layer':4096,'cache_active':4032,'cache_spare':64},
              'radix_cache':False,'fresh_process_per_trial_mode':True,
              'model_config_sha256':hashlib.sha256(Path(MODEL+'/config.json').read_bytes()).hexdigest(),
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'start_time':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    manifest.update(integration)
    write(out/'manifest.json',manifest)
    base=f'http://127.0.0.1:{args.port}'
    for trial in args.trials:
        # Rotate mode order across trials, with identical paired requests.
        modes=args.modes[trial%len(args.modes):]+args.modes[:trial%len(args.modes)]
        for mode in modes:
            run=out/f'trial{trial}_{mode}';run.mkdir(exist_ok=True)
            if (run/'done.json').exists():continue
            with socket.socket() as s:
                if s.connect_ex(('127.0.0.1',args.port))==0:raise RuntimeError('Port already in use; refusing to stop another process')
            cmd=['sglang','serve','--host','127.0.0.1','--port',str(args.port),
                 '--model-path',MODEL,'--trust-remote-code','--tp-size','1','--attention-backend','ascend',
                 '--mem-fraction-static','0.9','--max-total-tokens','8192','--context-length','4096',
                 '--cuda-graph-bs','1','2','4','8','--random-seed',str(SEED),'--disable-radix-cache']
            if mode=='cache':cmd+=['--enable-moe-expert-cache','--moe-expert-cache-size','4032',
                  '--moe-expert-cache-swap-per-update','64','--moe-expert-cache-update-interval','16',
                  '--moe-expert-cache-warmup-steps','16','--moe-expert-cache-decay','0.95']
            else:cmd+=['--enable-moe-offload','--moe-offload-start-layer','16' if mode=='layer' else '0',
                       '--moe-offload-quant-type','q4_0']
            write(run/'server_command.json',cmd)
            write(run/'environment_overrides.json',{k:env[k] for k in ['ASCEND_RT_VISIBLE_DEVICES','NANOVLLM_TP_SIZE','NANOVLLM_TP_THREADS_PER_NODE','OMP_NUM_THREADS','PYTHONPATH']})
            print('START',trial,mode,time.strftime('%H:%M:%S'),flush=True)
            proc=None
            with (run/'server.log').open('w') as log:
                try:
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    write(run/'owned_process.json',{'pid':proc.pid})
                    deadline=time.time()+1200
                    while time.time()<deadline:
                        if proc.poll() is not None:raise RuntimeError(f'Server exited {proc.returncode}')
                        try:
                            if requests.get(base+'/v1/models',timeout=3).status_code==200:break
                        except requests.RequestException:pass
                        time.sleep(3)
                    else:raise TimeoutError('Server readiness')
                    try:write(run/'server_info.json',requests.get(base+'/get_server_info',timeout=15).json())
                    except Exception as e:write(run/'server_info_error.json',{'error':str(e)})
                    print('READY',trial,mode,time.strftime('%H:%M:%S'),flush=True)
                    write(run/'calibration.json',asyncio.run(batch_request(base,warm,4,64)))
                    write(run/'cpu_topology.json',cpu_snapshot(proc.pid))
                    for c in ([1,8] if trial%2==0 else [8,1]):
                        result=asyncio.run(batch_request(base,trials[trial],c,128))
                        write(run/f'c{c}.json',result)
                        print('RESULT',trial,mode,c,{k:v for k,v in result.items() if k!='request_details'},flush=True)
                    write(run/'done.json',{'finished':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
                except Exception as e:
                    write(run/'error.json',{'error':repr(e)});raise
                finally:stop_owned(proc)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()

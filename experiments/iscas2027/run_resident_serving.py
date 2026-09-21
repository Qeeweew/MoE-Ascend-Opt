#!/usr/bin/env python3
"""Full-resident MiniMax A/B: change only the documented small-batch MoE switch.

Both paths keep the same W4 checkpoint, repacking, prefill, NPU count and graphs.
This complements the memory-constrained MiniMax study rather than replacing it.
"""
import asyncio, hashlib, json, os, re, signal, socket, subprocess, time
from pathlib import Path
import requests
import run_serving as common
from reference_devices import select_or_reuse, wait_for_idle
from integration_env import configure

ROOT=common.ROOT
MODEL=common.MODEL
OUT=ROOT/'experiments/iscas2027/results/resident_serving'
PORT=31129

def file_hash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    common.MODEL=MODEL
    warm,groups=common.prepare(OUT)
    groups=[g[:16] for g in groups]
    fingerprint=lambda row:hashlib.sha256(json.dumps(row['input_ids']).encode()).hexdigest()
    w={fingerprint(r) for r in warm};tests=[{fingerprint(r) for r in g} for g in groups]
    assert len(w)==16 and len(set.union(*tests))==48 and not w&set.union(*tests)
    devices=select_or_reuse()
    integration_env=os.environ.copy();integration=configure(integration_env)
    protocol={**integration,'model':MODEL,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'physical_npu_devices':devices,
        'script_sha256':file_hash(__file__),'request_driver_sha256':file_hash(common.__file__),
        'runtime_observer_sha256':file_hash(Path(__file__).parent/'runtime_observer/sitecustomize.py'),
        'seed':common.SEED,'trials':3,'requests_per_cell':16,'input_tokens':256,'output_tokens':512,
        'concurrencies':[1,8],'npu_cards':4,'tp_size':4,'expert_offload':False,'expert_cache':False,
        'radix_cache':False,'kv_tokens':8192,'fresh_server_per_trial_mode':True,
        'calibration_requests':16,'calibration_output_tokens':64,'calibration_concurrency':4,
        'modes':{'official':{'NPU_W4A16_SMALL_BS_THRESHOLD':'0'},'fused':{'NPU_W4A16_SMALL_BS_THRESHOLD':'8'}},
        'difference':'decode MoE: existing grouped W4A16 path versus fused vector path; same repack and prefill',
        'warmup_actual_input_hashes':sorted(w),'test_actual_input_hashes':[sorted(s) for s in tests]}
    common.write(OUT/'manifest.json',protocol)
    base=f'http://127.0.0.1:{PORT}'
    for trial in range(3):
        modes=['official','fused'] if trial%2==0 else ['fused','official']
        for mode in modes:
            run=OUT/f'trial{trial}_{mode}';run.mkdir(exist_ok=True)
            if (run/'done.json').exists():continue
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1',PORT))==0:raise RuntimeError('Port occupied')
            wait_for_idle(devices)
            threshold=protocol['modes'][mode]['NPU_W4A16_SMALL_BS_THRESHOLD']
            env=integration_env.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=','.join(map(str,devices)),OMP_NUM_THREADS='1',NANOVLLM_TP_SIZE='4',NANOVLLM_TP_THREADS_PER_NODE='20',
                                             NPU_W4A16_SMALL_BS_THRESHOLD=threshold)
            env['ISCAS_RUNTIME_OBSERVER_DIR']=str(run/'runtime_identity')
            env['PYTHONPATH']=str(Path(__file__).parent/'runtime_observer')+':'+str(Path(__file__).parent)+':'+env.get('PYTHONPATH','')
            env.pop('ISCAS_TRACE_MOE',None)
            env.pop('MOE_ASCEND_NPU_DISABLE',None)
            cmd=['sglang','serve','--host','127.0.0.1','--port',str(PORT),'--model-path',MODEL,
                 '--trust-remote-code','--tp-size','4','--attention-backend','ascend',
                 '--max-total-tokens','8192','--context-length','4096','--mem-fraction-static','0.9',
                 '--cuda-graph-bs','1','2','4','8','--random-seed',str(common.SEED),'--disable-radix-cache']
            common.write(run/'server_command.json',cmd)
            common.write(run/'environment_overrides.json',{k:env[k] for k in ['ASCEND_RT_VISIBLE_DEVICES','OMP_NUM_THREADS','NPU_W4A16_SMALL_BS_THRESHOLD','ISCAS_RUNTIME_OBSERVER_DIR','PYTHONPATH']})
            proc=None;print('START',trial,mode,time.strftime('%H:%M:%S'),flush=True)
            with (run/'server.log').open('w') as log:
                try:
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    common.write(run/'owned_process.json',{'pid':proc.pid})
                    deadline=time.time()+1200
                    while time.time()<deadline:
                        if proc.poll() is not None:raise RuntimeError('Server exited before readiness')
                        try:
                            if requests.get(base+'/v1/models',timeout=3).status_code==200:break
                        except requests.RequestException:pass
                        time.sleep(3)
                    else:raise TimeoutError('Readiness')
                    identities=[json.loads(p.read_text()) for p in (run/'runtime_identity').glob('identity-*.json')]
                    assert len(identities)==4,'Expected one runtime identity from each TP rank'
                    assert all(z['small_bs_threshold']==int(threshold) and z['method_module']=='moe_ascend_npu.patches.fused_moe_method' for z in identities),'The requested execution switch was not confirmed in the loaded method'
                    common.write(run/'server_info.json',requests.get(base+'/get_server_info',timeout=15).json())
                    print('READY',trial,mode,time.strftime('%H:%M:%S'),flush=True)
                    common.write(run/'calibration.json',asyncio.run(common.batch_request(base,warm,4,64)))
                    for c in ([1,8] if trial%2==0 else [8,1]):
                        result=asyncio.run(common.batch_request(base,groups[trial],c,512))
                        assert all(sum(z['tokens'] for z in row['stream_chunks'])==511 for row in result['request_details'])
                        common.write(run/f'c{c}.json',result)
                        print('RESULT',trial,mode,c,{k:v for k,v in result.items() if k!='request_details'},flush=True)
                    common.write(run/'done.json',{'finished':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
                except Exception as e:
                    common.write(run/'error.json',{'error':repr(e)});raise
                finally:common.stop_owned(proc)
    paths=[Path(MODEL)/n for n in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json']]
    paths+=list(Path(MODEL).glob('*.safetensors'))
    common.write(OUT/'model_fingerprints.json',{p.name:{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in paths if p.exists()})
    print('COMPLETE',flush=True)

if __name__=='__main__':main()

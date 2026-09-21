#!/usr/bin/env python3
"""Trace real model activations for quality debugging, never timed serving."""
import asyncio,json,os,socket,subprocess,time
from pathlib import Path
import requests
from transformers import AutoTokenizer
from run_serving import ROOT,MODEL,SEED,write,stop_owned
from run_quality import evaluate
from reference_devices import inventory
BASE=ROOT/'experiments/iscas2027'
OUT=BASE/'results/diagnostics/model_trace_phase_fixed'
OUT.mkdir(parents=True,exist_ok=True)
_,healthy,busy=inventory()
assert 6 in healthy-busy,'Diagnostic device is occupied'
port=31130
with socket.socket() as sock:
    assert sock.connect_ex(('127.0.0.1',port))!=0,'Diagnostic port is occupied'
env=os.environ.copy()
env.update(ASCEND_RT_VISIBLE_DEVICES='6',NANOVLLM_TP_SIZE='4',NANOVLLM_TP_THREADS_PER_NODE='20',
    OMP_NUM_THREADS='20',NPU_W4A16_SMALL_BS_THRESHOLD='8',ISCAS_TRACE_MOE='1',
    ISCAS_RUNTIME_OBSERVER_DIR=str(OUT/'trace'),PYTHONPATH=str(BASE/'runtime_observer')+':'+str(BASE/'integration_overlay')+':'+str(BASE)+':'+env.get('PYTHONPATH',''))
cmd=['sglang','serve','--host','127.0.0.1','--port',str(port),'--model-path',MODEL,
    '--trust-remote-code','--tp-size','1','--attention-backend','ascend','--max-total-tokens','8192',
    '--context-length','4096','--mem-fraction-static','0.9','--cuda-graph-bs','1','2','4','8',
    '--random-seed',str(SEED),'--disable-radix-cache','--enable-moe-expert-cache',
    '--moe-expert-cache-size','4032','--moe-expert-cache-swap-per-update','64',
    '--moe-expert-cache-update-interval','16','--moe-expert-cache-warmup-steps','16','--moe-expert-cache-decay','0.95']
write(OUT/'command.json',cmd)
write(OUT/'environment_overrides.json',{k:env[k] for k in ['ASCEND_RT_VISIBLE_DEVICES','NANOVLLM_TP_SIZE','NANOVLLM_TP_THREADS_PER_NODE','OMP_NUM_THREADS','NPU_W4A16_SMALL_BS_THRESHOLD','ISCAS_TRACE_MOE','ISCAS_RUNTIME_OBSERVER_DIR','PYTHONPATH']})
proc=None
try:
    with (OUT/'server.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(OUT/'owned_process.json',{'pid':proc.pid})
        base=f'http://127.0.0.1:{port}'
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            if proc.poll() is not None:raise RuntimeError('Diagnostic server exited')
            try:
                if requests.get(base+'/v1/models',timeout=3).status_code==200:break
            except requests.RequestException:pass
            time.sleep(3)
        else:raise TimeoutError('Readiness')
        (OUT/'trace/enable_trace').touch()
        tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
        data=json.loads((BASE/'arc_challenge_128.json').read_text())['data'][:8]
        items=[]
        for q in data:
            prefix=tok.encode('Question: '+q['question']+'\nAnswer:',add_special_tokens=False)
            for text,label in zip(q['choices']['text'],q['choices']['label']):
                ans=tok.encode(' '+text,add_special_tokens=False)
                items.append({'id':q['id'],'label':label,'gold':q['answerKey'],'chars':len(text),
                    'answer_ids':ans,'input_ids':prefix+ans})
        write(OUT/'choice_scores.json',asyncio.run(evaluate(base,items)))
        print('MODEL_TRACE_COMPLETE',flush=True)
finally:stop_owned(proc)

#!/usr/bin/env python3
"""Paired ARC-Challenge likelihood diagnostic, separate from timed serving.

This is a seeded 128-question subset, not a full official leaderboard score.
Scores the answer text after 'Question: ...\nAnswer:' without chat templating.
"""
import argparse, asyncio, hashlib, json, os, re, signal, socket, subprocess, sys, time
from pathlib import Path
import aiohttp, requests
from transformers import AutoTokenizer
from cpu_topology import snapshot as cpu_snapshot
from reference_devices import select_or_reuse, wait_for_idle
from integration_env import configure
from run_serving import ROOT, MODEL, SEED, write, stop_owned

async def evaluate(base,items):
    sem=asyncio.Semaphore(4)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        async def one(item):
            async with sem:
                body={'input_ids':item['input_ids'],'return_logprob':True,'logprob_start_len':0,
                      'sampling_params':{'temperature':0,'max_new_tokens':1,'ignore_eos':True}}
                async with s.post(base+'/generate',json=body) as r:
                    if r.status!=200:raise RuntimeError((r.status,(await r.text())[:500]))
                    obj=await r.json()
                pairs=obj['meta_info']['input_token_logprobs'][-len(item['answer_ids']):]
                assert [x[1] for x in pairs]==item['answer_ids'], 'Logprob/token alignment mismatch'
                vals=[x[0] for x in pairs]
                assert all(v is not None for v in vals)
                return {'id':item['id'],'label':item['label'],'gold':item['gold'],
                        'sum_logprob':sum(vals),'character_normalized_logprob':sum(vals)/item['chars'],
                        'answer_tokens':len(vals),'token_logprobs':vals}
        return await asyncio.gather(*(one(i) for i in items))

def main():
    p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',default=['full','cache'])
    p.add_argument('--port',type=int,default=31128);p.add_argument('--limit',type=int,default=128)
    args=p.parse_args();out=ROOT/'experiments/iscas2027/results/quality';out.mkdir(exist_ok=True)
    # A sequential CPU-only control added after the author's decode-focused revision.
    # It runs after serving and before either quality server; production binaries stay fixed.
    control=subprocess.run([sys.executable,str(Path(__file__).with_name('run_cpu_schedule_ablation.py'))])
    (out.parent/'cpu_schedule.exit').write_text(str(control.returncode)+'\n')
    control.check_returncode()
    source=Path(__file__).with_name('arc_challenge_128.json')
    data=json.loads(source.read_text());tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
    items=[]
    for q in data['data'][:args.limit]:
        prefix=tok.encode('Question: '+q['question']+'\nAnswer:',add_special_tokens=False)
        for text,label in zip(q['choices']['text'],q['choices']['label']):
            ans=tok.encode(' '+text,add_special_tokens=False)
            items.append({'id':q['id'],'label':label,'gold':q['answerKey'],'chars':len(text),
                          'answer_ids':ans,'input_ids':prefix+ans})
    reference_devices=select_or_reuse()
    integration_env=os.environ.copy();integration=configure(integration_env)
    write(out/'protocol.json',{**integration,'dataset_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'reference_npu_devices':reference_devices,
          'cpu_tp':4,'cpu_workers':80,'cpu_numa_nodes':[0,1,2,3],
          'subset_questions':args.limit,'seed':SEED,'scoring':'answer log-likelihood / character count',
          'prompt':'Question: {question}\nAnswer:', 'chat_template':False,
          'baseline':'same groupwise symmetric 4-bit checkpoint, all-NPU TP=4','proposed':'one NPU, K=4032 + 64 spare, CPU TP=4 x 20 workers',
          'qualification':'prefill likelihood diagnostic, not free-generation or full ARC benchmark',
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    base=f'http://127.0.0.1:{args.port}'
    for mode in args.modes:
        run=out/mode;run.mkdir(exist_ok=True)
        if (run/'scores.json').exists():continue
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',args.port))==0:raise RuntimeError('Port already occupied')
        devices=reference_devices if mode=='full' else [0]
        wait_for_idle(devices)
        env=integration_env.copy();env.update(NANOVLLM_TP_SIZE='4',NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='20',NPU_W4A16_SMALL_BS_THRESHOLD='8',
                                         ASCEND_RT_VISIBLE_DEVICES=','.join(map(str,devices)))
        env.pop('MOE_ASCEND_NPU_DISABLE',None)
        cmd=['sglang','serve','--host','127.0.0.1','--port',str(args.port),'--model-path',MODEL,
             '--trust-remote-code','--tp-size','4' if mode=='full' else '1','--attention-backend','ascend',
             '--max-total-tokens','8192','--context-length','4096','--mem-fraction-static','0.9',
             '--cuda-graph-bs','1','2','4','8','--random-seed',str(SEED),'--disable-radix-cache']
        if mode=='cache':cmd+=['--enable-moe-expert-cache','--moe-expert-cache-size','4032',
              '--moe-expert-cache-swap-per-update','64','--moe-expert-cache-update-interval','16',
              '--moe-expert-cache-warmup-steps','16','--moe-expert-cache-decay','0.95']
        elif mode=='cpu':cmd+=['--enable-moe-offload','--moe-offload-start-layer','0','--moe-offload-quant-type','q4_0']
        write(run/'server_command.json',cmd)
        write(run/'environment_overrides.json',{k:env[k] for k in ['ASCEND_RT_VISIBLE_DEVICES','NANOVLLM_TP_SIZE','NANOVLLM_TP_THREADS_PER_NODE','OMP_NUM_THREADS','NPU_W4A16_SMALL_BS_THRESHOLD','PYTHONPATH']})
        proc=None
        print('QUALITY_START',mode,time.strftime('%H:%M:%S'),flush=True)
        with (run/'server.log').open('w') as log:
            try:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(run/'owned_process.json',{'pid':proc.pid})
                deadline=time.time()+1200
                while time.time()<deadline:
                    if proc.poll() is not None:raise RuntimeError('Server exited')
                    try:
                        if requests.get(base+'/v1/models',timeout=3).status_code==200:break
                    except requests.RequestException:pass
                    time.sleep(3)
                else:raise TimeoutError('Readiness')
                write(run/'server_info.json',requests.get(base+'/get_server_info',timeout=15).json())
                scores=asyncio.run(evaluate(base,items));groups={}
                for row in scores:groups.setdefault(row['id'],[]).append(row)
                predictions=[]
                for qid,choices in groups.items():
                    best=max(choices,key=lambda c:c['character_normalized_logprob'])
                    predictions.append({'id':qid,'prediction':best['label'],'gold':best['gold'],'correct':best['label']==best['gold']})
                result={'accuracy':sum(x['correct'] for x in predictions)/len(predictions),
                        'count':len(predictions),'correct':sum(x['correct'] for x in predictions),
                        'predictions':predictions,'choice_scores':scores}
                if mode!='full':write(run/'cpu_topology.json',cpu_snapshot(proc.pid))
                write(run/'scores.json',result);print('QUALITY_RESULT',mode,result['correct'],result['count'],flush=True)
            finally:stop_owned(proc)
    print('QUALITY_COMPLETE',flush=True)

if __name__=='__main__':main()

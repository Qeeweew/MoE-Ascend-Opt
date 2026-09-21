"""One owned server, one independent residency state, one concurrency cell."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import requests
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/iscas2027'))
from run_serving import batch_request, stop_owned, write
from cpu_topology import snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cpu','layer','calibrate','static','dynamic','legacy'], required=True)
    p.add_argument('--split', choices=['calibration','development','test'], required=True)
    p.add_argument('--trial', type=int, default=0)
    p.add_argument('--concurrency', type=int, choices=[1,4,8], required=True)
    p.add_argument('--output-tokens', type=int, default=512)
    p.add_argument('--limit', type=int)
    p.add_argument('--seed-profile')
    p.add_argument('--interval', type=int, default=64)
    p.add_argument('--tau', type=int, default=2048)
    p.add_argument('--port', type=int, default=31137)
    p.add_argument('--name', required=True)
    a = p.parse_args()
    out = BASE/'results'/a.name
    out.mkdir(parents=True, exist_ok=False)
    data = json.loads((BASE/'workload.json').read_text())
    rows = data[a.split][a.trial] if a.split == 'test' else data[a.split]
    if a.limit: rows = rows[:a.limit]
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', a.port)) == 0:
            raise RuntimeError('Port in use; refusing to interfere with another process')
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES='0', NANOVLLM_TP_SIZE='4',
               NANOVLLM_TP_THREADS_PER_NODE='20', OMP_NUM_THREADS='20',
               PYTHONPATH=str(BASE/'overlay')+':'+env.get('PYTHONPATH',''))
    for key in ('MOE_ASCEND_NPU_DISABLE','MOE_EXPERT_CACHE_TRACE_PATH',
                'AKMOE_SEED_PROFILE','AKMOE_POLICY'):
        env.pop(key,None)
    if a.mode in ('calibrate','static','dynamic'):
        env.update(AKMOE_POLICY=a.mode, AKMOE_METRICS_PATH=str(out/'cache.jsonl'),
                   AKMOE_UPDATE_INTERVAL=str(a.interval), AKMOE_EMA_TOKENS=str(a.tau),
                   AKMOE_START_FLAG=str(out/'measure.start'),
                   AKMOE_FINISH_FLAG=str(out/'measure.finish'))
        if a.seed_profile:
            env['AKMOE_SEED_PROFILE'] = str(Path(a.seed_profile).resolve())
    cmd = ['sglang','serve','--host','127.0.0.1','--port',str(a.port),
           '--model-path','/mnt/models/MiniMax-M2.5-AWQ-4bit','--trust-remote-code',
           '--tp-size','1','--attention-backend','ascend','--mem-fraction-static','0.9',
           '--max-total-tokens','16384','--context-length','4096',
           '--cuda-graph-bs','1','2','4','8','--random-seed',str(data['seed']),
           '--disable-radix-cache']
    if a.mode in ('cpu','layer'):
        cmd += ['--enable-moe-offload','--moe-offload-start-layer',
                '0' if a.mode=='cpu' else '16','--moe-offload-quant-type','q4_0']
    else:
        cmd += ['--enable-moe-expert-cache','--moe-expert-cache-size','4032',
                '--moe-expert-cache-swap-per-update','64',
                '--moe-expert-cache-update-interval','16',
                '--moe-expert-cache-warmup-steps','16','--moe-expert-cache-decay','0.95']
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    write(out/'manifest.json', {'args':vars(a), 'command':cmd,
          'env':{k:v for k,v in env.items() if k.startswith(('AKMOE_','NANOVLLM_','ASCEND_RT_')) or k in ('OMP_NUM_THREADS','PYTHONPATH')},
          'workload_sha256':sha(BASE/'workload.json'),
          'source_ids':[r['source_id'] for r in rows],
          'source_sha256':{str(path.relative_to(BASE)):sha(path)
                           for path in list((BASE/'overlay').rglob('*.py'))+[Path(__file__)]},
          'seed_profile_sha256':sha(Path(a.seed_profile)) if a.seed_profile else None,
          'fresh_server':True,'concurrency':a.concurrency, 'cpu_numa_nodes':[0,1,2,3],
          'workers_per_node':20,'output_tokens':a.output_tokens,'started':time.time()})
    proc = None
    base = f'http://127.0.0.1:{a.port}'
    try:
        with (out/'server.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            write(out/'owned_process.json', {'pid':proc.pid})
            print('START', a.name, proc.pid, time.strftime('%H:%M:%S'), flush=True)
            deadline = time.time()+1200
            while time.time()<deadline:
                if proc.poll() is not None: raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    if requests.get(base+'/v1/models',timeout=3).status_code==200: break
                except requests.RequestException: pass
                time.sleep(3)
            else: raise TimeoutError('Server readiness')
            write(out/'server_info.json', requests.get(base+'/get_server_info',timeout=300).json())
            print('READY', a.name, time.strftime('%H:%M:%S'), flush=True)
            # Distinct warmup prompts; cache controller remains inactive.
            write(out/'warmup.json', asyncio.run(batch_request(base,data['warmup'][:a.concurrency],a.concurrency,8)))
            write(out/'cpu_topology.json', snapshot(proc.pid))
            (out/'measure.start').touch()
            result = asyncio.run(batch_request(base,rows,a.concurrency,a.output_tokens))
            for detail, row in zip(result['request_details'], rows):
                detail['input_tokens'] = len(row['input_ids'])
                detail['source_id'] = row['source_id']
            write(out/'result.json', result)
            print('RESULT', a.name, {k:v for k,v in result.items() if k!='request_details'}, flush=True)
            if a.mode in ('calibrate','static','dynamic'):
                (out/'measure.finish').touch()
                write(out/'flush.json', asyncio.run(batch_request(base,data['warmup'][:1],1,3)))
                records = [json.loads(line) for line in (out/'cache.jsonl').read_text().splitlines()]
                assert any(r.get('event')=='finish' for r in records), 'Missing final telemetry flush'
            write(out/'done.json', {'finished':time.time()})
    except Exception as error:
        write(out/'error.json', {'error':repr(error)})
        raise
    finally:
        stop_owned(proc)


if __name__ == '__main__': main()

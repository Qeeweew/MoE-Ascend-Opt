"""Fresh service; reset each case, retain live residency across code-to-math phases."""
import argparse,asyncio,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
import requests
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/iscas2027'))
from run_serving import batch_request,stop_owned,write
from cpu_topology import snapshot
from runtime_fingerprints import collect as fingerprints

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['pool','layer','cpu'],required=True)
    p.add_argument('--cases',required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--port',type=int,default=31137)
    p.add_argument('--host-ready-experts',type=int,default=0)
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--seed-profile',default=str(BASE/'calibrated_hot.json'))
    a=p.parse_args()
    cases=json.loads(Path(a.cases).read_text())
    out=BASE/'results'/a.name;out.mkdir(parents=True,exist_ok=False)
    workload=json.loads((BASE/'workload.json').read_text())
    env=os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES='0',NANOVLLM_TP_SIZE='4',
               NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='20',
               PYTHONPATH=str(BASE/'timeline_overlay')+':'+env.get('PYTHONPATH',''))
    env['AKMOE_CAPTURE_AUDIT_PATH']=str(out/'capture_audit.jsonl')
    env['AKMOE_MEMORY_CONTROL_PATH']=str(out/'memory_control.json')
    env.pop('AKMOE_REPLAY_DIAGNOSTICS',None)
    if a.diagnostics:env['AKMOE_REPLAY_DIAGNOSTICS']='1'
    for key in ('MOE_ASCEND_NPU_DISABLE','MOE_EXPERT_CACHE_TRACE_PATH'):
        env.pop(key,None)
    if a.mode=='pool':
        env.update(AKMOE_POLICY='static',AKMOE_METRICS_PATH=str(out/'startup_cache.jsonl'),
                   AKMOE_SEED_PROFILE=str(Path(a.seed_profile).resolve()),
                   AKMOE_START_FLAG=str(out/'never.start'),AKMOE_FINISH_FLAG=str(out/'never.finish'),
                   AKMOE_CONTROL_PATH=str(out/'control.json'))
        env['AKMOE_HOST_READY_EXPERTS']=str(a.host_ready_experts)
    cmd=['sglang','serve','--host','127.0.0.1','--port',str(a.port),
         '--model-path','/mnt/models/MiniMax-M2.5-AWQ-4bit','--trust-remote-code',
         '--tp-size','1','--attention-backend','ascend','--mem-fraction-static','0.9',
         '--max-total-tokens','16384','--context-length','4096',
         '--cuda-graph-bs','1','2','4','8','--random-seed',str(workload['seed']),'--disable-radix-cache']
    if a.mode=='pool':
        cmd+=['--enable-moe-expert-cache','--moe-expert-cache-size','4032',
              '--moe-expert-cache-swap-per-update','64','--moe-expert-cache-update-interval','16',
              '--moe-expert-cache-warmup-steps','16','--moe-expert-cache-decay','0.95']
    else:
        cmd+=['--enable-moe-offload','--moe-offload-start-layer','16' if a.mode=='layer' else '0',
              '--moe-offload-quant-type','q4_0']
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    write(out/'manifest.json',{'args':vars(a),'cases':cases,'command':cmd,
          'environment':{k:v for k,v in env.items() if k.startswith(('AKMOE_','NANOVLLM_','ASCEND_RT_')) or k in ('OMP_NUM_THREADS','PYTHONPATH')},
          'source_sha256':{str(path.relative_to(BASE)):sha(path) for path in list((BASE/'timeline_overlay').rglob('*.py'))+[Path(__file__)]},
          'workload_sha256':sha(BASE/'workload.json'),
          'initial_profile_sha256':sha(Path(a.seed_profile)) if a.mode=='pool' else None,
          'independence':'Fresh server per suite/trial; drained stream and restored weights, mapping, scores and counters before each cell',
          'cpu_numa_nodes':[0,1,2,3],'workers_per_node':20})
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',a.port))==0:raise RuntimeError('Port already occupied')
    base=f'http://127.0.0.1:{a.port}';proc=None
    try:
        with (out/'server.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(out/'owned_process.json',{'pid':proc.pid})
            print('START',a.name,proc.pid,time.strftime('%H:%M:%S'),flush=True)
            deadline=time.time()+1200
            while time.time()<deadline:
                if proc.poll() is not None:raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    if requests.get(base+'/v1/models',timeout=3).status_code==200:break
                except requests.RequestException:pass
                time.sleep(3)
            else:raise TimeoutError('Readiness')
            write(out/'server_info.json',requests.get(base+'/get_server_info',timeout=300).json())
            write(out/'runtime_binaries.json',fingerprints(proc.pid))
            print('READY',a.name,time.strftime('%H:%M:%S'),flush=True)
            initial_hash=None
            for case in cases:
                run=out/case['name'];run.mkdir()
                C=case['concurrency'];trial=case.get('trial',0)
                rows_a=workload['software_test'][trial] if case['split']=='test' else workload['software_development']
                rows_b=workload['test'][trial] if case['split']=='test' else workload['development']
                rows_a=rows_a[:case.get('requests_a',8)];rows_b=rows_b[:case.get('requests_b',8)]
                write(run/'protocol.json',case|{'source_ids_a':[r['source_id'] for r in rows_a],
                      'source_ids_b':[r['source_id'] for r in rows_b],
                      'transition':'Drain all software requests, then submit math requests; residency and scores persist across phases.'})
                if a.mode=='pool':
                    command={'case':case['name'],'mode':case['policy'],
                             'interval':case.get('interval',16),'tau':case.get('tau',2048),
                             'maintenance_tokens':case.get('maintenance_tokens',0),
                             'metrics_path':str(run/'cache.jsonl'),'start_flag':str(run/'measure.start'),
                             'finish_flag':str(run/'measure.finish')}
                    write(out/'control.tmp',command);(out/'control.tmp').replace(out/'control.json')
                write(out/'memory_control.tmp',{'output':str(run/'memory_warmup.json')})
                (out/'memory_control.tmp').replace(out/'memory_control.json')
                warm=asyncio.run(batch_request(base,workload['warmup'][:C],C,8))
                write(run/'warmup.json',warm)
                assert (run/'memory_warmup.json').exists()
                if a.mode=='pool':
                    record=json.loads((run/'cache.jsonl').read_text().splitlines()[0])
                    assert record['event']=='reset'
                    if initial_hash is None:initial_hash=record['initial_mapping_sha256']
                    assert initial_hash==record['initial_mapping_sha256']
                write(run/'cpu_topology.json',snapshot(proc.pid))
                (run/'measure.start').touch()
                phases=[]
                case_start=time.perf_counter()
                for phase,rows,outlen in [('software',rows_a,case.get('output_a',256)),
                                           ('math',rows_b,case.get('output_b',512))]:
                    (run/('phase_'+phase+'.start')).touch()
                    phase_start=time.monotonic_ns()
                    result=asyncio.run(batch_request(base,rows,C,outlen))
                    phase_end=time.monotonic_ns()
                    for detail,row in zip(result['request_details'],rows):
                        detail['input_tokens']=len(row['input_ids']);detail['source_id']=row['source_id']
                    result.update(phase=phase,start_monotonic_ns=phase_start,end_monotonic_ns=phase_end)
                    phases.append(result);write(run/(phase+'.json'),result)
                    print('PHASE',a.name,case['name'],phase,result['output_throughput'],flush=True)
                elapsed=time.perf_counter()-case_start
                tokens=sum(r['output_tokens'] for r in phases)
                result={'concurrency':C,'completed':sum(r['completed'] for r in phases),
                        'duration_s':elapsed,'output_tokens':tokens,'output_throughput':tokens/elapsed,
                        'phases':[{k:v for k,v in r.items() if k!='request_details'} for r in phases]}
                write(run/'result.json',result)
                write(out/'memory_control.tmp',{'output':str(run/'memory.json')})
                (out/'memory_control.tmp').replace(out/'memory_control.json')
                if a.mode=='pool':
                    (run/'measure.finish').touch()
                write(run/'flush.json',asyncio.run(batch_request(base,workload['warmup'][:1],1,3)))
                assert (run/'memory.json').exists()
                if a.mode=='pool':
                    records=[json.loads(line) for line in (run/'cache.jsonl').read_text().splitlines()]
                    assert any(r.get('event')=='finish' for r in records)
                write(run/'done.json',{'finished':time.time()})
                print('RESULT',a.name,case['name'],{k:v for k,v in result.items() if k!='request_details'},flush=True)
            write(out/'done.json',{'finished':time.time()})
    except Exception as error:
        write(out/'error.json',{'error':repr(error)});raise
    finally:stop_owned(proc)

if __name__=='__main__':main()

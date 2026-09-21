#!/usr/bin/env python3
"""Run only between full-model stages, with the installed runtime untouched."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
OUT=BASE/'results/cpu_schedule'

def main():
    if (OUT/'complete.json').exists():return
    if not (OUT/'build_manifest.json').exists():
        subprocess.run([sys.executable,str(BASE/'prepare_cpu_schedule_ablation.py')],check=True)
    build=json.loads((OUT/'build_manifest.json').read_text())
    assert hashlib.sha256(Path(build['isolated_binary']).read_bytes()).hexdigest()==build['isolated_binary_sha256']
    order=[['decode','generic','installed'],['generic','installed','decode'],['installed','decode','generic']]
    for trial,modes in enumerate(order):
        for mode in modes:
            out=OUT/f'trial{trial}_{mode}'
            if (out/'data.json').exists():continue
            out.mkdir(exist_ok=True)
            env=os.environ.copy();env.update(NANOVLLM_TP_SIZE='4',NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='1',
                                             ISCAS_CPU_SCHEDULE='generic' if mode=='generic' else 'decode')
            lib=BASE/'cpu_schedule_build/src' if mode!='installed' else BASE.parents[1]/'Int8-gemm'
            env['PYTHONPATH']=str(lib)+os.pathsep+env.get('PYTHONPATH','')
            cmd=[sys.executable,str(BASE/'benchmark_cpu_schedule.py'),'--trial',str(trial),'--mode',mode,'--out',str(out)]
            (out/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
            (out/'environment.json').write_text(json.dumps({k:env[k] for k in ['PYTHONPATH','NANOVLLM_TP_SIZE','NANOVLLM_TP_THREADS_PER_NODE','OMP_NUM_THREADS','ISCAS_CPU_SCHEDULE']},indent=2)+'\n')
            with (out/'run.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('CPU_SCHEDULE',trial,mode,'complete',flush=True)
    checks=[]
    for t in range(3):
        ref=np.load(OUT/f'trial{t}_installed/outputs.npy')
        for mode in ['decode','generic']:
            now=np.load(OUT/f'trial{t}_{mode}/outputs.npy')
            errors=np.linalg.norm((now-ref).reshape(128,-1),axis=1)/np.maximum(np.linalg.norm(ref.reshape(128,-1),axis=1),1e-12)
            assert np.isfinite(errors).all() and float(errors.max())<0.01,(t,mode,float(errors.max()))
            checks.append({'trial':t,'mode':mode,'max_relative_l2_vs_installed':float(errors.max())})
        hashes=[json.loads((OUT/f'trial{t}_{m}/data.json').read_text())['input_sha256'] for m in ['decode','generic','installed']]
        assert len(set(hashes))==1
    (OUT/'complete.json').write_text(json.dumps({'status':'passed','mode_order':order,'numerical_checks':checks,
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('CPU_SCHEDULE_COMPLETE',flush=True)

if __name__=='__main__':main()

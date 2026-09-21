import os,shutil,subprocess,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
deadline=time.time()+1200
while not (BASE/'results/calibration.exit').exists():
    if time.time()>deadline:raise TimeoutError('Calibration completion')
    time.sleep(5)
assert (BASE/'results/calibration.exit').read_text().strip()=='0'
def run(command,env=None,log=None):
    print('RUN',command,flush=True)
    if log:
        with (BASE/'results'/log).open('w') as f:subprocess.run(command,cwd=BASE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    else:subprocess.run(command,cwd=BASE,env=env,check=True)
try:
    run(['tar','-czf','results/math_calibration_v1/runtime_source.tar.gz','overlay','run_case.py','prepare_shift_workload.py','workload.json','sources/manifest.json'])
    run(['python','prepare_math_profile.py'])
    shutil.copy2(BASE/'revision_policy.py',BASE/'overlay/moe_ascend_npu/revision_policy.py')
    env=os.environ.copy()
    for key in list(env):
        if key.startswith('AKMOE_'):env.pop(key)
    env.update(PYTHONPATH=str(BASE/'overlay')+':'+env.get('PYTHONPATH',''),
               ASCEND_RT_VISIBLE_DEVICES='0',NANOVLLM_TP_SIZE='4',
               NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='20',
               AKMOE_HOST_READY_EXPERTS='16')
    run(['python','test_selection.py'],env)
    run(['python','test_revision.py'],env,'revision_smoke.log')
    run(['python','../../moe_ascend_npu/tests/test_cache_policy.py'],env,'cache_policy_tests.log')
    run(['python','benchmark_replay_protocol.py'],env,'protocol_micro.log')
    run(['python','run_shift_suite.py','--mode','pool','--cases','development_shift.json',
         '--name','development_shift_v1','--host-ready-experts','8192'])
    (BASE/'results/development.exit').write_text('0\n')
except Exception:
    (BASE/'results/development.exit').write_text('1\n');raise

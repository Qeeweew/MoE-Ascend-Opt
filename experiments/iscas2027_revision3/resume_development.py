import os,subprocess,shutil,tarfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
env=os.environ.copy()
for key in list(env):
    if key.startswith('AKMOE_'):env.pop(key)
env.update(PYTHONPATH=str(BASE/'overlay')+':'+env.get('PYTHONPATH',''),
           ASCEND_RT_VISIBLE_DEVICES='0',NANOVLLM_TP_SIZE='4',
           NANOVLLM_TP_THREADS_PER_NODE='20',OMP_NUM_THREADS='20')
diagnostic=BASE/'results/diagnostics/protocol_missing_capture_stream_callback'
diagnostic.mkdir(parents=True,exist_ok=True)
with tarfile.open(BASE/'development_bundle.tar.gz') as archive:
    (diagnostic/'original_benchmark.py').write_bytes(archive.extractfile('benchmark_replay_protocol.py').read())
for name in ['protocol_micro.log','protocol_micro.json','protocol_micro_controller.jsonl','development.exit']:
    source=BASE/'results'/name
    if source.exists():shutil.move(source,diagnostic/name)
try:
    with (BASE/'results/protocol_micro.log').open('w') as log:
        subprocess.run(['python','benchmark_replay_protocol.py'],cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run(['python','run_shift_suite.py','--mode','pool','--cases','development_shift.json',
                    '--name','development_shift_v1','--host-ready-experts','8192'],cwd=BASE,check=True)
    (BASE/'results/development.exit').write_text('0\n')
except Exception:
    (BASE/'results/development.exit').write_text('1\n');raise

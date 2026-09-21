"""Sequential isolated jobs; never overlap instrumented runs with serving timing."""
import json,subprocess,time
from pathlib import Path
BASE=Path(__file__).resolve().parent

def run(args):
    print('VALIDATION_START',args,time.strftime('%H:%M:%S'),flush=True)
    subprocess.run(['python']+args,cwd=BASE,check=True)

try:
    run(['run_formal.py'])
    run(['prepare_quality_workload.py'])
    run(['run_quality_suite.py','--mode','pool','--cases','quality_cases.json','--name','quality_final_v1','--host-ready-experts','8192'])
    run(['install_timeline.py'])
    run(['run_timeline_suite.py','--mode','pool','--cases','timeline_cases.json','--name','timeline_final_v1','--host-ready-experts','8192'])
    (BASE/'results/validation.exit').write_text('0\n')
except Exception:
    (BASE/'results/validation.exit').write_text('1\n');raise

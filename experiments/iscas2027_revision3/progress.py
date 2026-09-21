"""Read-only compact progress; never tunes or rewrites the frozen protocol."""
import json,time,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
m=json.loads((BASE/'formal_protocol/manifest.json').read_text())
completed=[];active=[]
for job in m['jobs']:
    suite=BASE/'results'/job['name']
    if not suite.exists():continue
    if not (suite/'done.json').exists():active.append(job['name'])
    cases=json.loads(Path(job['cases']).read_text())
    for case in cases:
        path=suite/case['name']
        if (path/'done.json').exists():
            r=json.loads((path/'result.json').read_text())
            math=json.loads((path/'math.json').read_text())
            completed.append(dict(trial=case['trial'],mode=case['policy'],C=case['concurrency'],
                              overall=round(r['output_throughput'],3),math=round(math['output_throughput'],3),
                              math_tpot=round(math['mean_tpot_ms'],3)))
exits={n:(BASE/'results'/n).read_text().strip() if (BASE/'results'/n).exists() else None for n in ['formal.exit','validation.exit']}
print(json.dumps(dict(time=time.strftime('%H:%M:%S'),completed=len(completed),active=active,exit=exits,cells=completed[-3:] if '--compact' in sys.argv else completed),indent=2))

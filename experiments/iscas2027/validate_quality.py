#!/usr/bin/env python3
"""Stop performance collection when the paired task diagnostic needs review."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent/'results'
p=json.loads((R/'quality/protocol.json').read_text())
assert p['integration_revision']=='prefill-phase-v1'
f,c=[json.loads((R/f'quality/{m}/scores.json').read_text()) for m in ['full','cache']]
assert f['count']==c['count']==128
a={z['id']:z for z in f['predictions']};b={z['id']:z for z in c['predictions']}
assert a.keys()==b.keys()
agree=sum(a[k]['prediction']==b[k]['prediction'] for k in a)
assert f['correct']-c['correct']<=0.05*128,'Large task-quality difference requires investigation before serving claims'
d={'status':'passed','qualification':'a diagnostic gate, not a statistical equivalence test',
   'full_correct':f['correct'],'cache_correct':c['correct'],'agreement':agree,'count':128}
(R/'quality/validation.json').write_text(json.dumps(d,indent=2)+'\n')
print(d)

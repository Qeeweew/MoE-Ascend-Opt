"""Deterministic ranking equivalence against a complete-sort specification."""
import ast,json,time
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
tree=ast.parse((BASE/'revision_policy.py').read_text())
functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('select_exchanges','_extreme_ids')]
space={'np':np};exec(compile(ast.Module(body=functions,type_ignores=[]),'<policy>','exec'),space)
select=space['select_exchanges']
def reference(flat,owners,cooldown,limit):
    ids=np.arange(len(flat));resident=np.zeros(len(flat),dtype=bool);resident[list(owners)]=True
    eligible=np.ones(len(flat),dtype=bool);eligible[list(cooldown)]=False
    hot=ids[~resident & eligible];cold=ids[resident & eligible]
    hot=hot[np.lexsort((hot,-flat[hot]))][:limit];cold=cold[np.lexsort((cold,flat[cold]))][:limit]
    pairs=[]
    for new,old in zip(hot,cold):
        if flat[new]<=0 or flat[new]<=1.1*flat[old]:break
        pairs.append((int(new),int(old)))
    return pairs
rng=np.random.default_rng(20260922)
cases=0
for size in (2,32,256,62*256):
    for repeat in range(100):
        flat=rng.random(size) if repeat%2 else rng.integers(0,8,size).astype(float)
        owners=set(rng.choice(size,rng.integers(0,size+1),replace=False).tolist())
        cooldown={int(i):2 for i in rng.choice(size,min(size,12),replace=False)}
        mask=np.zeros(size,dtype=bool);mask[list(owners)]=True
        for limit in (1,8):
            expected=reference(flat,owners,cooldown,limit)
            assert select(flat,owners,cooldown,limit)==expected
            assert select(flat,mask,cooldown,limit)==expected
            cases+=2
(BASE/'results').mkdir(exist_ok=True)
(BASE/'results/selection_test.json').write_text(json.dumps({'passed':True,'comparisons':cases,
    'covers':['tied scores','empty/full residency','cooldown','set and maintained-mask paths','limits 1 and 8']},indent=2))
print('SELECTION_EQUIVALENCE_PASSED',cases)

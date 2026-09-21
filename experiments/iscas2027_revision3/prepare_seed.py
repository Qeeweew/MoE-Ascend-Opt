import hashlib,json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
run=BASE/'results/calibration_v1'
assert (run/'done.json').exists()
p=run/'cache.profile.json'
data=json.loads(p.read_text())
counts=np.array(data['counts'],dtype=np.int64)
rates=counts/np.maximum(counts.sum(1,keepdims=True),1)
flat=np.arange(rates.size)
order=np.lexsort((flat,-rates.reshape(-1)))[:4032]
owners=[[data['layers'][int(index)//counts.shape[1]],int(index)%counts.shape[1]] for index in order]
out={'owners':owners,'scores':rates.tolist(),'counts':counts.tolist(),
     'selection':'Global descending normalized decode route frequency; ascending instance ID ties',
     'source_profile_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
     'calibration_manifest_sha256':hashlib.sha256((run/'manifest.json').read_bytes()).hexdigest(),
     'routes':data['routes']}
(BASE/'calibrated_hot.json').write_text(json.dumps(out))
hist=np.bincount([l for l,e in owners],minlength=counts.shape[0])
print('CALIBRATED_SEED',len(owners),'routes',data['routes'],
      'slots/layer min median max',int(hist.min()),float(np.median(hist)),int(hist.max()),
      'calibration frequency mass',float(rates.reshape(-1)[order].sum()/len(data['layers'])),flush=True)

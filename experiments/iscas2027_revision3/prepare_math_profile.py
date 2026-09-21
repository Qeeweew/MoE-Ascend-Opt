import hashlib,json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
profile=BASE/'results/math_calibration_v1/cache.profile.json'
assert (profile.parent/'done.json').exists()
data=json.loads(profile.read_text());counts=np.array(data['counts'],dtype=np.int64)
rates=counts/np.maximum(counts.sum(1,keepdims=True),1)
ids=np.arange(rates.size);order=np.lexsort((ids,-rates.reshape(-1)))[:4032]
owners=[[data['layers'][int(i)//counts.shape[1]],int(i)%counts.shape[1]] for i in order]
new={'owners':owners,'scores':rates.tolist(),'counts':counts.tolist(),
     'selection':'Independent GSM8K training calibration, global descending normalized decode frequency, instance ID ties',
     'source_profile_sha256':hashlib.sha256(profile.read_bytes()).hexdigest(),'routes':data['routes']}
(BASE/'math_calibrated_hot.json').write_text(json.dumps(new))
old=json.loads((BASE/'calibrated_hot.json').read_text());code=np.array(old['scores'])
code_ids=np.array([l*counts.shape[1]+e for l,e in old['owners']]);math_ids=set(order.tolist())
resident=np.zeros(rates.size,dtype=bool);resident[code_ids]=True
cold=code_ids[np.lexsort((code_ids,rates.reshape(-1)[code_ids]))]
absent=ids[~resident];hot=absent[np.lexsort((absent,-rates.reshape(-1)[absent]))]
cross=float(rates.reshape(-1)[code_ids].sum()/len(counts))
out={'source':'Independent calibration profiles only; no formal test requests used',
     'code_seed_hit_mass_on_code_calibration':float(code.reshape(-1)[code_ids].sum()/len(counts)),
     'code_seed_hit_mass_on_math_calibration':cross,
     'math_seed_hit_mass_on_math_calibration':float(rates.reshape(-1)[order].sum()/len(counts)),
     'shared_hot_experts':int(sum(i in math_ids for i in code_ids)),
     'active_experts':4032,
     'perfect_math_frequency_exchange_upper_bounds':{n:cross+float(np.maximum(rates.reshape(-1)[hot[:n]]-rates.reshape(-1)[cold[:n]],0).sum()/len(counts)) for n in [64,128,256,512,1024]}}
(BASE/'results/calibration_shift.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

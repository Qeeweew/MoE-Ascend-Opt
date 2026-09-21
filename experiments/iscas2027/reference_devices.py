"""Select four idle physical NPUs once, then retain that set for paired runs."""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

SELECTION=Path('/home/xwj/workspace/MoE-Ascend-Opt/experiments/iscas2027/results/reference_devices.json')

def inventory():
    raw=subprocess.check_output(['npu-smi','info'],text=True)
    busy={int(m.group(1)) for m in re.finditer(r'^\|\s+([0-7])\s+0\s+\|\s+\d+\s+\|',raw,re.M)}
    healthy={int(m.group(1)) for m in re.finditer(r'^\|\s+([0-7])\s+910B3\s+\|\s+OK\b',raw,re.M)}
    return raw,healthy,busy

def select_or_reuse():
    if SELECTION.exists():
        d=json.loads(SELECTION.read_text())
        ids=d['physical_npu_devices']
        assert len(ids)==len(set(ids))==4 and all(type(i)==int and 0<=i<8 for i in ids)
        return ids
    deadline=time.monotonic()+600
    while True:
        raw,healthy,busy=inventory()
        idle=healthy-busy
        candidates=[[0,1,2,3],[4,5,6,7]]
        ids=next((c for c in candidates if set(c)<=idle),None)
        if ids is None and len(idle)>=4:ids=sorted(idle)[:4]
        if ids is not None:
            d={'physical_npu_devices':ids,'selected_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
               'selection_rule':'prefer idle contiguous group of four, else four lowest idle physical IDs; preserve for every paired run',
               'selector_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'inventory_at_selection':raw}
            SELECTION.write_text(json.dumps(d,indent=2)+'\n')
            print('FOUR_NPU_SET_SELECTED',ids,flush=True)
            return ids
        if time.monotonic()>deadline:raise RuntimeError('Four healthy idle NPUs are not available')
        time.sleep(10)

def wait_for_idle(devices):
    deadline=time.monotonic()+600
    while True:
        _,healthy,busy=inventory()
        if set(devices)<=healthy and not set(devices)&busy:return
        if time.monotonic()>deadline:
            raise RuntimeError(f'Fixed paired NPU set unavailable: devices={devices}, busy={sorted(set(devices)&busy)}')
        time.sleep(10)

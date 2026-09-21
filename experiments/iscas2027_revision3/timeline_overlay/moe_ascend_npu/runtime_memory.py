"""Opt-in end-of-cell allocator accounting, outside measured requests."""
import json
import os
from pathlib import Path
import torch

_PATH=os.environ.get('AKMOE_MEMORY_CONTROL_PATH')
_VERSION=None

def after_forward():
    global _VERSION
    if not _PATH:return
    path=Path(_PATH)
    try:version=path.stat().st_mtime_ns
    except FileNotFoundError:return
    if version==_VERSION:return
    command=json.loads(path.read_text())
    torch.npu.synchronize()
    fields={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:','VmLck:')):
            key,value,unit=line.split()
            fields[key.rstrip(':')+'_bytes']=int(value)*1024
    fields.update(npu_allocated_bytes=torch.npu.memory_allocated(),
                  npu_peak_allocated_bytes=torch.npu.max_memory_allocated(),
                  npu_reserved_bytes=torch.npu.memory_reserved(),
                  npu_peak_reserved_bytes=torch.npu.max_memory_reserved(),
                  peak_scope='Process lifetime including loading, capture and preceding cells')
    Path(command['output']).write_text(json.dumps(fields,indent=2))
    _VERSION=version

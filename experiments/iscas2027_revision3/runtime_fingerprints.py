"""Fingerprint the extension files mapped by the owned serving process tree."""
import hashlib
from pathlib import Path

def collect(root_pid):
    parents={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():continue
        try:
            for line in (entry/'status').read_text().splitlines():
                if line.startswith('PPid:'):parents[int(entry.name)]=int(line.split()[1]);break
        except (OSError,ProcessLookupError):pass
    children={root_pid}
    while True:
        expanded=children|{pid for pid,parent in parents.items() if parent in children}
        if expanded==children:break
        children=expanded
    paths=set()
    for pid in children:
        try:lines=Path(f'/proc/{pid}/maps').read_text().splitlines()
        except OSError:continue
        for line in lines:
            path=line.split()[-1]
            if path.startswith('/') and (path.endswith('.so')) and ('nanovllm_ext' in path or 'libmoe_ascend_npu_kernels' in path):
                paths.add(path)
    argv=Path(f'/proc/{root_pid}/cmdline').read_bytes().decode().split('\0')
    marker='--moe-offload-start-layer'
    all_cpu=marker in argv and argv[argv.index(marker)+1]=='0'
    assert any('nanovllm_ext' in path for path in paths),paths
    assert len(paths)==(1 if all_cpu else 2),paths
    return [{'path':path,'bytes':Path(path).stat().st_size,
             'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()} for path in sorted(paths)]

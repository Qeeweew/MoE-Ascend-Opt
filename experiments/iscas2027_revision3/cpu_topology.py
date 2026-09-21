"""Verify the fixed four-NUMA CPU expert configuration from live Linux tasks."""
import collections
import hashlib
import os
from pathlib import Path

NODES = [0, 1, 2, 3]
WORKERS_PER_NODE = 20

def expand_list(text):
    out = set()
    for part in text.strip().split(','):
        if not part:
            continue
        ends = [int(x) for x in part.split('-')]
        out.update(range(ends[0], ends[-1] + 1))
    return out

def snapshot(root_pid=None):
    root_pid = root_pid or os.getpid()
    parents = {}
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in p.read_text().splitlines() if ':' in line)
            parents[int(p.parent.name)] = int(fields['PPid'])
        except (OSError, ValueError, KeyError):
            continue
    pids = {root_pid}
    while True:
        more = {pid for pid, parent in parents.items() if parent in pids}
        if more <= pids:
            break
        pids |= more
    nodes = {n: expand_list(Path(f'/sys/devices/system/node/node{n}/cpulist').read_text()) for n in NODES}
    sockets = {n: sorted({int(Path(f'/sys/devices/system/cpu/cpu{c}/topology/physical_package_id').read_text()) for c in cpus}) for n, cpus in nodes.items()}
    tasks = []
    for pid in sorted(pids):
        for p in Path(f'/proc/{pid}/task').glob('*/status'):
            try:
                fields = dict(line.split(':', 1) for line in p.read_text().splitlines() if ':' in line)
                cpus = expand_list(fields['Cpus_allowed_list'])
                local = [n for n, allowed in nodes.items() if cpus and cpus <= allowed]
                if local:
                    tasks.append({'pid': pid, 'tid': int(p.parent.name), 'node': local[0], 'cpus': sorted(cpus)})
            except (OSError, ValueError, KeyError):
                continue
    counts = collections.Counter(t['node'] for t in tasks)
    assert all(counts[n] >= WORKERS_PER_NODE for n in NODES), f'Four NUMA worker pools were not observed: {dict(counts)}'
    return {'expected_nodes': NODES, 'workers_per_node': WORKERS_PER_NODE,
            'bound_thread_counts': dict(counts), 'node_sockets': sockets,
            'tasks': tasks, 'root_pid': root_pid,
            'verification_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

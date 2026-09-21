#!/usr/bin/env python3
"""Audit graph/residency evidence in existing logs; performs no inference."""
import hashlib,json,re
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def summarize():
    path=P/'experiments/results/serving/trial0_cache/server.log'
    text=path.read_text();lines=text.splitlines()
    updates=[];decode=[];captures=[]
    for n,line in enumerate(lines,1):
        m=re.search(r'\[ExpertCache\] step=(\d+) active=(\d+) window_hit=([\d.]+)% swaps=(\d+)',line)
        if m:updates.append(dict(line=n,step=int(m[1]),active=int(m[2]),cumulative_exchanges=int(m[4])))
        if 'Decode batch,' in line:
            m=re.search(r'npu graph: (True|False)',line)
            assert m,('missing graph flag',n)
            decode.append(dict(line=n,graph=m[1]=='True'))
        if 'Capture npu graph begin.' in line:captures.append(n)
    assert updates and decode and captures
    assert all(row['graph'] for row in decode)
    assert max(captures)<updates[0]['line']
    assert all(b['step']-a['step']==16 and b['cumulative_exchanges']-a['cumulative_exchanges']==8 for a,b in zip(updates,updates[1:]))
    assert all(row['active']==4032 for row in updates)
    shape_line=next(line for line in lines if 'Capture cuda graph bs [' in line)
    shapes=json.loads(re.search(r'bs (\[[\d, ]+\])',shape_line)[1])
    result={'source':str(path.relative_to(P)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scope':'Complete existing expert-pool serving process, including calibration and both measured concurrency settings.','replacement_windows':len(updates),'cumulative_exchanges':updates[-1]['cumulative_exchanges'],'first_update':updates[0],'last_update':updates[-1],'periodic_decode_records':len(decode),'periodic_decode_records_graph_true':sum(r['graph'] for r in decode),'capture_phase_begin_lines':captures,'capture_batch_shapes':shapes,'capture_events_after_first_update':0,'interpretation':'Logged execution evidence, not an exhaustive per-replay trace, a recapture-cost measurement, or a numerical equivalence test for every replacement.'}
    (P/'experiments/results/cache_policy_review/graph_residency_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    macro=(f"The complete expert-pool serving log, including calibration, records {len(updates)} replacement windows and {updates[-1]['cumulative_exchanges']:,} expert exchanges. "
           f"All {len(decode)} periodic decode records report graph execution after initial capture for batches one, two, four, and eight; no subsequent capture event is logged. "
           "These records document dynamic replacement during graph-based serving.")
    return result,macro
if __name__=='__main__':print(json.dumps(summarize()[0],indent=2))

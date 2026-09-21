"""Inventory actual profiler records before defining layer/task attribution."""
import json,collections
from pathlib import Path
BASE=Path(__file__).resolve().parent
root=BASE/'results/timeline_final_v1';out=[]
for C in [1,4,8]:
    path=root/f'dynamic_c{C}'
    if not (path/'runtime_trace.json').exists():continue
    data=json.loads((path/'runtime_trace.json').read_text());events=data.get('traceEvents',[]) if isinstance(data,dict) else data
    durations=[e for e in events if e.get('ph')=='X']
    categories=collections.Counter(str(e.get('cat','')) for e in durations)
    names=collections.Counter(e.get('name','') for e in durations)
    examples={}
    for e in durations:
        key=(e.get('cat',''),e.get('name',''))
        if key not in examples:examples[key]=e
    result=dict(C=C,metadata=json.loads((path/'profile_metadata.json').read_text()),events=len(events),
                duration_events=len(durations),categories=dict(categories),names=dict(names),
                unique_examples=list(examples.values()))
    (path/'trace_inventory.json').write_text(json.dumps(result,indent=2))
    out.append(dict(C=C,events=len(events),categories=dict(categories),top_names=names.most_common(25)))
print(json.dumps(out,indent=2))

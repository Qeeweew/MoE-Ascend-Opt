import json,statistics
from pathlib import Path
BASE=Path(__file__).resolve().parent
rows=[]
for case in json.loads((BASE/'development_shift.json').read_text()):
    path=BASE/'results/development_shift_v1'/case['name']
    if not (path/'done.json').exists():continue
    total=json.loads((path/'result.json').read_text())
    events=[json.loads(line) for line in (path/'cache.jsonl').read_text().splitlines()]
    windows=[e for e in events if e['event']=='window']
    finish=next(e for e in events if e['event']=='finish')
    row={'case':case['name'],'C':case['concurrency'],'overall_tok_s':total['output_throughput'],
         'hit_rate':1-finish['misses']/finish['routes'],'swaps':finish['swaps'],
         'control_ms_per_replay':sum(e.get('control_ms',0) for e in windows)/finish['graph_replays'],
         'export_ms':sum(e.get('export_ms',0) for e in windows),
         'prepared_source_fraction':sum(e.get('prepared_source_hits',0) for e in windows)/max(1,finish['swaps']),
         'evicted_insertions':len(finish.get('evicted_insertions',[])),
         'zero_reuse_evictions':sum(e['route_reuses']==0 for e in finish.get('evicted_insertions',[]))}
    for phase in ('software','math'):
        data=json.loads((path/(phase+'.json')).read_text())
        row[phase+'_tok_s']=data['output_throughput'];row[phase+'_tpot_ms']=data['mean_tpot_ms']
    rows.append(row)
print(json.dumps(rows,indent=2))
(BASE/'results/development_summary.json').write_text(json.dumps(rows,indent=2))

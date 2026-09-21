"""Audit all prespecified cells and calculate trial-level paired uncertainty."""
import argparse,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path(__file__).resolve().parent)
p.add_argument('--partial',action='store_true',help='Audit only completed suites; never generate formal aggregate results')
a=p.parse_args();BASE=a.base
manifest=json.loads((BASE/'formal_protocol/manifest.json').read_text())
work=json.loads((BASE/'workload.json').read_text())
seen={};cells=[];initial_maps=set();captures=[]
for job in manifest['jobs']:
    suitepath=BASE/'results'/job['name']
    if a.partial and not (suitepath/'done.json').exists():continue
    assert (suitepath/'done.json').exists(),f'Incomplete suite {suitepath}'
    suite=json.loads((suitepath/'manifest.json').read_text())
    for name,digest in suite['source_sha256'].items():
        assert digest==manifest['source_sha256'][name],f'Unfrozen source: {name}'
    assert not any(k in suite['environment'] for k in ['AKMOE_REPLAY_DIAGNOSTICS'])
    assert suite['cpu_numa_nodes']==[0,1,2,3] and suite['workers_per_node']==20
    binaries=json.loads((suitepath/'runtime_binaries.json').read_text())
    expected={manifest['source_sha256'][n] for n in ['../../Int8-gemm/nanovllm_ext.cpython-311-aarch64-linux-gnu.so','overlay/moe_ascend_npu/lib/libmoe_ascend_npu_kernels.so']}
    assert {r['sha256'] for r in binaries}==expected
    audit=[json.loads(s) for s in (suitepath/'capture_audit.jsonl').read_text().splitlines()]
    assert sum(r['event']=='capture' for r in audit)==1
    captures.append(dict(suite=job['name'],captures=1))
    for spec in suite['cases']:
        path=suitepath/spec['name'];trial=spec['trial'];C=spec['concurrency'];mode=spec['policy']
        assert (path/'done.json').exists()
        total=json.loads((path/'result.json').read_text())
        assert total['completed']==24 and total['output_tokens']==10240 and total['concurrency']==C
        topo=json.loads((path/'cpu_topology.json').read_text())
        assert topo['expected_nodes']==[0,1,2,3] and topo['workers_per_node']==20
        assert all(topo['bound_thread_counts'].get(str(i),0)>=20 for i in range(4))
        row=dict(trial=trial,concurrency=C,mode=mode,throughput=total['output_throughput'],
                 duration_s=total['duration_s'],allocator_memory=json.loads((path/'memory.json').read_text()),
                 result_path=str(path.relative_to(BASE)))
        phases={}
        for phase,key,count,length in [('software','software_test',8,256),('math','test',16,512)]:
            data=json.loads((path/(phase+'.json')).read_text());phases[phase]=data
            details=data['request_details'];assert data['completed']==count and data['output_tokens']==count*length
            assert [r['source_id'] for r in details]==[r['source_id'] for r in work[key][trial][:count]]
            assert all(r['output_tokens']==length for r in details)
            row[phase+'_throughput']=data['output_throughput'];row[phase+'_tpot_ms']=data['mean_tpot_ms']
            row[phase+'_ttft_ms']=data['mean_ttft_ms']
            if phase=='math':row['math_tail_tpot_ms']=float(np.mean([r['tpot_ms'] for r in details[8:]]))
        if mode in ['static','dynamic']:
            records=[json.loads(s) for s in (path/'cache.jsonl').read_text().splitlines()]
            initial=records[0];assert initial['event']=='reset'
            assert initial['maintenance_tokens']==32 and initial['tau']==2048
            initial_maps.add(initial['initial_mapping_sha256'])
            ends=[r for r in records if r['event']=='finish'];assert len(ends)==1;end=ends[0]
            assert end['addresses_unchanged'] and end['eager_decode_steps']==0 and end['graph_replays']>0
            windows=[r for r in records if r['event']=='window']
            assert end['routes']==10240*62*8,('Incomplete or contaminated routing counters',path,end['routes'])
            assert sum(r['swaps'] for r in windows)==end['swaps']
            assert mode!='static' or end['swaps']==0
            # The final untimed flush gathers the last measured route counters
            # but is not maintenance performed during the serving interval.
            timed_windows=[r for r in windows if r['step']<=end['graph_replays']]
            assert len(windows)-len(timed_windows)==1
            row.update(hit_rate=1-end['misses']/end['routes'],swaps=end['swaps'],graph_replays=end['graph_replays'],
                       routes=end['routes'],memory=end['memory'],
                       control_ms_per_replay=sum(r['control_ms'] for r in timed_windows)/end['graph_replays'],
                       export_ms_per_replay=sum(r.get('export_ms',0) for r in timed_windows)/end['graph_replays'],
                       selection_ms_per_replay=sum(r.get('selection_ms',0) for r in timed_windows)/end['graph_replays'],
                       weight_copy_bytes=sum(r.get('weight_copy_bytes',0) for r in windows),
                       prepared_source_fraction=sum(r.get('prepared_source_hits',0) for r in windows)/max(1,end['swaps']),
                       evicted_insertions=len(end.get('evicted_insertions',[])),
                       zero_reuse_evictions=sum(r['route_reuses']==0 for r in end.get('evicted_insertions',[])))
            row['control_timer_scope']='Host controller timers before measured replays; excludes logging and the untimed final counter flush; not total update latency.'
            previous=0;phase_windows={phase:[] for phase in phases}
            for window in windows:
                now=window['monotonic_ns']
                for phase,data in phases.items():
                    if data['start_monotonic_ns']<=previous and now<=data['end_monotonic_ns']:
                        phase_windows[phase].append(window)
                previous=now
            for phase,part in phase_windows.items():
                routes=sum(sum(r['layer_routes']) for r in part);misses=sum(sum(r['layer_misses']) for r in part)
                row[phase+'_hit_rate']=1-misses/routes if routes else None
            row['phase_counter_scope']='Only update windows fully contained in the client phase; first crossing and post-finish flush windows excluded.'
        key=(trial,C,mode);assert key not in seen;seen[key]=row;cells.append(row)
if a.partial:
    report=dict(status='partial_audit_only',audited_cells=len(cells),expected_cells=27,unique_initial_mappings=len(initial_maps),scope='Completed suites only; no formal aggregates or confidence intervals generated')
    (BASE/'results/partial_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));raise SystemExit
assert len(cells)==27 and len(initial_maps)==1
metrics=['throughput','software_throughput','math_throughput','software_tpot_ms','math_tpot_ms','math_tail_tpot_ms',
         'software_ttft_ms','math_ttft_ms','hit_rate','software_hit_rate','math_hit_rate',
         'control_ms_per_replay','export_ms_per_replay','selection_ms_per_replay','swaps']
aggregate=[]
for C in [1,4,8]:
    for mode in ['layer','static','dynamic']:
        rows=[seen[t,C,mode] for t in range(3)];summary=dict(concurrency=C,mode=mode)
        for metric in metrics:
            if metric in rows[0]:
                values=[r[metric] for r in rows]
                summary[metric]=dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),trials=values)
        aggregate.append(summary)
contrasts=[]
for C in [1,4,8]:
    for baseline in ['layer','static']:
        for metric in ['throughput','math_throughput']:
            diffs=np.log([seen[t,C,'dynamic'][metric]/seen[t,C,baseline][metric] for t in range(3)])
            mean=float(diffs.mean());margin=4.302652729911275*float(diffs.std(ddof=1))/math.sqrt(3)
            contrasts.append(dict(concurrency=C,baseline=baseline,comparison='dynamic',metric=metric,
                  geometric_mean_gain_pct=100*math.expm1(mean),
                  ci95_gain_pct=[100*math.expm1(mean-margin),100*math.expm1(mean+margin)],
                  paired_gains_pct=[100*math.expm1(float(d)) for d in diffs]))
out=dict(status='complete',cells=cells,aggregate=aggregate,paired_contrasts=contrasts,captures=captures,
         identical_initial_mapping_sha256=next(iter(initial_maps)),statistics=manifest['statistics'])
(BASE/'results/formal_summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(dict(status='complete',cells=len(cells),paired_contrasts=contrasts),indent=2))

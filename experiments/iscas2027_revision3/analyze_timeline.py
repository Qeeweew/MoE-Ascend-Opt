"""Validate actual CANN task sequences and summarize expert-branch intervals.

Ordinary timing events captured inside NPUGraph were unusable on this runtime.
This analysis uses only exported profiler task timestamps, never those events.
"""
import argparse,collections,hashlib,json,statistics
from decimal import Decimal
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
BASE=Path(__file__).resolve().parent;root=BASE/'results/timeline_final_v1'
if not a.partial:assert (root/'done.json').exists()
D=lambda x:Decimal(str(x))
def start(e):return D(e['ts'])
def end(e):return start(e)+D(e['dur'])
KERNEL='fused_moe_small_bs_w4a16_bf16_3_mix_aiv'
summary=[];representatives=[];all_rows=[];audits=[]
for C in [1,4,8]:
    path=root/f'dynamic_c{C}'
    if a.partial and not (path/'profile_metadata.json').exists():continue
    meta=json.loads((path/'profile_metadata.json').read_text())
    assert meta['done'] and len(meta['steps'])==8
    assert all(s['valid_tokens']==C for s in meta['steps'])
    assert all(y['step']==x['step']+1 for x,y in zip(meta['steps'],meta['steps'][1:]))
    raw=json.loads((path/'runtime_trace.json').read_text())
    events=raw['traceEvents'] if isinstance(raw,dict) else raw
    durations=[e for e in events if e.get('ph')=='X']
    launches=sorted([e for e in durations if e['name']=='MODEL_EXECUTE'],key=start)
    scopes=sorted([e for e in durations if e['name'].startswith('AKMoE_profile_decode_')],key=start)
    kernels=sorted([e for e in durations if e['name']==KERNEL],key=start)
    assert len(launches)==len(scopes)==8 and len(kernels)==8*62
    graph_identities={(e['pid'],e['tid'],e['args']['Model Id']) for e in kernels}
    assert len(graph_identities)==1
    identity=next(iter(graph_identities))
    tasks=sorted([e for e in durations if 'Task Type' in e.get('args',{})
                  and (e['pid'],e['tid'],e['args']['Model Id'])==identity],key=start)
    layer_task_ids=None;case_rows=[]
    for replay,(launch,scope,step) in enumerate(zip(launches,scopes,meta['steps'])):
        assert scope['name']==f'AKMoE_profile_decode_{replay}_B{C}'
        assert start(scope)<=start(launch)<=end(scope)
        stop=start(launches[replay+1]) if replay+1<len(launches) else Decimal('Infinity')
        segment=[e for e in tasks if start(launch)<=start(e)<stop]
        positions=[i for i,e in enumerate(segment) if e['name']==KERNEL]
        assert len(positions)==62
        ids=[segment[i]['args']['Task Id'] for i in positions]
        if layer_task_ids is None:layer_task_ids=ids
        assert ids==layer_task_ids and len(set(ids))==62
        for layer,i in enumerate(positions):
            before=segment[i-7:i];kernel=segment[i];after=segment[i+1:i+6]
            assert [e['name'] for e in before]==['MEMCPY_ASYNC']*4+['HOSTFUNC_CALLBACK','EVENT_WAIT','EVENT_RESET'],(C,replay,layer,'before',[e['name'] for e in before])
            assert [e['name'] for e in after]==['HOSTFUNC_CALLBACK','EVENT_WAIT','EVENT_RESET','MEMCPY_ASYNC','aclnnAdd_AddAiCore_Add'],(C,replay,layer,'after',[e['name'] for e in after])
            ordered=before+[kernel]+after
            assert all(start(y)>=end(x)-D('.05') for x,y in zip(ordered,ordered[1:])),(C,replay,layer,'nonserial task timestamps')
            zero=start(before[0])
            offsets=[0.0,float((start(kernel)-zero)/1000),float((end(kernel)-zero)/1000),
                     float((end(after[3])-zero)/1000),float((end(after[4])-zero)/1000)]
            assert all(y>x for x,y in zip(offsets,offsets[1:]))
            row=dict(concurrency=C,layer=layer,replay_index=replay,step=step['step'],
                     offsets_ms=offsets,kernel_task_id=kernel['args']['Task Id'],
                     graph_model_id=identity[2],graph_stream_id=identity[1],start_timestamp_us=str(zero),
                     submission_wait_ms=float(D(before[5]['dur'])/1000),
                     completion_wait_ms=float(D(after[1]['dur'])/1000),
                     source_tasks=[{k:e[k] for k in ['name','ts','dur','args']} for e in ordered])
            case_rows.append(row)
    for layer in range(62):
        rows=[r for r in case_rows if r['layer']==layer];assert len(rows)==8
        total=statistics.median(r['offsets_ms'][4] for r in rows)
        summary.append(dict(concurrency=C,layer=layer,samples=8,
                            median_submit_ms=statistics.median(r['offsets_ms'][1] for r in rows),
                            median_npu_mlp_ms=statistics.median(r['offsets_ms'][2]-r['offsets_ms'][1] for r in rows),
                            median_join_h2d_ms=statistics.median(r['offsets_ms'][3]-r['offsets_ms'][2] for r in rows),
                            median_total_ms=total))
        if layer==31:
            representatives.append(min(rows,key=lambda r:(abs(r['offsets_ms'][4]-total),r['step'])))
    counters=[json.loads(line) for line in (path/'cache.jsonl').read_text().splitlines()]
    steps={s['step'] for s in meta['steps']}
    updates=[r for r in counters if r['event']=='window' and r['step'] in steps]
    assert sum(r['swaps'] for r in updates)>0
    audits.append(dict(concurrency=C,actual_model_launches=8,actual_fused_mlp_tasks=len(kernels),
                       callbacks=sum(e['name']=='HOSTFUNC_CALLBACK' for e in tasks),
                       layer_count=62,profiled_steps=sorted(steps),
                       profiled_exchanges=sum(r['swaps'] for r in updates),
                       profiled_weight_copy_bytes=sum(r.get('weight_copy_bytes',0) for r in updates),
                       host_control_ms=sum(r['control_ms'] for r in updates),
                       trace_sha256=hashlib.sha256((path/'runtime_trace.json').read_bytes()).hexdigest()))
    assert audits[-1]['callbacks']==8*62*2
    all_rows.extend(case_rows)
if not a.partial:
    assert len(summary)==186 and len(all_rows)==1488 and len(representatives)==3
    assert sum(json.loads(line)['event']=='capture' for line in (root/'capture_audit.jsonl').read_text().splitlines())==1
output=dict(status='partial' if a.partial else 'complete',
            scope='Separate instrumented real-model graph service. Eight consecutive decode forwards after 32 math-phase forwards; no instrumented throughput is used as a serving result.',
            measurement='Actual CANN device/runtime task timestamps in microseconds, parsed as Decimal before subtraction. D2H+submit includes launch callback and its completion wait; join+H2D includes residual CPU completion waiting and output transfer, not pure CPU-worker computation. Routing lookup and attention are outside these expert-branch intervals.',
            layer_attribution='Eight actual MODEL_EXECUTE launch records are enclosed by the eight labeled forwards. Each execution contains exactly 62 ordered fused-MLP tasks with an identical distinct task-ID sequence. Layer indices follow the fixed MiniMax 0..61 forward order; they are validated ordinal attributions, not profiler-native layer labels.',
            representative_rule='Layer 31; observed replay closest to its median total expert-branch interval per concurrency, ties resolved by earlier step.',
            aggregate=summary,representatives=representatives,audits=audits)
name='timeline_partial' if a.partial else 'timeline_summary'
(BASE/'results'/f'{name}.json').write_text(json.dumps(output,indent=2))
(BASE/'results'/f'{name}_samples.json').write_text(json.dumps(all_rows,indent=2))
print(json.dumps(dict(status=output['status'],audits=audits,middle_layer=[r for r in summary if r['layer']==31]),indent=2))

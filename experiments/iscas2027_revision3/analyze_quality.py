"""Describe the current-controller quality check without claiming accuracy gains."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent
root=BASE/'results/quality_final_v1'
assert (root/'done.json').exists()
formal=json.loads((BASE/'formal_protocol/manifest.json').read_text())
suite=json.loads((root/'manifest.json').read_text())
assert suite['cpu_numa_nodes']==[0,1,2,3] and suite['workers_per_node']==20
for name,digest in suite['source_sha256'].items():
    if name.startswith('overlay/'):
        assert formal['source_sha256'][name]==digest
expected_binaries={formal['source_sha256'][n] for n in ['../../Int8-gemm/nanovllm_ext.cpython-311-aarch64-linux-gnu.so','overlay/moe_ascend_npu/lib/libmoe_ascend_npu_kernels.so']}
assert {r['sha256'] for r in json.loads((root/'runtime_binaries.json').read_text())}==expected_binaries
assert sum(json.loads(line)['event']=='capture' for line in (root/'capture_audit.jsonl').read_text().splitlines())==1
work=json.loads((BASE/'quality_workload.json').read_text())
expected=[r['source_id'] for r in work['quality']]
result={}
for mode in ['static','dynamic']:
    path=root/mode
    topo=json.loads((path/'cpu_topology.json').read_text())
    assert topo['expected_nodes']==[0,1,2,3] and topo['workers_per_node']==20
    assert all(topo['bound_thread_counts'].get(str(i),0)>=20 for i in range(4))
    data=json.loads((path/'result.json').read_text());details=data['request_details']
    assert data['completed']==32 and data['scored']==32
    assert [r['source_id'] for r in details]==expected
    events=[json.loads(s) for s in (path/'cache.jsonl').read_text().splitlines()]
    finish=next(r for r in events if r['event']=='finish')
    assert finish['addresses_unchanged'] and finish['eager_decode_steps']==0
    assert finish['swaps']>0 if mode=='dynamic' else finish['swaps']==0
    result[mode]=dict(correct=data['correct'],truncated=data['truncated'],
                      correct_and_not_truncated=sum(r['correct'] and not r['truncated'] for r in details),
                      explicit_answer_delimiters=sum('####' in r['output_text'] for r in details),
                      output_tokens=data['output_tokens'],swaps=finish['swaps'],
                      graph_replays=finish['graph_replays'],predictions=[r['prediction'] for r in details],
                      missing_answers=sum(r['prediction'] is None for r in details),
                      complete_answers=[dict(source_id=r['source_id'],prediction=r['prediction'],gold=r['gold'],
                                             correct=r['correct'],truncated=r['truncated']) for r in details])
result['prediction_agreement']=sum(a==b and a is not None for a,b in zip(result['static']['predictions'],result['dynamic']['predictions']))
result['questions']=32
result['protocol']='Greedy natural-EOS generation, maximum 2048 new tokens; fixed numeric extraction; independent GSM8K test questions excluding all serving test IDs. Limited quality check, not evidence of accuracy improvement.'
(BASE/'results/quality_summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk not in ['predictions','complete_answers']} if isinstance(v,dict) else v for k,v in result.items()},indent=2))

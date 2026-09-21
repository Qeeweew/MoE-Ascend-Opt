"""Freeze the shift evaluation after development, before any held-out measurement."""
import argparse,hashlib,json,time,tarfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--tokens',type=int,required=True)
a=p.parse_args()
assert (BASE/'results/development.exit').read_text().strip()=='0'
assert not list((BASE/'results').glob('formal_trial*'))
work=json.loads((BASE/'workload.json').read_text())
ids=[r['source_id'] for kind in ['test','software_test'] for rows in work[kind] for r in rows]
assert len(ids)==96 and len(set(ids))==96
out=BASE/'formal_protocol';out.mkdir(exist_ok=False)
jobs=[]
for trial in range(3):
    cs=[1,4,8];cs=cs[trial:]+cs[:trial]
    for mode in (['layer','pool'] if trial%2==0 else ['pool','layer']):
        cases=[]
        for index,C in enumerate(cs):
            policies=['static','dynamic'] if (trial+index)%2==0 else ['dynamic','static']
            if mode!='pool':policies=[mode]
            for policy in policies:
                cases.append(dict(name=f'{policy}_c{C}',split='test',trial=trial,concurrency=C,
                                  requests_a=8,requests_b=16,output_a=256,output_b=512,
                                  policy=policy,interval=16,tau=2048,maintenance_tokens=a.tokens))
        path=out/f'trial{trial}_{mode}.json';path.write_text(json.dumps(cases,indent=2))
        jobs.append(dict(name=f'formal_trial{trial}_{mode}',mode=mode,cases=str(path)))
code=list((BASE/'overlay').rglob('*.py'))+[BASE/name for name in
     ['run_shift_suite.py','run_formal.py','cpu_topology.py','runtime_fingerprints.py',
      'workload.json','calibrated_hot.json','freeze_protocol.py','results/development_summary.json']]
code+=list(out.glob('trial*.json'))
external=['../iscas2027/run_serving.py','../../Int8-gemm/nanovllm_ext.cpython-311-aarch64-linux-gnu.so',
          'overlay/moe_ascend_npu/lib/libmoe_ascend_npu_kernels.so']
hashes={str(path.relative_to(BASE)):hashlib.sha256(path.read_bytes()).hexdigest() for path in code}
hashes.update({name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in external})
manifest=dict(frozen_at=time.time(),trials=3,concurrencies=[1,4,8],jobs=jobs,source_sha256=hashes,
 policy=dict(maintenance_tokens=a.tokens,interval_fallback=16,tau=2048,max_swaps=8,hysteresis=.1,
             cooldown_windows=2,active_slots=4032,spare_slots=64,host_ready_experts=8192),
 phases=[dict(domain='software',requests=8,output_tokens=256),dict(domain='math',requests=16,output_tokens=512)],
 primary_metrics=['whole-workload throughput','post-shift math throughput','post-shift math mean TPOT'],
 secondary_metrics=['last 8 math-request mean TPOT (predeclared adaptation check)','cache hit rate','maintenance cost'],
 statistics='Three independent paired trials; mean and sample SD; Student-t 95% interval (df=2) on paired log throughput ratios; requests are not independent replicates.',
 reset='Fresh service per trial and mode; restore weights, table, scores, cooldown, counters before each case; retain live history only across the two phases within a case.',
 selection='Parameters selected on the reserved development split only. Retain every completed held-out cell regardless of outcome.',
 scope='Controlled code-to-math workload shift with fixed output lengths and EOS ignored; not an agent task-success or natural-length workload claim.',
 control='Static pool is an updates-disabled ablation with the same initial experts, telemetry cadence, kernels, memory and graph execution. Full raw results remain in the archive.',
 cpu_numa_nodes=[0,1,2,3],workers_per_node=20)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(out/'runtime_source.tar.gz','w:gz') as archive:
    for path in code:archive.add(path,arcname=str(path.relative_to(BASE)))
print('FROZEN',len(jobs),'suites; 27 cells;',a.tokens,'tokens per update',flush=True)

"""Verify transported frozen sources, completion and independent splits."""
import argparse,hashlib,json,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--experiment',type=Path,default=Path(__file__).parent/'experiments')
a=p.parse_args();b=a.experiment.resolve()
m=json.loads((b/'formal_protocol/manifest.json').read_text());verified=[]
for name,h in m['source_sha256'].items():
    path=b/name if not name.startswith('../') else b/'runtime_dependencies'/Path(name).name
    actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==h,(name,actual,h)
    verified.append(dict(file=name,sha256=actual))
w=json.loads((b/'workload.json').read_text())
rows=w['calibration']+w['development']+w['warmup']+w['software_development']+sum(w['test'],[])+sum(w['software_test'],[])
ids=[r['source_id'] for r in rows];assert len(ids)==len(set(ids))==168
q=json.loads((b/'quality_workload.json').read_text());qid=[r['source_id'] for r in q['quality']]
assert len(qid)==len(set(qid))==32 and not set(qid)&set(ids)
seed=json.loads((b/'calibrated_hot.json').read_text());owners=[tuple(r) for r in seed['owners']]
assert len(owners)==len(set(owners))==4032
for flag in ['formal.exit','validation.exit']:assert (b/'results'/flag).read_text().strip()=='0'
s=json.loads((b/'results/formal_summary.json').read_text());assert s['status']=='complete' and len(s['cells'])==27
quality=json.loads((b/'results/quality_summary.json').read_text());assert quality['questions']==32
timeline=json.loads((b/'results/timeline_summary.json').read_text())
assert timeline['status']=='complete' and len(timeline['aggregate'])==186
assert len(timeline['representatives'])==3 and len(timeline['audits'])==3
for row in timeline['audits']:
    trace=b/'results/timeline_final_v1'/f'dynamic_c{row["concurrency"]}'/'runtime_trace.json'
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==row['trace_sha256']
    assert row['actual_model_launches']==8 and row['actual_fused_mlp_tasks']==496 and row['callbacks']==992
tails=json.loads((b/'results/tail_diagnostics.json').read_text())
assert tails['status']=='complete' and len(tails['cells'])==54 and len(tails['aggregate'])==18
identity=json.loads((b/'runtime_identity/identity.json').read_text())
archive=b/'runtime_identity/installed_sglang_python.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==identity['source_archive_sha256']
with tarfile.open(archive) as tar:
    for name,h in identity['sglang_files'].items():
        assert hashlib.sha256(tar.extractfile('sglang/'+name).read()).hexdigest()==h
report=dict(status='complete',frozen_files_verified=verified,formal_cells=27,workload_instances=168,
            quality_instances=32,active_experts=4032,policy=m['policy'],runtime_binary_changes=False,
            posthoc_tail_phase_cells=54,postrun_sglang_source_files=len(identity['sglang_files']),
            input_scope='24 of 48 reserved software test issues are used; all 48 math test questions are used; no replacement based on measured performance.')
(b/'results/artifact_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='frozen_files_verified'},indent=2))

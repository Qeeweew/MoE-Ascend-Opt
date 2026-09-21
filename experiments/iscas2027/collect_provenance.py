#!/usr/bin/env python3
"""Capture loaded source/binary identities and verify actual truncated inputs."""
import hashlib, importlib.metadata, json, os, platform, subprocess
from pathlib import Path
import torch, torch_npu, nanovllm_ext, sglang, moe_ascend_npu
from run_serving import ROOT, MODEL, prepare, write

out=ROOT/'experiments/iscas2027/results/provenance';out.mkdir(exist_ok=True)
write(out/'model_config.json',json.loads((Path(MODEL)/'config.json').read_text()))
warm,trials=prepare(out)
def fingerprint(row):return hashlib.sha256(json.dumps(row['input_ids']).encode()).hexdigest()
w={fingerprint(r) for r in warm};tests=[{fingerprint(r) for r in rows} for rows in trials]
assert len(w)==16 and len(set.union(*tests))==96
assert not w&set.union(*tests)
write(out/'input_audit.json',{'warmup_actual_input_hashes':sorted(w),
      'test_actual_input_hashes':[sorted(s) for s in tests],'disjoint':True})
sgroot=Path(sglang.__file__).parent
files=[Path(nanovllm_ext.__file__),Path(MODEL)/'config.json']
files += [p for p in (ROOT/'moe_ascend_npu').rglob('*.so')]
files += [p for p in (ROOT/'moe_ascend_npu/moe_ascend_npu').rglob('*.py')]
active_package=Path(moe_ascend_npu.__file__).parent
assert 'integration_overlay' in str(active_package),'Expected phase-correct integration'
files += [p for p in active_package.rglob('*') if p.is_file() and p.suffix in ['.py','.so']]
files += [Path(MODEL)/name for name in ['tokenizer.json','tokenizer_config.json','model.safetensors.index.json'] if (Path(MODEL)/name).exists()]
files += [sgroot/p for p in ['srt/server_args.py','srt/model_executor/model_runner.py',
          'srt/model_executor/cuda_graph_runner.py','srt/model_executor/npu_graph_runner.py',
          'srt/models/minimax_m2.py','srt/managers/scheduler.py'] if (sgroot/p).exists()]
def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
records={str(p):{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in files}
sg_git=subprocess.run(['git','-C',str(sgroot),'rev-parse','HEAD'],text=True,capture_output=True,timeout=10)
write(out/'environment.json',{'integration_revision':'prefill-phase-v1','active_python_package':str(active_package),
      'python':platform.python_version(),'torch':torch.__version__,
      'torch_npu':torch_npu.__version__,'sglang_package_version':importlib.metadata.version('sglang'),
      'sglang_git_commit':sg_git.stdout.strip() if sg_git.returncode==0 else None,
      'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      'platform':platform.platform(),'files':records})
write(out/'package_versions.json',dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions() if d.metadata.get('Name'))))
for name,cmd in [('lscpu',['lscpu']),('npu_smi',['npu-smi','info']),('numactl',['numactl','--hardware'])]:
    (out/(name+'.txt')).write_text(subprocess.check_output(cmd,text=True))
(out/'git_status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
for name in ['version.info','aarch64-linux/ascend_toolkit_install.info']:
    info=Path('/usr/local/Ascend/ascend-toolkit/latest')/name
    if info.exists():(out/('cann_'+info.name)).write_text(info.read_text())
weights={}
for p in sorted(Path(MODEL).glob('*.safetensors')):
    weights[p.name]={'bytes':p.stat().st_size,'sha256':sha256(p)}
    print('HASHED',p.name,flush=True)
write(out/'checkpoint_weights.json',weights)
print('PROVENANCE_COMPLETE',len(files),flush=True)

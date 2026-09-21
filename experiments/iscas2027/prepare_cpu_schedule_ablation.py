#!/usr/bin/env python3
"""Build an isolated CPU scheduling control; never install or replace runtime .so."""
import difflib, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiments/iscas2027'
SRC=BASE/'cpu_schedule_build/src'
OUT=BASE/'results/cpu_schedule'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'build_manifest.json').exists():
        d=json.loads((OUT/'build_manifest.json').read_text())
        assert sha(d['isolated_binary'])==d['isolated_binary_sha256']
        print('CPU_ABLATION_BUILD_REUSED',flush=True);return
    SRC.mkdir(parents=True,exist_ok=True)
    originals={}
    for p in (ROOT/'Int8-gemm').iterdir():
        if p.suffix in ['.cpp','.h'] or p.name=='setup.py':
            shutil.copy2(p,SRC/p.name);originals[p.name]=sha(p)
    p=SRC/'q8_gemm.cpp';before=p.read_text();after=before
    anchor='    const int64_t intermediate_shard = intermediate_size / tp_size;'
    assert after.count(anchor)==1
    after=after.replace(anchor,anchor+'\n\n    // Experiment-only control: both schedules retain the same integer kernels.\n    const char* schedule = std::getenv("ISCAS_CPU_SCHEDULE");\n    const bool specialized = !(schedule && std::strcmp(schedule, "generic") == 0);')
    anchor='    const bool decode_routes_eligible =\n        num_tokens == 1 &&'
    assert after.count(anchor)==1
    after=after.replace(anchor,'    const bool decode_routes_eligible =\n        specialized && num_tokens == 1 &&')
    anchor='} else if (!global_tasks.empty() && global_tasks.size() <= (size_t)pool_num_threads) {'
    assert after.count(anchor)==1
    after=after.replace(anchor,'} else if (specialized && !global_tasks.empty() && global_tasks.size() <= (size_t)pool_num_threads) {')
    p.write_text(after)
    (OUT/'scheduling_control.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='original/q8_gemm.cpp',tofile='control/q8_gemm.cpp')))
    env=os.environ.copy();env['MAX_JOBS']='2'
    with (OUT/'build.log').open('w') as log:
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=next(SRC.glob('nanovllm_ext*.so'))
    archive=OUT/'source';archive.mkdir(exist_ok=True)
    for name in originals:shutil.copy2(SRC/name,archive/name)
    shutil.copy2(binary,OUT/binary.name)
    d={'purpose':'isolated same-source comparison of decode scheduling and generic per-expert task scheduling',
       'installed_runtime_unchanged':True,'original_source_sha256':originals,
       'controlled_source_sha256':{name:sha(SRC/name) for name in originals},
       'isolated_binary':str(binary),'isolated_binary_sha256':sha(binary),
       'installed_binary_sha256':sha(next((ROOT/'Int8-gemm').glob('nanovllm_ext*.so'))),
       'prepare_script_sha256':sha(__file__),'compiler':subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
       'command':[sys.executable,'setup.py','build_ext','--inplace'],'max_jobs':2}
    (OUT/'build_manifest.json').write_text(json.dumps(d,indent=2)+'\n')
    print('CPU_ABLATION_BUILD_COMPLETE',flush=True)

if __name__=='__main__':main()

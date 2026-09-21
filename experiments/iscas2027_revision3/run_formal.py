import hashlib,json,subprocess,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
manifest=json.loads((BASE/'formal_protocol/manifest.json').read_text())
def verify():
    for name,expected in manifest['source_sha256'].items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected, f'Source changed after freeze: {name}'
try:
    for job in manifest['jobs']:
        verify();out=BASE/'results'/job['name']
        if (out/'done.json').exists():continue
        if out.exists():raise RuntimeError(f'Incomplete job requires explicit diagnosis: {out}')
        cmd=['python','run_shift_suite.py','--mode',job['mode'],'--cases',job['cases'],
             '--name',job['name'],'--host-ready-experts',str(manifest['policy']['host_ready_experts'])]
        print('FORMAL_START',job['name'],time.strftime('%H:%M:%S'),flush=True)
        subprocess.run(cmd,cwd=BASE,check=True)
    verify();(BASE/'results/formal.exit').write_text('0\n')
    print('FORMAL_COMPLETE',time.strftime('%H:%M:%S'),flush=True)
except Exception:
    (BASE/'results/formal.exit').write_text('1\n');raise

"""Identify and select the isolated, phase-correct Python integration."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
REVISION='prefill-phase-v1'
def configure(env):
    overlay=BASE/'integration_overlay'
    manifest=BASE/'results/phase_integration/manifest.json'
    d=json.loads(manifest.read_text())
    for name in ['patches/execution_context.py','patches/expert_cache_method.py','patches/cache_graph.py']:
        assert hashlib.sha256((overlay/'moe_ascend_npu'/name).read_bytes()).hexdigest()==d['files'][name]
    env['PYTHONPATH']=str(overlay)+':'+env.get('PYTHONPATH','')
    return {'integration_revision':REVISION,
        'integration_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'integration_overlay':str(overlay),'integration_environment_helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

"""Archive installed Python runtime identity after runs, without model weights."""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile
import time

base = Path(__file__).resolve().parent
out = base / 'runtime_identity'
out.mkdir(exist_ok=True)
package = Path(importlib.util.find_spec('sglang').origin).parent
files = sorted(package.rglob('*.py'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
with tarfile.open(out / 'installed_sglang_python.tar.gz', 'w:gz') as tar:
    for path in files:
        tar.add(path, arcname='sglang/' + str(path.relative_to(package)))
git = subprocess.run(['git', '-C', str(package), 'rev-parse', 'HEAD'], capture_output=True, text=True)
model = Path('/mnt/models/MiniMax-M2.5-AWQ-4bit')
for name in ['config.json', 'generation_config.json', 'tokenizer_config.json']:
    (out / name).write_bytes((model / name).read_bytes())
record = dict(collected_at=time.time(),
              scope='Post-run snapshot; no Git commit available if the installed source is not a Git checkout. This was not part of the pre-run frozen manifest. No model-weight revision or full-weight checksum is inferred from the directory name.',
              package_versions={k: importlib.metadata.version(k) for k in ['sglang', 'torch', 'torch-npu']},
              sglang_path=str(package), sglang_commit=git.stdout.strip() if git.returncode == 0 else None,
              sglang_files={str(p.relative_to(package)): sha(p) for p in files},
              checkpoint_path=str(model), checkpoint_revision=None,
              checkpoint_metadata={p.name: sha(p) for p in out.glob('*.json') if p.name != 'identity.json'},
              source_archive_sha256=sha(out / 'installed_sglang_python.tar.gz'))
(out / 'identity.json').write_text(json.dumps(record, indent=2))
print(json.dumps(dict(source_files=len(files), source_archive_bytes=(out / 'installed_sglang_python.tar.gz').stat().st_size, versions=record['package_versions'], commit=record['sglang_commit'])))

#!/usr/bin/env python3
"""Fetch the experiment archive through SSH without exposing model data.

Run after the remote pipeline finishes. Failed attempts are preserved under
diagnostics; the verified four-NUMA MiniMax and secondary expert-shape ablations are used.
"""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = '/home/xwj/workspace/MoE-Ascend-Opt/experiments/iscas2027'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='910b')
    p.add_argument('--container', default='moe-ascend')
    a = p.parse_args()
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
           '-o', 'ControlMaster=auto', '-o', 'ControlPersist=600',
           '-o', 'ControlPath=/tmp/codex-iscas-910b-%C', a.host]
    cmd = ['docker', 'exec', a.container, 'tar', '-czf', '-', '-C', ROOT, 'results']
    with tempfile.TemporaryDirectory(prefix='iscas-results-') as temp:
        temp = Path(temp)
        archive = temp / 'results.tar.gz'
        with archive.open('wb') as f:
            subprocess.run(ssh + [shlex.join(cmd)], stdout=f, check=True)
        with tarfile.open(archive) as tf:
            tf.extractall(temp, filter='data')
        incoming = temp / 'results'
        diagnostics = incoming / 'diagnostics'
        diagnostics.mkdir(exist_ok=True)
        for stem in ['ablation_qwen3','ablation_qwen3_v2','ablation_minimax']:
            for suffix in ['json', 'log', 'exit']:
                failed = incoming / (stem + '.' + suffix)
                if failed.exists():
                    shutil.move(failed, diagnostics / (stem + '_superseded.' + suffix))
        for model in ['qwen3','minimax']:
            revised=incoming/f'ablation_{model}_v3.json'
            assert revised.exists(), 'Expected buffer-lifetime-corrected measurements'
            d=json.loads(revised.read_text())
            assert d['protocol_revision'].startswith('v3-')
            assert d['cpu_tp']=='4', 'Expected the fixed four-NUMA protocol'
            assert (incoming/f'ablation_{model}_v3.exit').read_text().strip()=='0'
            shutil.copy2(revised, incoming/f'ablation_{model}.json')
        shutil.copytree(incoming, HERE / 'results', dirs_exist_ok=True)
    print(json.dumps({'destination': str(HERE / 'results'),
                      'microbenchmark_input': 'ablation_{qwen3,minimax}_v3.json',
                      'failed_attempts_retained': True}, indent=2))

if __name__ == '__main__':
    main()

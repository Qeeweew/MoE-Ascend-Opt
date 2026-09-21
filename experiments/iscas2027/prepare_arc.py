#!/usr/bin/env python3
"""Download the public ARC-Challenge test split and fix a seeded subset."""
import hashlib, io, json, random
from pathlib import Path
import pyarrow.parquet as pq
import requests
url='https://hf-mirror.com/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet'
r=requests.get(url,timeout=90);r.raise_for_status()
rows=pq.read_table(io.BytesIO(r.content)).to_pylist()
random.Random(20260919).shuffle(rows)
payload={'source':'allenai/ai2_arc, ARC-Challenge test', 'download_url':url,
         'parquet_sha256':hashlib.sha256(r.content).hexdigest(),
         'total_test_questions':len(rows),'seed':20260919,'data':rows[:128]}
Path(__file__).with_name('arc_challenge_128.json').write_text(json.dumps(payload,indent=2))
print('ARC_READY',len(rows),len(payload['data']),flush=True)

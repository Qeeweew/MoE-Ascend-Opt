"""Prospective code-to-math split; calibration/development never use test IDs."""
import hashlib,json,random
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from tokenizers import Tokenizer

BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'iscas2027_revision2'
(BASE/'results').mkdir(exist_ok=True)
SEED=20260922
MODEL='/mnt/models/MiniMax-M2.5-AWQ-4bit'
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
raw=Tokenizer.from_file(MODEL+'/tokenizer.json')
tok._tokenizer.pre_tokenizer=raw.pre_tokenizer
tok._tokenizer.decoder=raw.decoder

def row(key,text,**extra):
    ids=tok.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    return dict(source_id=key,sha256=hashlib.sha256(text.encode()).hexdigest(),input_ids=ids,**extra)

old=json.loads((OLD/'workload.json').read_text())
previous=old['calibration']+old['development']+old['warmup']+sum(old['test'],[])
excluded={r['source_id'] for r in previous}
code=[]
records=pq.read_table(OLD/'swe_verified.parquet').to_pylist()
random.Random(SEED).shuffle(records)
for record in records:
    if record['instance_id'] in excluded:continue
    text=('You are investigating a software issue. Analyze the likely cause and propose '
          'a concrete fix, including relevant code and tests.\n\nRepository: '
          +record['repo']+'\n\nIssue:\n'+record['problem_statement'])
    r=row(record['instance_id'],text,repo=record['repo'],domain='software')
    if 64<=len(r['input_ids'])<=1024:code.append(r)
assert len(code)>=48

math={}
for split in ['train','test']:
    source=[json.loads(line) for line in (BASE/'sources'/f'gsm8k_{split}.jsonl').read_text().splitlines()]
    indexed=list(enumerate(source));random.Random(SEED+(split=='test')).shuffle(indexed)
    rows=[]
    for index,record in indexed:
        text=('Solve the following mathematical reasoning problem. Explain the reasoning '
              'step by step and give the final numerical answer.\n\n'+record['question'])
        r=row(f'gsm8k/{split}/{index}',text,domain='math',answer=record['answer'])
        if 32<=len(r['input_ids'])<=1024:rows.append(r)
    math[split]=rows

work=dict(seed=SEED,description='Software issue to mathematical reasoning workload switch; inference only, not an agent success evaluation.',
          calibration=math['train'][:32],development=math['train'][32:48],
          warmup=old['warmup'],test=[math['test'][i*16:(i+1)*16] for i in range(3)],
          software_test=[code[i*16:(i+1)*16] for i in range(3)],
          software_development=old['development'],
          software_calibration_reference_sha256=hashlib.sha256((OLD/'calibrated_hot.json').read_bytes()).hexdigest(),
          math_sources=json.loads((BASE/'sources/manifest.json').read_text()),
          software_source_sha256=hashlib.sha256((OLD/'swe_verified.parquet').read_bytes()).hexdigest(),
          truncation=False,tokenizer='Original serialized pre-tokenizer and decoder restored to match SGLang')
newrows=work['calibration']+work['development']+sum(work['test'],[])+sum(work['software_test'],[])
assert len({r['source_id'] for r in newrows})==len(newrows)
assert not set(r['source_id'] for r in sum(work['software_test'],[]))&excluded
(BASE/'workload.json').write_text(json.dumps(work,ensure_ascii=False))
manifest={k:v for k,v in work.items() if k not in ['calibration','development','warmup','test','software_test','software_development']}
for split in ['calibration','development','warmup','test','software_test','software_development']:
    groups=work[split] if split in ('test','software_test') else [work[split]]
    manifest[split]=[[{k:v for k,v in r.items() if k not in ('input_ids','answer')}|{'input_tokens':len(r['input_ids'])} for r in g] for g in groups]
(BASE/'results/workload_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print('WORKLOAD_FROZEN',len(newrows),'new unique instances; 32 calibration,16 development,48 math test,48 new software test',flush=True)

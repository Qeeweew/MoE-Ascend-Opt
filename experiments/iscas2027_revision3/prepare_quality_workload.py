"""Prepare an independent natural-EOS check for the final controller."""
import hashlib,json,random
from pathlib import Path
from transformers import AutoTokenizer
from tokenizers import Tokenizer
BASE=Path(__file__).resolve().parent
MODEL='/mnt/models/MiniMax-M2.5-AWQ-4bit'
work=json.loads((BASE/'workload.json').read_text())
excluded={r['source_id'] for group in work['test'] for r in group}
tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True)
raw=Tokenizer.from_file(MODEL+'/tokenizer.json')
tok._tokenizer.pre_tokenizer=raw.pre_tokenizer;tok._tokenizer.decoder=raw.decoder
records=list(enumerate(json.loads(line) for line in (BASE/'sources/gsm8k_test.jsonl').read_text().splitlines()))
random.Random(20260923).shuffle(records)
rows=[]
for index,record in records:
    key=f'gsm8k/test/{index}'
    if key in excluded:continue
    text=('Solve the following mathematical reasoning problem. Explain your reasoning, '
          'then end your response with #### followed by the final numerical answer.\n\n'+record['question'])
    ids=tok.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True)
    if hasattr(ids,'keys'):ids=ids['input_ids']
    if not 32<=len(ids)<=1024:continue
    rows.append({'source_id':key,'sha256':hashlib.sha256(text.encode()).hexdigest(),
                 'input_ids':ids,'answer':record['answer']})
    if len(rows)==32:break
assert len(rows)==32
payload={'seed':20260923,'quality':rows,'warmup':work['warmup'],
         'source_sha256':hashlib.sha256((BASE/'sources/gsm8k_test.jsonl').read_bytes()).hexdigest(),
         'purpose':'Independent greedy natural-EOS arithmetic check; no inference task-success claim for software agents.',
         'excluded_formal_test_ids':sorted(excluded),'max_new_tokens':2048,'ignore_eos':False}
(BASE/'quality_workload.json').write_text(json.dumps(payload,ensure_ascii=False))
(BASE/'results/quality_workload_manifest.json').write_text(json.dumps({k:v for k,v in payload.items() if k not in ('quality','warmup')}|
    {'source_ids':[r['source_id'] for r in rows],'input_token_lengths':[len(r['input_ids']) for r in rows]},indent=2))
print('QUALITY_WORKLOAD_FROZEN',len(rows),flush=True)

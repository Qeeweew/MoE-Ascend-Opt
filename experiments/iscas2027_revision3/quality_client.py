"""Natural-EOS generation and deterministic numerical-answer extraction."""
import asyncio,hashlib,re,time
from decimal import Decimal,InvalidOperation
import aiohttp

def normalize(number):
    try:
        value=Decimal(number.replace(',','').strip())
        return '0' if not value else str(value.normalize())
    except (InvalidOperation,ValueError):return None

def extract_answer(text):
    number=r'([-+]?\d[\d,]*(?:\.\d+)?)'
    for pattern in [r'####\s*\$?\s*'+number,r'\\boxed\{\s*\$?\s*'+number+r'\s*\}',
                    r'(?:final answer|answer is)\s*[:=]?\s*\$?\s*'+number]:
        found=re.findall(pattern,text,re.I)
        if found:return normalize(found[-1])
    # Fixed fallback: last numeric expression on the last nonempty line.
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    found=re.findall(number,lines[-1]) if lines else []
    return normalize(found[-1]) if found else None

async def batch_request(base,rows,concurrency,outlen):
    sem=asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        async def one(index,row):
            async with sem:
                start=time.perf_counter()
                body={'input_ids':row['input_ids'],'stream':False,
                      'sampling_params':{'temperature':0,'max_new_tokens':outlen,'ignore_eos':False}}
                async with session.post(base+'/generate',json=body) as response:
                    if response.status!=200:raise RuntimeError((response.status,(await response.text())[:500]))
                    answer=await response.json()
                text=answer['text'];meta=answer['meta_info'];count=meta['completion_tokens']
                assert 0<count<=outlen
                finish=meta.get('finish_reason',{})
                prediction=extract_answer(text)
                gold=extract_answer(row['answer']) if 'answer' in row else None
                return {'index':index,'source_id':row['source_id'],'source_sha256':row['sha256'],
                        'input_tokens':len(row['input_ids']),'output_tokens':count,
                        'e2e_ms':(time.perf_counter()-start)*1000,'finish_reason':finish,
                        'truncated':finish.get('type')=='length','prediction':prediction,'gold':gold,
                        'correct':prediction==gold if gold is not None else None,
                        'output_sha256':hashlib.sha256(text.encode()).hexdigest(),'output_text':text}
        start=time.perf_counter();details=await asyncio.gather(*(one(i,r) for i,r in enumerate(rows)))
        elapsed=time.perf_counter()-start
    scored=[r for r in details if r['gold'] is not None]
    return {'purpose':'Quality validation, not a throughput experiment','concurrency':concurrency,
            'completed':len(details),'duration_s':elapsed,'output_tokens':sum(r['output_tokens'] for r in details),
            'correct':sum(r['correct'] for r in scored),'scored':len(scored),
            'truncated':sum(r['truncated'] for r in details),'request_details':details}

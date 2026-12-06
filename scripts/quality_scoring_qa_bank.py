#!/usr/bin/env python3
"""Generate and freeze the official Omni QA bank once for both scoring endpoints."""
import concurrent.futures,hashlib,json,os,sys,threading,time
from pathlib import Path
from types import SimpleNamespace
from quality_scoring import read,write,sha,Ledger
import quality_native_pilot as p
c=read(sys.argv[1]);root=Path(c['run']);bank=root/'qa-bank';p.RUN=root/'qa-generation';p.SOURCES=Path(c['sources']);source=p.SOURCES/'omni/dataset_construction/QA_generation.py'
local=threading.local()
def post(url,json=None,**kwargs):
 response=local.ledger.call('/v1/chat/completions',json)
 return SimpleNamespace(json=lambda:response,raise_for_status=lambda:None)
namespace={'json':json,'time':time,'requests':SimpleNamespace(post=post),'tqdm':__import__('tqdm').tqdm,'API_KEY':'local-native','API_URL':'local','MODEL_ID':'qwen38'}
native=p.functions(source,namespace,names=['call_llm_api'],assignments=['QA_GENERATION_PROMPT_TEMPLATE_V4','MAX_RETRIES','RETRY_DELAY'])
jobs=[]
for task in read(root/'manifest.json')['tasks']:
 if task['group']=='baseline' and task['dataset']=='omni':
  session=read(root/'tasks'/task['task']/'manifest.json')['sessions'][0]
  for t,row in enumerate(session['raw'],1):jobs.append((session['session_id'],t,row['modification_text']))
assert len(jobs)==73

def one(job):
 sid,t,instruction=job;key=hashlib.sha256((sid+':'+str(t)).encode()).hexdigest();path=bank/(key+'.json')
 if path.exists():return sha(path)
 local.ledger=Ledger(bank/key,c['endpoint']);qa=native.call_llm_api(instruction,key)
 if not isinstance(qa,list) or not 1<=len(qa)<=3 or not all('question' in x and 'correct_answer' in x for x in qa):raise RuntimeError('Invalid QA retained for '+sid+':'+str(t))
 write(path,{'instruction':instruction,'qa_pairs':qa,'source_sha256':sha(source),'ledger':str(bank/key)})
 return sha(path)
concurrency=read(root/'benchmark.json')['selected_concurrency']
with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:list(pool.map(one,jobs))
files={x.name:sha(x) for x in bank.glob('*.json') if x.name!='identity.json'}
write(bank/'identity.json',{'status':'frozen','rounds':73,'source_sha256':sha(source),'files':files,'generated_without_model_outputs':True,'time':time.time()})
print('Frozen shared QA bank: 73 instructions',flush=True)

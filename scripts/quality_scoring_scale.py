#!/usr/bin/env python3
"""Drain owned session workers naturally, then raise concurrency without model reload."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from quality_scoring import read,write,sha
config=Path(sys.argv[1]);c=read(config);root=Path(c['run']);base=Path(__file__).resolve().parents[1];revision=base/'runtime/quality_scoring_20261031_r2/scripts';revision.mkdir(parents=True,exist_ok=False)
files=['quality_scoring.py','quality_scoring_metric_worker.py','quality_scoring_metrics.py','quality_scoring_summary.py','quality_scoring_qa_bank.py','quality_native_pilot.py','quality_native_metrics.py','quality_native_mice_service.py']
for name in files:shutil.copyfile(base/'scripts'/name,revision/name)
# Exact controller command matching only; the model and native child workers keep running.
old=[]
for line in subprocess.check_output(['ps','-eo','pid,args'],text=True).splitlines():
 fields=line.strip().split(None,1)
 if len(fields)==2 and 'quality_scoring.py run --config '+str(config) in fields[1] and '--kind vlm' in fields[1]:old.append(int(fields[0]))
admission=read(c['admissions']);write(root/'concurrency-transition-r2.json',{'state':'draining','old_controllers':old,'previous_admissions':admission,'runtime':str(revision.parent),'files':{name:sha(revision/name) for name in files},'time':time.time()})
write(c['admissions'],{'version':admission['version']+1,'tasks':[],'concurrency':24})
while any(Path('/proc') .joinpath(str(pid)).exists() for pid in old):time.sleep(5)
# Recompute the admitted tasks after completed input migration; no completed results are replayed as new requests.
import hashlib
manifest=read(root/'manifest.json');tasks=[t['task'] for t in manifest['tasks'] if t['group']=='baseline' or t['group']=='alpha10' and int(hashlib.sha256(t['session'].encode()).hexdigest(),16)%2==0]
write(c['admissions'],{'version':admission['version']+2,'tasks':tasks,'concurrency':24})
write(root/'concurrency-transition-r2.json',{'state':'running_r2','runtime':str(revision.parent),'previous_concurrency':12,'concurrency':24,'admitted_tasks':len(tasks),'time':time.time()})
args=[sys.executable,'-B','-u',str(revision/'quality_scoring.py'),'run','--config',str(config),'--kind','vlm','--concurrency','24','--resume']
with (root/'formal-vlm-r2.log').open('a') as log:result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
write(root/'formal-vlm-r2-exit.json',{'exit_code':result.returncode,'time':time.time()})

#!/usr/bin/env python3
"""Resume native metrics on a frozen local-caption adapter after concurrency handover."""
import os,signal,subprocess,sys,time,shutil
from pathlib import Path
from quality_scoring import read,write,sha
config=Path(sys.argv[1]);c=read(config);root=Path(c['run']);base=Path(__file__).resolve().parents[1]
c['magicbrush_metadata']=str(root/'magicbrush-local-descriptions.json');write(config,c)
assert sha(c['magicbrush_metadata'])=='311466b3c94306f238efd83097217bc9f041c04f6bb23881a57c3f559ad62012'
# Stop only this queue's metric processes; no VLM request can originate from them.
old=[]
for line in subprocess.check_output(['ps','-eo','pid,args'],text=True).splitlines():
 fields=line.strip().split(None,1)
 if len(fields)!=2:continue
 command=fields[1]
 if command.startswith('/') and ('quality_scoring_metric_worker.py '+str(config) in command or 'quality_scoring.py run --config '+str(config) in command and '--kind metrics' in command):
  pid=int(fields[0]);os.kill(pid,signal.SIGTERM);old.append(pid)
write(root/'metrics-local-caption-transition.json',{'old_metric_pids':old,'caption_sha256':sha(c['magicbrush_metadata']),'vlm_untouched':True,'time':time.time()})
import hashlib
manifest=read(root/'manifest.json')
admission={'version':1,'tasks':[t['task'] for t in manifest['tasks'] if t['group']=='baseline' or t['group']=='alpha10' and int(hashlib.sha256(t['session'].encode()).hexdigest(),16)%2==0]}
write(root/'metric-admissions.json',admission)
c['admissions']=str(root/'metric-admissions.json');config=root/'config-metrics-r3.json';write(config,c)
revision=base/'runtime/quality_scoring_metrics_20261031_r3/scripts';revision.mkdir(parents=True,exist_ok=False)
for name in ['quality_scoring.py','quality_scoring_metric_worker.py','quality_scoring_metrics.py','quality_scoring_summary.py','quality_native_pilot.py']:
 shutil.copyfile(base/'scripts'/name,revision/name)
with (root/'formal-metrics-r3.log').open('a') as log:
 result=subprocess.run([sys.executable,'-B','-u',str(revision/'quality_scoring.py'),'run','--config',str(config),'--kind','metrics','--concurrency','1','--resume'],stdout=log,stderr=subprocess.STDOUT)
write(root/'formal-metrics-r3-exit.json',{'exit_code':result.returncode,'time':time.time()})

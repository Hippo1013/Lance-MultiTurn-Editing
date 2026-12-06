#!/usr/bin/env python3
"""Use disjoint session sets to fill 24 slots while old 12-slot sessions finish."""
import hashlib,os,signal,subprocess,sys,time
from pathlib import Path
from quality_scoring import read,write
config=Path(sys.argv[1]);c=read(config);root=Path(c['run']);base=Path(__file__).resolve().parents[1]
transition=read(root/'concurrency-transition-r2.json');old=transition['old_controllers'];active=set(read(root/'admission-state-vlm.json')['active'])
for line in subprocess.check_output(['ps','-eo','pid,args'],text=True).splitlines():
 fields=line.strip().split(None,1)
 if len(fields)==2 and fields[1].startswith('/') and 'quality_scoring_scale.py '+str(config) in fields[1]:os.kill(int(fields[0]),signal.SIGTERM)
all_tasks=[t['task'] for t in read(root/'manifest.json')['tasks'] if t['group']=='baseline' or t['group']=='alpha10' and int(hashlib.sha256(t['session'].encode()).hexdigest(),16)%2==0]
newconfig=root/'config-vlm-r2.json';newadmission=root/'admissions-vlm-r2.json';c['admissions']=str(newadmission);write(newconfig,c)
write(newadmission,{'version':1,'concurrency':12,'tasks':[t for t in all_tasks if t not in active]})
write(root/'active-config.json',{'vlm':str(newconfig),'metrics':str(root/'config-metrics-r3.json')})
entry=base/'runtime/quality_scoring_20261031_r2/scripts/quality_scoring.py'
with (root/'formal-vlm-r2.log').open('a') as log:
 child=subprocess.Popen([sys.executable,'-B','-u',str(entry),'run','--config',str(newconfig),'--kind','vlm','--concurrency','24','--resume'],stdout=log,stderr=subprocess.STDOUT)
 write(root/'concurrency-transition-r2.json',{'state':'overlapping_disjoint_sessions','old_controllers':old,'old_active':sorted(active),'new_controller':child.pid,'new_concurrency':12,'total_target':24,'time':time.time()})
 while any(Path('/proc',str(pid)).exists() for pid in old):time.sleep(5)
 write(newadmission,{'version':2,'concurrency':24,'tasks':all_tasks})
 write(root/'concurrency-transition-r2.json',{'state':'running_r2','concurrency':24,'admitted_tasks':len(all_tasks),'old_requests_finished_naturally':True,'time':time.time()})
 result=child.wait()
 write(root/'formal-vlm-r2-exit.json',{'exit_code':result,'time':time.time()})

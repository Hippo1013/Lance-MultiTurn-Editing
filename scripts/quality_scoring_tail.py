#!/usr/bin/env python3
"""Increase CPU-heavy MICE parallelism without interrupting existing calls."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from quality_scoring import read,write,sha
p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--mice',type=int,required=True);a=p.parse_args();c=read(a.config);root=Path(c['run']);base=Path(__file__).resolve().parents[1]
old_ad=read(c['admissions']);mice=[t for t in old_ad['tasks'] if '/mice/' in t]
new=[t for t in mice if not (root/'tasks'/t/'vlm-started.json').exists() and not (root/'tasks'/t/'metrics-started.json').exists()]
active=[t for t in mice if (root/'tasks'/t/'vlm-started.json').exists() and not (root/'tasks'/t/'vlm-completion.json').exists()]
if not new:raise SystemExit('No unstarted MICE tasks')
# Withdraw future cases from the old dispatcher before starting their new owner.
old_ad['tasks']=[t for t in old_ad['tasks'] if t not in new];old_ad['version']+=1;write(c['admissions'],old_ad)
time.sleep(6)
if any((root/'tasks'/t/'vlm-started.json').exists() for t in new):raise RuntimeError('A withdrawn task started; do not duplicate')
rt=base/'runtime/quality_scoring_mice_tail_20261031_r4/scripts';rt.mkdir(parents=True,exist_ok=False)
for name in ['quality_scoring.py','quality_scoring_summary.py','quality_native_pilot.py','quality_scoring_metrics.py']:
 shutil.copyfile(base/'scripts'/name,rt/name)
new_ad=root/'mice-tail-admissions.json';new_config=root/'config-mice-tail-r4.json';c['admissions']=str(new_ad);write(new_config,c)
write(new_ad,{'version':1,'tasks':new,'concurrency':24,'mice_concurrency':max(1,a.mice-len(active))})
event={'old_active':active,'new_tasks':new,'target_parallelism':a.mice,'runtime':str(rt.parent),'source_hashes':{x.name:sha(x) for x in rt.glob('*.py')},'time':time.time()};write(root/'mice-tail-transition.json',event)
with (root/'mice-tail-r4.log').open('a') as log:
 child=subprocess.Popen([sys.executable,'-B','-u',str(rt/'quality_scoring.py'),'run','--config',str(new_config),'--kind','vlm','--concurrency','24','--resume'],stdout=log,stderr=subprocess.STDOUT)
 while child.poll() is None:
  remaining=sum(not (root/'tasks'/t/'vlm-completion.json').exists() for t in active)
  ad=read(new_ad);ad['mice_concurrency']=max(1,a.mice-remaining);ad['version']+=1;write(new_ad,ad);time.sleep(5)
 event.update(exit_code=child.returncode,finished=time.time());write(root/'mice-tail-transition.json',event)

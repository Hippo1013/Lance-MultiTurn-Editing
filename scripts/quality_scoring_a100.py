#!/usr/bin/env python3
"""A100 configuration and deployment entry for the shared native scoring runner."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import subprocess, sys, time, urllib.request

ROOT=Path('/home/chs')
REPO=ROOT/'Lance-MultiTurn-Editing'
RUN=ROOT/'outputs/quality_scoring_20261031_v1'
MODEL_RUN=ROOT/'outputs/quality_scoring_model_20261031_v1'
PYTHON=ROOT/'envs/quality-native-metrics/bin/python'


def configuration():
 return {'run':str(RUN),'data':str(ROOT/'dataset/优质评测样本'),
  'sources':str(ROOT/'tools/native-evaluator-sources'),'endpoint':'http://127.0.0.1:38481',
  'groups':{'baseline':[str(ROOT/'outputs/quality_baseline_20261029_v1')],
   'alpha5':[str(ROOT/'outputs/imported_a800_alpha5_20261031_v1')],
   'alpha10':[str(ROOT/'outputs/quality_focus_full_a10_20261030_v1'),str(ROOT/'outputs/imported_a800_alpha10_tail_20261031_v1')]},
  'auxiliary_models':str(ROOT/'outputs/quality_native_pilot_20261030_v1/auxiliary-models.json'),
  'metric_models':str(ROOT/'models/native-evaluation'),'metrics_python':str(PYTHON),
  'worker_python':str(PYTHON),'grounding_url':'http://127.0.0.1:38384',
  'benchmark_bank':str(ROOT/'outputs/quality_native_pilot_20261030_v1'),'admissions':str(RUN/'admissions.json')}


def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['configure','prepare','benchmark','status','aggregate','validate','run']);p.add_argument('--kind',choices=['vlm','metrics'],default='vlm');p.add_argument('--concurrency',type=int);p.add_argument('--shard',type=int,default=1);p.add_argument('--shards',type=int,default=2);a=p.parse_args()
 RUN.mkdir(parents=True,exist_ok=True);config=RUN/'config.json';c=configuration()
 if a.command=='configure':
  if config.exists():
   existing=json.loads(config.read_text())
   for key in ['run','data','sources','endpoint','groups']:
    if existing[key]!=c[key]:raise RuntimeError('Existing A100 input or endpoint configuration differs')
   print(config);return
  config.write_text(json.dumps(c,ensure_ascii=False,indent=2));print(config);return
 if not config.exists():raise RuntimeError('Run configure first')
 entry=REPO/'scripts/quality_scoring.py'
 active=RUN/'active-config.json'
 if active.exists() and a.command in ['run','status','aggregate','validate']:
  active_data=json.loads(active.read_text());config=Path(active_data['config']);c=json.loads(config.read_text());entry=Path(active_data['runtime'])/'scripts/quality_scoring.py'
 if a.command=='run' and a.kind=='metrics' and (RUN/'config-metrics-r3.json').exists():
  config=RUN/'config-metrics-r3.json';c=json.loads(config.read_text());entry=Path(json.loads((RUN/'metrics-r3-transition.json').read_text())['runtime'])/'scripts/quality_scoring.py'
 args=[str(PYTHON),'-B','-u',str(entry),a.command,'--config',str(config)]
 if a.command=='benchmark':
  while True:
   try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(c['endpoint']+'/health',timeout=3):break
   except Exception:time.sleep(5)
 if a.command=='run':
  concurrency=a.concurrency
  if concurrency is None and a.kind=='metrics':concurrency=2
  if concurrency is None:
   benchmark=RUN/'benchmark.json'
   concurrency=json.loads(benchmark.read_text())['selected_concurrency'] if benchmark.exists() else json.loads(Path(c['admissions']).read_text()).get('concurrency',12)
  args+=['--kind',a.kind,'--concurrency',str(concurrency),'--shard',str(a.shard),'--shards',str(a.shards),'--resume']
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
 os.environ['LD_LIBRARY_PATH']='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:'+os.environ.get('LD_LIBRARY_PATH','')
 os.environ['PYTHONPATH']=str(ROOT/'tools/native-evaluator-sources/clip')+':'+os.environ.get('PYTHONPATH','')
 raise SystemExit(subprocess.call(args))
if __name__=='__main__':main()

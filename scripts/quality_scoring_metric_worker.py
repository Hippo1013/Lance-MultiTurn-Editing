#!/usr/bin/env python3
"""Persistent native metric worker; model weights reused across independent sessions."""
import functools,json,os,sys,traceback
from pathlib import Path
from quality_scoring import read,write,worker,status
config,task_file=sys.argv[1:3];c=read(config)
if os.environ.get('QUALITY_METRIC_DEVICE','cpu')=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
sys.modules['kernels']=None
import transformers.utils.import_utils as imports
imports._kernels_available=False
import torch,clip,transformers
# Cache checkpoint loads, leaving the official preprocessing and metric calls intact.
clip.load=functools.lru_cache(maxsize=2)(clip.load)
torch.hub.load=functools.lru_cache(maxsize=2)(torch.hub.load)
for cls in [transformers.CLIPModel,transformers.CLIPProcessor]:
 original=cls.from_pretrained
 cls.from_pretrained=functools.lru_cache(maxsize=3)(original)
for task in read(task_file):
 if c.get('admissions') and task['task'] not in set(read(c['admissions'])['tasks']):continue
 write(Path(c['run'])/'tasks'/task['task']/'metrics-started.json',{'time':__import__('time').time(),'task':task['task']})
 try:
  # Pilot adapter imports RUN by value; update it for this persistent process.
  import quality_scoring_metrics as metrics
  metrics.RUN=Path(c['run'])/'tasks'/task['task'];metrics.SOURCES=Path(c['sources']);metrics.MODEL_ROOT=Path(c['metric_models'])
  worker(Path(config),task['task'],'metrics')
  error=metrics.RUN/'error.json'
  if error.exists():error.unlink()
 except Exception as e:
  traceback.print_exc();write(Path(c['run'])/'tasks'/task['task']/'error.json',{'kind':'metrics','error':str(e)})
 write(Path(c['run'])/'persistent-metrics-status.json',status(c))

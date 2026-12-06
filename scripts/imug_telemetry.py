#!/usr/bin/env python3
"""Read-only NVML sampling, including memory outside PyTorch's allocator."""
import argparse,time
from pathlib import Path
import pynvml
from lance_mice.imug_data import read,write
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
pynvml.nvmlInit();handles={i:pynvml.nvmlDeviceGetHandleByIndex(i) for i in (0,1)};active={}
try:
 while not (a.root/'TELEMETRY_STOP').exists():
  for gpu,handle in handles.items():
   status_file=a.root/'workers'/f'gpu{gpu}'/'status.json'
   if not status_file.exists():continue
   s=read(status_file);output=s.get('output') if s.get('state')=='running' else None
   previous=active.get(gpu)
   if previous and previous['output']!=output:
    previous['ended_at']=time.time();write(a.root/'telemetry'/f"gpu{gpu}_{Path(previous['output']).name}.json",previous)
    write(Path(previous['output'])/'gpu_memory.json',previous)
    active.pop(gpu)
   if output:
    m=pynvml.nvmlDeviceGetMemoryInfo(handle);u=pynvml.nvmlDeviceGetUtilizationRates(handle)
    record=active.setdefault(gpu,dict(gpu=gpu,output=output,job_started_at=s['time'],sampling_started_at=time.time(),
        start_observed=time.time()-s['time']<.5,samples=0,max_used_bytes=0,min_free_bytes=m.total,total_bytes=m.total,sum_gpu_utilization=0))
    record['samples']+=1;record['max_used_bytes']=max(record['max_used_bytes'],m.used)
    record['min_free_bytes']=min(record['min_free_bytes'],m.free);record['sum_gpu_utilization']+=u.gpu
  time.sleep(.1)
finally:
 for gpu,r in active.items():
  r['ended_at']=time.time();write(a.root/'telemetry'/f"gpu{gpu}_{Path(r['output']).name}.partial.json",r)
 pynvml.nvmlShutdown()

#!/usr/bin/env python3
"""Minimal B36 qualification after the user's fixed-batch override."""
import argparse,time
from pathlib import Path
from lance_mice.imug_data import read,write,sha
from imug_compare import compare

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',required=True);a=p.parse_args()
done={}
while len(done)<2:
    for gpu,g in enumerate('AB'):
        if g in done:continue
        batch=a.root/f'batches/user_fixed_{g}_t2_B36'
        refs=[a.root/f'batches/user_fixed_{g}_t5_ref{k}_B1' for k in (0,1)] if a.host=='a800_1' else []
        work=a.root/f'workers/gpu{gpu}'
        if read(work/'status.json')['state']=='failed':raise RuntimeError('Fixed B36 worker failed; retained all artifacts')
        if not all((x/'validation.json').exists() for x in [batch]+refs):continue
        telemetry=a.root/f'telemetry/gpu{gpu}_{batch.name}.json'
        if not telemetry.exists():continue
        v=read(batch/'validation.json');nv=read(telemetry)
        assert v['status']=='passed' and sha(batch/'batch.receipt.json')==v['receipt_sha256']
        assert nv['start_observed'] and nv['min_free_bytes']>=4*2**30,'B36 physical memory margin below 4 GiB'
        comparisons=[]
        for k in (0,1):
            reference=a.root/f'batches/paired_{g}_t2_{k}_B1';pairs=compare(reference,batch)
            out=a.root/f'fixed36_comparisons/{g}_t2_ref{k}.json'
            evidence=dict(status='measured',pairs=pairs,candidate_performance={**v,'nvml_min_free_gib':nv['min_free_bytes']/2**30},reference_performance=read(reference/'validation.json'))
            if not out.exists():write(out,evidence)
            else:assert read(out)==evidence
            comparisons.append(str(out))
        for k,reference in enumerate(refs):
            candidate=a.root/f'batches/chain_{g}_t5_B11';pairs=compare(reference,candidate)
            out=a.root/f'fixed36_comparisons/{g}_t5_ref{k}.json';performance=read(candidate/'validation.json')
            old_nv=read(a.root/f'telemetry/gpu{gpu}_{candidate.name}.json')
            evidence=dict(status='measured',pairs=pairs,candidate_performance={**performance,'nvml_min_free_gib':old_nv['min_free_bytes']/2**30},reference_performance=read(reference/'validation.json'))
            if not out.exists():write(out,evidence)
            else:assert read(out)==evidence
            comparisons.append(str(out))
        done[g]=dict(gpu=gpu,batch=str(batch),validation=v,nvml=nv,comparisons=comparisons)
        stop=work/'STOP'
        if not stop.exists():write(stop,dict(reason='User fixed B36 validated; switch to separate formal run'))
    time.sleep(3)
write(a.root/'fixed36_ready.json',dict(status='passed',host=a.host,groups=done,
    user_override='Both groups fixed maximum B36; no further throughput search or adoption confirmation',time=time.time()))
print('Fixed B36 qualified; engineering workers released',flush=True)

#!/usr/bin/env python3
"""Freeze the 24,024-item local-scope experiment using accepted native history."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import time
from lance_mice.global_intervention import read,write,sha,verify_inputs
from lance_mice.local_intervention import BATCH,conditions,frozen_waves,LocalQueue
from run_global_intervention import environment,mirror

def prepare(a):
    runtime=Path(__file__).resolve().parents[1]
    qualification=read(runtime/'engineering_qualification.json')
    assert len(qualification['cards'])==4
    if a.batch_size==12:
        accepted=qualification.get('user_acceptance',{}).get('status')=='user_accepted'
        assert all(c['status']=='passed' or accepted and c['status']=='fallback_b1' for c in qualification['cards'])
    else:assert all(c['status'] in ('passed','fallback_b1') for c in qualification['cards'])
    numeric=('packed_pipeline.py','intervention.py','cache_semantics.py','semantic_pipeline.py','omni_pipeline.py','backend.py','settings.py','protocol.py')
    for c in qualification['cards']:
        for name in numeric:
            rel='src/lance_mice/'+name
            assert sha(runtime/rel)==c['source_files'][rel],rel
    old=a.repo/'outputs/interventions/edival_global_t3_a2_v1'
    final=read(old/'final_receipt.json');assert final['status']=='passed' and final['scope']=='all_4004'
    prior=read(old/'plan.json')
    effects=a.repo/'outputs/intervention_effects/edival_global_t3_a2_v1_effects_v1'
    ef=read(effects/'final_receipt.json');assert ef['status']=='passed'
    template=read(effects/'manifest.json')
    entries=prior['sessions'];assert len(entries)==572
    for entry in entries.values():verify_inputs(entry['folder'],entry)
    by_type={}
    for b in sorted(template['baselines'],key=lambda b:int(b['sid'])):
        by_type.setdefault(b['annotation']['task_type'],b['sid'])
        for evidence in b['evidence'].values():assert sha(evidence['path'])==evidence['sha256']
    assert len(by_type)==9
    pilot=list(by_type.values());waves=frozen_waves(entries,pilot,a.batch_size)
    tasks=[t for w in waves for t in w['tasks']]
    assert len(tasks)==len({t['key'] for t in tasks})==24024
    assert set(Counter(t['condition'] for t in tasks).values())=={572}
    config={**prior['config'],'batch':BATCH,'conditions':conditions(),'reuse_sessions':[]}
    root=a.root;root.mkdir(parents=True,exist_ok=False)
    write(root/'baseline_manifest.json',dict(source=str(old/'baseline_manifest.json'),source_sha256=sha(old/'baseline_manifest.json'),sessions=entries))
    files={str(p.relative_to(runtime)):sha(p) for p in sorted(runtime.rglob('*'))
           if p.is_file() and p.suffix in ('.py','.json','.md','.toml') and '__pycache__' not in p.parts}
    write(root/'runtime_manifest.json',dict(runtime=str(runtime),files=files,environment=environment(),
        code_identity=read(runtime/'deployment_identity.json')))
    plan=dict(batch=BATCH,created=time.time(),config=config,sessions=entries,tasks=tasks,waves=waves,batch_size=a.batch_size,
        pilot_sessions=pilot,pilot_by_type=by_type,pilot_count=378,
        runtime_manifest_sha256=sha(root/'runtime_manifest.json'),baseline_manifest_sha256=sha(root/'baseline_manifest.json'),
        baseline_effects_manifest=dict(path=str(effects/'manifest.json'),sha256=sha(effects/'manifest.json')),
        baseline_generation_final=dict(path=str(old/'final_receipt.json'),sha256=sha(old/'final_receipt.json')),
        baseline_effects_final=dict(path=str(effects/'final_receipt.json'),sha256=sha(effects/'final_receipt.json')),
        engineering_qualification_sha256=sha(runtime/'engineering_qualification.json'),
        cache_reuse=False,native_control='Reuse existing native output and first official scores; no full alpha1 control')
    write(root/'plan.json',plan);write(root/'reuse_manifest.json',dict(reused={},count=0))
    policy=old/'scheduler/batch_pixel_error_user_acceptance_20261019.json'
    target=root/'scheduler'/policy.name;target.parent.mkdir(parents=True,exist_ok=True)
    if qualification.get('user_acceptance'):
        write(target,qualification['user_acceptance'])
    else:
        with target.open('xb') as f:f.write(policy.read_bytes())
    write(root/'scheduler/policy_source.json',dict(path=str(policy),sha256=sha(policy),
        note='Original bounded acceptance retained; local B12 qualification required before production gate'))
    LocalQueue(root/'scheduler/queue.sqlite').initialize(plan,{})
    print(dict(status='prepared',tasks=len(tasks),waves=len(waves),pilot=pilot),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','mirror'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal'))
    p.add_argument('--batch-size',type=int,choices=[1,12],default=12)
    p.add_argument('--url',default='http://172.17.217.107:18881');p.add_argument('--token-file',type=Path)
    a=p.parse_args();globals()[a.action](a)

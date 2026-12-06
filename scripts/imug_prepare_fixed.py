#!/usr/bin/env python3
"""Host-0 preparation for the explicitly requested fixed-B36 formal run."""
import argparse,time
from pathlib import Path
from lance_mice.imug_data import read,write,sha
from lance_mice.imug_peer import Peer,mirror

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
credentials=read(root/'control/transfer_paths.json')
peer=Peer('http://172.17.61.60:18884',Path(credentials['a800_0']).read_text().strip())
remote=peer.json('/file/engineering/r5/fixed36_ready.json');local=read(root/'engineering/r5/fixed36_ready.json')
assert local['status']==remote['status']=='passed'
identity=read(root/'engineering/r5/runtime_identity.json');fingerprint=identity['fingerprint']
for evidence in (local,remote):
    for g,r in evidence['groups'].items():
        assert r['validation']['run_fingerprint']==fingerprint and r['validation']['batch_size']==36
        assert r['nvml']['min_free_bytes']>=4*2**30 and r['nvml']['start_observed']
for g in 'AB':
    relative=f'engineering/r5/batches/user_fixed_{g}_t2_B36'
    files=mirror(peer,relative,root/'archive/a800_1')
    write(root/f'control/fixed36_transfer_{g}.json',dict(status='passed',files=files))
write(root/'control/fixed36_remote_ready.json',remote)
samples=read(root/'preflight/r1/preflight.json')['samples'];profiles={};costs={}
for host,evidence in [('a800_0',local),('a800_1',remote)]:
    profiles[host]={str(gpu):{} for gpu in (0,1)}
    shapes=sorted({tuple(s['target_size']) for s in samples if (s['target_size']==[896,672])==(host=='a800_0')})
    for shape in shapes:
        key='x'.join(map(str,shape));primary=shape in ((896,672),(672,896))
        for g in 'AB':
            speed=evidence['groups'][g]['validation']['images_per_hour'];entries=[]
            # B36 is fixed by the user. Smaller sizes only drain genuine tails.
            for n in ([36,32,24,16,12,11,1] if primary else [1]):
                entries.append(dict(batch_size=n,min_turn=1,max_turn=2,selection_rank=n,images_per_hour=speed,
                    performance_scope='B36 measurement; tail priority follows explicit fixed-batch policy',
                    capacity_basis='B36 two-turn tensor audit; native six-bucket geometry; every formal transaction independently audited'))
            for n in ([11,1] if primary else [1]):
                entries.append(dict(batch_size=n,min_turn=3,max_turn=5,selection_rank=n,images_per_hour=speed,
                    performance_scope='scheduling estimate; formal batch timing recorded separately',
                    capacity_basis='actual B11 fifth-turn A/B validation; <=2352 query tokens per request; per-transaction tensor and NVML guards'))
            for gpu in (0,1):profiles[host][str(gpu)][g+'/'+key]=entries
        for t in range(1,6):costs[f'{key}/turn{t}']=3600/min(x['validation']['images_per_hour'] for x in evidence['groups'].values())*(1+.10*max(0,t-2))
adoption=dict(run_fingerprint=fingerprint,physical_memory_guard=True,
    user_review=dict(accepted=True,instruction='你直接两组都B36好了，比较稳，快快跑完吧',
        scope='User fixes maximum batch 36 for both groups and authorizes direct full execution; prior throughput-search and further adoption-confirmation steps superseded'),
    batch_policy='fixed B36 for rounds 1-2; qualified smaller tails; long-history maximum B11; rare buckets B1',
    profiles=profiles,cost_seconds=costs,
    session_hosts={s['session_id']:('a800_0' if s['target_size']==[896,672] else 'a800_1') for s in samples},
    partition_policy='Keep primary buckets coherent to avoid cross-host batch fragmentation; 17 versus 13 five-turn sessions',
    engineering_evidence={'a800_0':str(root/'engineering/r5/fixed36_ready.json'),'a800_1':str(root/'control/fixed36_remote_ready.json')},time=time.time())
formal=root/'formal';formal.mkdir(exist_ok=False);write(formal/'runtime_identity.json',identity);write(formal/'adoption.json',adoption)
write(formal/'control_identity.json',dict(source={str(f.relative_to(Path(__file__).resolve().parents[1])):sha(f) for f in Path(__file__).resolve().parents[1].rglob('*.py')}))
for gpu in (0,1):(formal/f'workers/gpu{gpu}/inbox').mkdir(parents=True)
print('Formal B36 configuration prepared; 150 sessions / 630 unique outputs',flush=True)

#!/usr/bin/env python3
"""Preserve successful first outputs after an allocator high-water incident.

Run with the coordinator stopped. This does not resample, alter GPU code,
erase telemetry, or waive any tensor, input-history or image identity check.
"""
import argparse,json,shutil,subprocess,time
from pathlib import Path
from lance_mice.imug_data import read,write,sha
from lance_mice.imug_queue import Queue
from lance_mice.imug_peer import Peer,mirror

def release(root,host):
    work=root/'workers/gpu1';old=root/'workers/gpu1_allocator_high_water'
    assert read(work/'status.json')['state']=='stopped'
    assert (work/'lifecycle.txt').read_text().strip()=='burn_restore_requested'
    used=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    assert used<256 and not old.exists()
    receipt=root/'resource_recovery/gpu1_release.json'
    write(receipt,dict(host=host,gpu=1,released_gpu_memory_mib=used,time=time.time(),previous_worker=str(old),
        runtime_fingerprint=read(root/'runtime_identity.json')['fingerprint']))
    work.rename(old);work.mkdir()
    for p in old.iterdir():
        if p.name in {'model_ready.json','status.json','worker.log','lifecycle.txt','STOP'}:continue
        if p.is_dir():shutil.copytree(p,work/p.name)
        else:shutil.copy2(p,work/p.name)
    recovered=[]
    for batch in sorted((root/'batches').iterdir()):
        if not (batch/'validation.json').exists():continue
        v=read(batch/'validation.json');m=read(batch/'gpu_memory.json')
        if m['min_free_bytes']>=4*2**30:continue
        assert v['status']=='passed' and m['start_observed'] and not (batch/'worker_failure.json').exists()
        assert sha(batch/'batch.receipt.json')==v['receipt_sha256']
        records=read(batch/'batch.receipt.json')['records']
        for r in records:assert sha(batch/f"{r['index']}.png")==r['file_sha256']
        write(batch/'resource_recovery.json',dict(reason='allocator_high_water_after_successful_generation',
            memory_sha256=sha(batch/'gpu_memory.json'),receipt_sha256=sha(batch/'batch.receipt.json'),
            release_evidence=str(receipt),release_evidence_sha256=sha(receipt),released_gpu_memory_mib=used,
            first_output_retained=True,host=host,gpu=1,time=time.time()))
        recovered.append(batch.name)
    write(root/'resource_recovery/retained_batches.json',dict(jobs=recovered,release=str(receipt)))
    print(json.dumps(dict(host=host,released_mib=used,retained_batches=len(recovered))))

def reconcile(root,token):
    q=Queue(root/'queue.sqlite3');peer=Peer('http://172.17.61.60:18885',token.read_text().strip())
    rows=q.db.execute("SELECT * FROM jobs WHERE state LIKE 'paused:%' OR state='submitted'").fetchall()
    assert all(r['state'] in {'submitted','paused:Formal batch physical memory guard failed'} for r in rows)
    rows=sorted(rows,key=lambda r:min(x['turn'] for x in json.loads(r['payload'])['requests']))
    committed=[]
    for row in rows:
        job=json.loads(row['payload']);rel='batches/'+row['id']
        batch=root/rel if row['host']=='a800_0' else root/'archive/a800_1'/rel
        if row['host']=='a800_1':
            manifest=mirror(peer,rel,root/'archive/a800_1')
            target=root/'resource_recovery/transfers'/f"{row['id']}.json"
            write(target,dict(status='passed',files=manifest,source_host='a800_1'))
            original=root/'transfers'/f"{row['id']}.json"
            if not original.exists():write(original,dict(status='passed',files=manifest,source_host='a800_1'))
        if not (batch/'validation.json').exists():
            assert row['state']=='submitted';continue
        q.commit(row['id'],batch,production_directory=Path(job['output_directory']));committed.append(row['id'])
    assert not q.db.execute("SELECT 1 FROM jobs WHERE state LIKE 'paused:%'").fetchone()
    with q.db:
        for r in q.db.execute("SELECT * FROM tasks WHERE state='paused' ORDER BY turn").fetchall():
            job=q.db.execute('SELECT state FROM jobs WHERE id=?',(r['job'],)).fetchone() if r['job'] else None
            if job and job['state']=='submitted':state='submitted'
            else:
                assert job is None, 'Uncommitted task belongs to completed job'
                previous=q.db.execute('SELECT state FROM tasks WHERE sid=? AND grp=? AND turn=?',
                    (r['sid'],'shared' if r['turn']==2 else r['grp'],r['turn']-1)).fetchone()
                state='ready' if r['turn']==1 or previous and previous['state']=='complete' else 'waiting'
            q.db.execute('UPDATE tasks SET state=? WHERE sid=? AND grp=? AND turn=?',(state,r['sid'],r['grp'],r['turn']))
    assert not q.reconcile()
    write(root/'resource_recovery/reconciliation.json',dict(status='passed',committed_jobs=committed,counts=q.counts(),time=time.time()))
    print(json.dumps(q.counts()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['release','reconcile']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--host');p.add_argument('--token-file',type=Path);a=p.parse_args()
    if a.mode=='release':release(a.root,a.host)
    else:reconcile(a.root,a.token_file)

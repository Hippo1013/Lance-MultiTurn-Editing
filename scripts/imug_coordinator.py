#!/usr/bin/env python3
"""Host-0 formal coordinator. Requires a reviewed, frozen adoption record."""
import argparse,json,time,urllib.error
from pathlib import Path
from lance_mice.imug_queue import Queue
from lance_mice.imug_peer import Peer,mirror
from lance_mice.imug_data import read,write,sha

def views(q,root):
    entries={g:{} for g in ('A','B')}
    for r in q.db.execute("SELECT * FROM tasks WHERE state='complete'"):
        for g in (('A','B') if r['grp']=='shared' else (r['grp'],)):
            entries[g].setdefault(r['sid'],{})[str(r['turn'])]=dict(session_id=r['sid'],group=g,turn=r['turn'],
                phase='formal',status='complete',image_path=r['image'],file_sha256=r['file_sha'],shared_first=r['grp']=='shared')
    for r in q.db.execute("SELECT * FROM tasks WHERE state='paused'"):
        for g in (('A','B') if r['grp']=='shared' else (r['grp'],)):
            entries[g].setdefault(r['sid'],{})[str(r['turn'])]=dict(session_id=r['sid'],group=g,turn=r['turn'],phase='formal',status='paused')
    for g in entries:write(root/f'view_{g}.json',dict(group=g,entries=entries[g]),replace=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--viewer-root',type=Path,required=True)
    p.add_argument('--adoption',type=Path,required=True);p.add_argument('--peer-url',required=True);p.add_argument('--token-file',type=Path,required=True)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    adoption=read(a.adoption);identity=read(a.root/'runtime_identity.json')
    q=Queue(a.root/'queue.sqlite3');q.initialize(read(a.preflight)['samples'],adoption,identity)
    damaged=q.reconcile()
    if damaged:write(a.root/f'resume_failures_{time.time_ns()}.json',dict(paused_sessions=damaged))
    peer=Peer(a.peer_url,a.token_file.read_text().strip())
    def stop_workers(reason):
        for gpu in (0,1):
            stop=a.root/'workers'/f'gpu{gpu}'/'STOP'
            if not stop.exists():write(stop,dict(reason=reason,time=time.time()))
            peer.json('/stop',dict(gpu=gpu,reason=reason))
    while not (a.root/'STOP').exists():
        peer_status=None
        try:peer_status=peer.json('/status')
        except (OSError,urllib.error.URLError):pass
        for row in q.db.execute("SELECT * FROM jobs WHERE state='submitted'").fetchall():
            job=json.loads(row['payload']);relative='batches/'+row['id']
            batch=a.root/relative if row['host']=='a800_0' else a.root/'archive/a800_1'/relative
            try:
                if row['host']=='a800_1':
                    if peer_status is None:continue
                    manifest=mirror(peer,relative,a.root/'archive/a800_1')
                    if not (batch/'gpu_memory.json').exists():continue
                    transfer=a.root/'transfers'/f"{row['id']}.json"
                    if not transfer.exists():write(transfer,dict(status='passed',files=manifest,source_host='a800_1'))
                if not (batch/'validation.json').exists():
                    if (batch/'worker_failure.json').exists():q.pause(row['id'],'worker failure')
                    continue
                q.commit(row['id'],batch,production_directory=Path(job['output_directory']))
            except urllib.error.HTTPError as e:
                if e.code not in (404,409):raise
                status={} if peer_status is None else peer_status.get(f"workers/gpu{row['gpu']}/status.json",{})
                if status.get('state')=='failed':q.pause(row['id'],'peer worker failed; retained remote artifacts')
            except (OSError,urllib.error.URLError):continue
            except (ValueError,KeyError) as e:q.pause(row['id'],str(e))
        # Outstanding recorded jobs are republished idempotently after a crash.
        for host in ('a800_0','a800_1'):
            for gpu in (0,1):
                if host=='a800_1' and peer_status is None:continue
                status=(read(a.root/'workers'/f'gpu{gpu}'/'status.json') if host=='a800_0' and (a.root/'workers'/f'gpu{gpu}'/'status.json').exists()
                        else (peer_status or {}).get(f'workers/gpu{gpu}/status.json',{}))
                if status.get('state') not in ('idle','running'):continue
                q.schedule(host,gpu,a.root,identity['fingerprint'],adoption['profiles'])
                row=q.db.execute("SELECT * FROM jobs WHERE host=? AND gpu=? AND state='submitted'",(host,gpu)).fetchone()
                if row is None:continue
                job=json.loads(row['payload']);name=row['id']+'.json'
                if host=='a800_0':
                    path=a.root/'workers'/f'gpu{gpu}'/'inbox'/name
                    if path.exists():
                        if read(path)!=job:raise ValueError('Inbox identity mismatch')
                    else:write(path,job)
                else:
                    try:peer.json('/job',dict(gpu=gpu,name=name,job=job))
                    except (OSError,urllib.error.URLError):pass
        views(q,a.viewer_root);counts=q.counts();write(a.root/'coordinator_status.json',dict(time=time.time(),counts=counts,peer_connected=peer_status is not None),replace=True)
        if counts=={'complete':630}:
            try:stop_workers('All 630 formal outputs committed')
            except (OSError,urllib.error.URLError):time.sleep(5);continue
            write(a.root/'completion_signal.json',dict(status='generation_complete',worker_stop_requested=True,time=time.time()))
            break
        time.sleep(5)
    if (a.root/'STOP').exists():stop_workers('Explicit coordinator stop; finish current jobs then release GPUs')

if __name__=='__main__':main()

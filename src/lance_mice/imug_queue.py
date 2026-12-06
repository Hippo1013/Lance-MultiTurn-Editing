"""Durable session-pinned formal queue; adoption is an explicit external gate.

The coordinator owns SQLite on host 0. Jobs are recorded before publication;
republication uses the same identity and is idempotent. Claims are never timed
out or automatically reassigned after a network disconnect.
"""
import json,sqlite3,time
from collections import defaultdict
from pathlib import Path
from .imug_data import read,write,sha,validate_record
from .protocol import digest

class Queue:
    def __init__(self,path):
        self.db=sqlite3.connect(path);self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS identity (key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (sid TEXT PRIMARY KEY,host TEXT,turns INTEGER,shape TEXT,cost REAL);
        CREATE TABLE IF NOT EXISTS tasks (sid TEXT,grp TEXT,turn INTEGER,state TEXT,job TEXT,image TEXT,rgb TEXT,file_sha TEXT,record TEXT, PRIMARY KEY(sid,grp,turn));
        CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY,host TEXT,gpu INTEGER,state TEXT,payload TEXT,receipt_sha TEXT);
        ''')
    def initialize(self,samples,adoption,identity):
        if adoption.get('user_review',{}).get('accepted') is not True:raise ValueError('Batch difference review is pending')
        if adoption['run_fingerprint']!=identity['fingerprint']:raise ValueError('Adoption source mismatch')
        frozen=digest([samples,adoption,identity])
        old=self.db.execute("SELECT value FROM identity WHERE key='frozen'").fetchone()
        if old:
            if old[0]!=frozen:raise ValueError('Queue resume identity mismatch')
            return
        loads={'a800_0':0.,'a800_1':0.}
        assignment=adoption.get('session_hosts')
        if assignment is not None and (set(assignment)!={s['session_id'] for s in samples} or not set(assignment.values())<=set(loads)):
            raise ValueError('Incomplete or invalid frozen session assignment')
        def cost(s):
            key='x'.join(map(str,s['target_size']))
            return sum(adoption['cost_seconds'].get(f'{key}/turn{t}',s['target_size'][0]*s['target_size'][1]/589824*(1+t*.4))*(1 if t==1 else 2) for t in range(1,s['turns']+1))
        with self.db:
            self.db.execute('INSERT INTO identity VALUES (?,?)',('frozen',frozen))
            self.db.execute('INSERT INTO identity VALUES (?,?)',('adoption',json.dumps(adoption)))
            self.db.execute('INSERT INTO identity VALUES (?,?)',('samples',json.dumps({s['session_id']:s for s in samples})))
            for s in sorted(samples,key=lambda s:(-cost(s),s['session_id'])):
                sid=s['session_id'];host=assignment[sid] if assignment is not None else min(loads,key=loads.get);loads[host]+=cost(s)
                self.db.execute('INSERT INTO sessions VALUES (?,?,?,?,?)',(sid,host,s['turns'],json.dumps(s['target_size']),cost(s)))
                for group,turn in [('shared',1)]+[(g,t) for g in ('A','B') for t in range(2,s['turns']+1)]:
                    self.db.execute('INSERT INTO tasks(sid,grp,turn,state) VALUES (?,?,?,?)',(sid,group,turn,'ready' if turn==1 else 'waiting'))
    def history(self,sid,group,turn):
        rows=[]
        for t in range(1,turn):
            r=self.db.execute('SELECT * FROM tasks WHERE sid=? AND grp=? AND turn=?',(sid,'shared' if t==1 else group,t)).fetchone()
            if r is None or r['state']!='complete':raise ValueError('Uncommitted history')
            p=Path(r['image'])
            if not p.is_file() or sha(p)!=r['file_sha']:raise ValueError('Historical image identity changed')
            rows.append(r)
        return rows
    def schedule(self,host,gpu,root,fingerprint,profiles):
        if self.db.execute("SELECT 1 FROM jobs WHERE host=? AND gpu=? AND state='submitted'",(host,gpu)).fetchone():return None
        candidates=self.db.execute("SELECT t.*,s.shape,s.turns,s.cost FROM tasks t JOIN sessions s ON t.sid=s.sid WHERE s.host=? AND t.state='ready' ORDER BY (s.turns-t.turn) DESC,s.cost DESC,t.sid",(host,)).fetchall()
        buckets=defaultdict(list)
        for r in candidates:buckets[(r['grp'],r['shape'])].append(r)
        if not buckets:return None
        choices=[]
        for (group,shape),waiting in buckets.items():
            key=('A' if group=='shared' else group)+'/'+ 'x'.join(map(str,json.loads(shape)))
            for profile in profiles[host][str(gpu)].get(key,[]):
                eligible=[r for r in waiting if profile.get('min_turn',1)<=r['turn']<=profile['max_turn']]
                if len(eligible)>=profile['batch_size']:
                    choices.append((sum(r['turns']-r['turn']+1 for r in eligible),profile.get('selection_rank',profile['images_per_hour']),profile,eligible[:profile['batch_size']]))
        # A GPU may be qualified for only a subset of buckets/policies. Other
        # workers continue; never silently substitute an unqualified batch.
        if not choices:return None
        _,_,profile,rows=max(choices,key=lambda x:(x[0],x[1]))
        requests=[]
        sources=json.loads(self.db.execute("SELECT value FROM identity WHERE key='samples'").fetchone()[0])
        for r in rows:
            prior=self.history(r['sid'],r['grp'],r['turn'])
            requests.append(dict(session_id=r['sid'],group=r['grp'],turn=r['turn'],history_images=[json.loads(p['record'])['production_path'] for p in prior],
                input_hashes=[sources[r['sid']]['source_rgb']]+[p['rgb'] for p in prior]))
        jid=digest([fingerprint,host,gpu,requests])[:24]
        job=dict(run_fingerprint=fingerprint,output_directory=str(root/'batches'/jid),requests=requests,qualified_profile=profile)
        with self.db:
            self.db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?)',(jid,host,gpu,'submitted',json.dumps(job),None))
            for r in rows:self.db.execute("UPDATE tasks SET state='submitted',job=? WHERE sid=? AND grp=? AND turn=?",(jid,r['sid'],r['grp'],r['turn']))
        return dict(id=jid,host=host,gpu=gpu,job=job)
    def commit(self,jid,batch,*,production_directory=None):
        job=self.db.execute('SELECT * FROM jobs WHERE id=?',(jid,)).fetchone();payload=json.loads(job['payload'])
        v=read(batch/'validation.json');receipt=read(batch/'batch.receipt.json')
        adoption=json.loads(self.db.execute("SELECT value FROM identity WHERE key='adoption'").fetchone()[0])
        if adoption.get('physical_memory_guard'):
            memory=read(batch/'gpu_memory.json')
            if memory['output']!=payload['output_directory'] or not memory['start_observed'] or memory['min_free_bytes']<4*2**30:
                recovery_path=batch/'resource_recovery.json'
                if not recovery_path.exists():raise ValueError('Formal batch physical memory guard failed')
                recovery=read(recovery_path)
                if (memory['output']!=payload['output_directory'] or not memory['start_observed'] or
                    recovery.get('reason')!='allocator_high_water_after_successful_generation' or
                    recovery.get('memory_sha256')!=sha(batch/'gpu_memory.json') or
                    recovery.get('receipt_sha256')!=sha(batch/'batch.receipt.json') or
                    recovery.get('released_gpu_memory_mib',256)>=256 or (batch/'worker_failure.json').exists()):
                    raise ValueError('Invalid resource recovery evidence')
        if v['status']!='passed' or sha(batch/'batch.receipt.json')!=v['receipt_sha256']:raise ValueError('Invalid commit receipt')
        if receipt['run_fingerprint']!=payload['run_fingerprint']:raise ValueError('Result code fingerprint')
        samples=json.loads(self.db.execute("SELECT value FROM identity WHERE key='samples'").fetchone()[0])
        updates=[]
        for spec,r in zip(payload['requests'],receipt['records'],strict=True):
            h=r['request'];validate_record(r,h)
            if (h['session_id'],h['group'],len(h['instructions']))!=(spec['session_id'],spec['group'],spec['turn']):raise ValueError('Result mapping')
            source=samples[spec['session_id']]
            if h['instructions']!=source['instructions'][:spec['turn']] or h['image_hashes'][0]!=source['source_rgb']:raise ValueError('Source input identity')
            if r['size']!=source['target_size']:raise ValueError('Session output size changed')
            prior=self.history(spec['session_id'],spec['group'],spec['turn'])
            if h['image_hashes'][1:]!=[p['rgb'] for p in prior]:raise ValueError('Generated history chain')
            im=batch/f"{r['index']}.png"
            if sha(im)!=r['file_sha256']:raise ValueError('Committed image hash')
            from PIL import Image
            from .images import image_hash
            with Image.open(im) as decoded:
                if image_hash(decoded)!=r['output_hash'] or list(decoded.size)!=r['size']:raise ValueError('Decoded result identity')
            path=(production_directory or batch)/im.name
            r['production_path']=str(path)
            updates.append((str(im),r['output_hash'],r['file_sha256'],json.dumps(r),spec['session_id'],spec['group'],spec['turn']))
        with self.db:
            for u in updates:
                self.db.execute("UPDATE tasks SET state='complete',image=?,rgb=?,file_sha=?,record=? WHERE sid=? AND grp=? AND turn=?",u)
                sid,group,turn=u[-3:]
                for g in (('A','B') if group=='shared' else (group,)):
                    self.db.execute("UPDATE tasks SET state='ready' WHERE sid=? AND grp=? AND turn=? AND state='waiting'",(sid,g,turn+1))
            self.db.execute("UPDATE jobs SET state='complete',receipt_sha=? WHERE id=?",(sha(batch/'batch.receipt.json'),jid))
    def pause(self,jid,reason):
        with self.db:
            self.db.execute("UPDATE jobs SET state=? WHERE id=?",('paused:'+reason,jid))
            self.db.execute("UPDATE tasks SET state='paused' WHERE sid IN (SELECT sid FROM tasks WHERE job=?) AND state!='complete'",(jid,))
    def reconcile(self):
        """Validate previously committed chains before any resumed dispatch."""
        sources=json.loads(self.db.execute("SELECT value FROM identity WHERE key='samples'").fetchone()[0]);bad={}
        for row in self.db.execute("SELECT * FROM tasks WHERE state='complete' ORDER BY turn").fetchall():
            sid=row['sid']
            if sid in bad:continue
            try:
                r=json.loads(row['record']);h=r['request'];validate_record(r,h)
                if (h['session_id'],h['group'],len(h['instructions']))!=(sid,row['grp'],row['turn']):raise ValueError('Stored request mapping')
                if sha(row['image'])!=row['file_sha'] or row['file_sha']!=r['file_sha256']:raise ValueError('Stored PNG identity')
                prior=self.history(sid,row['grp'],row['turn']);source=sources[sid]
                if row['rgb']!=r['output_hash'] or r['size']!=source['target_size']:raise ValueError('Stored output identity')
                if h['instructions']!=source['instructions'][:row['turn']] or h['image_hashes']!=[source['source_rgb']]+[p['rgb'] for p in prior]:raise ValueError('Stored history identity')
            except (ValueError,KeyError,OSError) as e:bad[sid]=str(e)
        with self.db:
            for sid in bad:self.db.execute("UPDATE tasks SET state='paused' WHERE sid=?",(sid,))
        return bad
    def counts(self):return dict(self.db.execute('SELECT state,COUNT(*) FROM tasks GROUP BY state').fetchall())

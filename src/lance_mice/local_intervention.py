"""Frozen local-scope experiment and non-expiring, immutable batch reservations."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import time
from .global_intervention import Queue, read, write, task_key, valid_owner
from .batch_contract import split_wave

BATCH = 'edival_local_t3_a2_v1'
OBJECTS = {'T1':['T1'], 'T2':['T2'], 'T1_T2':['T1','T2'], 'T3':['T3'],
           'I0':['I0'], 'I1':['I1'], 'I2':['I2']}
SCOPES = {'S01_10':dict(steps=list(range(1,11))),
          'S11_20':dict(steps=list(range(11,21))),
          'S21_30':dict(steps=list(range(21,31))),
          'L01_12':dict(layers=list(range(1,13))),
          'L13_24':dict(layers=list(range(13,25))),
          'L25_36':dict(layers=list(range(25,37)))}

def conditions():
    return {f'{scope}_{obj}_a2':dict(objects=keys,alpha=2,**select)
            for scope,select in SCOPES.items() for obj,keys in OBJECTS.items()}

def burn_trainer(processes,script,gpu,environment):
    """Identify the live training root by burn parentage and physical-device env.

    NVML PIDs may be in the host namespace while /proc is container-local.
    DataLoader children inherit argv, so an argv count alone overcounts models.
    """
    rows=[line.split(None,4) for line in processes.splitlines() if line.strip()]
    loops=[r for r in rows if len(r)==5 and r[4]==f'bash {script} {gpu}' and not r[3].startswith('Z')]
    if len(loops)!=1:raise AssertionError(('burn loops',loops))
    pid=loops[0][0]
    trainers=[r for r in rows if len(r)==5 and r[1]==pid and ' -m llamafactory.cli train ' in r[4] and not r[3].startswith('Z')]
    if len(trainers)!=1:raise AssertionError(('training roots',trainers))
    trainer=trainers[0][0]
    if environment(trainer).get('CUDA_VISIBLE_DEVICES')!=str(gpu):raise AssertionError('Burn GPU binding differs')
    return dict(loop_pid=int(pid),training_pid=int(trainer),physical_gpu=gpu,command=trainers[0][4])

def frozen_waves(sessions,pilot_sessions,batch_size=12):
    if batch_size not in (1,12):raise ValueError('Only prequalified B1 or B12')
    waves=[]
    for phase in ('pilot','full'):
        selected=sorted((s for s in sessions if (s in pilot_sessions)==(phase=='pilot')),key=int)
        for scope in SCOPES:
            tasks=[dict(id=s,condition=c,key=task_key(s,c)) for s in selected
                   for c in conditions() if c.startswith(scope+'_')]
            groups=split_wave(tasks) if batch_size==12 else [[t] for t in tasks]
            for group in groups:
                wave_id=f'w{len(waves):05d}'
                waves.append(dict(id=wave_id,phase=phase,scope=scope,
                                  tasks=[dict(t,wave_id=wave_id) for t in group]))
    return waves

class LocalQueue(Queue):
    def initialize(self,plan,reused):
        assert not reused
        super().initialize(plan,{})
        with self.connect() as db:
            db.execute('CREATE TABLE waves (id TEXT PRIMARY KEY, phase TEXT, scope TEXT, state TEXT, owner TEXT)')
            db.execute('CREATE TABLE members (wave_id TEXT, ordinal INTEGER, key TEXT UNIQUE)')
            for wave in plan['waves']:
                db.execute('INSERT INTO waves VALUES (?,?,?,?,NULL)',(wave['id'],wave['phase'],wave['scope'],'pending'))
                db.executemany('INSERT INTO members VALUES (?,?,?)',[(wave['id'],i,t['key']) for i,t in enumerate(wave['tasks'])])
        self.batch_size=plan['batch_size']
    def claim(self,*args,**kw):raise RuntimeError('Local experiment requires immutable batch reservation')
    def claim_batch(self,owner,size,previous=None):
        assert valid_owner(owner) and size in (1,12)
        phase='full' if (Path(self.path).parent/'production_gate.json').exists() else 'pilot'
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            assert not db.execute("SELECT 1 FROM tasks WHERE owner=? AND state='running'",(owner,)).fetchone()
            # Pilot remains first, including when a gate is opened after validation.
            wave=db.execute("SELECT * FROM waves WHERE state='pending' AND (phase='pilot' OR phase=?) ORDER BY id LIMIT 1",(phase,)).fetchone()
            if wave is None:return []
            rows=db.execute('SELECT t.*,m.ordinal FROM tasks t JOIN members m ON m.key=t.key WHERE m.wave_id=? ORDER BY m.ordinal',(wave['id'],)).fetchall()
            assert len(rows)<=size and all(r['state']=='pending' for r in rows)
            db.execute("UPDATE waves SET state='running',owner=? WHERE id=?",(owner,wave['id']))
            tasks=[]
            for r in rows:
                db.execute("UPDATE tasks SET state='running',owner=?,updated=? WHERE key=?",(owner,time.time(),r['key']))
                tasks.append(dict(key=r['key'],id=r['sid'],condition=r['condition'],wave_id=wave['id']))
            self._event(db,'batch_claimed',dict(owner=owner,wave=wave['id'],tasks=tasks))
            return tasks
    def commit(self,owner,key,receipt):
        super().commit(owner,key,receipt)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            wave=db.execute('SELECT wave_id FROM members WHERE key=?',(key,)).fetchone()[0]
            remaining=db.execute("SELECT 1 FROM tasks t JOIN members m ON t.key=m.key WHERE m.wave_id=? AND t.state!='done'",(wave,)).fetchone()
            if not remaining:db.execute("UPDATE waves SET state='done' WHERE id=?",(wave,))
    def fail(self,owner,key,error):
        super().fail(owner,key,error)
        with self.connect() as db:
            db.execute("UPDATE waves SET state='failed' WHERE id=(SELECT wave_id FROM members WHERE key=?)",(key,))

def queue_for(root):
    root=Path(root)
    cls=LocalQueue if read(root/'plan.json').get('batch')==BATCH else Queue
    return cls(root/'scheduler/queue.sqlite')

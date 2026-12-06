"""Create-only fixed-history intervention evidence and a single-host SQLite queue.

CUDA is imported only by the worker. No lease expiry or automatic regeneration.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
import time

BATCH = 'edival_global_t3_a2_v1'
FILES = ['session.json', 'turn_0_input.png', 'turn_1.png', 'turn_2.png', 'turn_3.png',
         'turn_1.json', 'turn_2.json', 'turn_3.json']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if replace:
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        with temporary.open('x') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
    else:
        with path.open('x') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())


def runtime_identity(root, runtime):
    root, runtime = Path(root), Path(runtime)
    original = read(root/'runtime_manifest.json')
    manifest_path = root/'runtime_manifest.json' if runtime == Path(original['runtime']) else root/'runtime_revisions'/f'{runtime.name}.json'
    manifest = read(manifest_path)
    if manifest_path != root/'runtime_manifest.json':
        assert manifest['predecessor_sha256'] == sha(root/'runtime_manifest.json')
        assert manifest['plan_sha256'] == sha(root/'plan.json')
        assert manifest['runtime'] == str(runtime)
    for rel, expected in manifest['files'].items():
        assert sha(runtime/rel) == expected, rel
    return sha(manifest_path)


def valid_owner(owner):
    return isinstance(owner,str) and re.fullmatch(r'a800_[01]/gpu[01](?:/slot[0-3])?',owner) is not None


def task_key(sid, condition):
    return f'{sid}:3:{condition}'


def result_dir(root, host, task):
    assert host in ('a800_0', 'a800_1')
    return Path(root) / 'hosts' / host / 'run' / task['condition'] / 'edival' / task['id']


def verify_inputs(folder, entry):
    from PIL import Image
    from .images import image_hash
    from .protocol import derive_seed
    folder = Path(folder)
    for name, expected in entry['files'].items():
        assert sha(folder / name) == expected, f'Input bytes changed: {folder/name}'
    session, source = read(folder/'session.json'), read(folder/'turn_3.json')
    assert session['session_id'] == entry['session_id']
    assert len(session['instructions']) == 3 and source['turn'] == 3
    assert source['instruction'] == session['instructions'][2]
    assert session['instructions'] == entry['instructions']
    previous = []
    for i, name in enumerate(['turn_0_input.png', 'turn_1.png', 'turn_2.png', 'turn_3.png']):
        with Image.open(folder/name) as im:
            im.load(); digest = image_hash(im.convert('RGB'))
        if i:
            receipt = read(folder/f'turn_{i}.json')
            assert receipt['input_hashes'] == previous
            assert receipt['output_hash'] == digest
            assert receipt['instruction'] == session['instructions'][i-1]
            assert receipt['session_fingerprint'] == session['fingerprint']
            assert receipt['backend']['seed'] == derive_seed(42, session['session_id'], 'noise', i)
        previous.append(digest)
    assert previous[:3] == entry['input_hashes'] == source['input_hashes']
    assert previous[3] == entry['native_output_hash'] == source['output_hash']
    assert source['backend']['seed'] == entry['seed']
    return session, source


def validate_metadata(meta, entry, objects):
    import numpy as np
    from .intervention import InterventionConfig
    expected_config = objects if isinstance(objects, dict) else dict(objects=objects, alpha=2)
    expected_steps, expected_heads = InterventionConfig.parse(expected_config).selection(30,36,16)
    selected = {(s,l) for s in expected_steps for l in expected_heads}
    objects = expected_config['objects']
    assert meta['session_id'] == entry['session_id'] and meta['turn'] == 3
    assert meta['protocol'] == 'lance-history-chat-v1'
    assert meta['image_hashes'] == entry['input_hashes'] and meta['seed'] == entry['seed']
    audit = meta['cache_identity_audit']
    assert audit['status'] == 'passed' and audit['layers'] == list(range(36))
    for layer in range(36):
        assert audit['checks'][f'target_query:layer{layer}'] == 30
        assert audit['checks'][f'positive_query:layer{layer}'] >= 30
        assert audit['checks'][f'positive_key:layer{layer}'] >= 30
    ev = meta['intervention']; cfg = ev['config']
    assert ev['status'] == 'passed' and ev['branch'] == 'positive'
    assert list(cfg['objects']) == list(objects) and cfg['alpha'] == 2 and cfg['query_chunk'] == 64
    assert not cfg['recompute_noop']
    for k in ['steps','layers','heads','layer_heads']:
        assert json.loads(json.dumps(cfg.get(k))) == json.loads(json.dumps(expected_config.get(k))), k
    assert ev['unselected_output_exact'] and ev['visited_positions'] == 1080
    assert ev['selected_positions'] == len(selected)
    assert ev['target_query_count'] == 1024
    rows = ev['rows']
    assert len(rows) == len(selected)
    assert {(r['step'], r['layer']) for r in rows} == selected
    assert all(r['heads'] == expected_heads[r['layer']] for r in rows)
    stats = np.asarray([r['stats'] for r in rows], dtype=float)
    assert stats.shape == (len(selected),16,4) and np.isfinite(stats).all()
    assert stats[:,:,2:].min() >= 0 and stats[:,:,2:].max() <= 5e-6
    assert stats[:,:,:2].min() >= 0 and stats[:,:,:2].max() <= 1+5e-6
    assert np.all(stats[:,:,1]+2e-6 >= stats[:,:,0])
    # Independent spans from actual positive trace, excluding image markers.
    keys = set()
    for obj in objects:
        matches = [t for t in meta['positive_trace'] if
                   (obj[0]=='T' and t.get('role') in ('history','current') and t.get('turn')==int(obj[1:])) or
                   (obj[0]=='I' and t.get('kind') in ('vit','vae') and t.get('image_index')==int(obj[1:]))]
        assert len(matches) == (1 if obj[0]=='T' else 2)
        for trace in matches:
            lo,hi = trace['tokens']
            if trace['kind']=='vit':
                assert trace['cache_identity_verified']; lo,hi=lo+1,hi-1
            if trace['kind']=='vae':
                assert trace['cache_identity_verified'] and trace['cache_order']=='text-markers-then-spatial'; lo+=2
            keys.update(range(lo,hi))
    assert sorted(keys) == ev['key_positions']
    if 'batch_execution' in meta:
        from .batch_contract import validate_execution
        validate_execution(meta,entry)
    return dict(formula_error=float(stats[:,:,2].max()), normalization_error=float(stats[:,:,3].max()),
                pre_mass=float(stats[:,:,0].mean()), post_mass=float(stats[:,:,1].mean()), head_positions=len(selected)*16)


def validate_result(folder, task, entry, objects, plan_hash=None):
    from PIL import Image
    from .images import image_hash
    folder=Path(folder); receipt=read(folder/'turn_3.json')
    assert receipt['key']==task['key'] and receipt['condition']==task['condition']
    if plan_hash is not None: assert receipt['plan_sha256']==plan_hash
    assert receipt['settings']['attention_format']=='target-token-region-stats-v2'
    assert receipt['baseline_files']==entry['files']
    assert receipt['instructions']==entry['instructions']
    assert sha(folder/'turn_3.png')==receipt['png_sha256']
    with Image.open(folder/'turn_3.png') as im:
        im.load(); assert im.size == tuple(receipt['backend']['size'])
        assert image_hash(im.convert('RGB'))==receipt['output_hash']
    if receipt['origin']['kind']=='first_generation':
        assert runtime_identity(Path(folder).parents[5],receipt['origin']['runtime']) == receipt['runtime_manifest_sha256']
    if 'batch_receipt' in receipt['origin']:
        from .protocol import digest
        origin=receipt['origin'];root=Path(folder).parents[5]
        relative=Path(origin['batch_receipt'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert relative.parts[:3]==('hosts',origin['host'],'attempts')
        source=root/relative;assert sha(source)==origin['batch_receipt_sha256']
        batch=read(source);i=origin['batch_index'];assert 0<=i<batch['batch_size']
        record=batch['records'][i]
        meta=dict(receipt['backend']);execution=meta.pop('batch_execution')
        assert execution['index']==i and execution['batch_size']==batch['batch_size']
        assert execution['requests'][i]['key']==task['key']
        assert execution['one_model_per_gpu'] and digest(execution)==origin['batch_execution_sha256']
        assert record['backend']==meta and record['output_hash']==receipt['output_hash']
        policy=root/'scheduler/batch_pixel_error_user_acceptance_20261019.json'
        assert read(policy)['status']=='user_accepted' and sha(policy)==origin['batch_policy_sha256']
    row=validate_metadata(receipt['backend'],entry,objects)
    row.update(key=task['key'], png_sha256=sha(folder/'turn_3.png'), receipt_sha256=sha(folder/'turn_3.json'),
               seconds=receipt['seconds'], origin=receipt['origin'])
    return row


class Queue:
    """All transactions occur on coordinator's local disk, under BEGIN IMMEDIATE."""
    def __init__(self, path):
        self.path=str(path)
    def connect(self):
        db=sqlite3.connect(self.path, timeout=60)
        db.row_factory=sqlite3.Row
        return db
    def initialize(self, plan, reused):
        Path(self.path).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE tasks (key TEXT PRIMARY KEY, sid TEXT, condition TEXT, state TEXT, owner TEXT, updated REAL, receipt TEXT)')
            db.execute('CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, time REAL, kind TEXT, detail TEXT)')
            for task in plan['tasks']:
                origin=reused.get(task['key'])
                db.execute('INSERT INTO tasks VALUES (?,?,?,?,?,?,?)',(task['key'],task['id'],task['condition'],
                    'done' if origin else 'pending','reuse' if origin else None,time.time(),json.dumps(origin) if origin else None))
            self._event(db,'prepared',{'tasks':len(plan['tasks']),'reused':len(reused)})
    def _event(self,db,kind,detail):
        db.execute('INSERT INTO events(time,kind,detail) VALUES (?,?,?)',(time.time(),kind,json.dumps(detail)))
    def claim(self,owner,previous=None):
        assert valid_owner(owner)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            assert not db.execute("SELECT 1 FROM tasks WHERE owner=? AND state='running'",(owner,)).fetchone(), 'Owner already has live task'
            row=db.execute("SELECT * FROM tasks WHERE state='pending' ORDER BY CASE WHEN sid=? THEN 0 ELSE 1 END, CAST(sid AS INTEGER), key LIMIT 1",(previous or '',)).fetchone()
            if not row:return None
            db.execute("UPDATE tasks SET state='running',owner=?,updated=? WHERE key=? AND state='pending'",(owner,time.time(),row['key']))
            self._event(db,'claimed',{'key':row['key'],'owner':owner})
            return dict(key=row['key'],id=row['sid'],condition=row['condition'])
    def claim_batch(self,owner,size,previous=None):
        """Reserve one bounded wave atomically; each result still commits alone."""
        assert valid_owner(owner)
        assert type(size) is int and size in (1,2,4,8,12)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            assert not db.execute("SELECT 1 FROM tasks WHERE owner=? AND state='running'",(owner,)).fetchone(), 'Owner already has live tasks'
            rows=db.execute("SELECT * FROM tasks WHERE state='pending' ORDER BY CASE WHEN sid=? THEN 0 ELSE 1 END, CAST(sid AS INTEGER), key LIMIT ?",(previous or '',size)).fetchall()
            now=time.time()
            for row in rows:
                db.execute("UPDATE tasks SET state='running',owner=?,updated=? WHERE key=? AND state='pending'",(owner,now,row['key']))
            tasks=[dict(key=r['key'],id=r['sid'],condition=r['condition']) for r in rows]
            if tasks:self._event(db,'batch_claimed',dict(owner=owner,requested_size=size,tasks=tasks))
            return tasks
    def commit(self,owner,key,receipt):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT * FROM tasks WHERE key=?',(key,)).fetchone()
            assert row and row['owner']==owner and row['state'] in ('running','done')
            if row['state']=='done':
                assert json.loads(row['receipt'])==receipt
                return
            db.execute("UPDATE tasks SET state='done',receipt=?,updated=? WHERE key=?",(json.dumps(receipt),time.time(),key))
            self._event(db,'committed',{'key':key,'owner':owner})
            if not db.execute("SELECT 1 FROM tasks WHERE state!='done'").fetchone():self._event(db,'generation_complete',{'total':db.execute('SELECT COUNT(*) FROM tasks').fetchone()[0]})
    def fail(self,owner,key,error):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT * FROM tasks WHERE key=?',(key,)).fetchone()
            assert row and row['owner']==owner and row['state']=='running'
            db.execute("UPDATE tasks SET state='failed',updated=? WHERE key=?",(time.time(),key))
            self._event(db,'error',{'key':key,'owner':owner,'error':error})
    def event(self,kind,detail):
        with self.connect() as db:self._event(db,kind,detail)
    def status(self,after=0):
        with self.connect() as db:
            counts={r[0]:r[1] for r in db.execute('SELECT state,COUNT(*) FROM tasks GROUP BY state')}
            workers=[dict(r) for r in db.execute("SELECT owner,COUNT(*) AS done,MAX(updated) AS updated FROM tasks WHERE owner IS NOT NULL GROUP BY owner")]
            running=[dict(r) for r in db.execute("SELECT key,owner,updated FROM tasks WHERE state='running'")]
            events=[dict(r) for r in db.execute("SELECT * FROM events WHERE seq>? AND kind IN ('error','worker_exit','generation_complete','validation_complete') ORDER BY seq",(after,))]
            seq=db.execute('SELECT COALESCE(MAX(seq),0) FROM events').fetchone()[0]
            return dict(counts=counts,workers=workers,running=running,events=events,cursor=seq,time=time.time())

#!/usr/bin/env python3
"""Authenticated coordinator and two-worker local supervisor; no model polling."""
import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from lance_mice.global_intervention import Queue, read, result_dir, sha, task_key, validate_result, validate_metadata, write, valid_owner
from run_global_intervention import Client


def claim_paused(root, owner):
    assert valid_owner(owner)
    return (root/"scheduler/paused.json").exists() or (root/"scheduler/paused_owners"/(owner.replace("/", "_")+".json")).exists()


def serve(args):
    from lance_mice.local_intervention import queue_for
    root=args.root; plan=read(root/'plan.json'); queue=queue_for(root)
    token=args.token_file.read_text().strip(); condition=threading.Condition()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,data,status=200):
            payload=json.dumps(data).encode(); self.send_response(status); self.send_header('Content-Length',str(len(payload)))
            self.end_headers(); self.wfile.write(payload)
        def authorize(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.reply({'error':'unauthorized'},403); return False
            return True
        def do_GET(self):
            if not self.authorize():return
            route=urllib.parse.urlsplit(self.path); path=route.path
            try:
                if path in ('/status','/watch'):
                    cursor=int(urllib.parse.parse_qs(route.query).get('after',['0'])[0])
                    if path=='/watch':
                        deadline=time.monotonic()+45
                        with condition:
                            while not queue.status(cursor)['events'] and time.monotonic()<deadline:
                                condition.wait(timeout=max(0,deadline-time.monotonic()))
                    self.reply(queue.status(cursor)); return
                if path.startswith('/artifact/'):
                    name=path.removeprefix('/artifact/')
                    assert name in ['plan.json','baseline_manifest.json','runtime_manifest.json','reuse_manifest.json','runtime.tar']
                    file=root/name
                elif path.startswith('/input/'):
                    _,_,sid,name=path.split('/')
                    assert sid in plan['sessions'] and name in plan['sessions'][sid]['files']
                    file=Path(plan['sessions'][sid]['folder'])/name
                else:self.reply({'error':'unknown'},404); return
                size=file.stat().st_size; self.send_response(200); self.send_header('Content-Length',str(size)); self.end_headers()
                with file.open('rb') as f:
                    while data:=f.read(1024*1024):self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as error:self.reply({'error':repr(error)},400)
        def do_POST(self):
            if not self.authorize():return
            try:
                n=int(self.headers['Content-Length']); assert 0<n<32*1024*1024
                raw=self.rfile.read(n)
                if self.path.startswith('/upload_batch/'):
                    _,_,attempt,wave=self.path.split('/')
                    assert re.fullmatch(r'r[0-9]+b[0-9]+[a-z]?',attempt)
                    assert re.fullmatch(r'gpu[01]_(?:b[0-9]{5}|w[0-9]{5})',wave)
                    owner=self.headers.get('X-Owner');assert valid_owner(owner) and owner.startswith('a800_1/')
                    assert wave.startswith(owner.split('/')[1]+'_')
                    assert hashlib.sha256(raw).hexdigest()==self.headers['X-SHA256']
                    batch=json.loads(raw);keys=self.headers['X-Keys'].split(',')
                    assert len(keys)==len(set(keys))==len(batch['records'])==batch['batch_size']
                    assert batch['batch_size'] in (1,2,4,8,12)
                    for key,record in zip(keys,batch['records'],strict=True):
                        with queue.connect() as db:row=db.execute('SELECT * FROM tasks WHERE key=?',(key,)).fetchone()
                        assert row and row['owner']==owner and row['state'] in ('running','done')
                        validate_metadata(record['backend'],plan['sessions'][row['sid']],plan['config']['conditions'][row['condition']])
                    dest=root/'hosts/a800_1/attempts'/attempt/'batches'/wave/'batch.receipt.json'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():assert dest.read_bytes()==raw
                    else:
                        temporary=dest.with_name(dest.name+'.upload')
                        with temporary.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
                        os.link(temporary,dest);temporary.unlink()
                    self.reply({'status':'stored'});return
                if self.path.startswith('/upload/'):
                    _,_,cond,sid,name=self.path.split('/')
                    assert cond in plan['config']['conditions'] and sid in plan['sessions'] and name in ('turn_3.png','turn_3.json')
                    assert valid_owner(self.headers.get('X-Owner')) and self.headers['X-Owner'].startswith('a800_1/')
                    key=task_key(sid,cond)
                    with queue.connect() as db:
                        row=db.execute('SELECT state,owner FROM tasks WHERE key=?',(key,)).fetchone()
                    assert row['owner']==self.headers['X-Owner'] and row['state'] in ('running','done')
                    assert hashlib.sha256(raw).hexdigest()==self.headers['X-SHA256']
                    task=dict(key=key,id=sid,condition=cond); dest=result_dir(root,'a800_1',task)/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():assert dest.read_bytes()==raw
                    else:
                        # Serialized per unique key; publish only a complete verified file.
                        temporary=dest.with_name(name+'.upload')
                        with temporary.open('xb') as f:f.write(raw); f.flush(); os.fsync(f.fileno())
                        os.link(temporary,dest); temporary.unlink()
                    self.reply({'status':'stored'}); return
                data=json.loads(raw)
                if self.path=='/claim':value={'task':None if claim_paused(root,data['owner']) else queue.claim(data['owner'],data.get('previous'))}
                elif self.path=='/claim_batch':value={'tasks':[] if claim_paused(root,data['owner']) else queue.claim_batch(data['owner'],data['size'],data.get('previous'))}
                elif self.path=='/commit':
                    task=next(t for t in plan['tasks'] if t['key']==data['key']); host=data['owner'].split('/')[0]
                    checked=validate_result(result_dir(root,host,task),task,plan['sessions'][task['id']],
                                             plan['config']['conditions'][task['condition']],sha(root/'plan.json'))
                    assert checked==data['receipt']
                    queue.commit(data['owner'],data['key'],checked); value={'status':'committed'}
                elif self.path=='/fail':queue.fail(data['owner'],data['key'],data['error']); value={'status':'failed_recorded'}
                elif self.path=='/event':
                    assert data['kind'] in ('worker_exit','error','validation_complete')
                    queue.event(data['kind'],data['detail']); value={'status':'recorded'}
                else:self.reply({'error':'unknown'},404); return
                with condition:condition.notify_all()
                self.reply(value)
            except Exception as error:
                self.reply({'error':repr(error)},409)
    server=ThreadingHTTPServer((args.bind,args.port),Handler); server.daemon_threads=True
    write(root/'scheduler/coordinator.json',dict(pid=os.getpid(),hostname=socket.gethostname(),bind=args.bind,port=args.port,time=time.time(),runtime=str(Path(__file__).resolve().parents[1])),replace=True)
    print(json.dumps(dict(event='coordinator_ready',pid=os.getpid(),bind=args.bind,port=args.port)),flush=True)
    def terminate(signum,frame):
        threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,terminate)
    try:server.serve_forever()
    finally:server.server_close()


def run(command):return subprocess.check_output(command,text=True).strip()


def restore_burn(host,gpu,worker_pgid):
    # Descendants must have exited too, including vLLM's model process.
    processes=run(['ps','-eo','pgid=,stat=,args=']).splitlines()
    alive=[line for line in processes if line.split() and line.split()[0]==str(worker_pgid) and not line.split()[1].startswith('Z')]
    if alive:raise RuntimeError(f'Worker process group still live: {alive}')
    gpu_uuid=run(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'])
    apps=run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'])
    if any(line.startswith(gpu_uuid+',') for line in apps.splitlines()):raise RuntimeError('GPU still has compute processes; burn not started')
    pane=f'{gpu}:0.0'
    current=run(['tmux','display-message','-p','-t',pane,'#{pane_current_command}'])
    assert current in ('bash','zsh'),current
    script='/media/damoxing/tangzecong/llamafactory_burn.sh' if host=='a800_0' else '/home/chs/tools/gpu-burn/llamafactory_burn.sh'
    command=f'cd /media/damoxing/tangzecong && BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash {script} {gpu}'
    subprocess.run(['tmux','send-keys','-t',pane,command,'C-m'],check=True)
    return dict(status='started',gpu=gpu,script=script,time=time.time(),compute_apps_before=apps)


def supervise(args):
    root=args.root; runtime=(args.worker_runtime or Path(__file__).resolve().parents[1]).resolve(); base=root/'hosts'/args.host
    attempt=os.environ.get('GLOBAL_INTERVENTION_ATTEMPT','initial')
    attempt_base=base/'attempts'/attempt
    (attempt_base/'logs').mkdir(parents=True,exist_ok=False)
    c=Client(args.url,args.token_file.read_text().strip())
    children={}; exited={}; resources={}; errors=[]
    write(attempt_base/'supervisor.json',dict(pid=os.getpid(),hostname=socket.gethostname(),time=time.time(),workers_per_gpu=args.workers_per_gpu,batch_size=args.batch_size,gpus=args.gpus,worker_runtime=str(runtime)))
    try:
        for gpu in args.gpus:
            for slot in range(args.workers_per_gpu):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),LANCE_AUDIT_ALL_LAYERS='1',PYTHONPATH=str(runtime/'src'),
                         OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
                name=f'gpu{gpu}_slot{slot}'
                log=(attempt_base/'logs'/f'{name}.log').open('x')
                local=read(root/'plan.json')['batch']=='edival_local_t3_a2_v1'
                worker_script='run_packed_global_intervention.py' if local or args.batch_size>1 else 'run_global_intervention.py'
                command=[sys.executable,str(runtime/'scripts'/worker_script),'worker','--root',str(root),
                         '--host',args.host,'--gpu',str(gpu),'--slot',str(slot),'--url',args.url,'--token-file',str(args.token_file)]
                if local or args.batch_size!=1:command+=['--batch-size',str(args.batch_size)]
                p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children[(gpu,slot)]=(p,log)
        while children:
            for (gpu,slot),(p,log) in list(children.items()):
                code=p.poll()
                if code is None:continue
                log.close(); detail=dict(host=args.host,gpu=gpu,slot=slot,pid=p.pid,exit_code=code,time=time.time())
                c.retry('/event',dict(kind='worker_exit',detail=detail))
                if code:errors.append(detail)
                exited[(gpu,slot)]=p.pid; del children[(gpu,slot)]
                if any(key[0]==gpu for key in children):continue
                time.sleep(5)
                try:
                    # Every slot is terminal before the physical GPU is restored.
                    processes=run(['ps','-eo','pgid=,stat=,args=']).splitlines()
                    groups={str(pid) for key,pid in exited.items() if key[0]==gpu}
                    assert not any(line.split() and line.split()[0] in groups and not line.split()[1].startswith('Z') for line in processes)
                    resources[str(gpu)]=restore_burn(args.host,gpu,p.pid)
                except Exception as error:
                    resources[str(gpu)]=dict(status='blocked',error=repr(error)); errors.append(resources[str(gpu)])
                    c.retry('/event',dict(kind='error',detail=dict(host=args.host,gpu=gpu,error=repr(error))))
            time.sleep(2)
    finally:
        result=dict(status='failed' if errors else 'generation_workers_exited',errors=errors,attempt=attempt,
              workers_per_gpu=args.workers_per_gpu,batch_size=args.batch_size,gpus=args.gpus,worker_runtime=str(runtime),burn=resources,time=time.time(),note='Full engineering validation and observed burn loading required for final receipt.')
        write(attempt_base/'completion.json',result)
        write(base/'completion.json',result,replace=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['serve','supervise'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--token-file',type=Path,required=True)
    parser.add_argument('--host',choices=['a800_0','a800_1'])
    parser.add_argument('--workers-per-gpu',type=int,choices=[1,2,4],default=1)
    parser.add_argument('--batch-size',type=int,choices=[1,2,4,8,12],default=1)
    parser.add_argument('--gpus',type=int,nargs='+',choices=[0,1],default=[0,1])
    parser.add_argument('--worker-runtime',type=Path)
    parser.add_argument('--url',default='http://172.17.217.107:18879')
    parser.add_argument('--bind',default='172.17.217.107'); parser.add_argument('--port',type=int,default=18879)
    args=parser.parse_args()
    if len(set(args.gpus))!=len(args.gpus):parser.error('Duplicate physical GPU')
    if args.batch_size>1 and args.workers_per_gpu!=1:parser.error('Packed batching requires one model worker per physical GPU')
    globals()[args.action](args)

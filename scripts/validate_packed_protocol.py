#!/usr/bin/env python3
"""Use accepted real GPU outputs to exercise HTTP upload/commit in a disposable queue."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from lance_mice.global_intervention import Queue,read,write,sha,result_dir,validate_result,runtime_identity
from lance_mice.protocol import digest


def main(a):
    runtime=Path(__file__).resolve().parents[1];R=a.root;G=a.guard;formal=read(R/'plan.json');gp=read(G/'plan.json')
    source=G/'b4/wave0/batch.receipt.json';evidence=read(source)
    assert evidence['native_mask_poison_exact'] and evidence['native_cross_request_exact'] and evidence['batch_size']==4
    q=Queue(R/'scheduler/queue.sqlite')
    def snapshot(queue):
        with queue.connect() as db:return hashlib.sha256(json.dumps([dict(x) for x in db.execute('SELECT * FROM tasks ORDER BY key')],sort_keys=True).encode()).hexdigest()
    before=snapshot(q);assert not q.status()['running']
    with tempfile.TemporaryDirectory(prefix='edival-batch-protocol-') as tmp:
        T=Path(tmp);(T/'scheduler').mkdir();(T/'runtime_revisions').mkdir()
        for name in ['plan.json','runtime_manifest.json']:shutil.copyfile(R/name,T/name)
        shutil.copyfile(R/'runtime_revisions'/f'{runtime.name}.json',T/'runtime_revisions'/f'{runtime.name}.json')
        policy='scheduler/batch_pixel_error_user_acceptance_20261019.json';shutil.copyfile(R/policy,T/policy)
        tasks=[dict(key=c['key'],id=c['id'],condition=c['condition']) for c in gp['cases']];assert len(tasks)==4
        testq=Queue(T/'scheduler/queue.sqlite');testq.initialize(dict(tasks=tasks),{})
        token=T/'token';token.write_text('isolated-local-test-token')
        sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
        with (T/'server.log').open('w') as log:
            server=subprocess.Popen([sys.executable,str(runtime/'scripts/supervise_global_intervention.py'),'serve','--root',str(T),'--token-file',str(token),'--bind','127.0.0.1','--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+20
                while not (T/'scheduler/coordinator.json').exists():
                    if server.poll() is not None:raise RuntimeError((T/'server.log').read_text())
                    assert time.monotonic()<deadline;time.sleep(.05)
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));owner='a800_1/gpu0/slot0'
                def post(path,value,raw=False,headers=None):
                    body=value if raw else json.dumps(value).encode()
                    request=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=body,headers={'Authorization':'Bearer isolated-local-test-token',**(headers or {})})
                    with opener.open(request,timeout=30) as response:return json.load(response)
                claimed=post('/claim_batch',dict(owner=owner,size=4))['tasks'];assert {t['key'] for t in claimed}=={t['key'] for t in tasks}
                attempt='r7b4z';wave='gpu0_b00000';relative=f'hosts/a800_1/attempts/{attempt}/batches/{wave}/batch.receipt.json'
                post('/upload_batch/'+attempt+'/'+wave,source.read_bytes(),True,{'X-Owner':owner,'X-SHA256':sha(source),'X-Keys':','.join(t['key'] for t in tasks)})
                assert sha(T/relative)==sha(source)
                requests=[dict(key=t['key'],session_id=formal['sessions'][t['id']]['session_id'],seed=formal['sessions'][t['id']]['seed'],input_hashes=formal['sessions'][t['id']]['input_hashes']) for t in tasks]
                execution={k:v for k,v in evidence.items() if k not in ['records','output_directory']};execution.update(requests=requests,one_model_per_gpu=True)
                for i,task in enumerate(tasks):
                    entry=formal['sessions'][task['id']];record=evidence['records'][i];meta=copy.deepcopy(record['backend']);meta['batch_execution']=dict(execution,index=i)
                    png=G/f'b4/wave0/{i}.png'
                    receipt=dict(key=task['key'],condition=task['condition'],settings=formal['config']['settings'],instructions=entry['instructions'],baseline_files=entry['files'],
                        plan_sha256=sha(T/'plan.json'),backend=meta,output_hash=record['output_hash'],png_sha256=sha(png),seconds=evidence['elapsed_seconds']/4,
                        runtime_manifest_sha256=runtime_identity(T,runtime),origin=dict(kind='first_generation',host='a800_1',owner=owner,pid=os.getpid(),runtime=str(runtime),
                            batch_receipt=relative,batch_receipt_sha256=sha(source),batch_index=i,batch_policy_sha256=sha(T/policy),batch_execution_sha256=digest(meta['batch_execution'])))
                    for name,body in [('turn_3.png',png.read_bytes()),('turn_3.json',json.dumps(receipt).encode())]:
                        post('/upload/'+task['condition']+'/'+task['id']+'/'+name,body,True,{'X-Owner':owner,'X-SHA256':hashlib.sha256(body).hexdigest()})
                    dest=result_dir(T,'a800_1',task);row=validate_result(dest,task,entry,formal['config']['conditions'][task['condition']],sha(T/'plan.json'))
                    post('/commit',dict(owner=owner,key=task['key'],receipt=row));post('/commit',dict(owner=owner,key=task['key'],receipt=row))
                assert testq.status()['counts']==dict(done=4)
            finally:server.terminate();server.wait(timeout=10)
    assert snapshot(q)==before
    result=dict(status='passed',scope='real batch outputs through isolated coordinator/queue, never formal generation',tasks=4,
        batch_upload=True,individual_png_receipt_upload=True,independent_commit=True,idempotent_commit=True,formal_queue_unchanged=True,
        native_mask_poison_exact=True,native_cross_request_exact=True,guard_receipt_sha256=sha(source),runtime_manifest_sha256=runtime_identity(R,runtime),time=time.time())
    write(R/'validation/packed_protocol_r7.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--guard',type=Path,required=True);main(p.parse_args())

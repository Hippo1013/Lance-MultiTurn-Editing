"""Exercise the real coordinator pause/auth/batch reservation endpoint, no GPU."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from lance_mice.global_intervention import Queue,write

class BatchHTTP(unittest.TestCase):
    def test_real_pause_auth_and_atomic_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'scheduler').mkdir()
            tasks=[dict(key=f'{i}:3:T1_a2',id=str(i),condition='T1_a2') for i in range(13)]
            write(root/'plan.json',dict(tasks=tasks,config=dict(conditions={'T1_a2':['T1']}),sessions={}))
            q=Queue(root/'scheduler/queue.sqlite');q.initialize(dict(tasks=tasks),{})
            token=root/'token';token.write_text('local-test-token')
            sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
            runtime=Path(__file__).resolve().parents[1]
            with (root/'server.log').open('w') as log:
                proc=subprocess.Popen([sys.executable,str(runtime/'scripts/supervise_global_intervention.py'),'serve','--root',str(root),'--token-file',str(token),
                    '--bind','127.0.0.1','--port',str(port)],env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
                try:
                    deadline=time.monotonic()+15
                    while not (root/'scheduler/coordinator.json').exists():
                        if proc.poll() is not None:self.fail((root/'server.log').read_text())
                        if time.monotonic()>deadline:self.fail('coordinator startup deadline')
                        time.sleep(.05)
                    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    def post(owner,size=12,auth='local-test-token'):
                        req=urllib.request.Request(f'http://127.0.0.1:{port}/claim_batch',data=json.dumps(dict(owner=owner,size=size)).encode(),headers={'Authorization':'Bearer '+auth})
                        with opener.open(req,timeout=5) as response:return json.load(response)
                    with self.assertRaises(urllib.error.HTTPError) as error:post('a800_0/gpu0/slot0',auth='invalid')
                    self.assertEqual(error.exception.code,403)
                    pause=root/'scheduler/paused.json';write(pause,dict(reason='test'))
                    self.assertEqual(post('a800_0/gpu0/slot0')['tasks'],[]);pause.unlink()
                    owner_pause=root/'scheduler/paused_owners/a800_0_gpu0_slot0.json';write(owner_pause,dict(reason='single GPU benchmark'))
                    self.assertEqual(post('a800_0/gpu0/slot0')['tasks'],[])
                    self.assertEqual(q.status()['counts'],{'pending':13})
                    first=post('a800_0/gpu1/slot0')['tasks'];self.assertEqual(len(first),12)
                    with self.assertRaises(urllib.error.HTTPError) as error:post('a800_0/gpu1/slot0')
                    self.assertEqual(error.exception.code,409)
                    tail=post('a800_1/gpu1/slot0')['tasks'];self.assertEqual(len(tail),1)
                    self.assertEqual(len({t['key'] for t in first+tail}),13)
                    owner_pause.unlink()
                    self.assertEqual(post('a800_0/gpu0/slot0')['tasks'],[])
                finally:
                    proc.terminate();proc.wait(timeout=5)

if __name__=='__main__':unittest.main()

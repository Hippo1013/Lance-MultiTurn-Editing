import os,socket,subprocess,sys,tempfile,time,unittest,urllib.error
from pathlib import Path
from lance_mice.imug_peer import Peer,mirror
from lance_mice.imug_data import write,sha

class PeerContracts(unittest.TestCase):
    def test_authenticated_committed_transport(self):
        with tempfile.TemporaryDirectory(prefix='umm-imug-peer-test-') as d:
            root=Path(d);source=root/'source';source.mkdir();archive=root/'archive'
            token=root/'token';token.write_text('test-only-token')
            with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
            proc=subprocess.Popen([sys.executable,'-B','-m','lance_mice.imug_peer','--root',str(source),'--token-file',str(token),'--bind','127.0.0.1','--port',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            try:
                peer=Peer(f'http://127.0.0.1:{port}',token.read_text())
                for _ in range(100):
                    try:peer.json('/status');break
                    except OSError:time.sleep(.02)
                else:self.fail('Peer did not start')
                with self.assertRaises(urllib.error.HTTPError) as e:Peer(peer.url,'incorrect').json('/status')
                self.assertEqual(e.exception.code,403)
                write(source/'batches/x/requests.json',{})
                (source/'batches/x/0.png').write_bytes(b'fixture')
                with self.assertRaises(urllib.error.HTTPError):peer.call('/file/batches/x/0.png')
                write(source/'batches/x/validation.json',{'status':'fixture'})
                files=mirror(peer,'batches/x',archive)
                self.assertEqual(len(files),3);self.assertEqual(sha(source/'batches/x/0.png'),sha(archive/'batches/x/0.png'))
                job=dict(gpu=0,name='one.json',job={'output_directory':str(source/'batches/new'),'requests':[]})
                self.assertEqual(peer.json('/job',job)['status'],'accepted');peer.json('/job',job)
                job['job']['requests']=[{'changed':True}]
                with self.assertRaises(urllib.error.HTTPError):peer.json('/job',job)
                self.assertEqual(peer.json('/stop',dict(gpu=0,reason='completed test'))['status'],'stop_requested')
                self.assertTrue((source/'workers/gpu0/STOP').exists())
            finally:
                proc.terminate();proc.wait(timeout=5);proc.stderr.close()

if __name__=='__main__':unittest.main()

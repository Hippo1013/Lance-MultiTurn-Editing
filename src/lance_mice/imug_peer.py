"""Authenticated server-to-server transport for committed run artifacts only."""
import argparse,hashlib,hmac,json,os,time,urllib.request
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import quote,unquote,urlsplit
from .imug_data import read,write,sha

class Peer:
    def __init__(self,url,token):
        self.url=url.rstrip('/');self.token=token
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def call(self,route,data=None):
        req=urllib.request.Request(self.url+route,data=None if data is None else json.dumps(data).encode(),
            headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'})
        with self.opener.open(req,timeout=120) as r:return r.read()
    def json(self,route,data=None):return json.loads(self.call(route,data))

def serve(a):
    root=a.root.resolve();token=a.token_file.read_text().strip()
    class Handler(BaseHTTPRequestHandler):
        def auth(self):
            if hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):return True
            self.send_error(403);return False
        def respond(self,body):
            if not isinstance(body,bytes):body=json.dumps(body).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def resolve_path(self,name):
            p=(root/name).resolve()
            if not p.is_relative_to(root):raise ValueError('Path escape')
            return p
        def do_GET(self):
            if not self.auth():return
            try:
                route=unquote(urlsplit(self.path).path)
                if route=='/status':
                    self.respond({str(p.relative_to(root)):read(p) for p in root.glob('workers/gpu*/status.json')});return
                if route.startswith('/file/'):
                    p=self.resolve_path(route[6:])
                    # Incomplete PNGs are never transported. Failure JSON is retained remotely.
                    if p.suffix=='.png' and not (p.parent/'validation.json').is_file():raise ValueError('Uncommitted image')
                    self.respond(p.read_bytes());return
                if route.startswith('/manifest/'):
                    p=self.resolve_path(route[10:])
                    if not (p/'validation.json').is_file():raise ValueError('Uncommitted batch')
                    self.respond([{ 'path':str(f.relative_to(root)),'sha256':sha(f),'bytes':f.stat().st_size}
                        for f in sorted(p.iterdir()) if f.is_file() and not f.name.endswith('.part')]);return
                self.send_error(404)
            except FileNotFoundError:self.send_error(404)
            except Exception as e:self.send_error(409,str(e))
        def do_POST(self):
            if not self.auth():return
            try:
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path=='/stop':
                    if data.get('gpu') not in (0,1):raise ValueError('GPU index')
                    stop=root/'workers'/f"gpu{data['gpu']}"/'STOP'
                    if not stop.exists():write(stop,dict(reason=data.get('reason','owned coordinator stop'),time=time.time()))
                    self.respond({'status':'stop_requested'});return
                if self.path!='/job':self.send_error(404);return
                gpu=data['gpu'];name=data['name'];job=data['job']
                if gpu not in (0,1) or Path(name).name!=name or not name.endswith('.json'):raise ValueError('Job name')
                dest=Path(job['output_directory']).resolve()
                if not dest.is_relative_to(root):raise ValueError('Job output root')
                p=root/'workers'/f'gpu{gpu}'/'inbox'/name
                if p.exists():
                    if read(p)!=job:raise ValueError('Conflicting job')
                else:write(p,job)
                self.respond({'status':'accepted'})
            except Exception as e:self.send_error(409,str(e))
        def log_message(self,*args):pass
    ThreadingHTTPServer((a.bind,a.port),Handler).serve_forever()

def mirror(peer,relative,archive):
    """All files are SHA checked; transaction validation is exposed last."""
    entries=peer.json('/manifest/'+quote(relative,safe='/'))
    entries.sort(key=lambda e:e['path'].endswith('/validation.json'))
    receipt=[]
    for e in entries:
        p=(archive/e['path']).resolve()
        if not p.is_relative_to(archive.resolve()):raise ValueError('Archive path escape')
        if p.exists():
            if sha(p)!=e['sha256']:raise ValueError('Existing archive hash mismatch')
        else:
            data=peer.call('/file/'+quote(e['path'],safe='/'))
            if hashlib.sha256(data).hexdigest()!=e['sha256'] or len(data)!=e['bytes']:raise ValueError('Transfer hash')
            p.parent.mkdir(parents=True,exist_ok=True);part=p.with_name(p.name+f'.{os.getpid()}.part')
            with part.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.link(part,p);part.unlink()
        receipt.append(e)
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--bind',required=True);p.add_argument('--port',type=int,default=18884);serve(p.parse_args())

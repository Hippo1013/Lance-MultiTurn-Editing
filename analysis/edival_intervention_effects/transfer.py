"""Authenticated, allowlisted server-to-server evidence transport; no local relay."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import hashlib
import os
import secrets
import shutil
import urllib.parse
import urllib.request
from .common import *


def mirror_files(m):
    paths={}
    for r in records_for(m,2)+records_for(m,3):
        for k in ('original','previous','native','target','generation_receipt'):
            x=r[k];paths[x['path']]=x['sha256']
    for b in m['benchmark']['baselines']:
        for k in ('original','previous','native'):
            x=b[k];paths[x['path']]=x['sha256']
        for call in b['calls']:
            for message in call['messages']:
                if isinstance(message['content'],list):
                    for x in message['content']:
                        if x['type']=='image_url':paths[x['evidence_path']]=x['jpeg_sha256']
    for call in m['benchmark']['packets']:
        for message in call['messages']:
            if isinstance(message['content'],list):
                for x in message['content']:
                    if x['type']=='image_url':paths[x['evidence_path']]=x['jpeg_sha256']
    return paths


def serve(root,port,token_file):
    root=Path(root);m=read(root/'manifest.json');allowed=mirror_files(m)
    allowed[str(root/'manifest.json')]=sha(root/'manifest.json')
    # Completed search and later score evidence are explicitly served under this new run root only.
    token=Path(token_file).read_text().strip()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.headers.get('Authorization')!='Bearer '+token:self.send_error(403);return
            path=Path(urllib.parse.unquote(self.path[1:])).resolve()
            if self.path=='/index':
                data=json.dumps(allowed).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
            allowed_extra=path.is_relative_to(root) and path.is_file() and not any(x in path.parts for x in ('locks',))
            if str(path) not in allowed and not allowed_extra:self.send_error(404);return
            try:
                size=path.stat().st_size;self.send_response(200);self.send_header('Content-Length',str(size));self.end_headers()
                with path.open('rb') as stream:shutil.copyfileobj(stream,self.wfile)
            except (BrokenPipeError,ConnectionResetError):pass
    ThreadingHTTPServer(('0.0.0.0',port),Handler).serve_forever()


def mirror(root,url,token,workers=8):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def download(path,dest,expected=None):
        if dest.exists():
            if expected:check(dest,expected)
            return
        req=urllib.request.Request(url+'/'+urllib.parse.quote(str(path),safe=''),headers={'Authorization':'Bearer '+token})
        dest.parent.mkdir(parents=True,exist_ok=True)
        part=dest.with_name(dest.name+'.partial')
        with urllib.request.urlopen(req,timeout=180) as src,part.open('xb') as dst:shutil.copyfileobj(src,dst)
        if expected:check(part,expected)
        os.link(part,dest);part.unlink()
    remote=DEFAULT_OUTPUT
    download(remote/'manifest.json',root/'manifest.json')
    m=read(root/'manifest.json');files=mirror_files(m)
    def item(pair):
        path,h=pair;path=Path(path)
        dest=root/'inputs/project'/path.relative_to(PROJECT)
        download(path,dest,h)
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(item,files.items()))
    write(root/'mirror.json',dict(status='passed',files=len(files),manifest_sha256=sha(root/'manifest.json'),at=now()))


def export_scores(root):
    root=Path(root);m=manifest(root);paths=set()
    for row in records_for(m,2)+records_for(m,3):
        for stage in ('if','cc'):
            path=result_path(root,stage,row)
            if not path.exists():raise RuntimeError(f'Missing export stage: {row["key"]}:{stage}')
            paths.add(path)
    for shard in (2,3):
        paths.add(root/'production'/f'card_{shard}.json')
        for folder in (root/'work'/f'if_shard_{shard}',root/'benchmark/approved_format'/f'card_{shard}',root/'benchmark'/f'card_{shard}'):
            paths.update(p for p in folder.rglob('*') if p.is_file() and 'locks' not in p.parts)
        for folder in (root/'jobs').glob(f'*_{shard}*'):
            state=read(folder/'state.json')
            if state['state']!='completed' or state.get('burn',{}).get('status')!='loaded':
                raise RuntimeError(f'Export requires terminal card jobs: {folder}')
            paths.update(p for p in folder.rglob('*') if p.is_file())
    for p in root.glob('*_host_1_checks.json'):paths.add(p)
    files={str(p.relative_to(root)):sha(p) for p in sorted(paths)}
    value=dict(protocol='effects-score-export-v1',manifest_sha256=sha(root/'manifest.json'),files=files,at=now())
    write(root/'score_export.json',value)
    print('Export files:',len(files))


def merge_scores(root,url,token):
    root=Path(root)
    def fetch(path):
        return urllib.request.urlopen(urllib.request.Request(url+'/'+urllib.parse.quote(str(path),safe=''),
            headers={'Authorization':'Bearer '+token}),timeout=180)
    with fetch(DEFAULT_OUTPUT/'score_export.json') as stream:index=json.load(stream)
    if index['protocol']!='effects-score-export-v1' or index['manifest_sha256']!=sha(root/'manifest.json'):
        raise RuntimeError('Score export manifest differs')
    def one(pair):
        rel,expected=pair;dest=root/rel
        if not dest.resolve().is_relative_to(root.resolve()):raise RuntimeError('Export escapes result root')
        if dest.exists():check(dest,expected);return
        dest.parent.mkdir(parents=True,exist_ok=True)
        fd,name=tempfile.mkstemp(prefix='.transfer-',dir=dest.parent)
        try:
            with os.fdopen(fd,'wb') as output,fetch(DEFAULT_OUTPUT/rel) as source:shutil.copyfileobj(source,output)
            check(name,expected);os.link(name,dest)
        finally:os.unlink(name)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,index['files'].items()))
    write(root/'transfers/from_host1.json',dict(status='passed',files=len(index['files']),source=url,
        manifest_sha256=index['manifest_sha256'],export=index,at=now()))
    print('Merged files:',len(index['files']))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','mirror','export','merge']);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--port',type=int,default=18881);p.add_argument('--url');p.add_argument('--token-file',type=Path);a=p.parse_args()
    if a.action=='export':export_scores(a.output)
    elif a.action=='serve':serve(a.output,a.port,a.token_file)
    elif a.action=='merge':merge_scores(a.output,a.url,a.token_file.read_text().strip())
    else:mirror(a.output,a.url,a.token_file.read_text().strip())

#!/usr/bin/env python3
"""Download pinned official model bytes, with resumable transport and digest checks."""
import argparse, concurrent.futures, hashlib, json, os, pathlib, time, urllib.request, ssl
from urllib.parse import quote

def copy_range(response, output, length, deadline, clock=time.monotonic):
    """Read available chunks so a trickling response cannot reset the total deadline."""
    copied=0
    while copied<length:
        if clock()>=deadline:raise TimeoutError('Range request exceeded wall-clock deadline')
        chunk=response.read1(min(64*1024,length-copied))
        if not chunk:raise IOError('Early end of range')
        output.write(chunk);copied+=len(chunk)
    return copied

def digest(path, git=False):
    h=hashlib.sha1() if git else hashlib.sha256()
    if git:h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=pathlib.Path,required=True);p.add_argument('--destination',type=pathlib.Path,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--cdn-map',type=pathlib.Path);p.add_argument('--proxy-url');p.add_argument('--range-mib',type=int,default=4);p.add_argument('--request-timeout',type=float,default=30);p.add_argument('--request-deadline',type=float,default=120);p.add_argument('--transport',choices=['modelscope','huggingface'],default='modelscope');a=p.parse_args()
    m=json.loads(a.manifest.read_text());a.destination.mkdir(parents=True,exist_ok=True)
    # ModelScope is only a transport: file identity comes from the pinned HF manifest.
    op=urllib.request.build_opener(urllib.request.ProxyHandler({'http':a.proxy_url,'https':a.proxy_url}) if a.proxy_url else (urllib.request.ProxyHandler({}) if a.transport=='modelscope' else urllib.request.ProxyHandler()), urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile='/etc/ssl/certs/ca-certificates.crt')))
    def transfer(f):
        name=f['rfilename']; path=a.destination/name;path.parent.mkdir(parents=True,exist_ok=True)
        lfs=f.get('lfs');expected=(lfs.get('sha256') or lfs.get('oid','').removeprefix('sha256:')) if lfs else f['blobId'];git=not bool(lfs);size=f.get('size')
        def valid(q):return q.is_file() and q.stat().st_size==size and digest(q,git)==expected
        if path.exists():
            if not valid(path):raise ValueError('Existing file differs: '+name)
            print(json.dumps({'state':'verified','file':name}),flush=True);return
        part=path.with_name(path.name+'.download.part')
        url=('https://modelscope.cn/models/'+m['repo']+'/resolve/master/' if a.transport=='modelscope' else 'https://huggingface.co/'+m['repo']+'/resolve/'+m['revision']+'/')+quote(name,safe='/')
        n=part.stat().st_size if part.exists() else 0
        if n>size:raise ValueError('Oversize partial: '+name)
        while n<size:
            for attempt in range(10):
                n=part.stat().st_size if part.exists() else 0
                end=min(size-1,n+a.range_mib*1024**2-1)
                request_url=url
                if a.cdn_map and a.cdn_map.exists():
                    routes=json.loads(a.cdn_map.read_text())
                    if routes.get('revision')!=m['revision']:raise ValueError('CDN revision differs')
                    if time.time()-routes.get('created_unix',0)<3600 and attempt%3!=2:request_url=routes['urls'].get(name,url)
                try:
                    req=urllib.request.Request(request_url,headers={'Range':f'bytes={n}-{end}'})
                    deadline=time.monotonic()+a.request_deadline
                    with op.open(req,timeout=a.request_timeout) as r:
                        if r.status!=206:raise ValueError('Server refused range: '+name)
                        if not r.headers.get('Content-Range','').startswith(f'bytes {n}-'):raise ValueError('Wrong range: '+name)
                        with part.open('ab') as out:
                            n+=copy_range(r,out,end-n+1,deadline)
                    break
                except Exception as e:
                    print(json.dumps({'state':'transport_error','file':name,'attempt':attempt,'error':str(e)}),flush=True)
                    if attempt==9:raise
                    time.sleep(2+attempt)
        if not valid(part):raise ValueError('Size/digest mismatch: '+name)
        part.replace(path)
        print(json.dumps({'state':'downloaded_verified','file':name,'bytes':size}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:list(pool.map(transfer,m['files']))
    receipt={'status':'verified','repo':m['repo'],'revision':m['revision'],'transport':('hf-cdn-with-modelscope-fallback' if a.cdn_map else a.transport),'proxy':a.proxy_url,'range_mib':a.range_mib,'request_timeout':a.request_timeout,'request_deadline':a.request_deadline,'files':len(m['files']),'bytes':sum(f.get('size',0) for f in m['files']),'completed_unix':time.time()}
    (a.destination/'download-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()

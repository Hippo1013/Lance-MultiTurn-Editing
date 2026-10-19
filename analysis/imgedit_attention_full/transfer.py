"""Task-only authenticated streaming transfer between the two data servers."""
import argparse,hmac,json,os,tarfile,urllib.request
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
PROJECT=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
PREFIXES=['outputs/attention_recollection/imgedit_semantic_20261012_v1','outputs/attention_analysis/imgedit_semantic_20261012_v1']
def serve(bind,token_path):
 token=token_path.read_text().strip()
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   if self.path!='/bundle' or not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):self.send_error(403);return
   self.send_response(200);self.send_header('Content-Type','application/x-tar');self.end_headers()
   with tarfile.open(fileobj=self.wfile,mode='w|') as tar:
    for prefix in PREFIXES:
     for p in sorted((PROJECT/prefix).rglob('*')):
      if p.is_file() and not p.is_symlink():tar.add(p,arcname=str(p.relative_to(PROJECT)),recursive=False)
  def log_message(self,*args):pass
 HTTPServer((bind,18813),Handler).serve_forever()
def fetch(url,token_path,destination):
 destination.mkdir(parents=True,exist_ok=False);count=0
 req=urllib.request.Request(url+'/bundle',headers={'Authorization':'Bearer '+token_path.read_text().strip()})
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=300) as response,tarfile.open(fileobj=response,mode='r|') as tar:
  for item in tar:
   rel=Path(item.name)
   if not item.isfile() or rel.is_absolute() or '..' in rel.parts or not any(str(rel).startswith(p+'/') for p in PREFIXES):raise ValueError('Unexpected archive entry')
   p=destination/rel;p.parent.mkdir(parents=True,exist_ok=True)
   with tar.extractfile(item) as source,p.open('xb') as target:
    import shutil;shutil.copyfileobj(source,target,1024*1024)
   assert p.stat().st_size==item.size;count+=1
 print(json.dumps({'status':'transferred_requires_manifest_validation','files':count}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['serve','fetch']);p.add_argument('--token',type=Path,required=True);p.add_argument('--bind');p.add_argument('--url');p.add_argument('--destination',type=Path);a=p.parse_args()
 if a.mode=='serve':serve(a.bind,a.token)
 else:fetch(a.url,a.token,a.destination)

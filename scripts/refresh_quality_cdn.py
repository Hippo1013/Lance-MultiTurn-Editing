#!/usr/bin/env python3
"""Refresh public official HF CDN transport URLs; never relay model bytes locally."""
import concurrent.futures,json,pathlib,subprocess,time,urllib.request
MODELS={'Qwen3.5-122B-A10B':'dc4d348443bc740c68e2d77492492c11606384d5','Qwen3.8-Flash-Next-FP8':'236dfdf285828023ca3bcd3f37366c58a3469b13'}
def refresh(name,rev):
 m=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/Qwen/{name}/revision/{rev}?blobs=true',timeout=30));assert m['sha']==rev
 def get(f):
  try:
   u=f'https://huggingface.co/Qwen/{name}/resolve/{rev}/'+f['rfilename'];r=urllib.request.urlopen(urllib.request.Request(u,method='HEAD'),timeout=30);return f['rfilename'],r.geturl()
  except Exception:return f['rfilename'],None
 with concurrent.futures.ThreadPoolExecutor(8) as pool:urls=dict(pool.map(get,[f for f in m['siblings'] if f.get('lfs')]))
 urls={k:v for k,v in urls.items() if v};data=json.dumps({'repo':'Qwen/'+name,'revision':rev,'created_unix':time.time(),'urls':urls}).encode()
 cmd='umask 077; cat > /home/chs/download_jobs/'+name+'.cdn.json.tmp && mv /home/chs/download_jobs/'+name+'.cdn.json.tmp /home/chs/download_jobs/'+name+'.cdn.json'
 subprocess.run(['ssh','-o','ConnectTimeout=12','a100',cmd],input=data,check=True,timeout=90);print(name,'public CDN routes refreshed',len(urls),flush=True)
if __name__=='__main__':
 while True:
  for n,r in MODELS.items():
   try:refresh(n,r)
   except Exception as e:print(n,type(e).__name__,flush=True)
  time.sleep(900)

"""Create an isolated, pilot-gated 768 square observation runtime."""
import hashlib,json,shutil
from common import PROJECT,TASK,sha

def main():
    source=PROJECT/'runtime/edival_semantic_20261009_v2_r2';target=PROJECT/'runtime'/(TASK+'_r2')
    previous=json.loads((source/'recollection_manifest.json').read_text())
    for name,digest in previous['files'].items():
        if name.endswith(('.py','.json')) and sha(source/name)!=digest:raise ValueError(('Changed source runtime',name))
    if target.exists():raise FileExistsError(target)
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc','recollection_manifest.json'))
    p=target/'src/lance_mice/cache_semantics.py';s=p.read_text();assert 'nv!=1024' in s
    s=s.replace('nv!=1024','nv not in (1024,2304)').replace('[0,1025]','[0,nv+1]').replace('range(1,1025)','range(1,nv+1)').replace('pinned 512px layout','pinned 512px warmup or pilot-gated 768px square layout');p.write_text(s)
    manifest={'base':str(source),'base_manifest_sha256':sha(source/'recollection_manifest.json'),'observation_format':'target-token-region-stats-v2','target_query_layout':2304,'status':'requires real pilot','files':{str(p.relative_to(target)):sha(p) for p in target.rglob('*') if p.is_file()}}
    (target/'recollection_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()

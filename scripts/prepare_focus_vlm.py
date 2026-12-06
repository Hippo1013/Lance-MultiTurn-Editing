#!/usr/bin/env python3
"""Download the pinned official selector checkpoint without touching Lance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import ssl
import urllib.request
from urllib.parse import quote

REPO = 'Qwen/Qwen3.8-Flash-Next-FP8'
REVISION = '236dfdf285828023ca3bcd3f37366c58a3469b13'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--transport',choices=('huggingface','modelscope'),default='huggingface')
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError('workers must be 1..32')
    os.environ.setdefault('SSL_CERT_FILE', '/etc/ssl/certs/ca-certificates.crt')
    os.environ.setdefault('REQUESTS_CA_BUNDLE', '/etc/ssl/certs/ca-certificates.crt')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','120')
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','120')
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    import httpx
    def retry_network(operation,label):
        for attempt in range(1,4):
            try:
                return operation()
            except (OSError,httpx.HTTPError) as exc:
                print(json.dumps(dict(state='network_retry',file=label,attempt=attempt,error=type(exc).__name__)),flush=True)
                if attempt==3:raise
                time.sleep(2**attempt)
    info = retry_network(lambda:HfApi().model_info(REPO, revision=REVISION, files_metadata=True),'official_manifest')
    if info.sha != REVISION:
        raise ValueError('Model revision changed')
    if shutil.disk_usage(args.destination.parent).free < 240*1024**3:
        raise ValueError('Less than 240 GiB free for model download')
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    start = time.time()
    print(json.dumps(dict(state='downloading', repo=REPO, revision=REVISION,
                         bytes=sum(x.size or 0 for x in info.siblings))), flush=True)
    if args.transport=='huggingface':
        snapshot_download(REPO, revision=REVISION, local_dir=args.destination, max_workers=args.workers)
    else:
        # Qwen's own ModelScope repository is a transport only. Trust the
        # pinned HF revision's LFS digests, not a mutable mirror manifest.
        args.destination.mkdir(parents=True,exist_ok=True)
        def transfer(item):
            target=args.destination/item.rfilename
            if not target.resolve().is_relative_to(args.destination.resolve()):
                raise ValueError('Out-of-root model file')
            if not item.lfs:
                hf_hub_download(REPO,item.rfilename,revision=REVISION,local_dir=args.destination)
                return
            expected=item.lfs.sha256
            if target.is_file() and target.stat().st_size==item.size:
                digest=hashlib.sha256()
                with target.open('rb') as stream:
                    for chunk in iter(lambda:stream.read(8*1024**2),b''):digest.update(chunk)
                if digest.hexdigest()==expected:
                    print(json.dumps(dict(state='verified_existing',file=item.rfilename)),flush=True)
                    return
                raise ValueError(f'Existing model file checksum mismatch: {item.rfilename}')
            staged=target.with_name(target.name+'.modelscope.part')
            digest=hashlib.sha256();size=0;started=time.time()
            if staged.exists():
                with staged.open('rb') as stream:
                    for chunk in iter(lambda:stream.read(8*1024**2),b''):
                        digest.update(chunk);size+=len(chunk)
                if size>item.size:raise ValueError('Oversized interrupted model transfer')
            if size==item.size:
                if digest.hexdigest()!=expected:raise ValueError('Interrupted complete model file checksum mismatch')
                staged.replace(target)
                return
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),
                urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=os.environ['SSL_CERT_FILE'])))
            url='https://modelscope.cn/models/'+REPO+'/resolve/master/'+quote(item.rfilename,safe='/')
            target.parent.mkdir(parents=True,exist_ok=True)
            request=urllib.request.Request(url,headers={'Range':f'bytes={size}-'} if size else {})
            with opener.open(request,timeout=120) as response:
                if size and response.status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {size}-'):
                        raise ValueError('Incorrect resume range')
                    mode='ab'
                elif response.status==200:
                    mode='wb';size=0;digest=hashlib.sha256()
                else:
                    raise ValueError('Unexpected ModelScope transfer status')
                with staged.open(mode) as stream:
                    for chunk in iter(lambda:response.read(8*1024**2),b''):
                        stream.write(chunk);digest.update(chunk);size+=len(chunk)
            if size!=item.size or digest.hexdigest()!=expected:
                raise ValueError(f'ModelScope bytes differ from pinned HF file: {item.rfilename}')
            staged.replace(target)
            print(json.dumps(dict(state='downloaded_verified',file=item.rfilename,bytes=size,seconds=time.time()-started)),flush=True)
        with ThreadPoolExecutor(args.workers) as executor:
            list(executor.map(lambda item:retry_network(lambda:transfer(item),item.rfilename),info.siblings))
    files = {}
    for item in info.siblings:
        path = args.destination/item.rfilename
        if not path.is_file() or (item.size is not None and path.stat().st_size != item.size):
            raise ValueError(f'Incomplete model file: {item.rfilename}')
        files[item.rfilename] = dict(bytes=path.stat().st_size, lfs_sha256=(item.lfs.sha256 if item.lfs else None))
    result = dict(status='downloaded', repo=REPO, revision=REVISION, destination=str(args.destination),
                  transport=args.transport,lfs_sha256_verified=(args.transport=='modelscope'),
                  files=files, started=start, seconds=time.time()-start)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    staging=args.receipt.with_suffix('.json.part')
    staging.write_text(json.dumps(result, indent=2)+'\n')
    staging.replace(args.receipt)
    print(json.dumps(dict(status=result['status'], files=len(files), seconds=result['seconds'])), flush=True)


if __name__ == '__main__':
    main()

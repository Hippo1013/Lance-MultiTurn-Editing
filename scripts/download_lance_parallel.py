#!/usr/bin/env python3
"""Download the fixed image-edit components using resumable concurrent ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import ssl
import threading
import time
import urllib.request
from urllib.parse import quote
from download_quality_judges import copy_range, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--direct-cdn', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    context = ssl.create_default_context(cafile='/etc/ssl/certs/ca-certificates.crt')
    local = threading.local()
    def opener():
        if not hasattr(local, 'opener'):
            local.opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': 'http://127.0.0.1:7891'}),
                urllib.request.HTTPSHandler(context=context))
        return local.opener
    def direct_opener():
        if not hasattr(local, 'direct'):
            local.direct = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                urllib.request.HTTPSHandler(context=context))
        return local.direct
    tasks, handles = [], []
    for row in manifest['files']:
        path = args.destination / row['rfilename']
        if path.exists(): continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + '.download.part')
        journal = part.with_name(part.name + '.ranges.jsonl')
        size = row['size']
        if journal.exists():
            lines = journal.read_text().splitlines()
            header = json.loads(lines[0]); completed = {json.loads(line)['start'] for line in lines[1:] if line.strip()}
        else:
            header = dict(prefix=part.stat().st_size if part.exists() else 0, size=size, chunk=4 * 1024**2)
            journal.write_text(json.dumps(header) + '\n'); completed = set()
        if header['size'] != size: raise ValueError('Download manifest changed')
        fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o600)
        handles.append((fd, path, part, journal, row))
        route = 'https://huggingface.co/' + manifest['repo'] + '/resolve/' + manifest['revision'] + '/' + quote(row['rfilename'], safe='/')
        with opener().open(urllib.request.Request(route, headers={'Range': 'bytes=0-0'}), timeout=30) as response:
            cdn = response.geturl()
        for start in range(header['prefix'], size, header['chunk']):
            if start not in completed: tasks.append((fd, row['rfilename'], journal, start, min(size - 1, start + header['chunk'] - 1), cdn, route))
    lock = threading.Lock()
    def transfer(task):
        fd, name, journal, start, end, cdn, route = task
        for attempt in range(12):
            try:
                request = urllib.request.Request(cdn if attempt % 3 != 2 else route, headers={'Range': f'bytes={start}-{end}'})
                client = direct_opener() if args.direct_cdn and attempt % 3 != 2 else opener()
                with client.open(request, timeout=30) as response:
                    if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                        raise ValueError('Wrong response range')
                    buffer = io.BytesIO()
                    copy_range(response, buffer, end - start + 1, time.monotonic() + 120)
                data = buffer.getvalue(); offset = 0
                while offset < len(data): offset += os.pwrite(fd, data[offset:], start + offset)
                with lock:
                    with journal.open('a') as stream: stream.write(json.dumps(dict(start=start)) + '\n')
                return end - start + 1
            except Exception as error:
                if attempt == 11: raise RuntimeError(f'Range download failed: {name} offset {start}: {type(error).__name__}') from None
                time.sleep(min(15, 1 + attempt))
    copied = 0; started = time.monotonic(); last = started
    with ThreadPoolExecutor(args.workers) as executor:
        futures = [executor.submit(transfer, task) for task in tasks]
        for future in as_completed(futures):
            copied += future.result()
            if time.monotonic() - last > 10:
                print(json.dumps(dict(state='downloading', newly_copied_bytes=copied,
                    mib_per_second=round(copied / 1024**2 / (time.monotonic() - started), 2))), flush=True)
                last = time.monotonic()
    for fd, path, part, journal, row in handles:
        os.fsync(fd); os.close(fd)
        lfs = row.get('lfs') or {}
        expected = lfs.get('sha256') or lfs.get('oid', '').removeprefix('sha256:') or row.get('blobId')
        if part.stat().st_size != row['size'] or digest(part, git=not bool(lfs)) != expected:
            raise ValueError('Final fixed-version digest mismatch: ' + row['rfilename'])
        part.replace(path); journal.unlink()
        print(json.dumps(dict(state='downloaded_verified', file=row['rfilename'], bytes=row['size'])), flush=True)
    for row in manifest['files']:
        path = args.destination / row['rfilename']; lfs = row.get('lfs') or {}
        expected = lfs.get('sha256') or lfs.get('oid', '').removeprefix('sha256:') or row.get('blobId')
        if path.stat().st_size != row['size'] or digest(path, git=not bool(lfs)) != expected:
            raise ValueError('Fixed-version file mismatch: ' + row['rfilename'])
    receipt = dict(status='verified', repo=manifest['repo'], revision=manifest['revision'],
        files=len(manifest['files']), bytes=sum(row['size'] for row in manifest['files']),
        transport='huggingface-concurrent-ranges-direct-cdn' if args.direct_cdn else 'huggingface-concurrent-ranges',
        completed_unix=time.time())
    (args.destination / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__': main()

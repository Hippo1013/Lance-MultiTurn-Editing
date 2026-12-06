#!/usr/bin/env python3
"""Prepare, run, validate and browse the custom ten-set, with no automatic scoring."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from lance_mice.custom10 import (OFFICIAL_COMMIT, OFFICIAL_SOURCE, SYSTEM_PROMPT, SYSTEM_SHA256,
                                PROTOCOLS, build_dataset_file, dataset_manifest, read, sha, settings, validate_session)
from lance_mice.protocol import digest


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + '.part')
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    staged.replace(path)


def source_identity():
    files = [Path(__file__).relative_to(PROJECT), Path('web/custom10-review.html'),
             Path('scripts/run_custom10_worker.sh')]
    files += [Path('src/lance_mice') / (name + '.py') for name in
              ('__init__', 'protocol', 'settings', 'backend', 'images', 'dataset',
               'runner', 'omni_pipeline', 'custom10', 'custom10_pipeline')]
    return {str(p): sha(PROJECT / p) for p in files}


def prepare(args):
    from lance_mice.runner import model_identity
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = dataset_manifest(args.dataset)
    plan = dict(version='custom10-official-system-v1', dataset=dataset, runtime=source_identity(),
                model=str(args.model.resolve()), model_files=model_identity(args.model),
                system=dict(text=SYSTEM_PROMPT, sha256=SYSTEM_SHA256, source=OFFICIAL_SOURCE,
                            commit=OFFICIAL_COMMIT),
                protocols={m: settings(m).identity() for m in PROTOCOLS},
                execution_order=list(range(1, 11)),
                sampling='One first output per turn; same sample/turn seeds across protocols; own generated histories',
                evaluation='Human visual inspection only; no automatic scoring or attention collection')
    plan['fingerprint'] = digest(plan)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', plan)
    for mode in PROTOCOLS:
        spec = dict(experiment=plan['fingerprint'], protocol=mode, settings=settings(mode).identity())
        write(args.output / mode / 'run.json', dict(fingerprint=digest(spec), **spec))
    print(json.dumps(dict(status='prepared', sessions=20, output_images=66,
                          fingerprint=plan['fingerprint']), ensure_ascii=False))


def checked_plan(args):
    plan = read(args.output / 'plan.json')
    identity = {k: v for k, v in plan.items() if k != 'fingerprint'}
    if digest(identity) != plan['fingerprint'] or source_identity() != plan['runtime']:
        raise ValueError('Manifest or frozen runtime changed')
    if dataset_manifest(Path(plan['dataset']['root'])) != plan['dataset']:
        raise ValueError('Dataset changed')
    if plan['system']['sha256'] != SYSTEM_SHA256:
        raise ValueError('System prompt changed')
    for mode in PROTOCOLS:
        spec = dict(experiment=plan['fingerprint'], protocol=mode, settings=settings(mode).identity())
        if digest(read(args.output / mode / 'run.json')) != digest(dict(fingerprint=digest(spec), **spec)):
            raise ValueError('Protocol run identity changed')
    return plan


def run(args):
    if args.protocol == 'both':
        gpus = args.gpus.split(',')
        if len(gpus) != 2 or len(set(gpus)) != 2:
            raise ValueError('Both protocols need two distinct GPUs')
        children = []
        try:
            for mode, gpu in zip(PROTOCOLS, gpus):
                command = [sys.executable, str(Path(__file__)), 'run', '--output', str(args.output),
                           '--protocol', mode, '--gpus', gpu, '--samples', args.samples]
                if args.resume:
                    command.append('--resume')
                children.append(subprocess.Popen(command))
            codes = [child.wait() for child in children]
            if any(codes):
                raise RuntimeError(f'Worker exit codes: {codes}')
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        return
    if ',' in args.gpus:
        raise ValueError('One protocol worker uses one GPU')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    plan = checked_plan(args)
    from lance_mice.backend import OmniBackend
    from lance_mice.dataset import Sample
    from lance_mice.runner import model_identity, run_session
    model = Path(plan['model'])
    if model_identity(model) != plan['model_files']:
        raise ValueError('Model files changed')
    mode = args.protocol
    chosen = plan['execution_order'] if args.samples == 'all' else [int(x) for x in args.samples.split(',')]
    if len(set(chosen)) != len(chosen) or any(i not in range(1, 11) for i in chosen):
        raise ValueError('Invalid sample selection')
    root = args.output / mode
    backend = None
    with (root / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state='starting', pid=os.getpid(), gpu=args.gpus, samples=chosen, completed=[])
        write(root / 'status.json', status)
        try:
            backend = OmniBackend(model, settings(mode), audit=True,
                                  pipeline_class='lance_mice.custom10_pipeline.Custom10LancePipeline')
            for sample_id in chosen:
                item = next(x for x in plan['dataset']['samples'] if x['id'] == sample_id)
                status.update(state='running', current_sample=sample_id)
                write(root / 'status.json', status)
                sample = Sample('custom10', str(sample_id),
                                Path(plan['dataset']['root']) / item['source_image'],
                                tuple(item['instructions']))
                run_session(sample, root, settings(mode), backend,
                            run_id=read(root / 'run.json')['fingerprint'], resume=args.resume,
                            max_turns=len(item['instructions']))
                validate_session(args.output, item, mode)
                status['completed'].append(sample_id)
                write(root / 'status.json', status)
                print(f'COMPLETE {mode} sample={sample_id} turns={len(item["instructions"])}', flush=True)
            status.update(state='completed', current_sample=None)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc))
            raise
        finally:
            if backend is not None:
                backend.close()
            status['finished_at'] = time.time()
            write(root / 'status.json', status)


def validate(args):
    plan = checked_plan(args)
    chosen = range(1, 11) if args.samples == 'all' else [int(x) for x in args.samples.split(',')]
    modes = list(PROTOCOLS) if args.protocol == 'both' else [args.protocol]
    totals = {}
    for mode in modes:
        totals[mode] = sum(validate_session(args.output, item, mode)
                           for item in plan['dataset']['samples'] if item['id'] in chosen)
    receipt = dict(status='passed', modes=totals, sessions_per_mode=len(chosen),
                   total_images=sum(totals.values()), experiment=plan['fingerprint'], time=time.time())
    if args.samples == 'all' and args.protocol == 'both':
        if totals != {'bare': 33, 'chat': 33}:
            raise ValueError(totals)
        write(args.output / 'validation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def catalog(output):
    plan = read(output / 'plan.json')
    items, counts, statuses = [], {m: 0 for m in PROTOCOLS}, {}
    for mode in PROTOCOLS:
        path = output / mode / 'status.json'
        statuses[mode] = read(path) if path.exists() else dict(state='prepared')
    for original in plan['dataset']['samples']:
        item = {**original, 'variants': {}}
        for mode in PROTOCOLS:
            directory = output / mode / 'custom10' / str(item['id'])
            images = [f'/image/source/{item["id"]}/0']
            for turn in range(1, len(item['instructions']) + 1):
                exists = (directory / f'turn_{turn}.png').is_file() and (directory / f'turn_{turn}.json').is_file()
                images.append(f'/image/{mode}/{item["id"]}/{turn}' if exists else None)
                counts[mode] += int(exists)
            item['variants'][mode] = images
        items.append(item)
    return dict(samples=items, counts=counts, statuses=statuses,
                validation=read(output / 'validation.json') if (output / 'validation.json').exists() else None)


def serve(args):
    plan = checked_plan(args)
    page = (PROJECT / 'web/custom10-review.html').read_bytes()
    images = {}
    for item in plan['dataset']['samples']:
        images[f'/image/source/{item["id"]}/0'] = Path(plan['dataset']['root']) / item['source_image']
        for mode in PROTOCOLS:
            for turn in range(1, len(item['instructions']) + 1):
                images[f'/image/{mode}/{item["id"]}/{turn}'] = args.output / mode / 'custom10' / str(item['id']) / f'turn_{turn}.png'
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(False)
        def do_HEAD(self):
            self.respond(True)
        def respond(self, head):
            route = urlsplit(self.path).path
            path = None
            if route == '/':
                body, mime = page, 'text/html; charset=utf-8'
            elif route == '/api/catalog':
                body, mime = json.dumps(catalog(args.output), ensure_ascii=False).encode(), 'application/json; charset=utf-8'
            elif route in images and images[route].is_file():
                path, mime = images[route], 'image/png'
                body = None
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(path.stat().st_size if path else len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            if not head:
                try:
                    if path:
                        with path.open('rb') as stream:
                            shutil.copyfileobj(stream, self.wfile)
                    else:
                        self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
            break
        except OSError as exc:
            if exc.errno != 98:
                raise
    else:
        raise RuntimeError('No free review port')
    write(args.output / 'viewer.json', dict(host='127.0.0.1', port=port, pid=os.getpid()))
    print(f'REVIEW http://127.0.0.1:{port}', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build-dataset', 'prepare', 'run', 'validate', 'serve'))
    parser.add_argument('--dataset', type=Path, default=Path('/home/chs/dataset/custom-history-10-v1'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', type=Path, default=Path('/home/chs/model/Lance'))
    parser.add_argument('--protocol', choices=('bare', 'chat', 'both'), default='both')
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--samples', default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--port', type=int, default=8775)
    args = parser.parse_args()
    if args.command == 'build-dataset':
        path = build_dataset_file(args.dataset)
        dataset = dataset_manifest(args.dataset)
        print(json.dumps(dict(dataset=str(path), sha256=sha(path), sessions=dataset['sessions'],
                              turns=dataset['turns']), ensure_ascii=False))
        return
    if args.output is None:
        parser.error('--output is required for this command')
    globals()[args.command](args)


if __name__ == '__main__':
    main()

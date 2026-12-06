#!/usr/bin/env python3
"""Read-only, CPU-only viewer for the completed alpha 2/5/10 focus runs."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PROJECT = Path('/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal')
WEB = Path(__file__).resolve().parent.parent / 'web'


def read(path):
    return json.loads(path.read_text())


class Catalog:
    def __init__(self, configuration):
        config = read(configuration)
        dataset = read(Path(config['data']) / 'dataset.json')
        self.samples = {s['session_id']: s for s in dataset['samples']}
        self.folders = {}
        for group in ('alpha2', 'alpha5', 'alpha10', 'baseline'):
            roots = []
            for run in config['groups'][group]:
                run = Path(run)
                roots.extend([run / 'results'] if (run / 'results').is_dir()
                             else sorted(run.glob('hosts/*/*/results')))
            for sid, sample in self.samples.items():
                matches = [r / sid for r in roots if (r / sid / 'turn_1.json').is_file()]
                if len(matches) != 1:
                    raise ValueError(f'{group}/{sid}: expected one result chain, got {len(matches)}')
                folder = matches[0]
                required = ['turn_0_input.png'] + [f'turn_{t}.{ext}' for t in range(1, len(sample['instructions']) + 1) for ext in ('png', 'json')]
                if any(not (folder / name).is_file() for name in required):
                    raise ValueError(f'Incomplete result chain: {group}/{sid}')
                self.folders[group, sid] = folder
        self.manifest = dict(schema='quality-focus-viewer-v1', fingerprint=dataset['fingerprint'],
                             groups=['alpha2', 'alpha5', 'alpha10'],
                             comparison_group='baseline',
                             sessions=[dict(id=sid, dataset=s['dataset'], name=s['id'], turns=len(s['instructions'])) for sid, s in self.samples.items()],
                             sessions_per_group=len(self.samples), turns_per_group=sum(len(s['instructions']) for s in self.samples.values()))

    @lru_cache(maxsize=32)
    def baseline(self, sid):
        sample = self.samples[sid]
        folder = self.folders['baseline', sid]
        sizes = [sample['source_size']]
        source_hash = None
        for t, instruction in enumerate(sample['instructions'], 1):
            meta = read(folder / f'turn_{t}.json')
            if meta['turn'] != t or meta['instruction'] != instruction:
                raise ValueError(f'Instruction mismatch: baseline/{sid}/{t}')
            sizes.append(meta['backend']['size'])
            if t == 1:
                source_hash = meta['input_hashes'][0]
        return dict(image_sizes=sizes, source_hash=source_hash)

    @lru_cache(maxsize=32)
    def session(self, group, sid):
        if group not in self.manifest['groups']:
            raise KeyError(group)
        folder = self.folders[group, sid]
        sample = self.samples[sid]
        instructions = sample['instructions']
        turns = []
        image_sizes = [sample['source_size']]
        baseline = self.baseline(sid)
        for t, instruction in enumerate(instructions, 1):
            meta = read(folder / f'turn_{t}.json')
            if meta['turn'] != t or meta['instruction'] != instruction:
                raise ValueError(f'Instruction mismatch: {group}/{sid}/{t}')
            if t == 1 and meta['input_hashes'][0] != baseline['source_hash']:
                raise ValueError(f'Baseline source image mismatch: {group}/{sid}')
            backend = meta['backend']
            image_sizes.append(backend['size'])
            if backend['intervention']['config']['alpha'] != int(group[5:]):
                raise ValueError(f'Alpha mismatch: {group}/{sid}/{t}')
            selection = backend['focus_selection']
            focus = selection['focus']
            for image in focus['images']:
                assert 0 <= int(image['image_id'][1:]) < t
                for box in image['boxes']:
                    x0, y0, x1, y1 = box
                    assert 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000
            for text in focus['texts']:
                ti = int(text['instruction_id'][1:])
                assert 1 <= ti <= t
                for span in text['spans']:
                    assert 0 <= span['start'] < span['end'] <= len(instructions[ti-1])
                    assert instructions[ti-1][span['start']:span['end']] == span['quote']
            # Use the exact selection passed to Lance, including explicit repair provenance.
            repair = selection.get('selection_repair') or backend.get('selection_repair')
            turns.append(dict(turn=t, focus=focus, repaired=bool(repair)))
        return dict(id=sid, group=group, instructions=instructions, turns=turns, image_sizes=image_sizes,
                    baseline_image_sizes=baseline['image_sizes'])

    def image(self, group, sid, index):
        if not 0 <= index <= len(self.samples[sid]['instructions']):
            raise KeyError(index)
        return self.folders[group, sid] / ('turn_0_input.png' if index == 0 else f'turn_{index}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', type=Path, default=PROJECT.parent.parent / 'viewer-state/quality-focus-8843/configuration.json')
    parser.add_argument('--web', type=Path, default=WEB)
    parser.add_argument('--port', type=int, default=8843)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    catalog = Catalog(args.configuration)
    if args.check:
        repaired = {g: 0 for g in catalog.manifest['groups']}
        for group, sid in catalog.folders:
            if group == 'baseline':
                catalog.baseline(sid)
            else:
                repaired[group] += sum(t['repaired'] for t in catalog.session(group, sid)['turns'])
        print(json.dumps(dict(status='passed', sessions_per_group=catalog.manifest['sessions_per_group'],
                              turns_per_group=catalog.manifest['turns_per_group'], repaired_turns=repaired,
                              baseline_sessions=len(catalog.samples))))
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, mime, status=200, cache='no-cache'):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', cache)
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            url = urlsplit(self.path)
            q = parse_qs(url.query)
            try:
                assets = {'/': ('quality-focus-review.html', 'text/html; charset=utf-8'),
                          '/app.js': ('quality-focus-review.js', 'text/javascript; charset=utf-8'),
                          '/style.css': ('quality-focus-review.css', 'text/css; charset=utf-8')}
                if url.path in assets:
                    name, mime = assets[url.path]
                    return self.send((args.web / name).read_bytes(), mime)
                if url.path == '/api/manifest':
                    data = catalog.manifest
                elif url.path == '/api/session':
                    data = catalog.session(q['group'][0], q['id'][0])
                elif url.path == '/image':
                    path = catalog.image(q['group'][0], q['id'][0], int(q['index'][0]))
                    return self.send(path.read_bytes(), 'image/png', cache='private, max-age=86400')
                else:
                    return self.send(b'Not found', 'text/plain', 404)
                return self.send(json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
            except (KeyError, IndexError, ValueError, FileNotFoundError):
                return self.send(b'Not found', 'text/plain', 404)

    print(f'http://127.0.0.1:{args.port}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Read-only browser for the eight native-protocol sample evaluations."""
import argparse
import base64
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import statistics
import time
import urllib.parse

RUN = Path('/home/chs/umm_image_edit/outputs/quality_native_pilot_20261030_v1')
HTML = Path(__file__).resolve().parent.parent / 'web/quality-native-review.html'
VIEWER_MANIFEST = Path('/home/chs/umm_image_edit/viewer-state/quality-native-pilot-20261030/manifest.json')


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def payload(number):
    folder = RUN / 'requests' / f'{number:04d}'
    with gzip.open(folder / 'request.json.gz', 'rt') as f:
        return json.load(f)


def parts(request):
    for message in request.get('messages', request.get('input', [])):
        for part in message.get('content', []):
            yield part


def summary():
    manifest = load(VIEWER_MANIFEST)
    sessions = []
    for session in manifest['sessions']:
        ds = session['dataset']
        folder = RUN / 'results' / ds
        files = {p.name: load(p) for p in folder.glob('*.json') if p.name != 'started.json'}
        if (folder / 'metrics.jsonl').exists():
            files['metrics.jsonl'] = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line.strip()]
        if (folder / 'result.jsonl').exists():
            files['result.jsonl'] = load(folder / 'result.jsonl')
        if ds == 'lme':
            files['native-results.json'] = load(RUN / 'native/lme/judge/results.json')
        sessions.append({k: session[k] for k in ['dataset', 'id', 'session_id', 'turn_count', 'instructions', 'images', 'assets', 'annotation']} | {'result_files': files, 'completed': (folder / 'completion.json').exists()})
    requests = []
    for p in sorted((RUN / 'requests').glob('*/receipt.json')):
        receipt = load(p)
        if receipt.get('status') == 502 and 'HTTPError 400' in receipt.get('error', '') and not (p.parent / 'response.json').exists():
            # These archived requests failed schema validation before inference.
            continue
        response = load(p.parent / 'response.json', {})
        if 'choices' in response:
            content = response['choices'][0].get('message', {}).get('content', '')
        else:
            content = '\n'.join(part.get('text', '') for item in response.get('output', []) for part in item.get('content', []) if part.get('type') == 'output_text')
        requests.append(receipt | {'content': content, 'usage': response.get('usage'), 'finish_reason': response.get('choices', [{}])[0].get('finish_reason'), 'response_status': response.get('status')})
    for dataset in ['mse', 'weave', 'lme', 'mice']:
        group = [r for r in requests if r['native_context']['dataset'] == dataset]
        for index, record in enumerate(group):
            ctx = record['native_context']
            if dataset == 'mice':
                record.update(turn=ctx.get('turn'), metric=ctx.get('metric'))
            elif dataset == 'mse':
                image_count = sum(part.get('type') == 'input_image' for part in parts(payload(record['number'])))
                record.update(turn=image_count-1, metric='指令遵循 / 一致性')
            elif dataset == 'weave' and len(group) == 15 and (RUN / 'results/weave/completion.json').exists():
                record.update(turn=index//3+1, metric=['KP', 'VC', 'IQ'][index%3])
            elif dataset == 'lme' and len(group) == 20 and (RUN / 'results/lme/completion.json').exists():
                text = ' '.join(part.get('text', '') for part in parts(payload(record['number'])))
                record.update(turn=index%10+1, metric='崩溃判定' if index>=10 else '画质检查' if 'Rate ONLY the visual quality' in text else '编辑成功评估')
    telemetry = []
    p = RUN / 'gpu-telemetry.jsonl'
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                telemetry.append(json.loads(line))
            except ValueError:
                pass
    stats = []
    if requests:
        start = min(r['started_unix'] for r in requests)
        end = max(r.get('completed_unix', time.time()) for r in requests)
        cards = {}
        for sample in telemetry:
            if not start <= sample['unix'] <= end:
                continue
            for line in sample['csv'].splitlines():
                values = [x.strip() for x in line.split(',')]
                if len(values) != 6:
                    continue
                card = cards.setdefault(values[0], {'util': [], 'memory': []})
                card['util'].append(float(values[2]))
                card['memory'].append(float(values[3]) / 1024)
        for number, card in sorted(cards.items()):
            stats.append({'卡号': number, '平均利用率 %': round(statistics.fmean(card['util']), 2), '峰值利用率 %': max(card['util']), '峰值显存 GiB': round(max(card['memory']), 3), '采样数': len(card['util'])})
    return {'manifest_sha256': load(RUN / 'manifest-identity.json'), 'sessions': sessions, 'requests': requests, 'model_stage': load(RUN / 'model-stage.json', {'state': 'preparing'}), 'validation': load(RUN / 'validation.json'), 'gpu_latest': telemetry[-1] if telemetry else None, 'gpu_statistics': stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8838)
    a = parser.parse_args()
    manifest = load(VIEWER_MANIFEST)
    allowed = {p for s in manifest['sessions'] for p in s['images']}
    allowed.update(p['absolute_path'] for s in manifest['sessions'] for p in s['assets'])
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def send(self, data, content_type='application/json; charset=utf-8', code=200):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            try:
                if url.path == '/':
                    return self.send(HTML.read_bytes(), 'text/html; charset=utf-8')
                if url.path == '/api/native':
                    return self.send(json.dumps(summary(), ensure_ascii=False).encode())
                if url.path == '/image':
                    path = urllib.parse.parse_qs(url.query)['path'][0]
                    assert path in allowed
                    return self.send(Path(path).read_bytes(), mimetypes.guess_type(path)[0] or 'image/png')
                if url.path.startswith('/api/request/'):
                    number = int(url.path.rsplit('/', 1)[-1])
                    request = payload(number)
                    img = 0
                    for part in parts(request):
                        if part.get('type') in ['image_url', 'input_image']:
                            part.clear()
                            part.update(type='native_image', url=f'/request-image/{number}/{img}')
                            img += 1
                    response = load(RUN / 'requests' / f'{number:04d}' / 'response.json')
                    return self.send(json.dumps({'request': request, 'response': response}, ensure_ascii=False).encode())
                if url.path.startswith('/request-image/'):
                    _, _, number, index = url.path.split('/')
                    urls = []
                    for part in parts(payload(int(number))):
                        if part.get('type') == 'image_url':
                            urls.append(part['image_url']['url'])
                        elif part.get('type') == 'input_image':
                            urls.append(part['image_url'])
                    value = urls[int(index)]
                    mime, data = value.split(',', 1)
                    return self.send(base64.b64decode(data), mime.split(';')[0][5:])
                return self.send(b'Not found', 'text/plain', 404)
            except (KeyError, ValueError, AssertionError, FileNotFoundError):
                return self.send(b'Not found', 'text/plain', 404)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()

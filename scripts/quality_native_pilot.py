#!/usr/bin/env python3
"""Eight existing sessions evaluated by the original benchmark implementations.

The adapter only maps files, configures a local model endpoint and records transport.
Upstream prompts, image encoders, decision rules and parsers execute unchanged.
"""
from __future__ import annotations
import argparse
import ast
import base64
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace, ModuleType
import urllib.error
import urllib.request

ROOT = Path('/home/chs')
RUN = ROOT / 'outputs/quality_native_pilot_20261030_v1'
DATA = ROOT / 'dataset/优质评测样本'
SOURCES = ROOT / 'tools/native-evaluator-sources'
OLD = ROOT / 'outputs/quality_judge_pilot_20261029_v1'
UPSTREAM = 'http://127.0.0.1:38381'
PROXY = 'http://127.0.0.1:38382'
DS_ORDER = ['compbench', 'i2ebench', 'lme', 'magicbrush', 'mice', 'mse', 'omni', 'weave']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(p)


def link(source, destination):
    source, destination = Path(source), Path(destination)
    assert source.is_file(), source
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        assert destination.resolve() == source.resolve()
    else:
        assert not destination.exists(), destination
        destination.symlink_to(source)


def prepare():
    if (RUN / 'manifest.json').exists():
        return read(RUN / 'manifest.json')
    previous = read(OLD / 'manifest.json')
    dataset = read(DATA / 'dataset.json')
    samples = {(s['dataset'], s['session_id']): s for s in dataset['samples']}
    selected = {}
    for name in previous['selected_sessions']:
        ds = name.split('/')[0]
        selected.setdefault(ds, name)
    sessions = []
    for ds in DS_ORDER:
        name = selected[ds]
        sample = next(s for s in dataset['samples'] if s['dataset'] == ds and s['id'] == name.split('/', 1)[1])
        old_items = [x for x in previous['items'] if x['session_id'] == name]
        last = old_items[-1]
        assert all(sha(Path(p).read_bytes()) == h for p, h in zip(last['images'], last['sha256']))
        raw = DATA / sample['raw_annotation']
        assets = []
        for image in sample['annotation']['images']:
            path = DATA / image['path']
            assert path.is_file() and sha(path.read_bytes()) == image['sha256']
            assets.append({**image, 'absolute_path': str(path)})
        sessions.append({'dataset': ds, 'id': sample['id'], 'session_id': name, 'turn_count': len(sample['instructions']), 'instructions': sample['instructions'], 'images': last['images'], 'sha256': last['sha256'], 'raw_annotation': str(raw), 'raw_annotation_sha256': sha(raw.read_bytes()), 'raw': read(raw), 'annotation': sample['annotation'], 'assets': assets})
    assert len(sessions) == 8 and sum(s['turn_count'] for s in sessions) == 40
    source_lock = {}
    for ds in DS_ORDER:
        repo = SOURCES / ds
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        files = {}
        for p in repo.rglob('*.py'):
            if '.git' in p.parts or '__pycache__' in p.parts:
                continue
            files[str(p.relative_to(repo))] = sha(p.read_bytes())
        source_lock[ds] = {'commit': commit, 'files': files}
    manifest = {'version': 'quality-native-model-replacement-v1', 'purpose': 'User visual inspection of native judge responses; previous custom four-dimensional test is void', 'selection': 'First of the previously frozen selected sessions in each dataset; no selection based on scores', 'model': 'Qwen/Qwen3.8-Flash-Next-FP8', 'revision': '236dfdf285828023ca3bcd3f37366c58a3469b13', 'model_alias': 'qwen38', 'session_count': 8, 'turn_count': 40, 'sessions': sessions, 'upstream': source_lock, 'dataset_sha256': sha((DATA / 'dataset.json').read_bytes()), 'created_unix': time.time()}
    write(RUN / 'manifest.json', manifest)
    write(RUN / 'manifest-identity.json', {'sha256': sha((RUN / 'manifest.json').read_bytes()), 'created_before_first_judge_request': not (RUN / 'requests').exists()})
    # Native path layouts; all images remain the unchanged, existing files.
    for s in sessions:
        ds = s['dataset']
        if ds == 'lme':
            layout = RUN / 'native/lme' / s['raw']['id']
            link(s['images'][0], layout / 'source.png')
            for t, p in enumerate(s['images'][1:], 1):
                link(p, layout / f'turn{t}.png')
        elif ds == 'mse':
            row = s['raw']['record']
            index = row['index']
            # The native evaluator serializes the input image to JPEG before encoding.
            from PIL import Image
            p = RUN / 'native/mse/data' / f'{index}.jpg'
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.open(s['images'][0]).save(p)
            for t, image in enumerate(s['images'][1:]):
                link(image, RUN / 'native/mse/generated' / f'{index}_turn{t}_rep0_seed{index}.png')
        elif ds == 'weave':
            for number, image in enumerate(s['raw']['images']):
                link(s['images'][number], RUN / 'native/weave/generated' / Path(image).name)
                link(s['assets'][number]['absolute_path'], RUN / 'native/weave/references' / image)
    print('FROZEN', len(sessions), 'sessions', manifest['turn_count'], 'turns', flush=True)
    return manifest


def verify():
    m = read(RUN / 'manifest.json')
    assert sha((RUN / 'manifest.json').read_bytes()) == read(RUN / 'manifest-identity.json')['sha256']
    for ds, source in m['upstream'].items():
        for relative, digest in source['files'].items():
            assert sha((SOURCES / ds / relative).read_bytes()) == digest, (ds, relative)
    for s in m['sessions']:
        assert sha(Path(s['raw_annotation']).read_bytes()) == s['raw_annotation_sha256']
        assert all(sha(Path(p).read_bytes()) == h for p, h in zip(s['images'], s['sha256']))
        assert all(sha(Path(image['absolute_path']).read_bytes()) == image['sha256'] for image in s['assets'])
    return m


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def functions(path, namespace, names=None, assignments=()):
    """Execute selected original AST nodes, avoiding upstream CLI side effects."""
    tree = ast.parse(Path(path).read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (names is None or node.name in names):
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in node.targets):
            nodes.append(node)
    compiled = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + nodes, type_ignores=[])
    ast.fix_missing_locations(compiled)
    exec(compile(compiled, str(path), 'exec'), namespace)
    identity = {getattr(n, 'name', str(n.lineno)): sha(ast.dump(n, include_attributes=False).encode()) for n in nodes}
    write(RUN / 'function-identities' / (str(Path(path).relative_to(SOURCES)).replace('/', '__') + '.json'), identity)
    return SimpleNamespace(**namespace)


def wait_ready():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        try:
            with opener.open(UPSTREAM + '/health', timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)


def proxy():
    prepare()
    folder = RUN / 'requests'
    folder.mkdir(exist_ok=True)
    count = max([int(p.name) for p in folder.iterdir() if p.is_dir()] + [0])
    lock = threading.Lock()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            with opener.open(UPSTREAM + self.path, timeout=10) as r:
                raw = r.read()
                self.send_response(r.status)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(raw)
        def do_POST(self):
            nonlocal count
            raw = self.rfile.read(int(self.headers['Content-Length']))
            payload = json.loads(raw)
            assert payload['model'] == 'qwen38'
            with lock:
                count += 1
                out = folder / f'{count:04d}'
                out.mkdir()
            with gzip.open(out / 'request.json.gz', 'wb') as f:
                f.write(raw)
            context = read(RUN / 'request-context.json') if (RUN / 'request-context.json').exists() else {}
            record = {'number': count, 'endpoint': self.path, 'request_sha256': sha(raw), 'started_unix': time.time(), 'native_context': context, 'stainless_retry_count': self.headers.get('x-stainless-retry-count')}
            write(out / 'receipt.json', record)
            forwarded = payload
            if self.path == '/v1/responses':
                # OpenAI defaults omitted image detail to auto; vLLM's schema
                # requires that same default explicitly. Preserve the native body.
                forwarded = json.loads(raw)
                for message in forwarded.get('input', []):
                    for part in message.get('content', []):
                        if part.get('type') == 'input_image':
                            part.setdefault('detail', 'auto')
            forwarded_raw = json.dumps(forwarded, ensure_ascii=False).encode()
            with gzip.open(out / 'backend-request.json.gz', 'wb') as f:
                f.write(forwarded_raw)
            record['backend_request_sha256'] = sha(forwarded_raw)
            write(out / 'receipt.json', record)
            try:
                req = urllib.request.Request(UPSTREAM + self.path, data=forwarded_raw, headers={'Content-Type': 'application/json'})
                with opener.open(req, timeout=900) as r:
                    response = r.read()
                    status = r.status
                (out / 'response.json').write_bytes(response)
                record.update(status=status, completed_unix=time.time(), response_sha256=sha(response))
                write(out / 'receipt.json', record)
                print('NATIVE_RESPONSE', count, context, status, flush=True)
            except urllib.error.HTTPError as e:
                status = e.code
                response = e.read()
                (out / 'response.json').write_bytes(response)
                record.update(status=status, completed_unix=time.time(), response_sha256=sha(response), error='upstream_http_error')
                write(out / 'receipt.json', record)
            except Exception as e:
                status = 502
                response = json.dumps({'error': {'message': str(e), 'type': 'native_transport_error'}}).encode()
                (out / 'transport-error.json').write_bytes(response)
                record.update(status=status, completed_unix=time.time(), error=repr(e))
                write(out / 'receipt.json', record)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            try:
                self.wfile.write(response)
            except BrokenPipeError:
                write(out / 'client-disconnected.json', {'unix': time.time(), 'response_saved': (out / 'response.json').exists()})
    print('NATIVE_TRANSPORT_READY', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 38382), Handler).serve_forever()


def context(dataset, **kwargs):
    write(RUN / 'request-context.json', {'dataset': dataset, **kwargs})


def score(dataset):
    m = verify()
    s = next(s for s in m['sessions'] if s['dataset'] == dataset)
    out = RUN / 'results' / dataset
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'completion.json').exists():
        return
    # Restarting a partially executed native routine is not an implicit new vote.
    if (out / 'started.json').exists():
        recovery = read(out / 'infrastructure-resume.json') if (out / 'infrastructure-resume.json').exists() else {}
        assert recovery.get('status') == 'request_schema_rejected_before_inference'
        attempts = [p for p in (RUN / 'requests').glob('*/receipt.json') if read(p).get('native_context', {}).get('dataset') == dataset]
        assert attempts and all(not (p.parent / 'response.json').exists() and read(p).get('status') == 502 and 'HTTPError 400' in read(p).get('error', '') for p in attempts)
        write(out / 'resumed-r2.json', {'unix': time.time(), 'prior_schema_rejections': len(attempts), 'model_answers_before_resume': 0})
    wait_ready()
    os.environ.update(OPENAI_API_KEY='local-native', OPENAI_BASE_URL=PROXY + '/v1', NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    if not (out / 'started.json').exists():
        write(out / 'started.json', {'unix': time.time(), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes())})
    context(dataset)
    if dataset == 'lme':
        sys.path.insert(0, str(SOURCES / 'lme'))
        evaluator = module('native_lme_evaluate', SOURCES / 'lme/benchmark/evaluate.py')
        result = evaluator.evaluate(str(RUN / 'native/lme'), [s['raw']], SimpleNamespace(api_model='qwen38', workers=1))
        write(out / 'scores.json', result)
    elif dataset == 'mse':
        import openai, random, traceback
        from PIL import Image
        sys.path.insert(0, str(SOURCES / 'mse/evaluation'))
        utils = module('native_mse_utils', SOURCES / 'mse/evaluation/utils.py')
        ns = {'openai': openai, 'json': json, 'os': os, 'Image': Image, 'random': random, 'time': time, 'traceback': traceback, 'parse_mixed_string': utils.parse_mixed_string, 'session_img_path_to_base64': utils.session_img_path_to_base64}
        evaluator = functions(SOURCES / 'mse/evaluation/compute_score.py', ns, names=['save_json', 'read_json', 'evaluate_with_gpt', 'process_batch'], assignments=['prompt_template', 'NUM_TRY'])
        row = s['raw']['record']
        index = row['index']
        item = {'context': row['context'], 'index': index, 'img_paths': [f'{index}.jpg']}
        result = evaluator.process_batch([(index, item)], str(RUN / 'native/mse/data'), str(RUN / 'native/mse/generated'), SimpleNamespace(res_path=str(out / 'native.json'), success_threshold=6), [('local-native', 'qwen38')])
        write(out / 'scores.json', {'native_results': result})
    elif dataset == 'weave':
        config = ModuleType('config')
        config.OPENAI_MODEL = 'qwen38'
        config.AZURE_API_KEY = 'local-native'
        config.AZURE_ENDPOINT = PROXY + '/v1/chat/completions'
        config.DATASET_PATH = str(RUN / 'native/weave/references')
        config.WEAVE_METRICS = {'img': ['key_point', 'visual_consistency', 'image_quality'], 'txt': ['accuracy']}
        config.WEAVE_DOMAIN = {'Science': ['optics', 'geography', 'astronomy', 'chemistry', 'physics', 'biology'], 'Creation': ['edit', 'recall', 'fusion', 'story'], 'Logic': ['spatial', 'mathematics'], 'Game': ['chess_game', 'visual_jigsaw', 'minecraft', 'maze']}
        sys.modules['config'] = config
        sys.path.insert(0, str(SOURCES / 'weave/eval'))
        for name in ['prompts', 'utils', 'vlm_tools']:
            module(name, SOURCES / 'weave/eval' / (name + '.py'))
        evaluator = module('native_weave_main', SOURCES / 'weave/eval/main.py')
        assert evaluator.process_task_evaluation(evaluator.GPT(), s['raw'], str(out / 'metrics.jsonl'), 'img', str(RUN / 'native/weave/generated'))
        summarizer = module('native_weave_summarize', SOURCES / 'weave/eval/summarize.py')
        summarizer.analyze_data(SimpleNamespace(metrics_file=str(out / 'metrics.jsonl')))
        assert (out / 'result.jsonl').exists()
    else:
        raise ValueError(dataset)
    write(out / 'completion.json', {'state': 'completed', 'dataset': dataset, 'session_id': s['session_id'], 'turns_available': s['turn_count'], 'completed_unix': time.time(), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes())})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'proxy', 'score'])
    parser.add_argument('--dataset', choices=DS_ORDER)
    a = parser.parse_args()
    if a.command == 'prepare':
        prepare()
    elif a.command == 'proxy':
        proxy()
    else:
        score(a.dataset)


if __name__ == '__main__':
    main()

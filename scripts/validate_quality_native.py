#!/usr/bin/env python3
"""Audit native payloads by replaying upstream evaluators against saved answers.

This verifier never sends a model request. All model transport is replaced with
recorded responses; original prompt builders, encoders, parsers and decisions run.
"""
import argparse
import ast
import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback
from types import ModuleType, SimpleNamespace

from quality_native_pilot import RUN, SOURCES, functions, module, read, sha, verify, write


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def output_text(response):
    return '\n'.join(p.get('text', '') for item in response.get('output', []) for p in item.get('content', []) if p.get('type') == 'output_text')


class Replay:
    def __init__(self, dataset):
        self.records = []
        for p in sorted((RUN / 'requests').glob('*/receipt.json')):
            receipt = read(p)
            if receipt['native_context']['dataset'] != dataset or receipt.get('status') != 200:
                continue
            assert (p.parent / 'response.json').exists()
            with gzip.open(p.parent / 'request.json.gz', 'rt') as f:
                request = json.load(f)
            response = read(p.parent / 'response.json')
            self.records.append((request, response, receipt))
        self.index = 0
    def consume(self, payload):
        assert self.index < len(self.records), 'Native replay attempted an unsaved call'
        expected, response, receipt = self.records[self.index]
        assert canonical(payload) == canonical(expected), ('Native payload mismatch', receipt['number'])
        self.index += 1
        return response
    def create(self, **payload):
        return SimpleNamespace(output_text=output_text(self.consume(payload)))
    def finish(self):
        assert self.index == len(self.records), ('Unconsumed saved answers', self.index, len(self.records))
        return {'status': 'passed', 'native_requests_reconstructed': self.index, 'model_requests_sent_by_auditor': 0}


def mse_replay(s):
    from PIL import Image
    replay = Replay('mse')
    fake = SimpleNamespace(OpenAI=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=replay.create)))
    utils = module('audit_mse_utils', SOURCES / 'mse/evaluation/utils.py')
    ns = {'openai': fake, 'json': json, 'os': os, 'Image': Image, 'random': random, 'time': time, 'traceback': traceback, 'parse_mixed_string': utils.parse_mixed_string, 'session_img_path_to_base64': utils.session_img_path_to_base64}
    native = functions(SOURCES / 'mse/evaluation/compute_score.py', ns, names=['save_json', 'read_json', 'evaluate_with_gpt', 'process_batch'], assignments=['prompt_template', 'NUM_TRY'])
    row = s['raw']['record']
    item = {'context': row['context'], 'index': row['index'], 'img_paths': [f"{row['index']}.jpg"]}
    with tempfile.TemporaryDirectory(prefix='umm-native-replay-') as temp:
        result = native.process_batch([(row['index'], item)], str(RUN / 'native/mse/data'), str(RUN / 'native/mse/generated'), SimpleNamespace(res_path=str(Path(temp) / 'mse.json'), success_threshold=6), [('local-native', 'qwen38')])
    saved = read(RUN / 'results/mse/scores.json')['native_results']
    assert canonical(result) == canonical(saved)
    # Execute the original summary-building AST, using only the selected data.
    main = next(n for n in ast.parse((SOURCES / 'mse/evaluation/compute_score.py').read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    def assigned(node, name):
        return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    start = next(i for i, n in enumerate(main.body) if assigned(n, 'n_turn'))
    end = next(i for i in range(start, len(main.body)) if assigned(main.body[i], 'res_str'))
    rows_start = next(i for i, n in enumerate(main.body) if assigned(n, 'rows'))
    summary_nodes = main.body[start:end] + main.body[rows_start:rows_start+2]
    tree = ast.Module(body=summary_nodes, type_ignores=[])
    ast.fix_missing_locations(tree)
    scope = {'all_prompts': [item], 'all_res': [result[0][1]], 'math': math}
    exec(compile(tree, str(SOURCES / 'mse/evaluation/compute_score.py'), 'exec'), scope)
    write(RUN / 'results/mse/native-summary.json', {'columns': ['turn', 'success_rate', 'prompt_following', 'consistency', 'overall'], 'rows': scope['rows'], 'valid_turns': scope['valid_turns'], 'denominator_sessions': 1})
    return replay.finish()


def lme_replay(s):
    replay = Replay('lme')
    native = module('audit_lme_judge', SOURCES / 'lme/mtopsd/judge.py')
    native.make_client = lambda api_key: SimpleNamespace(responses=SimpleNamespace(create=replay.create))
    client = ('local-native', 'qwen38')
    pass1 = native.score_session(client, s['raw']['turns'], s['images'])
    pass2 = {str(t): native.score_collapse_turn(client, s['images'][0], s['images'][t], s['raw']['turns'][:t]) for t in range(1, s['turn_count']+1)}
    saved = read(RUN / 'native/lme/judge/results.json')
    sid = s['raw']['id']
    assert canonical(pass1) == canonical(saved['pass1'][sid])
    assert canonical(pass2) == canonical(saved['pass2'][sid])
    report = native.lme_report({sid: pass1}, {sid: {int(t): v for t, v in pass2.items()}}, s['turn_count'], 1)
    assert canonical(report) == canonical(saved['report'])
    return replay.finish()


def weave_replay(s):
    replay = Replay('weave')
    config = ModuleType('config')
    config.OPENAI_MODEL, config.AZURE_API_KEY = 'qwen38', 'local-native'
    config.AZURE_ENDPOINT = 'http://127.0.0.1:38382/v1/chat/completions'
    config.DATASET_PATH = str(RUN / 'native/weave/references')
    config.WEAVE_METRICS = {'img': ['key_point', 'visual_consistency', 'image_quality'], 'txt': ['accuracy']}
    sys.modules['config'] = config
    sys.path.insert(0, str(SOURCES / 'weave/eval'))
    for name in ['prompts', 'utils', 'vlm_tools']:
        module(name, SOURCES / 'weave/eval' / (name + '.py'))
    import vlm_tools
    def post(url, json=None, **kwargs):
        assert url == config.AZURE_ENDPOINT
        response = replay.consume(json)
        return SimpleNamespace(json=lambda: response)
    vlm_tools.requests = SimpleNamespace(post=post)
    native = module('audit_weave_main', SOURCES / 'weave/eval/main.py')
    with tempfile.TemporaryDirectory(prefix='umm-native-weave-replay-') as temp:
        output = Path(temp) / 'metrics.jsonl'
        assert native.process_task_evaluation(native.GPT(), s['raw'], str(output), 'img', str(RUN / 'native/weave/generated'))
        result = [json.loads(x) for x in output.read_text().splitlines()]
    saved = [json.loads(x) for x in (RUN / 'results/weave/metrics.jsonl').read_text().splitlines()]
    assert canonical(result) == canonical(saved)
    return replay.finish()


def mice_replay(s):
    import base64
    from io import BytesIO
    import pickle
    import torch
    from PIL import Image
    replay = Replay('mice')
    row = s['raw']
    saved = read(RUN / 'results/mice/scores.json')
    detection_cache = {}
    for folder in sorted((RUN / 'grounding-requests').iterdir()):
        detection_cache[canonical(read(folder / 'request.json'))] = read(folder / 'response.json')
    def response(value):
        return SimpleNamespace(json=lambda: value, raise_for_status=lambda: None)
    def server_post(url, json=None, **kwargs):
        if url.endswith('/detect'):
            return response(detection_cache[canonical(json)])
        assert url == 'http://127.0.0.1:38382/v1/chat/completions'
        return response(replay.consume(json))
    namespace = {'base64': base64, 'BytesIO': BytesIO, 'Image': Image, 'requests': SimpleNamespace(post=server_post), 'VLLM_MODEL_PATH': 'qwen38', 'VLLM_URL': 'http://127.0.0.1:38382/v1', 'GROUNDINGDINO_URL': 'http://127.0.0.1:38384', 'VLM_TEMPERATURE': 0.6}
    server = functions(SOURCES / 'mice/rewards/reward_server/edival_reward_server.py', namespace, names=['pil_to_base64', 'call_groundingdino', 'call_vlm_2image', '_calculate_iou', 'parse_instruction', 'evaluate_single'], assignments=['VLM_ADD_PROMPT', 'VLM_REPLACE_PROMPT'])
    os.environ.update(VLLM_MODEL_PATH='qwen38', EDIVAL_GA_TEMPERATURE='0.6', EDIVAL_GA_NUM_VOTES='1')
    client = module('audit_mice_client', SOURCES / 'mice/flow_grpo/edival_client.py')
    client.GA_VLM_URL = 'http://127.0.0.1:38382/v1'
    class Session:
        def mount(self, *args):
            pass
        def post(self, url, json=None, data=None, **kwargs):
            if url.endswith('/mode/consistency'):
                value = pickle.loads(data)
                assert len(value['base_images']) == s['turn_count']
                for image in value['base_images']:
                    assert image == client._pil_to_bytes(images[0])
                expected_meta = [{k: row[k][t] for k in ['unchanged_objects', 'all_objects']} for t in range(s['turn_count'])]
                assert value['metadatas'] == expected_meta
                result = saved['native_cc_details']
                return SimpleNamespace(content=pickle.dumps(result), raise_for_status=lambda: None)
            assert url == 'http://127.0.0.1:38382/v1/chat/completions'
            return response(replay.consume(json))
    client.requests = SimpleNamespace(Session=Session)
    images = [Image.open(p).convert('RGB') for p in s['images']]
    metadata = [{k: row[k][t] for k in ['task_type', 'formatted_instruction', 'bg_consistency', 'unchanged_objects', 'all_objects']} for t in range(s['turn_count'])]
    cc, extra = client.edival_cc_score_client(server_url='http://127.0.0.1:38383')([images[0]] * s['turn_count'], images[1:], metadata)
    assert cc == [r['CC'] for r in saved['rows']]
    for t in range(s['turn_count']):
        # The unchanged native IF RPC serializes each image as JPEG once, then
        # the original server's VLM helper encodes that decoded JPEG again.
        ref = Image.open(BytesIO(client._pil_to_bytes(images[t]))).convert('RGB')
        cur = Image.open(BytesIO(client._pil_to_bytes(images[t+1]))).convert('RGB')
        score, reason = server.evaluate_single(ref, cur, row['instruction'][t], row['formatted_instruction'][t], row['task_type'][t])
        assert score == saved['rows'][t]['IF'] and reason == saved['rows'][t]['IF_reason']
        ga, extra = client.edival_cu_score_client()([images[:t+2]], [row['instruction'][:t+1]], [row['formatted_instruction'][:t+1]])
        assert ga[0] == saved['rows'][t]['GA_CU']
        assert canonical(extra) == canonical(read(RUN / f'results/mice/ga-cu-turn-{t+1}.json')['extra'])
    return replay.finish()


def native_fixed_summary(dataset, data):
    if dataset == 'compbench':
        import pandas as pd
        tree = ast.parse((SOURCES / 'compbench/eval_all.py').read_text())
        function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'calc_macro_mean')
        metrics = ['LC-T', 'LC-I', 'PSNR', 'SSIM', 'LPIPS']
        scope = {'model_name': 'Lance', 'target_metrics': metrics}
        unit = ast.Module(body=[function], type_ignores=[])
        exec(compile(unit, str(SOURCES / 'compbench/eval_all.py'), 'exec'), scope)
        rows = []
        for record in data['rows']:
            # This selected subtask contains one image, so the original detailed
            # subtask mean is its score, rounded to three places before macro mean.
            detailed = {k: round(record[k], 3) for k in metrics}
            rows.append(scope['calc_macro_mean'](pd.DataFrame([detailed]), f"Multi-turn (Turn {record['turn']})"))
        write(RUN / 'results/compbench/native-summary.json', {'rows': rows})
    elif dataset == 'i2ebench':
        import numpy as np
        tree = ast.parse((SOURCES / 'i2ebench/eval_scripts/summary.py').read_text())
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and any(isinstance(v, ast.Constant) and v.value == 'StyleAlteration' for v in n.test.comparators))
        rows = []
        for record in data['rows']:
            scope = {'np': np, 'json_data': {'3': {'evaluation': {'clip_score': record['clip_score']}}}, 'MAX_SCORE': 0, 'MIN_SCORE': 1000, 'model': 'Lance', 'summary_model': {}, 'summary_task': {}}
            exec(compile(ast.Module(body=branch.body, type_ignores=[]), str(SOURCES / 'i2ebench/eval_scripts/summary.py'), 'exec'), scope)
            rows.append({'turn': record['turn'], **scope['summary_model']})
        write(RUN / 'results/i2ebench/native-summary.json', {'rows': rows})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--partial', action='store_true')
    a = p.parse_args()
    m = verify()
    completed = [s for s in m['sessions'] if (RUN / 'results' / s['dataset'] / 'completion.json').exists()]
    if not a.partial:
        assert len(completed) == 8
    audits = {}
    for s in completed:
        ds = s['dataset']
        if ds == 'mse':
            audits[ds] = mse_replay(s)
        elif ds == 'lme':
            audits[ds] = lme_replay(s)
        elif ds == 'weave':
            audits[ds] = weave_replay(s)
        elif ds == 'mice':
            audits[ds] = mice_replay(s)
        else:
            data = read(RUN / 'results' / ds / 'scores.json')
            assert data['rows']
            native_fixed_summary(ds, data)
            audits[ds] = {'status': 'passed', 'native_rows': len(data['rows']), 'source_and_input_identity': 'passed'}
    requests, rejected, response_ids = [], [], []
    for p in sorted((RUN / 'requests').glob('*/receipt.json')):
        receipt = read(p)
        with gzip.open(p.parent / 'request.json.gz', 'rb') as f:
            body = f.read()
        assert sha(body) == receipt['request_sha256']
        if receipt.get('status') == 502 and 'HTTPError 400' in receipt.get('error', '') and not (p.parent / 'response.json').exists():
            rejected.append(receipt['number'])
            continue
        if a.partial and receipt.get('status') is None:
            continue
        assert receipt.get('status') == 200, receipt
        response_path = p.parent / 'response.json'
        assert sha(response_path.read_bytes()) == receipt['response_sha256']
        response_ids.append(read(response_path)['id'])
        with gzip.open(p.parent / 'backend-request.json.gz', 'rb') as f:
            forwarded = f.read()
        assert sha(forwarded) == receipt['backend_request_sha256']
        native, backend = json.loads(body), json.loads(forwarded)
        if receipt['endpoint'] == '/v1/responses':
            for message in backend['input']:
                for part in message['content']:
                    if part.get('type') == 'input_image':
                        assert part.pop('detail') == 'auto'
        assert canonical(native) == canonical(backend)
        requests.append(receipt)
    counts = {ds: sum(r['native_context']['dataset'] == ds for r in requests) for ds in ['mse', 'weave', 'lme', 'mice']}
    assert len(response_ids) == len(set(response_ids))
    if not a.partial:
        assert counts['weave'] >= 15 and counts['lme'] >= 20 and counts['mice'] == 5 and 1 <= counts['mse'] <= 100
    result = {'status': 'partial' if a.partial else 'passed', 'sessions': len(completed), 'available_edit_turns': sum(s['turn_count'] for s in completed), 'native_dataset_audits': audits, 'model_answers': len(requests), 'unique_response_ids': len(set(response_ids)), 'model_answers_per_dataset': counts, 'startup_schema_rejections_without_model_answer': len(rejected), 'native_request_to_backend_difference': 'Only explicit Responses input_image detail=auto where omitted; identical text, image bytes, order and sampling fields', 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes()), 'auditor_sha256': sha(Path(__file__).read_bytes()), 'checked_unix': time.time(), 'auditor_sent_model_requests': 0}
    write(RUN / ('validation-partial.json' if a.partial else 'validation.json'), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

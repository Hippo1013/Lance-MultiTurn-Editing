#!/usr/bin/env python3
"""Independently bind saved first answers to frozen images, instructions and settings."""
import argparse
import base64
import collections
import hashlib
import json
import pathlib
import re
import statistics
import time

ROOT = pathlib.Path('/home/chs')
RUN = ROOT / 'outputs/quality_judge_pilot_20261029_v1'
BASE = ROOT / 'outputs/quality_baseline_20261029_v1/hosts/a800_0/gpu0/results'
DIMS = ['instruction_following', 'preservation', 'visual_quality', 'history_consistency']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(partial):
    manifest_path = RUN / 'manifest.json'
    m = read(manifest_path)
    original = read(RUN / 'scope-change-20261030-single-judge.json')
    require(sha(manifest_path) == original['manifest_sha256_before'], 'Frozen manifest changed')
    require(hashlib.sha256(m['prompt'].encode()).hexdigest() == m['prompt_sha256'], 'Prompt identity mismatch')
    require(read(RUN / 'model-scope.json')['active_models'] == ['qwen38'], 'Inactive candidate included')
    require(m['session_count'] == 16 and m['turn_count'] == 71 and len(m['items']) == 71,
            'Unexpected pilot coverage')
    require(len({item['id'] for item in m['items']}) == 71, 'Duplicate pilot item')
    sessions = {item['session_id']: item['dataset'] for item in m['items']}
    require(len(sessions) == 16 and set(collections.Counter(sessions.values()).values()) == {2},
            'Pilot no longer has two sessions per dataset')
    identity = read(RUN / 'active-runtime.json')
    runtime = pathlib.Path(identity['runtime'])
    for filename, expected in identity['files'].items():
        require(sha(runtime / 'scripts' / filename) == expected, 'Frozen runtime changed: ' + filename)
    receipt = read(ROOT / 'models/Qwen3.8-Flash-Next-FP8/download-receipt.json')
    require(receipt['status'] == 'verified' and receipt['repo'] == 'Qwen/Qwen3.8-Flash-Next-FP8'
            and receipt['revision'] == '236dfdf285828023ca3bcd3f37366c58a3469b13', 'Wrong checkpoint receipt')
    launch = read(RUN / ('qwen38-' + runtime.name + '-launch.json'))
    require(launch['args'][launch['args'].index('serve')+1]
            == str(ROOT / 'models/Qwen3.8-Flash-Next-FP8'), 'Service loaded a different checkpoint')
    require(sha(RUN / 'sm80-patch.json') == identity['compatibility_patch_sha256']
            and sha(RUN / 'sm80-lookup-validation.json') == identity['compatibility_validation_sha256'],
            'SM80 compatibility evidence changed')
    require(sha(RUN / 'native-sampler-validation.json') == identity['native_sampler_validation_sha256']
            and launch['execution_environment']['VLLM_USE_FLASHINFER_SAMPLER'] == '0',
            'Native sampling configuration or its qualification changed')
    completed = RUN / 'qwen38/completion.json'
    if not partial:
        c = read(completed)
        require(c['state'] == 'completed' and c['model'] == 'qwen38' and c['turns'] == 71,
                'Missing or inconsistent completion')
        require(not list((RUN / 'qwen38').glob('*.inflight.json')), 'Unresolved request marker')
    images, valid, pending, seen = {}, [], [], set()
    for item in m['items']:
        stem = item['id'].replace('/', '__')
        result_path = RUN / 'qwen38' / (stem + '.json')
        if not result_path.exists():
            require(partial, 'Missing result: ' + item['id'])
            continue
        result = read(result_path)
        request = read(result_path.with_name(stem + '.request.json'))
        require(item['turn'] + 1 == len(item['images']) == len(item['sha256'])
                and len(item['instructions']) == item['turn'], 'Incomplete chronological history')
        for evidence in [result, request]:
            require(evidence['item_id'] == item['id'] and evidence['model'] == 'qwen38', 'Wrong result identity')
            require(evidence['input_sha256'] == item['sha256']
                    and evidence['prompt_sha256'] == m['prompt_sha256'], 'Input/prompt binding mismatch')
            require(evidence['settings'] == m['sampling'] and evidence['instructions'] == item['instructions']
                    and evidence['images'] == item['images'], 'Request settings/history changed')
        content = [{'type': 'text', 'text': m['prompt']}]
        for index, (name, expected) in enumerate(zip(item['images'], item['sha256'], strict=True)):
            path = pathlib.Path(name).resolve()
            require(path.is_relative_to(BASE.resolve()), 'Image escaped the frozen baseline')
            if name not in images:
                require(sha(path) == expected, 'Image file changed: ' + name)
                images[name] = (expected, base64.b64encode(path.read_bytes()).decode())
            require(images[name][0] == expected, 'Inconsistent image hash across requests')
            if index:
                content.append({'type': 'text', 'text': f'Instruction {index}: ' + item['instructions'][index-1]})
            label = f'Image #{index+1}' + (' (candidate output)' if index == item['turn'] else '')
            content.extend([{'type': 'text', 'text': label},
                            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + images[name][1]}}])
        body = {'model': 'qwen38', 'messages': [{'role': 'user', 'content': content}],
                **{key: value for key, value in m['sampling'].items() if key != 'enable_thinking'},
                'chat_template_kwargs': {'enable_thinking': False}}
        expected_request = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        require(result['request_sha256'] == request['request_sha256'] == expected_request,
                'Saved request does not bind the actual frozen payload')
        raw = result['raw']
        require(raw['model'] == 'qwen38' and len(raw['choices']) == 1, 'Unexpected response model or vote count')
        choice = raw['choices'][0]
        require(result['finish_reason'] == choice['finish_reason'], 'Finish reason mismatch')
        require(result['status'] in ['valid', 'pending_review'], 'Unresolved/failed first answer')
        seen.add(result_path.name)
        if result['status'] == 'valid':
            text = (choice['message'].get('content') or '').strip()
            parsed = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text))
            require(choice['finish_reason'] == 'stop' and parsed == result['scores'], 'Parsed scores differ from first answer')
            require(all(type(parsed.get(key)) is int and 0 <= parsed[key] <= 10 for key in DIMS),
                    'Invalid dimension scores')
            require(all(isinstance(parsed['reasons'].get(key), str) and parsed['reasons'][key] for key in DIMS),
                    'Missing per-dimension evidence')
            require(type(parsed.get('uncertain')) is bool and isinstance(parsed.get('evidence'), str),
                    'Missing uncertainty or visible evidence')
            valid.append((item, parsed))
        else:
            require('scores' not in result, 'Pending first answer must not enter score aggregation')
            pending.append({'item_id': item['id'], 'finish_reason': result['finish_reason'],
                            'reason': result.get('parse_error')})
    actual = {p.name for p in (RUN / 'qwen38').glob('*.json')
              if not p.name.endswith(('.request.json', '.inflight.json')) and p.name != 'completion.json'}
    require(actual == seen, 'Unexpected result files or duplicates')
    means = {key: round(statistics.mean(score[key] for _, score in valid), 3) if valid else None for key in DIMS}
    if not partial:
        require(len(seen) == 71, 'Incomplete first-answer coverage')
        summary = read(RUN / 'summary.json')['summaries']['qwen38']
        require((summary['answered'], summary['valid'], summary['pending'], summary['means'])
                == (71, len(valid), len(pending), means), 'Summary denominators/means differ from raw evidence')
    per_dataset = {}
    for dataset in sorted({item['dataset'] for item in m['items']}):
        scores = [score for item, score in valid if item['dataset'] == dataset]
        per_dataset[dataset] = {'valid': len(scores), 'means': {
            key: round(statistics.mean(score[key] for score in scores), 3) if scores else None for key in DIMS}}
    return {'status': 'partial_passed' if partial else 'passed', 'model': 'qwen38',
            'expected': 71, 'answered': len(seen), 'valid': len(valid), 'pending': len(pending),
            'means': means, 'per_dataset': per_dataset, 'pending_items': pending,
            'manifest_sha256': sha(manifest_path), 'auditor_sha256': sha(pathlib.Path(__file__)),
            'scope': 'Frozen input, saved request, first response, parse and aggregation identity; not a human accuracy evaluation',
            'checked_unix': time.time()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    result = validate(args.partial)
    output = RUN / ('validation-partial.json' if args.partial else 'validation.json')
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({key: value for key, value in result.items() if key not in ['per_dataset', 'pending_items']}, ensure_ascii=False))

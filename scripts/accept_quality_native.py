#!/usr/bin/env python3
"""Final read-only evidence, browser, image-serving and service-lifecycle acceptance."""
import base64
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import urllib.request

from PIL import Image
from quality_native_pilot import RUN, read, sha, verify, write


def main():
    m = verify()
    validation = read(RUN / 'validation.json')
    assert validation['status'] == 'passed' and validation['sessions'] == 8 and validation['model_answers'] == 45
    assert validation['model_answers_per_dataset'] == {'mse': 5, 'weave': 15, 'lme': 20, 'mice': 5}
    audit = read(RUN / 'audit-runtime-r2.json')
    auditor = Path(audit['runtime']) / 'scripts/validate_quality_native.py'
    assert sha(auditor.read_bytes()) == validation['auditor_sha256']
    for path, digest in read(RUN / 'native-runtime-files.json').items():
        assert sha(Path(path).read_bytes()) == digest, path
    for s in m['sessions']:
        assert (RUN / 'results' / s['dataset'] / 'completion.json').exists()
        if s['dataset'] == 'mse':
            buffer = BytesIO()
            Image.open(s['images'][0]).save(buffer, format='JPEG')
            assert buffer.getvalue() == (RUN / f"native/mse/data/{s['raw']['record']['index']}.jpg").read_bytes()
        elif s['dataset'] == 'lme':
            layout = RUN / 'native/lme' / s['raw']['id']
            assert sha((layout / 'source.png').read_bytes()) == s['sha256'][0]
            for t in range(1, s['turn_count']+1):
                assert sha((layout / f'turn{t}.png').read_bytes()) == s['sha256'][t]
        elif s['dataset'] == 'weave':
            for t, relative in enumerate(s['raw']['images']):
                assert s['assets'][t]['id'] == f'Image #{t+1}'
                assert s['assets'][t]['source']['member'] == relative
                assert sha((RUN / 'native/weave/generated' / Path(relative).name).read_bytes()) == s['sha256'][t]
                assert sha((RUN / 'native/weave/references' / relative).read_bytes()) == s['assets'][t]['sha256']
    ids, finishes, reasoning = [], Counter(), 0
    for p in sorted((RUN / 'requests').glob('*/response.json')):
        response = read(p)
        ids.append(response['id'])
        if 'choices' in response:
            finishes[response['choices'][0]['finish_reason']] += 1
            reasoning += (response.get('usage', {}).get('completion_tokens_details') or {}).get('reasoning_tokens', 0)
        else:
            finishes[response['status']] += 1
            reasoning += (response.get('usage', {}).get('output_tokens_details') or {}).get('reasoning_tokens', 0)
    assert len(ids) == len(set(ids)) == 45
    assert finishes == {'completed': 25, 'stop': 20}
    assert reasoning == 0
    assert read(RUN / 'model-stage.json')['state'] == 'released'
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    assert all(float(line.split(',')[2]) == 0 for line in gpu.splitlines())
    processes = {}
    for name in ['model-server', 'model-controller', 'reward', 'detector', 'native-vlm', 'native-metrics', 'mice']:
        p = RUN / (name + '.pid')
        if p.exists():
            pid = int(p.read_text())
            cmd = Path(f'/proc/{pid}/cmdline')
            assert not cmd.exists() or not cmd.read_bytes(), (name, pid)
            processes[name] = {'pid': pid, 'exited': True}
    temps = set(re.findall(r'/tmp/umm-native-judge-[^/\s]+', (RUN / 'model-server.log').read_text()))
    assert temps and all(not Path(p).exists() for p in temps)
    assert not list(Path('/tmp').glob('umm-native-grounding-*'))
    browser = read(RUN / 'browser-validation.json')
    assert len(browser['panes']) == 8 and all(p['table'] and p['images'] >= 2 for p in browser['panes'])
    assert not browser['consoleErrors'] and browser['requestDetailImages'] == 2
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assets = {p: h for s in m['sessions'] for p, h in zip(s['images'], s['sha256'])}
    assets.update({x['absolute_path']: x['sha256'] for s in m['sessions'] for x in s['assets']})
    for path, expected in assets.items():
        url = 'http://127.0.0.1:8838/image?' + urllib.parse.urlencode({'path': path})
        with opener.open(url, timeout=30) as response:
            digest = hashlib.sha256()
            while block := response.read(1 << 20):
                digest.update(block)
        assert digest.hexdigest() == expected, path
    with opener.open('http://127.0.0.1:8838/api/native', timeout=30) as response:
        view = json.load(response)
    assert sum(s['completed'] for s in view['sessions']) == 8
    assert sum(r.get('status') == 200 for r in view['requests']) == 45
    write(RUN / 'gpu-statistics.json', {'rows': view['gpu_statistics'], 'scope': 'Five-second samples during native scoring, excluding model startup'})
    result = {'status': 'passed', 'sessions': 8, 'available_edit_turns': 40, 'native_model_answers': 45, 'unique_response_ids': 45, 'finish_counts': dict(finishes), 'reasoning_tokens': reasoning, 'native_replay_validation_sha256': sha((RUN / 'validation.json').read_bytes()), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes()), 'served_images_verified': len(assets), 'browser_sha256': sha((RUN / 'browser-validation.json').read_bytes()), 'gpu_released': True, 'gpu_snapshot': gpu, 'task_processes': processes, 'task_model_caches_removed': sorted(temps), 'viewer_retained': 'http://127.0.0.1:8838/', 'checked_unix': time.time()}
    write(RUN / 'final-acceptance.json', result)
    print(json.dumps({k: result[k] for k in ['status', 'sessions', 'available_edit_turns', 'native_model_answers', 'unique_response_ids', 'served_images_verified', 'gpu_released']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

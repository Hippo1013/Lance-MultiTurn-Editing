#!/usr/bin/env python3
"""Evaluate MICE CU with its original IF, CC and CU/GA clients and prompts."""
import os
from pathlib import Path
import time
import urllib.request

os.environ['CUDA_VISIBLE_DEVICES'] = ''
from quality_native_pilot import RUN, SOURCES, context, module, read, verify, write, sha


def main():
    import torch
    from PIL import Image
    torch.set_num_threads(8)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        try:
            with opener.open('http://127.0.0.1:38384/health', timeout=5) as response:
                if response.status == 200:
                    break
        except Exception:
            pass
        time.sleep(5)
    # The native reward health endpoint includes the VLM and cannot be ready until
    # the TP8 model is ready. Check its listener without sending evaluation calls.
    while True:
        try:
            with opener.open('http://127.0.0.1:38383/health', timeout=10) as response:
                if response.status == 200:
                    break
        except Exception:
            pass
        time.sleep(5)
    m = verify()
    s = next(s for s in m['sessions'] if s['dataset'] == 'mice')
    r = s['raw']
    out = RUN / 'results/mice'
    if (out / 'completion.json').exists():
        return
    if (out / 'started.json').exists():
        raise RuntimeError('Existing MICE attempt requires inspection before resume')
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(EDIVAL_SERVER_URL='http://127.0.0.1:38383', EDIVAL_GA_VLM_URL='http://127.0.0.1:38382/v1', VLLM_MODEL_PATH='qwen38', EDIVAL_GA_TEMPERATURE='0.6', EDIVAL_IF_NUM_VOTES='1', EDIVAL_GA_NUM_VOTES='1', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    client = module('native_mice_client', SOURCES / 'mice/flow_grpo/edival_client.py')
    images = [Image.open(p).convert('RGB') for p in s['images']]
    metadata = [{k: r[k][t] for k in ['task_type', 'formatted_instruction', 'bg_consistency', 'unchanged_objects', 'all_objects']} for t in range(s['turn_count'])]
    write(out / 'started.json', {'unix': time.time(), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes()), 'native_setup': 'README IF temperature 0.6; native GA/CU default temperature 0.6; one native default vote'})
    # Native caller keeps base_images equal to the original source, independently
    # of the immediately previous actual output used for instruction following.
    cc, cc_extra = client.edival_cc_score_client()([images[0]] * s['turn_count'], images[1:], metadata)
    rows = [{'turn': t + 1, 'CC': cc[t]} for t in range(s['turn_count'])]
    write(out / 'scores.json', {'rows': rows, 'native_cc_details': cc_extra})
    while not all((RUN / 'results' / ds / 'completion.json').exists() for ds in ['mse', 'weave', 'lme']):
        time.sleep(5)
    for t in range(s['turn_count']):
        context('mice', turn=t+1, metric='IF')
        score, extra = client.edival_if_score_client()([images[t]], [images[t+1]], [r['instruction'][t]], [metadata[t]])
        rows[t]['IF'] = score[0]
        rows[t]['IF_reason'] = extra['reasons'][0]
        write(out / f'if-turn-{t+1}.json', {'scores': score, 'extra': extra})
        context('mice', turn=t+1, metric='GA_CU')
        score, extra = client.edival_cu_score_client()([images[:t+2]], [r['instruction'][:t+1]], [r['formatted_instruction'][:t+1]])
        rows[t]['GA_CU'] = score[0]
        write(out / f'ga-cu-turn-{t+1}.json', {'scores': score, 'extra': extra})
        write(out / 'scores.json', {'rows': rows, 'native_cc_details': cc_extra})
    write(out / 'completion.json', {'state': 'completed', 'dataset': 'mice', 'session_id': s['session_id'], 'turns_available': s['turn_count'], 'completed_unix': time.time(), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes())})
    print('MICE_NATIVE_COMPLETED', flush=True)


if __name__ == '__main__':
    main()

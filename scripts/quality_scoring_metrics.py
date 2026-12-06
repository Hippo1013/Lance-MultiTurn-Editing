#!/usr/bin/env python3
"""Run the selected sessions' original non-VLM metrics without occupying judge GPUs."""
import argparse
import json
import os
import sys
from pathlib import Path
import time
from types import SimpleNamespace

from quality_native_pilot import RUN, SOURCES, functions, module, read, sha, verify, write, link

MODEL_ROOT = Path(os.environ.get('QUALITY_METRIC_MODELS','/home/chs/models/native-evaluation'))
METRIC_DEVICE = os.environ.get('QUALITY_METRIC_DEVICE','cpu')


def wait_assets(names):
    while True:
        p = RUN / 'auxiliary-models.json'
        lock = read(p) if p.exists() else {'models': {}}
        if all(lock['models'].get(n, {}).get('state') == 'verified' for n in names):
            return lock
        time.sleep(5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['compbench', 'i2ebench', 'magicbrush', 'omni'], required=True)
    a = p.parse_args()
    if METRIC_DEVICE == 'cpu': os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TORCH_HOME'] = str(MODEL_ROOT / 'torch')
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    # The inherited optional Hub-kernels plugin targets Transformers 5.  Native
    # CPU metrics use standard Torch, exactly as when that optional plugin is absent.
    sys.modules['kernels'] = None
    import transformers.utils.import_utils as transformer_imports
    transformer_imports._kernels_available = False
    import torch
    if METRIC_DEVICE != 'cpu': torch.cuda.set_per_process_memory_fraction(8 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    import numpy as np
    from PIL import Image
    from torchvision import transforms
    import clip
    from tqdm import tqdm
    import scipy.spatial
    torch.set_num_threads(8)
    m = verify()
    s = next(x for x in m['sessions'] if x['dataset'] == a.dataset)
    out = RUN / 'results' / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'completion.json').exists():
        return
    ns = {'torch': torch, 'np': np, 'Image': Image, 'os': os, 'json': json, 'tqdm': tqdm}
    rows = []
    if a.dataset == 'compbench':
        lock = wait_assets(['clip-l14', 'squeezenet1_1'])
        from torchmetrics.multimodal import CLIPScore
        from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        from transformers import CLIPModel, CLIPProcessor
        import torch.nn.functional as F
        def local_clip_score(model_name_or_path):
            # TorchMetrics accepts a callable loader for a local checkpoint;
            # its scoring implementation and the native CLIP weights are unchanged.
            return CLIPScore(model_name_or_path=lambda: (CLIPModel.from_pretrained(model_name_or_path), CLIPProcessor.from_pretrained(model_name_or_path)))
        ns.update(CLIPScore=local_clip_score, PeakSignalNoiseRatio=PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure=StructuralSimilarityIndexMeasure, LearnedPerceptualImagePatchSimilarity=LearnedPerceptualImagePatchSimilarity, CLIPModel=CLIPModel, CLIPProcessor=CLIPProcessor, F=F)
        native = functions(SOURCES / 'compbench/eval_all.py', ns, names=['CompBenchEvaluator'])
        evaluator = native.CompBenchEvaluator(device=METRIC_DEVICE, clip_path=lock['models']['clip-l14']['path'], metric='all')
        assets = {x['sha256']: x['absolute_path'] for x in s['assets']}
        for t, record in enumerate(s['raw'], 1):
            r = record['record']
            args = [assets[r['input_image']['sha256']], s['images'][t], assets[r['mask']['sha256']], assets[r['edited_image']['sha256']]]
            images = evaluator.preprocess_images(*args)
            captions = r['caption'] if isinstance(r['caption'], list) else [r['caption']]
            result = evaluator.calculate_metrics(*images, captions)
            assert result is not None
            rows.append({'turn': t, **{k: float(v) for k, v in result.items()}})
            write(out / 'scores.json', {'rows': rows, 'native_captions': [x['record']['caption'] for x in s['raw']]})
    elif a.dataset == 'omni':
        lock = wait_assets(['clip-b32', 'vgg16'])
        from transformers import CLIPModel, CLIPProcessor
        import lpips
        mu = module('metrics_utils', SOURCES / 'omni/evaluation/metrics_utils.py')
        mu._DEVICE = METRIC_DEVICE
        # Path configuration only: the same CLIP weights, frozen on this host.
        mu._CLIP_MODEL_HF = CLIPModel.from_pretrained(lock['models']['clip-b32']['path']).to(METRIC_DEVICE)
        mu._CLIP_PROCESSOR_HF = CLIPProcessor.from_pretrained(lock['models']['clip-b32']['path'])
        native = functions(SOURCES / 'omni/evaluation/evaluate.py', dict(ns, mu=mu), names=['_resize_image', '_resize_mask', 'process_sample'], assignments=['STANDARD_SIZE'])
        assets = {x['source'].get('official_path'): x['absolute_path'] for x in s['assets']}
        for t, r in enumerate(s['raw'], 1):
            paths = {'sample_id': r['sample_id'], 'img_target': assets[r['modified_image_path']], 'mask_target': assets[r['target_mask_path']], 'img_gen': s['images'][t]}
            result = native.process_sample(paths)
            assert result is not None
            rows.append({'turn': t, **result})
            write(out / 'scores.json', {'rows': rows})
        # Same native All aggregation: BG metrics weighted by BG fraction; FG LPIPS by FG fraction.
        keys = ['LPIPS', 'PSNR', 'SSIM', 'CLIP_I', 'FG_LPIPS', 'FG_CLIP_I', 'BG_LPIPS', 'BG_CLIP_I']
        aggregate = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        for k, w in [('BG_LPIPS', '_BG_Weight'), ('BG_CLIP_I', '_BG_Weight'), ('FG_LPIPS', '_FG_Weight')]:
            weights = np.array([r[w] for r in rows])
            aggregate[k] = float(np.average([r[k] for r in rows], weights=weights)) if weights.sum() else None
        write(out / 'scores.json', {'rows': rows, 'native_all': aggregate})
    elif a.dataset == 'i2ebench':
        wait_assets(['openai-clip-b32'])
        model, preprocess = clip.load('ViT-B/32', METRIC_DEVICE, download_root=str(MODEL_ROOT / 'openai-clip'))
        native = functions(SOURCES / 'i2ebench/eval_scripts/metrics_utils/clip_utils.py', dict(ns, model=model, preprocess=preprocess, clip=clip, device=METRIC_DEVICE), names=['run_clip'])
        for t, r in enumerate(s['raw'], 1):
            value = native.run_clip(r['record']['style'], s['images'][t])
            rows.append({'turn': t, 'clip_score': value, 'native_style': r['record']['style']})
            write(out / 'scores.json', {'rows': rows})
    else:
        lock = wait_assets(['openai-clip-b32', 'dino-vits16'])
        metadata = os.environ.get('QUALITY_MAGICBRUSH_METADATA')
        if not metadata or not Path(metadata).is_file():
            raise RuntimeError('Fixed MagicBrush local_descriptions.json must be configured before scoring')
        captions = read(metadata)
        write(out / 'metadata-identity.json', {'path':metadata, 'sha256':sha(Path(metadata).read_bytes()), 'source':'frozen official MagicBrush local_descriptions.json'})
        native = functions(SOURCES / 'magicbrush/evaluation/image_eval.py', dict(ns, nn=torch.nn, transforms=transforms, clip=clip, spatial=scipy.spatial, caption_dict=captions), names=['eval_distance', 'eval_clip_i', 'eval_clip_t', 'get_final_turn_img'])
        gen = RUN / 'native/magicbrush/generated' / s['raw'][0]['record']['img_id']
        gt = RUN / 'native/magicbrush/gt' / s['raw'][0]['record']['img_id']
        for t, r in enumerate(s['raw'], 1):
            name = f"{r['record']['img_id']}_{'1' if t == 1 else 'iter_' + str(t)}.png"
            link(s['images'][t], gen / name)
            target = r['record']['target_img']
            asset = next(x['absolute_path'] for x in s['assets'] if x['sha256'] == target['sha256'])
            link(asset, gt / target['native_path'])
        pairs = [(native.get_final_turn_img(str(gen), 'generated'), native.get_final_turn_img(str(gt), 'gt'))]
        args = SimpleNamespace(device=torch.device(METRIC_DEVICE))
        scores = {'l1': native.eval_distance(pairs, 'l1'), 'l2': native.eval_distance(pairs, 'l2')}
        model, transform = clip.load('ViT-B/32', METRIC_DEVICE, download_root=str(MODEL_ROOT / 'openai-clip'))
        scores['clip-i'] = native.eval_clip_i(args, pairs, model, transform)
        scores['clip-t'], scores['clip-t_oracle'] = native.eval_clip_t(args, pairs, model, transform)
        del model
        model = torch.hub.load(str(SOURCES / 'dino'), 'dino_vits16', source='local').eval().to(METRIC_DEVICE)
        transform = transforms.Compose([transforms.Resize(256, interpolation=3), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        scores['dino'] = native.eval_clip_i(args, pairs, model, transform, metric='dino')
        scores = {key: float(value) for key, value in scores.items()}
        rows = [{'turn': s['turn_count'], **scores}]
        write(out / 'scores.json', {'rows': rows, 'final_turn': scores, 'native_setting': 'multi-turn final-turn evaluation on recursive outputs; independent single-turn branch is not applied to recursive images', 'image_pairs': pairs})
    write(out / 'completion.json', {'state': 'completed', 'dataset': a.dataset, 'session_id': s['session_id'], 'turns_available': s['turn_count'], 'evaluated_rows': len(rows), 'completed_unix': time.time(), 'manifest_sha256': sha((RUN / 'manifest.json').read_bytes())})
    print('NATIVE_METRICS_COMPLETED', a.dataset, flush=True)


if __name__ == '__main__':
    main()

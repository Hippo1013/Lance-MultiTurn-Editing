#!/usr/bin/env python3
"""Download the native metrics' original auxiliary models on the target host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    from huggingface_hub import HfApi, snapshot_download
    import clip
    import torch
    args = argparse.ArgumentParser()
    args.add_argument('--run', type=Path, required=True)
    args.add_argument('--sources', type=Path, required=True)
    a = args.parse_args()
    root = Path('/home/chs/models/native-evaluation')
    root.mkdir(parents=True, exist_ok=True)
    lock_path = a.run / 'auxiliary-models.json'
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {'models': {}, 'created_unix': time.time()}
    for short, repo in [('clip-b32', 'openai/clip-vit-base-patch32'), ('clip-l14', 'openai/clip-vit-large-patch14'), ('dinov3-l16', 'timm/vit_large_patch16_dinov3.lvd1689m'), ('bert-base-uncased', 'google-bert/bert-base-uncased')]:
        entry = lock['models'].get(short)
        if entry is None:
            info = HfApi().model_info(repo, files_metadata=True)
            names = [s.rfilename for s in info.siblings]
            patterns = ['*.json', '*.txt', '*.model', '*.tiktoken']
            patterns += ['*.safetensors'] if any(n.endswith('.safetensors') for n in names) else ['pytorch_model.bin']
            entry = {'repo': repo, 'revision': info.sha, 'allow_patterns': patterns, 'path': str(root / short), 'state': 'downloading'}
            lock['models'][short] = entry
            lock_path.write_text(json.dumps(lock, indent=2))
        if entry.get('state') == 'verified':
            assert all(digest(Path(entry['path']) / n) == v['sha256'] for n, v in entry['files'].items())
            continue
        print('DOWNLOAD', short, entry['revision'], flush=True)
        snapshot_download(repo, revision=entry['revision'], local_dir=entry['path'], allow_patterns=entry['allow_patterns'], max_workers=8)
        files = {str(p.relative_to(entry['path'])): {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in Path(entry['path']).rglob('*') if p.is_file() and '.cache' not in p.parts}
        entry.update(state='verified', files=files)
        lock_path.write_text(json.dumps(lock, indent=2))
    clip_dir = root / 'openai-clip'
    clip_dir.mkdir(exist_ok=True)
    model, _ = clip.load('ViT-B/32', device='cpu', download_root=str(clip_dir))
    del model
    p = clip_dir / 'ViT-B-32.pt'
    lock['models']['openai-clip-b32'] = {'path': str(p), 'sha256': digest(p), 'state': 'verified', 'source': 'OpenAI CLIP built-in SHA256-validated URL'}
    dino = torch.hub.load(str(a.sources / 'dino'), 'dino_vits16', source='local')
    del dino
    p = Path(os.environ['TORCH_HOME']) / 'hub/checkpoints/dino_deitsmall16_pretrain.pth'
    lock['models']['dino-vits16'] = {'path': str(p), 'sha256': digest(p), 'state': 'verified', 'source': 'facebookresearch/dino hubconf.py dino_vits16'}
    # Native LPIPS uses VGG; CompBench uses SqueezeNet. Download both backbones.
    import torchvision.models as models
    for name, fn, weights in [('vgg16', models.vgg16, models.VGG16_Weights.IMAGENET1K_V1), ('squeezenet1_1', models.squeezenet1_1, models.SqueezeNet1_1_Weights.IMAGENET1K_V1)]:
        m = fn(weights=weights)
        del m
        url = weights.url
        p = Path(os.environ['TORCH_HOME']) / 'hub/checkpoints' / url.rsplit('/', 1)[-1]
        lock['models'][name] = {'path': str(p), 'url': url, 'sha256': digest(p), 'state': 'verified'}
    p = root / 'groundingdino_swint_ogc.pth'
    url = 'https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth'
    if not p.exists():
        partial = p.with_suffix('.part')
        with urllib.request.urlopen(url, timeout=60) as src, partial.open('wb') as out:
            while block := src.read(1 << 20):
                out.write(block)
        partial.replace(p)
    lock['models']['groundingdino-swint'] = {'path': str(p), 'url': url, 'sha256': digest(p), 'state': 'verified'}
    lock['source_commits'] = {p.name: subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip() for p in a.sources.iterdir() if (p / '.git').exists()}
    lock['state'] = 'verified'
    lock['completed_unix'] = time.time()
    lock_path.write_text(json.dumps(lock, indent=2))
    print('AUXILIARY MODELS VERIFIED', flush=True)


if __name__ == '__main__':
    main()

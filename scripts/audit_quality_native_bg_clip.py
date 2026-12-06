#!/usr/bin/env python3
"""Audit native Omni BG-CLIP preprocessing without encoder or judge inference."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
sys.modules['kernels'] = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPProcessor
    run = Path('/home/chs/outputs/quality_native_pilot_20261030_v1')
    out = run / 'visual_audit_20261030_v1'
    out.mkdir(exist_ok=True)
    # Protect the existing scores, first answers, and frozen manifest.
    protected = [run / 'manifest.json', run / 'manifest-identity.json']
    protected += sorted((run / 'results').rglob('*'))
    protected += sorted((run / 'requests').rglob('*'))
    protected = [p for p in protected if p.is_file()]
    before = {str(p.relative_to(run)): sha(p) for p in protected}
    source = Path('/home/chs/tools/native-evaluator-sources/omni/evaluation/metrics_utils.py')
    source_hash = sha(source)
    names = {'calculate_clip_score', 'calculate_background_clip_score'}
    nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == 2
    processor = CLIPProcessor.from_pretrained('/home/chs/models/native-evaluation/clip-b32', local_files_only=True)

    class Capture:
        """Capture native encoder inputs; dummy features are never reported as scores."""
        def get_image_features(self, **inputs):
            self.pixels = inputs['pixel_values'].clone()
            return torch.tensor([[1., 0.], [1., 0.]])

    capture = Capture()
    scope = {'Image': Image, 'np': np, 'torch': torch, '_DEVICE': 'cpu',
             '_CLIP_MODEL_HF': capture, '_CLIP_PROCESSOR_HF': processor,
             '_initialize_device': lambda: None}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    session = next(s for s in json.loads((run / 'manifest.json').read_text())['sessions'] if s['dataset'] == 'omni')
    assets = {a['id']: a['absolute_path'] for a in session['assets']}
    scores = json.loads((run / 'results/omni/scores.json').read_text())['rows']
    rows = []
    for turn in range(1, session['turn_count'] + 1):
        gen = Image.open(session['images'][turn]).convert('RGB').resize((768, 768), Image.Resampling.LANCZOS)
        ref = Image.open(assets[f'target-{turn}']).convert('RGB').resize((768, 768), Image.Resampling.LANCZOS)
        mask = Image.open(assets[f'mask-{turn}']).convert('L').resize((768, 768), Image.Resampling.NEAREST)
        scope['calculate_clip_score'](gen, ref)
        full = capture.pixels
        _, proportion = scope['calculate_background_clip_score'](gen, ref, mask)
        bg = capture.pixels
        pixels_equal = bool(torch.equal(full, bg))
        row = {'turn': turn, 'background_proportion': float(proportion),
               'mask_has_both_regions': bool(0 < proportion < 1),
               'native_preprocessed_tensors_bitwise_equal': pixels_equal,
               'max_abs_difference': float((full-bg).abs().max()),
               'tensor_shape': list(bg.shape),
               'saved_full_clip': scores[turn-1]['CLIP_I'],
               'saved_bg_clip': scores[turn-1]['BG_CLIP_I']}
        assert row['mask_has_both_regions'] and pixels_equal
        assert row['saved_full_clip'] == row['saved_bg_clip']
        rows.append(row)
    after = {str(p.relative_to(run)): sha(p) for p in protected}
    assert before == after and source_hash == sha(source)
    evidence = {'status': 'confirmed', 'created_unix': time.time(),
                'scope': 'native AST functions plus actual local CLIPProcessor; encoder replaced by tensor capture only',
                'model_inference_calls': 0, 'judge_calls': 0,
                'finding': 'BG alpha is discarded during RGB preprocessing; BG and full-image encoder inputs are identical',
                'source': str(source), 'source_sha256': source_hash, 'rows': rows,
                'original_records_unchanged': True, 'protected_file_count': len(protected),
                'protected_sha256': before}
    (out / 'bg-clip-preprocessing.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in evidence.items() if k != 'protected_sha256'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

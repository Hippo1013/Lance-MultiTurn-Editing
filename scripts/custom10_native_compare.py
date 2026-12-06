#!/usr/bin/env python3
"""Unmodified official inference_lance.py CLI comparison of custom samples 1/2."""
from __future__ import annotations
import argparse
import hashlib
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

REVISION = '4baeee086648996f6ab12e673cbe461b0b149997'
ENGLISH_INSTRUCTIONS = {
    1: ('I want to turn this image into a poster for a stargazing event aimed at foreign tourists. '
        'All text added later must be in English. First, remove the cat and the stool in the '
        'lower-right corner to make the image a little less cluttered. Keep everything else unchanged.'),
    2: ('I want to turn this photo into a promotional image for a coffee shop aimed at overseas tourists. '
        'All text added later must be in English. First, remove the folded cloth on the left side '
        'of the counter to make the countertop a little tidier. Keep everything else unchanged.'),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    part.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_sources(plan):
    root = Path(plan['native_source'])
    manifest = read(root / 'source-manifest.json')
    if manifest['revision'] != REVISION:
        raise ValueError('Unexpected official source revision')
    for name, expected in manifest['files'].items():
        if sha(root / name) != expected:
            raise ValueError(f'Official file changed: {name}')
    for sample in plan['samples']:
        if sha(sample['source']) != sample['source_file_sha256'] or sha(sample['adapter']) != sample['adapter_file_sha256']:
            raise ValueError('Source or reference image changed')


def prepare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = read(args.baseline / 'plan.json')
    samples = []
    for sid in (1, 2):
        item = next(x for x in baseline['dataset']['samples'] if x['id'] == sid)
        reference = args.baseline / 'bare/custom10' / str(sid)
        meta = read(reference / 'turn_1.json')
        source = Path(baseline['dataset']['root']) / item['source_image']
        config = {f'{sid:04d}': dict(interleave_array=[meta['instruction'], str(source)],
                                  element_dtype_array=['text', 'image'], istarget_in_interleave=[0, 0])}
        target = args.output / f'sample_{sid}'
        config_path = args.output / f'input_{sid}.json'
        values = dict(model_path='/home/chs/model/Lance/Lance_3B',
                      vit_path='/home/chs/model/Lance/Qwen2.5-VL-ViT',
                      vit_type='qwen_2_5_vl_original', llm_qk_norm='true', llm_qk_norm_und='true',
                      llm_qk_norm_gen='true', tie_word_embeddings='false', validation_num_timesteps='30',
                      validation_timestep_shift='3.5', copy_init_moe='true', max_num_frames='121',
                      max_latent_size='64', visual_und='true', visual_gen='true', vae_model_type='wan',
                      apply_qwen_2_5_vl_pos_emb='true', apply_chat_template='false', cfg_type='0',
                      global_seed='42', validation_data_seed=str(meta['backend']['seed']),
                      validation_max_samples='1', task='image_edit', save_path_gen=str(target),
                      resolution='image_768res', text_template='true', cfg_text_scale='4',
                      cfg_renorm_type='global', cfg_renorm_min='0', use_KVcache='true',
                      enhance_prompt='false', num_frames='1', video_height='768', video_width='768',
                      val_dataset_config_file=str(config_path))
        command = [str(args.native_python), '-B', str(args.native_source / 'inference_lance.py')]
        command += [part for key, value in values.items() for part in ('--' + key, value)]
        command += ['--latent_patch_size', '1', '1', '1', '--cfg_interval', '0.4', '1.0']
        samples.append(dict(id=sid, instruction=meta['instruction'], source=str(source),
                            source_file_sha256=sha(source), source_pixel_hash=item['source_hash'],
                            adapter=str(reference / 'turn_1.png'),
                            adapter_file_sha256=sha(reference / 'turn_1.png'),
                            noise_seed=meta['backend']['seed'], output=str(target / f'{sid:06d}.png'),
                            command=command, input_config=config))
    plan = dict(native_revision=REVISION, native_source=str(args.native_source),
                native_python=str(args.native_python), baseline=str(args.baseline), samples=samples,
                execution='Direct unmodified official inference_lance.py subprocess for each sample',
                matching='Original image bytes, raw Chinese instruction, image-edit system, 768 resolution, 30 steps, BF16, shift3.5, text CFG4, image CFG1, interval(0.4,1], global/min0, target-noise seed',
                limitation='Native global seed=42 and native VAE RNG consumption are retained; adapter uses a derived per-image VAE seed. Different environments/kernels and encoding RNG prevent assuming pixel equivalence from a matching target-noise seed.')
    verify_sources(plan)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', plan)
    for sample in samples:
        write(args.output / f'input_{sample["id"]}.json', sample['input_config'])
    print(json.dumps(dict(status='prepared', samples=2, output=str(args.output))))


def prepare_english(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    chinese = read(args.chinese_run / 'plan.json')
    if read(args.chinese_run / 'status.json')['state'] != 'completed':
        raise ValueError('Chinese native reference is incomplete')
    samples = []
    for original in chinese['samples']:
        sid = original['id']
        instruction = ENGLISH_INSTRUCTIONS[sid]
        config_path = args.output / f'input_{sid}.json'
        target = args.output / f'sample_{sid}'
        command = list(original['command'])
        command[0] = str(args.native_python)
        command[command.index('--save_path_gen') + 1] = str(target)
        command[command.index('--val_dataset_config_file') + 1] = str(config_path)
        config = {f'{sid:04d}': dict(interleave_array=[instruction, original['source']],
                                  element_dtype_array=['text', 'image'], istarget_in_interleave=[0, 0])}
        sample = {**original, 'instruction': instruction, 'instruction_zh': original['instruction'],
                  'adapter': original['output'], 'adapter_file_sha256': sha(original['output']),
                  'output': str(target / f'{sid:06d}.png'), 'command': command, 'input_config': config}
        # Only interpreter/output/config paths differ in the CLI; all model and sampler arguments match.
        normalized = list(command)
        normalized[0] = original['command'][0]
        for flag in ('--save_path_gen', '--val_dataset_config_file'):
            normalized[normalized.index(flag) + 1] = original['command'][original['command'].index(flag) + 1]
        if normalized != original['command']:
            raise ValueError('Native inference arguments changed')
        samples.append(sample)
    plan = {**chinese, 'experiment': 'custom10-native-language-v1', 'baseline': str(args.chinese_run),
            'native_python': str(args.native_python), 'samples': samples,
            'environment_reference': read(args.chinese_run / 'runtime.json'),
            'reference_title': '官方原生 · 中文指令', 'output_title': '官方原生 · 英文指令',
            'page_title': 'LANCE 首轮中英文指令对照',
            'matching': 'Same official native source, weights, original PNG, system, complete CLI sampler/model arguments, global seed, target-noise seed and package versions; only the instruction is translated.',
            'limitation': 'Two purposive cases at one fixed seed each. Translation preserves intent but changes wording/tokenization. This does not estimate general Chinese-versus-English capability.'}
    verify_sources(plan)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', plan)
    for sample in samples:
        write(args.output / f'input_{sample["id"]}.json', sample['input_config'])
    print(json.dumps(dict(status='prepared', experiment=plan['experiment'], samples=2)))


def run(args):
    plan = read(args.output / 'plan.json')
    verify_sources(plan)
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'diffusers', 'flash-attn', 'Pillow', 'numpy'):
        packages[name] = importlib.metadata.version(name)
    if 'environment_reference' in plan:
        if packages != plan['environment_reference']['packages'] or sys.version != plan['environment_reference']['python']:
            raise ValueError('Native environment differs from Chinese reference')
    write(args.output / 'runtime.json', dict(python=sys.version, executable=sys.executable, packages=packages,
                                            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    rows = []
    for sample in plan['samples']:
        target = Path(sample['output'])
        if target.parent.exists():
            raise FileExistsError(target.parent)
        write(args.output / 'status.json', dict(state='running', sample=sample['id'], completed=len(rows)))
        env = os.environ.copy()
        env['PYTHONPATH'] = plan['native_source']
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'):
            env.pop(name, None)
        started = time.time()
        with (args.output / f'native_{sample["id"]}.log').open('w') as log:
            result = subprocess.run(sample['command'], cwd=plan['native_source'], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        row = dict(sample_id=sample['id'], exit_code=result.returncode, wall_seconds=time.time() - started)
        write(args.output / f'process_{sample["id"]}.json', row)
        if result.returncode or not target.exists():
            write(args.output / 'status.json', dict(state='failed', **row))
            raise RuntimeError(f'Native entry failed for sample {sample["id"]}: {result.returncode}')
        from PIL import Image
        import numpy as np
        with Image.open(target) as image:
            native = np.asarray(image.convert('RGB')).copy()
            if image.size != (768, 768):
                raise ValueError('Unexpected native output size')
        with Image.open(sample['adapter']) as image:
            adapter = np.asarray(image.convert('RGB')).copy()
        row.update(native_file_sha256=sha(target), adapter_file_sha256=sha(sample['adapter']),
                   identical_pixels=bool(np.array_equal(native, adapter)),
                   pixel_mae_0_255=float(np.abs(native.astype(float) - adapter.astype(float)).mean()))
        rows.append(row)
        write(args.output / 'comparison.json', rows)
        print(json.dumps(row), flush=True)
    verify_sources(plan)
    write(args.output / 'status.json', dict(state='completed', samples=2, rows=rows))


def serve(args):
    plan = read(args.output / 'plan.json')
    images = {}
    sections = []
    for sample in plan['samples']:
        sid = sample['id']
        figures = []
        for key, title in (('source', '原图'), ('adapter', plan.get('reference_title', '现有适配结果 · 第一轮')),
                           ('output', plan.get('output_title', '官方原生结果 · 第一轮'))):
            route = f'/image/{sid}/{key}'
            images[route] = Path(sample[key])
            figures.append(f'<figure><figcaption>{title}</figcaption><a href="{route}" target="_blank"><img src="{route}"></a></figure>')
        instructions = ('<p><strong>中文：</strong>' + html.escape(sample['instruction_zh']) + '</p>'
                        '<p><strong>英文：</strong>' + html.escape(sample['instruction']) + '</p>') if 'instruction_zh' in sample else '<p>' + html.escape(sample['instruction']) + '</p>'
        sections.append(f'<section><h2>样本 {sid} 首轮对照</h2>{instructions}<div class="row">{"".join(figures)}</div></section>')
    title = html.escape(plan.get('page_title', 'LANCE 原生首轮对照'))
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>body{{font:16px/1.6 system-ui;background:#f4f5ef;color:#243832;margin:32px auto;max-width:1600px;padding:0 24px}}'
            'h1{font-size:28px}h2{font-size:22px}.row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}figure{margin:0}img{width:100%;border-radius:8px;background:#e1e5df}'
            'figcaption{margin:10px 0;font-weight:600}section{background:white;padding:24px;margin:24px 0;border-radius:10px}p{color:#52635b}@media(max-width:700px){.row{grid-template-columns:1fr}}</style>'
            f'<h1>{title}</h1><p>固定原图、官方原生入口、推理参数和种子。点击图片查看原尺寸。</p>'
            + ''.join(sections) + '</html>').encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/':
                body, mime = page, 'text/html; charset=utf-8'
            elif route in images and images[route].is_file():
                body, mime = images[route].read_bytes(), 'image/png'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'prepare-english', 'run', 'serve'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_20261025_v3'))
    parser.add_argument('--native-source', type=Path, default=Path('/home/chs/tools/Lance-native') / REVISION)
    parser.add_argument('--native-python', type=Path)
    parser.add_argument('--chinese-run', type=Path, default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_native_20261025_v1'))
    parser.add_argument('--port', type=int, default=8776)
    args = parser.parse_args()
    if args.command in ('prepare', 'prepare-english') and args.native_python is None:
        parser.error('--native-python required for prepare')
    globals()[args.command.replace('-', '_')](args)


if __name__ == '__main__':
    main()

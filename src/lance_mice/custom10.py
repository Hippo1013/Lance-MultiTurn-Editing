"""Source parsing and engineering validation for the custom history ten-set."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .protocol import CHAT_PROTOCOL_VERSION, PROTOCOL_VERSION, derive_seed, history_segments
from .settings import Settings

OFFICIAL_COMMIT = '9717d9160ed16fedfdad5ce39ccbc6c9d69695e0'
OFFICIAL_SOURCE = f'https://github.com/bytedance/Lance/blob/{OFFICIAL_COMMIT}/data/common.py'
SYSTEM_PROMPT = (
    'Describe the key features of the input image (color, shape, size, '
    'texture, objects, background), then explain how the user’s text '
    'instruction should alter or modify the image. Generate a new image '
    'that meets the user’s requirements while maintaining consistency '
    'with the original input where appropriate.'
)
SYSTEM_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
PROTOCOLS = {'bare': PROTOCOL_VERSION, 'chat': CHAT_PROTOCOL_VERSION}
EXPECTED_TURNS = {i: 4 if i in (2, 9, 10) else 3 for i in range(1, 11)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def settings(mode):
    return Settings(cache_mode='prefix', history_protocol=PROTOCOLS[mode])


def system_segments():
    return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n',
            '<|im_end|>\n<|im_start|>assistant\n')


def parse_description(path, sample_id):
    text = Path(path).read_text(encoding='utf-8')
    title = re.search(r'^# (.+)$', text, re.M).group(1)
    def field(name):
        match = re.search(r'^- ' + re.escape(name) + r'：(.+)$', text, re.M)
        if not match:
            raise ValueError(f'Missing {name}: {path}')
        return match.group(1)
    # Only blockquotes in the explicit edit-instruction section are model input.
    section = re.split(r'^## [三四]轮编辑指令\s*$', text, flags=re.M)
    if len(section) != 2:
        raise ValueError(f'Missing or duplicate instruction section: {path}')
    blocks = re.split(r'^### 第 (\d+) 轮：([^\n]+)\n', section[1], flags=re.M)
    instructions, turn_titles = [], []
    for i in range(1, len(blocks), 3):
        number, turn_title, body = blocks[i:i + 3]
        lines = [line[2:] for line in body.splitlines() if line.startswith('> ')]
        if int(number) != len(instructions) + 1 or len(lines) != 1 or not lines[0].strip():
            raise ValueError(f'Invalid instruction block: {path}, turn {number}')
        instructions.append(lines[0])
        turn_titles.append(turn_title)
    if len(instructions) != EXPECTED_TURNS[sample_id]:
        raise ValueError(f'Unexpected turn count: {path}')
    return dict(id=sample_id, title=title, task_type=field('类型'),
                dependence=field('历史依赖'), style=field('图像风格'),
                instructions=instructions, turn_titles=turn_titles)


def build_dataset_file(root):
    """One-time conversion on the server; inference consumes dataset.json only."""
    from PIL import Image
    from .images import image_hash
    from .protocol import digest
    root = Path(root).resolve()
    target = root / 'dataset.json'
    if target.exists():
        dataset_manifest(root)
        return target
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*'))
             if p.is_file() and not any(x.startswith('.') for x in p.relative_to(root).parts)}
    expected = {'README.md', 'agent.md'} | {f'{i}/{name}' for i in range(1, 11)
                                          for name in ('原图.png', '样本说明.md')}
    if set(files) != expected:
        raise ValueError(f'Unexpected dataset files: {set(files) ^ expected}')
    samples = []
    for i in range(1, 11):
        item = parse_description(root / str(i) / '样本说明.md', i)
        item['source_image'] = f'{i}/原图.png'
        with Image.open(root / str(i) / '原图.png') as image:
            item.update(source_hash=image_hash(image), source_size=list(image.size))
        samples.append(item)
    payload = dict(schema='lance-history-editing-dataset-v1', name='custom-history-10-v1',
                   source_files=files, samples=samples, sessions=10, turns=33)
    payload['fingerprint'] = digest(payload)
    staging = target.with_suffix('.json.part')
    staging.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    staging.replace(target)
    return target


def dataset_manifest(root):
    """Load the fixed structured dataset, without extracting instructions from Markdown."""
    from PIL import Image
    from .images import image_hash
    from .protocol import digest
    root = Path(root).resolve()
    path = root / 'dataset.json'
    data = read(path)
    identity = {k: v for k, v in data.items() if k != 'fingerprint'}
    if data['schema'] != 'lance-history-editing-dataset-v1' or digest(identity) != data['fingerprint']:
        raise ValueError('Structured dataset identity mismatch')
    if [s['id'] for s in data['samples']] != list(range(1, 11)):
        raise ValueError('Expected ten ordered samples')
    for name, expected in data['source_files'].items():
        source = (root / name).resolve()
        if not source.is_relative_to(root) or sha(source) != expected:
            raise ValueError(f'Dataset source changed: {name}')
    for item in data['samples']:
        image = (root / item['source_image']).resolve()
        if not image.is_relative_to(root) or len(item['instructions']) != EXPECTED_TURNS[item['id']]:
            raise ValueError('Invalid structured dataset sample')
        if any(not isinstance(x, str) or not x.strip() for x in item['instructions']):
            raise ValueError('Empty structured instruction')
        with Image.open(image) as pixels:
            if list(pixels.size) != item['source_size'] or image_hash(pixels) != item['source_hash']:
                raise ValueError('Structured source pixels changed')
    return dict(root=str(root), files={**data['source_files'], 'dataset.json': sha(path)},
                samples=data['samples'], sessions=10, turns=33,
                dataset_fingerprint=data['fingerprint'], schema=data['schema'])


def check_trace(meta, instructions, mode, sid):
    backend = meta['backend']
    if backend['protocol'] != PROTOCOLS[mode] or backend['seed'] != derive_seed(42, sid, 'noise', len(instructions)):
        raise ValueError('Protocol or seed mismatch')
    if backend['system_prompt_sha256'] != SYSTEM_SHA256 or tuple(backend['system_segments']) != system_segments():
        raise ValueError('Official system prompt mismatch')
    for name, current in (('positive_trace', True), ('negative_trace', False)):
        trace = backend[name]
        for kind in ('vit', 'vae'):
            if [s['image_index'] for s in trace if s['kind'] == kind] != list(range(len(instructions))):
                raise ValueError(f'Incomplete image history: {name}, {kind}')
        expected = history_segments(instructions, version=PROTOCOLS[mode])
        expected_text = [(s.role, s.turn, s.text) for s in expected
                         if s.kind == 'text' and (current or s.role != 'current')]
        actual_text = [(s['role'], s['turn'], s['text']) for s in trace if s['kind'] == 'text']
        if actual_text != expected_text:
            raise ValueError(f'Actual input trace differs: {name}')
    if backend['image_hashes'] != meta['input_hashes']:
        raise ValueError('Backend history hashes differ')


def validate_session(output, item, mode, *, require_complete=True):
    from PIL import Image
    from .images import image_hash
    from .protocol import digest
    root = Path(output)
    run = read(root / mode / 'run.json')
    sid = f'custom10/{item["id"]}'
    directory = root / mode / sid
    spec = read(directory / 'session.json')
    expected_fingerprint = digest([sid, tuple(item['instructions']), item['source_hash'],
                                   settings(mode).identity(), run['fingerprint']])
    if (spec['fingerprint'] != expected_fingerprint or spec['instructions'] != item['instructions']
            or spec['source_hash'] != item['source_hash'] or spec['session_id'] != sid):
        raise ValueError(f'Session identity mismatch: {directory}')
    with Image.open(directory / 'turn_0_input.png') as image:
        if image_hash(image) != item['source_hash']:
            raise ValueError('Saved source changed')
    hashes, completed = [item['source_hash']], 0
    for turn in range(1, len(item['instructions']) + 1):
        png, meta_path = directory / f'turn_{turn}.png', directory / f'turn_{turn}.json'
        if not png.exists() and not meta_path.exists() and not require_complete:
            if any(directory.glob(f'turn_{turn + 1}.*')):
                raise ValueError('History gap')
            break
        meta = read(meta_path)
        with Image.open(png) as image:
            pixels, size = image_hash(image), image.size
        if (meta['session_fingerprint'] != spec['fingerprint'] or meta['turn'] != turn
                or meta['instruction'] != item['instructions'][turn - 1]
                or meta['input_hashes'] != hashes or meta['output_hash'] != pixels or size != (768, 768)):
            raise ValueError(f'History or output mismatch: {png}')
        check_trace(meta, item['instructions'][:turn], mode, sid)
        hashes.append(pixels)
        completed += 1
    if require_complete and completed != len(item['instructions']):
        raise ValueError(f'Incomplete session: {directory}')
    return completed

import json
import tempfile
import unittest
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from PIL import Image
from lance_mice.custom10 import (SYSTEM_SHA256, SYSTEM_PROMPT, build_dataset_file, dataset_manifest, parse_description,
                                settings, system_segments, validate_session)
from lance_mice.dataset import Sample
from lance_mice.images import image_hash
from lance_mice.protocol import derive_seed, history_segments
from lance_mice.runner import run_session


class FakeBackend:
    def __init__(self, mode, fail_at=None):
        self.mode, self.fail_at, self.calls = mode, fail_at, []

    def edit(self, sid, images, instructions, **kwargs):
        turn = len(instructions)
        if turn == self.fail_at:
            raise RuntimeError('simulated interruption')
        self.calls.append(turn)
        trace = []
        for segment in history_segments(instructions, version=settings(self.mode).history_protocol):
            if segment.kind == 'image':
                trace.extend(dict(kind=k, image_index=segment.image_index) for k in ('vit', 'vae'))
            else:
                trace.append(dict(kind='text', role=segment.role, turn=segment.turn, text=segment.text))
        meta = dict(protocol=settings(self.mode).history_protocol, seed=derive_seed(42, sid, 'noise', turn),
                    system_prompt_sha256=SYSTEM_SHA256, system_segments=list(system_segments()),
                    positive_trace=trace, negative_trace=[x for x in trace if x.get('role') != 'current'],
                    image_hashes=[image_hash(x) for x in images])
        return Image.new('RGB', (768, 768), (turn * 20, 30, 40)), meta


class Custom10Tests(unittest.TestCase):
    def test_structured_dataset_is_direct_inference_source(self):
        with tempfile.TemporaryDirectory(prefix='custom10-dataset-') as directory:
            root = Path(directory)
            (root / 'README.md').write_text('dataset')
            (root / 'agent.md').write_text('rules')
            for i in range(1, 11):
                sample = root / str(i)
                sample.mkdir()
                Image.new('RGB', (16, 16), 'white').save(sample / '原图.png')
                n = 4 if i in (2, 9, 10) else 3
                sample.joinpath('样本说明.md').write_text(
                    f'# 样本 {i}：测试\n- 类型：规则\n- 历史依赖：约定\n- 图像风格：摄影\n'
                    + f'## {"四" if n == 4 else "三"}轮编辑指令\n'
                    + ''.join(f'### 第 {t} 轮：步骤\n\n> 指令 {i}-{t}。\n\n' for t in range(1, n + 1)))
            path = build_dataset_file(root)
            with patch('lance_mice.custom10.parse_description', side_effect=AssertionError('Markdown reparse')):
                loaded = dataset_manifest(root)
            self.assertEqual(sum(len(x['instructions']) for x in loaded['samples']), 33)
            self.assertEqual(loaded['samples'][0]['source_image'], '1/原图.png')
            changed = json.loads(path.read_text())
            changed['samples'][0]['instructions'][0] = 'tampered'
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                dataset_manifest(root)

    def test_prepared_manifest_survives_json_roundtrip(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/custom10_eval.py'
        spec = importlib.util.spec_from_file_location('custom10_entry_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='custom10-manifest-') as directory:
            args = SimpleNamespace(output=Path(directory) / 'output', dataset=Path(directory), model=Path(directory))
            with patch.object(module, 'dataset_manifest', return_value={'root': directory}), \
                    patch.object(module, 'source_identity', return_value={}), \
                    patch('lance_mice.runner.model_identity', return_value={}):
                module.prepare(args)
                self.assertEqual(module.checked_plan(args)['version'], 'custom10-official-system-v1')

    def test_official_prompt(self):
        self.assertEqual(SYSTEM_SHA256, 'fd17d2bf186ddbfbd985af0db10314fedf49a29ef55103da23309fe51491f75b')
        self.assertEqual(SYSTEM_PROMPT.count('’'), 2)

    def test_four_turn_resume_and_tampering(self):
        with tempfile.TemporaryDirectory(prefix='custom10-test-') as directory:
            root = Path(directory)
            image = root / 'source.png'
            Image.new('RGB', (1254, 1254), 'white').save(image)
            sample = Sample('custom10', '2', image, ('中文一', '中文二', '中文三', '中文四'))
            item = dict(id=2, instructions=list(sample.instructions), source_hash=image_hash(sample.read_source()))
            for mode in ('bare', 'chat'):
                arm = root / mode
                arm.mkdir()
                (arm / 'run.json').write_text(json.dumps(dict(fingerprint='run')))
                first = FakeBackend(mode, fail_at=3)
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    run_session(sample, arm, settings(mode), first, run_id='run', max_turns=4)
                second = FakeBackend(mode)
                run_session(sample, arm, settings(mode), second, run_id='run', max_turns=4, resume=True)
                self.assertEqual(second.calls, [3, 4])
                self.assertEqual(validate_session(root, item, mode), 4)
                meta = arm / 'custom10/2/turn_4.json'
                value = json.loads(meta.read_text())
                value['input_hashes'][1] = 'tampered'
                meta.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    validate_session(root, item, mode)

    def test_instruction_section_excludes_generation_prompt(self):
        with tempfile.TemporaryDirectory(prefix='custom10-parser-') as directory:
            path = Path(directory) / '样本说明.md'
            path.write_text('# 样本 2：测试\n- 类型：规则\n- 历史依赖：约定\n- 图像风格：摄影\n'
                            '## 原图生成提示词\n> 不得输入模型的生成提示词\n## 四轮编辑指令\n' +
                            ''.join(f'### 第 {i} 轮：步骤\n\n> 中文指令 {i}。\n\n' for i in range(1, 5)))
            item = parse_description(path, 2)
            self.assertEqual(item['instructions'], [f'中文指令 {i}。' for i in range(1, 5)])
            self.assertNotIn('生成提示词', ''.join(item['instructions']))


if __name__ == '__main__':
    unittest.main()

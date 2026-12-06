"""CPU regression checks for long histories, numbering and immutable resume."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('quality_eval', PROJECT / 'scripts/quality_eval.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


class FakeBackend:
    def __init__(self, numbered=False):
        self.numbered, self.calls = numbered, []

    def edit(self, sid, images, instructions, **kwargs):
        turn = len(instructions)
        self.calls.append(turn)
        image = Image.new('RGB', q.bucket_size(*images[0].size), (turn, 20, 30))
        traces = {}
        for name, positive in [('positive_trace', True), ('negative_trace', False)]:
            trace = []
            for segment in q.segments(instructions, self.numbered):
                if segment.kind == 'image':
                    trace.extend(dict(kind=k, image_index=segment.image_index) for k in ('vit', 'vae'))
                elif positive or segment.role != 'current':
                    trace.append(dict(kind='text', role=segment.role, turn=segment.turn, text=segment.text))
            traces[name] = trace
        return image, dict(quality_protocol=q.VERSION, protocol=q.CHAT_PROTOCOL_VERSION,
                           numbered_images=self.numbered, seed=q.derive_seed(42, sid, 'noise', turn),
                           system_prompt_sha256=q.SYSTEM_SHA256,
                           system_segments=list(q.strings(turn, self.numbered)),
                           image_hashes=[q.image_hash(im) for im in images], **traces)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='quality-test-', dir=os.environ['TMPDIR'])
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.png'
        Image.new('RGB', (120, 80)).save(self.source)

    def tearDown(self):
        self.tmp.cleanup()

    def setup_case(self, turns=10, numbered=False):
        ds = 'weave' if numbered else 'lme'
        instructions = tuple(f'Edit Image #{i}.' if numbered else f'Edit number {i}.' for i in range(1, turns + 1))
        sample = q.Sample(ds, 'test', self.source, instructions)
        item = dict(session_id=sample.session_id, instructions=list(instructions),
                    source_hash=q.image_hash(sample.read_source()), source_size=[120, 80], numbered_images=numbered)
        return sample, item

    def test_ten_turn_resume_uses_saved_history(self):
        sample, item = self.setup_case()
        first = FakeBackend()
        q.run_session(sample, self.root, q.SETTINGS, first, run_id='test', max_turns=4)
        self.assertEqual(q.validate_session(self.root, item, 'test', complete=False), 4)
        saved = {p.name: q.sha(p) for p in (self.root / sample.session_id).glob('turn_*')}
        second = FakeBackend()
        q.run_session(sample, self.root, q.SETTINGS, second, run_id='test', max_turns=10, resume=True)
        self.assertEqual(second.calls, list(range(5, 11)))
        self.assertEqual(q.validate_session(self.root, item, 'test'), 10)
        for name, value in saved.items():
            self.assertEqual(q.sha(self.root / sample.session_id / name), value)

    def test_weave_numbered_history_and_cfg(self):
        sample, item = self.setup_case(5, True)
        q.run_session(sample, self.root, q.SETTINGS, FakeBackend(True), run_id='test', max_turns=5)
        self.assertEqual(q.validate_session(self.root, item, 'test'), 5)
        self.assertTrue(q.strings(5, True)[1].endswith('Image #6:\n'))
        labels = [s.text for s in q.segments(list(sample.instructions), True) if s.role == 'image_label']
        self.assertEqual(labels, [f'Image #{i}:\n' for i in range(1, 6)])

    def test_tampered_history_rejected(self):
        sample, item = self.setup_case(2)
        q.run_session(sample, self.root, q.SETTINGS, FakeBackend(), run_id='test', max_turns=1)
        Image.new('RGB', (768, 768), 'red').save(self.root / sample.session_id / 'turn_1.png')
        with self.assertRaises(ValueError):
            q.validate_session(self.root, item, 'test', complete=False)

    def test_orphan_and_gap_rejected(self):
        sample, item = self.setup_case(3)
        q.run_session(sample, self.root, q.SETTINGS, FakeBackend(), run_id='test', max_turns=3)
        directory = self.root / sample.session_id
        (directory / 'turn_2.json').unlink()
        with self.assertRaises(ValueError):
            q.validate_session(self.root, item, 'test', complete=False)
        (directory / 'turn_2.png').unlink()
        with self.assertRaises(ValueError):
            q.validate_session(self.root, item, 'test', complete=False)

    def test_changed_instruction_rejected(self):
        sample, item = self.setup_case(2)
        q.run_session(sample, self.root, q.SETTINGS, FakeBackend(), run_id='test', max_turns=2)
        item['instructions'][0] = 'Changed instruction'
        with self.assertRaises(ValueError):
            q.validate_session(self.root, item, 'test')

    def test_default_segments_preserved(self):
        from lance_mice.protocol import history_segments
        instructions = ['one', 'two']
        self.assertEqual(q.segments(instructions), history_segments(instructions, version=q.CHAT_PROTOCOL_VERSION))


if __name__ == '__main__':
    unittest.main()

"""Trace-coordinate regressions, executable without torch or model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


def trace_fields(kind, start, count, path=None):
    tree = ast.parse((path or ROOT / 'src/lance_mice/omni_pipeline.py').read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_prefill_image')
    for call in ast.walk(method):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or ast.unparse(call.func) != 'trace.append':
            continue
        node = call.args[0]
        fields = {k.value: v for k, v in zip(node.keys, node.values)}
        if ast.literal_eval(fields['kind']) != kind:
            continue
        names = ('tokens', 'spatial_tokens', 'input_spatial_tokens', 'input_marker_positions',
                 'marker_key_positions', 'cache_order', 'cache_identity_verified', 'image_trace_schema')
        return {k: eval(compile(ast.Expression(fields[k]), '<trace>', 'eval'),
                        {'start': start, 'lens': [start + count + 2]}) for k in names}
    raise AssertionError(kind)


class TestCacheTrace(unittest.TestCase):
    def test_every_token_identity_and_history_offset(self):
        # All six 768-area buckets plus the existing 512px semantic protocol.
        for w, h in [(1184, 512), (1024, 576), (896, 672), (768, 768), (672, 896), (576, 1024), (512, 512)]:
            start = 37
            for image in range(10):
                for kind, count in [('vit', (w // 28) * (h // 28)), ('vae', (w // 16) * (h // 16))]:
                    with self.subTest(size=(w, h), image=image, kind=kind):
                        x = trace_fields(kind, start, count)
                        spatial = [('patch', image, kind, i) for i in range(count)]
                        markers = [('start', image, kind), ('end', image, kind)]
                        input_order = markers[:1] + spatial + markers[1:]
                        cached = input_order if kind == 'vit' else markers + spatial
                        lo, hi = x['spatial_tokens']
                        self.assertEqual(cached[lo-start:hi-start], spatial)
                        self.assertEqual([cached[p-start] for p in x['marker_key_positions']], markers)
                        lo, hi = x['input_spatial_tokens']
                        self.assertEqual(input_order[lo-start:hi-start], spatial)
                        self.assertFalse(x['cache_identity_verified'])
                        if kind == 'vae':
                            self.assertNotEqual(cached[1:-1], spatial)  # same length, wrong identity
                        start += count + 2
                start += 11  # intervening instruction tokens

    def test_semantic_wrapper_preserves_input_coordinates(self):
        tree = ast.parse((ROOT / 'src/lance_mice/semantic_pipeline.py').read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_prefill_image')
        base = type('Base', (), {'_prefill_image': lambda self, *a: None})
        cls = ast.ClassDef(name='Semantic', bases=[ast.Name(id='Base', ctx=ast.Load())], keywords=[], body=[method], decorator_list=[])
        env = {'Base': base}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), '<semantic>', 'exec'), env)
        pipeline = env['Semantic']()
        pipeline.identity_audit = SimpleNamespace(orders={}, image_cache_order=lambda: [0, 5, 1, 2, 3, 4])
        trace = [trace_fields('vit', 17, 4), trace_fields('vae', 23, 4)]
        pipeline._prefill_image(None, None, 0, '', None, None, trace)
        self.assertEqual(trace[1]['input_spatial_tokens'], [24, 28])
        self.assertEqual(trace[1]['spatial_tokens'], [25, 29])
        self.assertTrue(all(x['cache_identity_verified'] for x in trace))


if __name__ == '__main__':
    unittest.main()

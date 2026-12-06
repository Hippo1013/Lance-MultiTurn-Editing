import unittest
from types import SimpleNamespace
import numpy as np
import torch
from lance_mice.intervention import InterventionConfig, object_keys, biased_attention, AttentionIntervention


def trace():
    return [dict(kind='vit', image_index=0, tokens=[1, 7], spatial_tokens=[2, 6], grid_hw=[2, 2],
                 marker_key_positions=[1, 6], cache_identity_verified=True),
            dict(kind='vae', image_index=0, tokens=[7, 13], spatial_tokens=[9, 13], grid_hw=[2, 2],
                 marker_key_positions=[7, 8], cache_identity_verified=True),
            dict(kind='text', role='current', turn=1, tokens=[13, 15], text='ab',
                 token_ids=[101, 102], offsets=[[0, 1], [1, 2]])]


class Native(torch.nn.Module):
    def forward(self, q, k, v, attn_metadata=None):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


class Layer(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_idx, self.attn_noncausal_local = i, Native()
    def _forward_gen(self):
        pass


class Bagel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=2, num_attention_heads=4))
        self.blocks = torch.nn.ModuleList([Layer(0), Layer(1)])
    def forward(self, q, k, v, timestep=None):
        return [m.attn_noncausal_local(q, k, v) for m in self.blocks]


class TestIntervention(unittest.TestCase):
    def test_formula_value_and_chunks(self):
        torch.manual_seed(7)
        q, k, v = torch.randn(3, 9, 8), torch.randn(3, 17, 8), torch.randn(3, 17, 8)
        keys = torch.tensor([0, 3, 8, 16])
        original = (q.double() @ k.double().transpose(-1, -2) / np.sqrt(8)).softmax(-1)
        for alpha in (1., 1.5, 2., 4., 5., 10.):
            weights = original.clone()
            weights[..., keys] *= alpha
            weights /= weights.sum(-1, keepdim=True)
            expected = weights @ v.double()
            for chunk in (1, 4, 64):
                actual, stats = biased_attention(q, k, v, keys, alpha, chunk)
                torch.testing.assert_close(actual.double(), expected, atol=4e-7, rtol=4e-6)
                torch.testing.assert_close(stats[:, 1].double(), weights[..., keys].sum(-1).mean(-1), atol=2e-7, rtol=1e-6)
                self.assertLess(float(stats[:, 2:].max()), 1e-6)
                torch.testing.assert_close(weights[..., 0] / weights[..., 3], original[..., 0] / original[..., 3])

    def test_mapping_markers_and_missing(self):
        from lance_mice.attention_regions_v2 import region_layout
        layout = region_layout(trace(), 16, 2, 5)
        keys, counts = object_keys(layout, ['I0', 'T1'])
        self.assertEqual(keys.tolist(), [2, 3, 4, 5, 9, 10, 11, 12, 13, 14])
        self.assertEqual(counts, {'I0': 8, 'T1': 2})
        with self.assertRaises(ValueError): object_keys(layout, ['T2'])
        broken = trace(); broken[1]['spatial_tokens'] = [8, 12]
        with self.assertRaises(ValueError): region_layout(broken, 16, 2, 5)

    def test_config_rejection(self):
        for change in ({'alpha': 0}, {'alpha': float('nan')}, {'objects': ['T0']}, {'objects': ['T01']},
                       {'objects': ['T1', 'T1']}, {'heads': []}, {'steps': [0]}, {'layers': [True]},
                       {'query_chunk': 1000}, {'recompute_noop': True}, {'layer_heads': [[1, 0]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                InterventionConfig.parse({'objects': ['T1'], **change})
        for change in ({'steps': [31]}, {'layers': [37]}, {'heads': [17]}, {'layer_heads': [[37, 1]]},
                       {'layers': [1], 'layer_heads': [[2, 1]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                InterventionConfig.parse({'objects': ['T1'], **change}).selection(30, 36, 16)

    def test_scope_noop_and_cleanup(self):
        torch.manual_seed(9)
        bagel = Bagel()
        q, k, v = torch.randn(2, 7, 4, 8), torch.randn(2, 23, 4, 8), torch.randn(2, 23, 4, 8)
        original = bagel(q=q, k=k, v=v)
        for alpha in (1., 2.):
            config = dict(objects=['T1'], alpha=alpha, steps=[2], layers=[2], layer_heads=[[2, 3]])
            inter = AttentionIntervention(bagel, trace(), 16, 2, 5, 2, config)
            with inter:
                first = bagel(q=q, k=k, v=v)
                second = bagel(q=q, k=k, v=v)
            for x, y in zip(first, original): self.assertTrue(torch.equal(x, y))
            self.assertTrue(torch.equal(second[0], original[0]))
            self.assertTrue(torch.equal(second[1][1], original[1][1]))
            self.assertTrue(torch.equal(second[1][0, :2], original[1][0, :2]))
            self.assertTrue(torch.equal(second[1][0, 2:, [0, 1, 3]], original[1][0, 2:, [0, 1, 3]]))
            self.assertEqual(torch.equal(second[1], original[1]), alpha == 1)
            evidence = inter.evidence()
            self.assertEqual(evidence['selected_positions'], 1)
            self.assertEqual(evidence['visited_positions'], 4)
            for x, y in zip(bagel(q=q, k=k, v=v), original): self.assertTrue(torch.equal(x, y))
            self.assertTrue(all(not m.attn_noncausal_local._forward_hooks for m in bagel.blocks))

    def test_exception_cleanup_and_incomplete_coverage(self):
        bagel = Bagel(); original = bagel.forward
        inter = AttentionIntervention(bagel, trace(), 16, 2, 5, 2, dict(objects=['T1']))
        with self.assertRaises(RuntimeError):
            with inter: raise RuntimeError('test')
        self.assertEqual(bagel.forward, original)
        with self.assertRaises(ValueError): inter.evidence()
        self.assertTrue(all(not m.attn_noncausal_local._forward_hooks for m in bagel.blocks))

    def test_focus_strengths_and_recomputed_noop(self):
        from lance_mice.focus import resolve_focus
        torch.manual_seed(17)
        bagel = Bagel()
        q, k, v = torch.randn(2, 7, 4, 8), torch.randn(2, 23, 4, 8), torch.randn(2, 23, 4, 8)
        native = bagel(q=q, k=k, v=v)
        focus = resolve_focus(dict(images=[], texts=[dict(instruction_id='T1',
                              spans=[dict(quote='a', occurrence=1)])]), ['ab'])
        for alpha in (1., 5., 10.):
            controller = AttentionIntervention(bagel, trace(), 16, 2, 5, 1,
                dict(focus=focus, alpha=alpha, recompute_noop=(alpha==1)))
            with controller:
                outputs = bagel(q=q, k=k, v=v)
            for actual, original in zip(outputs, native):
                self.assertTrue(torch.equal(actual[1:], original[1:]))
                self.assertTrue(torch.equal(actual[0,:2], original[0,:2]))
            report = controller.evidence()
            self.assertEqual(report['key_positions'], [13])
            self.assertNotIn('rows', report)
            self.assertLess(report['summary']['max_formula_error'], 5e-6)
            if alpha>1:self.assertGreater(report['summary']['mean_post_mass'],report['summary']['mean_pre_mass'])


if __name__ == '__main__': unittest.main()

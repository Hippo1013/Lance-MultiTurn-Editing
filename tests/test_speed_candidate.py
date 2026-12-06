"""Engineering-only deferred validation, without loading model or CUDA."""
import ast,math,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from lance_mice.deferred_checks import DeferredChecks

ROOT=Path(__file__).resolve().parents[1]

def load_attention(name,checks):
    tree=ast.parse((ROOT/'src/lance_mice'/name).read_text())
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='packed_biased_attention')
    scope=dict(torch=torch,math=math,CHECKS=checks)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name,'exec'),scope)
    return scope[node.name]

class DeferredValidationTests(unittest.TestCase):
    def test_gpu_constant_cache_is_per_bundle(self):
        checks=DeferredChecks();first=checks.cached(("keys",0),lambda:torch.tensor([1,2]))
        self.assertIs(first,checks.cached(("keys",0),lambda:torch.tensor([9])))
        checks.reset();self.assertEqual(checks.cached(("keys",0),lambda:torch.tensor([9])).tolist(),[9])

    def test_independent_failure_gates_receipt(self):
        checks=DeferredChecks();checks.equal(torch.zeros(1),torch.ones(1),'wrong_cache')
        with self.assertRaisesRegex(ValueError,'wrong_cache'):checks.flush()
        self.assertIsNone(checks.summary)

    def test_shape_failure_is_immediate(self):
        with self.assertRaisesRegex(ValueError,'shape mismatch'):DeferredChecks().equal(torch.ones(2),torch.ones(3))

    def test_nonfinite_and_formula_failures(self):
        for label,value in [('finite_value',torch.isfinite(torch.tensor(float('nan')))),('formula',torch.tensor(6e-6)<=5e-6)]:
            checks=DeferredChecks();checks.add(value,label)
            with self.assertRaisesRegex(ValueError,label):checks.flush()

    def test_fp32_output_statistics_and_rows_exact(self):
        checks=DeferredChecks();ref=load_attention('packed_pipeline.py',checks);candidate=load_attention('packed_deferred.py',checks)
        gen=torch.Generator().manual_seed(732);q=torch.randn(2,16,32,8,generator=gen);k=torch.randn(2,16,41,8,generator=gen);v=torch.randn(k.shape,generator=gen)
        keys=[torch.tensor([3,4]),torch.tensor([6,7,8])];pads=[3,5]
        x,s=ref(q,k,v,keys,pads);y,t=candidate(q,k,v,keys,pads)
        self.assertTrue(torch.equal(x,y));self.assertTrue(torch.equal(s,t))
        observers=[SimpleNamespace(rows=[]) for _ in range(2)];checks.stats(observers,10,12,pads,t,torch.tensor([1.,2.]));summary=checks.flush()
        self.assertEqual(summary['selected_positions'],1)
        for b,observer in enumerate(observers):
            row=observer.rows[0];self.assertEqual(row['step'],10);self.assertEqual(row['layer'],12)
            self.assertEqual(row['heads'],list(range(1,17)));self.assertEqual(row['stats'],s[b].tolist());self.assertEqual(row['physical_key_padding'],pads[b]);self.assertEqual(row['output_delta_max'],b+1)

if __name__=='__main__':unittest.main()

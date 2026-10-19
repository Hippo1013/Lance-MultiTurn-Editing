"""Contract tests use CPU tensors and do not load weights or allocate CUDA."""
import ast
from pathlib import Path
import math
import unittest
import torch

source=Path(__file__).resolve().parents[1]/'src/lance_mice/packed_pipeline.py'
module=ast.parse(source.read_text())
namespace=dict(torch=torch,math=math)
exec(compile(ast.Module(body=[n for n in module.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(source),'exec'),namespace)
key_padding=namespace['key_padding'];pack_inputs=namespace['pack_inputs'];packed=namespace['packed_biased_attention']

class BatchContract(unittest.TestCase):
    def test_mask_requires_exact_valid_suffix(self):
        mask=torch.tensor([[False,False,True,True],[True,True,True,True]])
        self.assertEqual(key_padding(mask,0,4,2),2)
        self.assertEqual(key_padding(mask,1,4,4),0)
        with self.assertRaises(ValueError):key_padding(~mask,0,4,2)
        with self.assertRaises(ValueError):key_padding(None,0,4,2)

    def test_storage_offsets_do_not_shift_mrope(self):
        def item(rope):
            return dict(packed_seqlens=torch.tensor([1026]),packed_text_indexes=torch.tensor([0,1025]),
                packed_vae_token_indexes=torch.arange(1,1025),packed_position_ids=torch.full((3,1026),rope),
                packed_init_noises=torch.full((1024,2),float(rope)))
        a,b=item(7),item(29);x=pack_inputs([a,b])
        self.assertEqual(x['packed_text_indexes'].tolist(),[0,1025,1026,2051])
        self.assertTrue(torch.equal(x['packed_position_ids'],torch.cat([a['packed_position_ids'],b['packed_position_ids']],1)))
        self.assertTrue(torch.equal(x['packed_init_noises'][:1024],a['packed_init_noises']))

    def test_unequal_padding_matches_separate_full_key_attention(self):
        torch.manual_seed(72)
        q=torch.randn(2,3,9,4);k=torch.randn(2,3,17,4);v=torch.randn_like(k)
        pads=[0,6];keys=[torch.tensor([1,3,9]),torch.tensor([6,11])]
        # Poisoned padding must contribute no probability or output.
        k[1,:,:6]=10000;v[1,:,:6]=-10000
        out,stats=packed(q,k,v,keys,pads,2,4)
        for b,pad in enumerate(pads):
            logits=q[b]@k[b,:,pad:].transpose(-1,-2)/2
            logits[:,:,keys[b]-pad]+=math.log(2)
            expected=logits.softmax(-1)@v[b,:,pad:]
            torch.testing.assert_close(out[b],expected,rtol=2e-6,atol=2e-6)
        self.assertLess(float(stats[:,:,2:].max()),5e-6)
        q2=q.clone();q2[1]*=100
        out2,_=packed(q2,k,v,keys,pads,2,4)
        self.assertTrue(torch.equal(out[0],out2[0]))

    def test_preparation_matches_original(self):
        original=ast.parse((source.parent/'omni_pipeline.py').read_text())
        a=next(n for n in ast.walk(original) if isinstance(n,ast.FunctionDef) and n.name=='_forward_history')
        b=next(n for n in ast.walk(module) if isinstance(n,ast.FunctionDef) and n.name=='_prepare_history_batch_item')
        cutoff=next(i for i,n in enumerate(a.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='intervention' for t in n.targets))
        self.assertEqual(ast.dump(ast.Module(body=a.body[:cutoff],type_ignores=[])),ast.dump(ast.Module(body=b.body[:-1],type_ignores=[])))

if __name__=='__main__':unittest.main()

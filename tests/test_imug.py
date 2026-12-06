import copy
import tempfile
import unittest
from pathlib import Path
from lance_mice.imug_data import *
from lance_mice.protocol import history_segments,CHAT_PROTOCOL_VERSION

class ImugContracts(unittest.TestCase):
    def test_input_boundary(self):
        s=ImugSample('Weather/solar_lighting/1',Path('/not/read'),tuple('instruction '+str(i) for i in range(5)),'solar_lighting')
        for t in (1,2,5):
            for group in ('A','B'):
                h=history_spec(s,group,t,['hash']*t);validate_request(h)
                self.assertEqual(h['instructions'],list(s.instructions[:t]))
                self.assertNotIn('system_prompt',h)
        self.assertEqual(history_spec(s,'A',5,['h']*5)['seed'],history_spec(s,'B',5,['h']*5)['seed'])

    def test_negative_policy(self):
        self.assertEqual(negative_spec(1,'drop_current'),negative_spec(1,'latest_image_only'))
        self.assertEqual(negative_spec(5,'latest_image_only'),dict(images=[4],instructions=[]))
        self.assertEqual(negative_spec(5,'drop_current'),dict(images=list(range(5)),instructions=[1,2,3,4]))

    def test_group_tamper(self):
        s=ImugSample('Weather/solar_lighting/1',Path('/not/read'),('one','two'),'solar_lighting')
        h=history_spec(s,'A',2,['a','b']);h['group']='B'
        with self.assertRaises(ValueError):validate_request(h)

    def test_five_turn_order(self):
        seg=history_segments(['a','b','c','d','e'],version=CHAT_PROTOCOL_VERSION)
        self.assertEqual([s.image_index for s in seg if s.kind=='image'],[0,1,2,3,4])
        self.assertEqual([s.text for s in seg if s.role in ('history','current')],['a','b','c','d','e'])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory(prefix='umm-imug-test-') as d:
            p=Path(d)/'receipt.json';write(p,dict(a=1))
            with self.assertRaises(FileExistsError):write(p,dict(a=2))
            self.assertEqual(read(p),dict(a=1))

    def test_real_dataset(self):
        root=Path('/home/chs/dataset/IMUG-Bench-Multi-Turn-Editing')
        if not root.exists():self.skipTest('server-only data')
        samples=load(root)
        self.assertEqual(sum(1+2*(len(s.instructions)-1) for s in samples),630)

class PackedInputs(unittest.TestCase):
    def test_cfg_global_norm_is_per_request(self):
        import torch
        from types import SimpleNamespace
        from vllm_omni.diffusion.models.bagel.bagel_transformer import Bagel
        helper=SimpleNamespace(_combine_cfg=Bagel._combine_cfg)
        positive=torch.tensor([[1.,2.],[3.,4.],[9.,1.],[2.,1.],[4.,4.]])
        negative=torch.tensor([[2.,1.],[1.,3.],[1.,5.],[3.,8.],[2.,7.]])
        def combine(neg):return Bagel._combine_cfg_per_request(helper,positive,neg,None,[2,3],[4.,4.],[1.,1.],'global',0.)
        actual=combine(negative)
        expected=torch.cat([Bagel._combine_cfg(p,n,None,4.,1.,'global',0.) for p,n in zip(positive.split([2,3]),negative.split([2,3]))])
        self.assertTrue(torch.equal(actual,expected))
        changed=negative.clone();changed[2:]*=1000
        self.assertTrue(torch.equal(combine(changed)[:2],actual[:2]))

    def test_nested_cache_request_and_cfg_order(self):
        import torch
        from vllm_omni.diffusion.models.lance.lance_transformer import NaiveCache
        caches=[]
        for tag,length in enumerate([3,5,2,4],start=1):
            c=NaiveCache(1);c.key_values_lens=[length]
            c.key_cache[0]=torch.full((length,2,4),float(tag));c.value_cache[0]=c.key_cache[0]+100;caches.append(c)
        merged=NaiveCache.merge([NaiveCache.merge(caches[:2]),NaiveCache.merge(caches[2:])])
        self.assertEqual(merged.key_values_lens,[3,5,2,4])
        self.assertTrue(torch.equal(merged.key_cache[0],torch.cat([c.key_cache[0] for c in caches])))
        self.assertTrue(torch.equal(merged.value_cache[0],torch.cat([c.value_cache[0] for c in caches])))
        merged.key_cache[0][0]=99
        self.assertEqual(float(caches[0].key_cache[0][0,0,0]),1)

    def test_storage_offsets_not_rope_offsets(self):
        import torch
        from lance_mice.imug_pipeline import pack_inputs
        n=42*56;length=n+2
        a=dict(packed_seqlens=torch.tensor([length]),packed_text_indexes=torch.tensor([0,length-1]),
               packed_vae_token_indexes=torch.arange(1,length-1),packed_position_ids=torch.arange(3*length).reshape(3,length),
               packed_init_noises=torch.zeros(n,48))
        b={k:v.clone() for k,v in a.items()};b['packed_position_ids']+=17
        r=pack_inputs([a,b])
        self.assertTrue(torch.equal(r['packed_text_indexes'],torch.tensor([0,length-1,length,2*length-1])))
        self.assertTrue(torch.equal(r['packed_position_ids'][:,length:],b['packed_position_ids']))
        self.assertTrue(torch.equal(r['packed_vae_token_indexes'][n:],b['packed_vae_token_indexes']+length))

if __name__=='__main__':unittest.main()

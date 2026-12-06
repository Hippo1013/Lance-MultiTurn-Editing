import ast
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from lance_mice.local_intervention import conditions,SCOPES,frozen_waves,LocalQueue
from lance_mice.global_intervention import write
from lance_mice.intervention import InterventionConfig

class LocalPlanTests(unittest.TestCase):
    def test_burn_root_ignores_dataloader_copies_and_host_pid(self):
        from lance_mice.local_intervention import burn_trainer
        script='/owned/burn.sh'
        processes='10 1 10 S bash /owned/burn.sh 0\n11 10 10 Sl python -m llamafactory.cli train a.yaml\n12 11 10 Sl python -m llamafactory.cli train a.yaml\n'
        env=lambda pid:{'CUDA_VISIBLE_DEVICES':'0'}
        self.assertEqual(burn_trainer(processes,script,0,env)['training_pid'],11)
        with self.assertRaises(AssertionError):burn_trainer(processes,script,0,lambda pid:{'CUDA_VISIBLE_DEVICES':'1'})
        with self.assertRaises(AssertionError):burn_trainer(processes+'13 10 10 Sl python -m llamafactory.cli train b.yaml\n',script,0,env)
    def test_simultaneous_interval_uses_joint_maximum(self):
        from analysis.edival_intervention_effects.local import simultaneous_intervals
        d=np.array([[100,0],[-100,100],[0,-100]],float)
        weights=np.array([[3,0,0],[0,3,0],[0,0,3],[1,1,1]])
        mean,cutoff,interval=simultaneous_intervals(d,weights)
        reference=np.quantile([max(abs((w[:,None]*d).sum(0)/sum(w)-d.mean(0))) for w in weights],.95)
        self.assertEqual(cutoff,reference)
        np.testing.assert_allclose(interval[:,0],mean-cutoff)
        np.testing.assert_allclose(interval[:,1],mean+cutoff)
    def test_all_six_equal_scopes_and_boundaries(self):
        self.assertEqual(len(conditions()),42)
        for c in conditions().values():
            ss,hs=InterventionConfig.parse(c).selection(30,36,16)
            self.assertEqual(len(ss)*len(hs),360)
            self.assertEqual(sum(len(v) for v in hs.values())*len(ss),5760)
        for a,b,end in [('S01_10','S11_20',10),('S11_20','S21_30',20),('L01_12','L13_24',12),('L13_24','L25_36',24)]:
            field='steps' if a.startswith('S') else 'layers'
            self.assertEqual(SCOPES[a][field][-1],end)
            self.assertEqual(SCOPES[b][field][0],end+1)
            self.assertFalse(set(SCOPES[a][field])&set(SCOPES[b][field]))
    def test_frozen_waves_cover_full_product_and_never_mix_scopes(self):
        w=frozen_waves([str(i) for i in range(572)],[str(i) for i in range(9)])
        tasks=[t for x in w for t in x['tasks']]
        self.assertEqual(len(tasks),24024);self.assertEqual(len({t['key'] for t in tasks}),24024)
        self.assertEqual(sum(len(x['tasks']) for x in w if x['phase']=='pilot'),378)
        for x in w:
            self.assertIn(len(x['tasks']),(1,2,4,8,12))
            self.assertTrue(all(t['condition'].startswith(x['scope']+'_') and t['wave_id']==x['id'] for t in x['tasks']))
    def test_reservations_cannot_be_reclaimed_or_regrouped(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);w=frozen_waves(['0','2'],['0'])
            q=LocalQueue(root/'scheduler/q.sqlite');q.initialize(dict(waves=w,tasks=[t for x in w for t in x['tasks']],batch_size=12),{})
            first=q.claim_batch('a800_0/gpu0',12)
            self.assertEqual(first,w[0]['tasks'])
            with self.assertRaises(AssertionError):q.claim_batch('a800_0/gpu0',12)
            restarted=LocalQueue(q.path)
            other=restarted.claim_batch('a800_1/gpu0',12)
            self.assertEqual(other,w[1]['tasks'])
            for t in first:q.commit('a800_0/gpu0',t['key'],{'first':t['key']})
            for t in other:q.fail('a800_1/gpu0',t['key'],'fixture technical failure')
            seen=set(t['key'] for t in first+other)
            while next_wave:=q.claim_batch('a800_0/gpu0',12):
                self.assertFalse(seen&{t['key'] for t in next_wave});seen.update(t['key'] for t in next_wave)
                for t in next_wave:q.commit('a800_0/gpu0',t['key'],{'first':t['key']})
            self.assertEqual(len(seen),42)
            write(root/'scheduler/production_gate.json',{'status':'passed'})
            self.assertTrue(all(t['id']=='2' for t in q.claim_batch('a800_0/gpu0',12)))

class LocalHookTests(unittest.TestCase):
    def test_scope_skip_and_native_negative_marker_isolation(self):
        source=Path(__file__).resolve().parents[1]/'src/lance_mice/packed_pipeline.py'
        nodes=ast.parse(source.read_text()).body
        ns=dict(torch=torch,math=math)
        keep=[n for n in nodes if isinstance(n,ast.FunctionDef) or isinstance(n,ast.ClassDef) and n.name=='PackedIntervention']
        exec(compile(ast.Module(body=keep,type_ignores=[]),str(source),'exec'),ns)
        packed=ns['PackedIntervention'].__new__(ns['PackedIntervention'])
        obs=[SimpleNamespace(step=0,steps=30,visited=set(),selected_steps=list(range(11,21)),selected_heads={13:list(range(1,17))},
             keys=np.array([2,4]),layout={'labels':list(range(7))},rows=[]) for _ in range(2)]
        packed.items=[{},{}];packed.observers=obs;packed.step=10
        q=torch.randn(4,1026,16,4);k=torch.randn(4,7,2,4);v=torch.randn_like(k);output=torch.randn_like(q)
        # Non-selected steps and layers return the same storage, not a recomputed copy.
        self.assertIs(packed._hook(13)(None,(q,k,v),{},output),output)
        packed.step=11
        self.assertIs(packed._hook(12)(None,(q,k,v),{},output),output)
        changed=packed._hook(13)(None,(q,k,v),{},output)
        self.assertTrue(torch.equal(changed[2:],output[2:]))
        self.assertTrue(torch.equal(changed[:2,:2],output[:2,:2]))
        self.assertEqual(len(obs[0].rows),1);self.assertEqual(obs[0].rows[0]['step'],11)
        self.assertLess(max(x[2] for x in obs[0].rows[0]['stats']),5e-6)

if __name__=='__main__':unittest.main()

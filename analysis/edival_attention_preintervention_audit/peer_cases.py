"""Self-contained contract examples with hand-calculated expected values."""
from __future__ import annotations
import json
import unittest
import warnings
import numpy as np
from peer_math import (LOW, BASE_OBJECTS, preference, summarize_steps, topk_membership,
                       group_comparison, cluster_bootstrap, fixed_heads, verify_fixed_heads, pair_if)


class ContractExamples(unittest.TestCase):
    def base(self, layers=1, heads=16):
        a = np.full((layers, heads, 9), np.nan)
        a[..., [0, 3, 4]] = 0
        return a

    def test_step_mean_precedes_ratio(self):
        a = np.full((2, 1, 16, 9), np.nan)
        a[0, ..., [0, 3, 4]] = np.array([1, 0, 0])[:, None, None]
        a[1, ..., [0, 3, 4]] = np.array([1, 8, 0])[:, None, None]
        z = summarize_steps(a, np.array([1,np.nan,np.nan,576,1024,np.nan,np.nan,np.nan,np.nan]), 1)
        # m=(1,4,0), D=5 -> p(T1)=1/5, whereas mean(1,1/9)=5/9.
        np.testing.assert_allclose(z['p'][..., 0], 1/5)
        self.assertNotAlmostEqual(float(z['p'][0,0,0]), 5/9)

    def test_session_mean_precedes_cohort(self):
        a, b = self.base(), self.base()
        a[..., 0] = 1; b[..., 0] = 1; b[..., 3] = 8
        ps = np.stack([preference(a,1)['p'], preference(b,1)['p']])
        got = group_comparison(ps,np.array([1,1]))['success']
        np.testing.assert_allclose(got[...,0],5/9)
        self.assertNotAlmostEqual(float(got[0,0,0]),1/5)

    def test_common_attention_scale_E_one(self):
        a = self.base()
        scale = np.arange(1,17)/100
        a[..., 0] = scale; a[..., 3] = 2*scale; a[..., 4] = 3*scale
        z = preference(a,1)
        np.testing.assert_allclose(z['E'][..., [0,3,4,9]],1,atol=1e-15)
        self.assertGreater(z['mass'][0,15,0],z['mass'][0,0,0])

    def test_specialist_E_above_one(self):
        a = self.base(); a[...,0]=1; a[...,3]=1; a[0,0,0]=3; a[0,0,3]=0
        z=preference(a,1)
        # b(T1)=18/33, specialist p=1 -> E=33/18.
        self.assertAlmostEqual(z['E'][0,0,0],33/18)
        self.assertGreater(z['E'][0,0,0],1)
        self.assertEqual(z['E'][0,0,3],0)

    def test_low_D_and_low_reference_masked(self):
        a=self.base(); a[...,0]=LOW/3; a[...,3]=LOW/3; a[...,4]=LOW/3
        z=preference(a,1); self.assertFalse(z['valid_p'].any());self.assertFalse(z['valid_E'].any())
        a=self.base(); a[...,3]=1; a[...,0]=LOW/2
        z=preference(a,1); self.assertTrue(z['valid_p'][...,0].all());self.assertFalse(z['valid_E'][...,0].any())

    def test_absence_and_zero_not_fake_preference(self):
        a=self.base(); a[...,3]=1
        z=preference(a,1)
        self.assertTrue(np.isnan(z['mass'][...,1]).all());self.assertTrue(np.isnan(z['E'][...,0]).all())
        self.assertTrue(np.isnan(topk_membership(z['mass'])['membership'][...,0]).all())

    def test_ties_stable_indices_and_zero_padding_excluded(self):
        vals=np.ones((1,16,1));r=topk_membership(vals)
        self.assertTrue(r['cutoff_tie'][0,0]);np.testing.assert_array_equal(np.flatnonzero(r['membership'][0,:,0]),[0,1,2,3])
        vals[:]=0;vals[0,7,0]=2;r=topk_membership(vals)
        np.testing.assert_array_equal(np.flatnonzero(r['membership'][0,:,0]),[7])
        vals[:]=0;self.assertTrue(np.isnan(topk_membership(vals)['membership']).all())

    def test_combined_images_not_double_counted(self):
        a=self.base();a[...,0]=1;a[...,3]=2;a[...,4]=3
        z=preference(a,1);np.testing.assert_equal(z['D'],6);np.testing.assert_allclose(z['p'][...,9],5/6)

    def test_original_group_repeated_sessions_keep_equal_weight(self):
        values=np.array([0,6,9,20])[:,None];labels=np.array([1,1,1,0]);groups=['A','A','B','C']
        point=group_comparison(values,labels)
        self.assertEqual(point['success'][0],5) # (0+6+9)/3, not ((0+6)/2+9)/2=6.
        # One common draw: A,A,C. Both A sessions get weight 2, failure C weight 1.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            b=cluster_bootstrap(values,labels,groups,seed=7,reps=1,draws=np.array([[0,0,2]]))
        self.assertEqual(b['samples']['success'][0,0],3)
        self.assertEqual(b['samples']['success_n'][0,0],4)
        self.assertEqual(b['samples']['failure'][0,0],20)
        self.assertEqual(b['samples']['difference'][0,0],-17)

    def test_one_common_bootstrap_draw_for_all_turns(self):
        values=np.array([[1,2,4],[10,20,40],[3,6,12],[30,60,120]])
        labels=np.array([1,0,1,0]);groups=['A','A','B','B']
        b=cluster_bootstrap(values,labels,groups,seed=1,reps=2,draws=np.array([[0,0],[1,1]]))
        np.testing.assert_allclose(b['samples']['difference'],[[-9,-18,-36],[-27,-54,-108]])
        c=cluster_bootstrap(values,labels,groups,seed=19,reps=2000)
        np.testing.assert_allclose(c['samples']['difference'][:,1],2*c['samples']['difference'][:,0])

    def test_freezing_global_heads_and_reject_changes(self):
        a=np.arange(576,dtype=float).reshape(36,16,1)+1
        frozen=fixed_heads(a);self.assertEqual(frozen[0]['heads'],[[35,15],[35,14],[35,13],[35,12]])
        self.assertTrue(verify_fixed_heads({str(k):v for k,v in frozen.items()},a))
        frozen[0]['heads'][0]=[0,0]
        with self.assertRaises(ValueError):verify_fixed_heads({'0':frozen[0]},a)

    def test_IF_identity_mismatch_blocks_and_missing_not_scored(self):
        a={'session_id':'edival/1','generation_turn':1,'output_hash':'rgb','input_hashes':['orig'],'session_fingerprint':'finger'}
        self.assertEqual(pair_if([a],[])[0]['IF'],None)
        b=dict(a,status='valid',IF=1);self.assertEqual(pair_if([a],[b])[0]['IF'],1)
        b['output_hash']='different'
        with self.assertRaises(ValueError):pair_if([a],[b])


def run_cases():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ContractExamples)
    result=unittest.TestResult();suite.run(result)
    return {'tests_run':result.testsRun,'passed':result.wasSuccessful(),
            'failures':[(str(t),s) for t,s in result.failures],
            'errors':[(str(t),s) for t,s in result.errors],
            'cases':unittest.defaultTestLoader.getTestCaseNames(ContractExamples)}


if __name__=='__main__':
    r=run_cases();print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 1)

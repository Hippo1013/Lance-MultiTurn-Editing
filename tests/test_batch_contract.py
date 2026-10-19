import concurrent.futures
import copy
from pathlib import Path
import tempfile
import unittest
from lance_mice.global_intervention import Queue
from lance_mice.batch_contract import split_wave,validate_execution

class BatchScheduling(unittest.TestCase):
    def test_tail_partition_without_duplicate_or_dummy(self):
        for n in range(1,13):
            tasks=list(range(n));parts=split_wave(tasks)
            self.assertEqual([x for p in parts for x in p],tasks)
            self.assertTrue(all(len(p) in (1,2,4,8,12) for p in parts))
        self.assertEqual([len(p) for p in split_wave(list(range(11)))],[8,2,1])

    def test_atomic_reservations_and_individual_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            q=Queue(Path(tmp)/'q.sqlite');q.initialize(dict(tasks=[dict(key=f'{i}:3:T1_a2',id=str(i),condition='T1_a2') for i in range(49)]),{})
            owners=[f'{h}/gpu{g}/slot0' for h in ('a800_0','a800_1') for g in (0,1)]
            with concurrent.futures.ThreadPoolExecutor(4) as pool:groups=list(pool.map(lambda owner:q.claim_batch(owner,12),owners))
            self.assertEqual([len(g) for g in groups],[12]*4)
            self.assertEqual(len({t['key'] for g in groups for t in g}),48)
            with self.assertRaises(AssertionError):q.claim_batch(owners[0],12)
            for i,t in enumerate(groups[0]):
                q.commit(owners[0],t['key'],dict(i=i))
                if i<11:
                    with self.assertRaises(AssertionError):q.claim_batch(owners[0],12)
            tail=q.claim_batch(owners[0],12);self.assertEqual(len(tail),1)
            q.fail(owners[0],tail[0]['key'],'test')
            self.assertEqual(q.claim_batch(owners[0],12),[])
            self.assertEqual(q.status()['counts'],dict(done=12,failed=1,running=36))

class ExecutionBindings(unittest.TestCase):
    def fixture(self):
        entry=dict(session_id='edival/a',input_hashes=['a','b','c'],seed=17)
        shapes=[dict(step=s,q=[4 if s<=20 else 2,1026,16,128],k=[4 if s<=20 else 2,6000,2,128]) for s in range(1,31)]
        ev=dict(batch_size=2,index=1,requests=[dict(key='0:3:T1_a2',session_id='other',seed=8,input_hashes=['x']*3),dict(key='1:3:I0_a2',**entry)],
            one_model_per_gpu=True,native_mask_poison_exact=True,native_cross_request_exact=True,model_forward_shapes=shapes,
            cfg_normalization='native _combine_cfg_per_request; independent 1024-token norms')
        meta=dict(session_id=entry['session_id'],image_hashes=entry['input_hashes'],seed=entry['seed'],batch_execution=ev,
            cache_identity_audit=dict(checks={f'negative_key:layer{l}':20 for l in range(36)},batch_padding={str(l):[21] for l in range(36)}),
            intervention=dict(rows=[dict(layer=l,physical_key_padding=21) for l in range(1,37)]))
        return meta,entry
    def test_identity_cfg_and_padding_binding(self):
        meta,entry=self.fixture();validate_execution(meta,entry)
        for edit in [lambda x:x['batch_execution'].update(index=0),lambda x:x['batch_execution'].update(native_mask_poison_exact=False),
                     lambda x:x['batch_execution'].update(native_cross_request_exact=False),
                     lambda x:x['cache_identity_audit']['batch_padding'].update({'0':[20]}),
                     lambda x:x['batch_execution']['requests'][1].update(seed=99)]:
            bad=copy.deepcopy(meta);edit(bad)
            with self.assertRaises(AssertionError):validate_execution(bad,entry)

if __name__=='__main__':unittest.main()

import concurrent.futures
import tempfile
from pathlib import Path
import unittest
from lance_mice.global_intervention import Queue, read, write


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.q=Queue(Path(self.tmp.name)/'queue.sqlite')
        self.tasks=[dict(key=f'{i}:3:T1_a2',id=str(i),condition='T1_a2') for i in range(12)]
        self.q.initialize(dict(tasks=self.tasks),{self.tasks[0]['key']:dict(reused=True)})
    def test_concurrent_claims_have_one_owner(self):
        owners=[f'{h}/gpu{g}' for h in ('a800_0','a800_1') for g in (0,1)]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            results=list(pool.map(self.q.claim,owners))
        self.assertEqual(len({r['key'] for r in results}),4)
        self.assertNotIn(self.tasks[0]['key'],[r['key'] for r in results])
        with self.assertRaises(AssertionError):self.q.claim(owners[0])
    def test_commit_is_idempotent_and_owner_bound(self):
        row=self.q.claim('a800_0/gpu0')
        with self.assertRaises(AssertionError):self.q.commit('a800_1/gpu0',row['key'],{})
        self.q.commit('a800_0/gpu0',row['key'],dict(sha='first'))
        self.q.commit('a800_0/gpu0',row['key'],dict(sha='first'))
        with self.assertRaises(AssertionError):self.q.commit('a800_0/gpu0',row['key'],dict(sha='second'))
    def test_restart_never_reclaims_running_or_failed(self):
        row=self.q.claim('a800_0/gpu0')
        self.q.fail('a800_0/gpu0',row['key'],'technical error')
        other=Queue(self.q.path).claim('a800_0/gpu0')
        self.assertNotEqual(row['key'],other['key'])
        self.assertEqual(self.q.status()['counts']['failed'],1)
        self.assertEqual(self.q.status()['events'][0]['kind'],'error')
    def test_same_session_priority(self):
        row=self.q.claim('a800_0/gpu0','9')
        self.assertEqual(row['id'],'9')
    def test_create_only_and_atomic_status(self):
        p=Path(self.tmp.name)/'status.json';write(p,{'a':1})
        with self.assertRaises(FileExistsError):write(p,{'a':2})
        write(p,{'a':3},replace=True);self.assertEqual(read(p),{'a':3})


if __name__=='__main__':unittest.main()

class MetadataBoundaryTests(unittest.TestCase):
    def test_live_tuple_and_serialized_list_have_same_strict_config(self):
        import copy,json
        from lance_mice.global_intervention import validate_metadata
        rows=[dict(step=s,layer=l,heads=list(range(1,17)),stats=[[.1,.18,1e-7,1e-7]]*16)
              for s in range(1,31) for l in range(1,37)]
        cfg=dict(objects=('T1',),alpha=2,query_chunk=64,recompute_noop=False,steps=None,layers=None,heads=None,layer_heads=None)
        checks={f'{kind}:layer{l}':30 for l in range(36) for kind in ['target_query','positive_query','positive_key']}
        meta=dict(session_id='edival/test',turn=3,protocol='lance-history-chat-v1',image_hashes=['i0','i1','i2'],seed=42,
                  cache_identity_audit=dict(status='passed',layers=list(range(36)),checks=checks),
                  positive_trace=[dict(kind='text',role='history',turn=1,tokens=[3,6])],
                  intervention=dict(config=cfg,status='passed',branch='positive',unselected_output_exact=True,
                       visited_positions=1080,selected_positions=1080,target_query_count=1024,rows=rows,key_positions=[3,4,5]))
        entry=dict(session_id='edival/test',input_hashes=['i0','i1','i2'],seed=42)
        live=validate_metadata(meta,entry,['T1'])
        disk=validate_metadata(json.loads(json.dumps(meta)),entry,['T1'])
        self.assertEqual(live,disk)
        bad=copy.deepcopy(meta);bad['intervention']['config']['alpha']=3
        with self.assertRaises(AssertionError):validate_metadata(bad,entry,['T1'])

class ParallelQueueTests(unittest.TestCase):
    def test_sixteen_owners_claim_distinct_tasks(self):
        from lance_mice.global_intervention import valid_owner
        with tempfile.TemporaryDirectory() as tmp:
            q=Queue(Path(tmp)/'q.sqlite')
            tasks=[dict(key=f'{i}:3:I0_a2',id=str(i),condition='I0_a2') for i in range(20)]
            q.initialize(dict(tasks=tasks),{})
            owners=[f'{h}/gpu{g}/slot{s}' for h in ('a800_0','a800_1') for g in (0,1) for s in range(4)]
            with concurrent.futures.ThreadPoolExecutor(16) as pool:rows=list(pool.map(q.claim,owners))
            self.assertEqual(len({r['key'] for r in rows}),16)
            self.assertTrue(all(valid_owner(o) for o in owners))
            for bad in ['a800_1/gpu0/slot4','a800_2/gpu0/slot0','a800_0/gpu2/slot0']:
                self.assertFalse(valid_owner(bad))

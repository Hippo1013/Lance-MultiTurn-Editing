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

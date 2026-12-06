import copy,tempfile,unittest
from pathlib import Path
from lance_mice.imug_queue import Queue

class QueueContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='umm-imug-queue-test-');self.root=Path(self.tmp.name)
        self.q=Queue(self.root/'queue.sqlite3')
        self.samples=[dict(session_id=f'Weather/solar/{i}',turns=5 if i<30 else 2,target_size=[896,672],instructions=['x']*5,source_rgb='source') for i in range(150)]
        self.identity={'fingerprint':'frozen'}
        self.adopt={'user_review':{'accepted':True},'run_fingerprint':'frozen','cost_seconds':{}}
    def tearDown(self):self.q.db.close();self.tmp.cleanup()
    def test_gate(self):
        self.adopt['user_review']['accepted']=False
        with self.assertRaises(ValueError):self.q.initialize(self.samples,self.adopt,self.identity)
        self.assertEqual(self.q.counts(),{})
    def test_pinned_scope_resume_and_first_round(self):
        self.q.initialize(self.samples,self.adopt,self.identity)
        self.assertEqual(self.q.counts(),{'ready':150,'waiting':480})
        self.assertEqual(dict(self.q.db.execute('SELECT host,COUNT(*) FROM sessions WHERE turns=5 GROUP BY host')),{'a800_0':15,'a800_1':15})
        self.q.initialize(self.samples,self.adopt,self.identity)
        changed=copy.deepcopy(self.adopt);changed['cost_seconds']['changed']=1
        with self.assertRaises(ValueError):self.q.initialize(self.samples,changed,self.identity)
    def test_no_duplicate_dispatch_or_invented_tail(self):
        self.q.initialize(self.samples,self.adopt,self.identity)
        profiles={'a800_0':{'0':{'A/896x672':[dict(max_turn=5,batch_size=16,images_per_hour=100)]}}}
        job=self.q.schedule('a800_0',0,self.root,'frozen',profiles)
        self.assertEqual(len(job['job']['requests']),16)
        self.assertEqual(len({r['session_id'] for r in job['job']['requests']}),16)
        self.assertTrue(all(r['group']=='shared' and r['turn']==1 for r in job['job']['requests']))
        self.assertIsNone(self.q.schedule('a800_0',0,self.root,'frozen',profiles))
        self.assertEqual(self.q.counts()['submitted'],16)
    def test_unknown_history_is_not_ready(self):
        self.q.initialize(self.samples,self.adopt,self.identity)
        with self.assertRaises(ValueError):self.q.history(self.samples[0]['session_id'],'A',2)

    def test_bucket_assignment_and_qualification_boundaries(self):
        self.adopt['session_hosts']={s['session_id']:'a800_1' for s in self.samples}
        self.q.initialize(self.samples,self.adopt,self.identity)
        self.assertEqual(dict(self.q.db.execute('SELECT host,COUNT(*) FROM sessions GROUP BY host')),{'a800_1':150})
        profiles={'a800_1':{'0':{'A/896x672':[dict(min_turn=2,max_turn=2,batch_size=24,images_per_hour=500)]}}}
        self.assertIsNone(self.q.schedule('a800_1',0,self.root,'frozen',profiles))
        profiles['a800_1']['0']['A/896x672'].append(dict(min_turn=1,max_turn=1,batch_size=32,images_per_hour=400))
        self.assertEqual(len(self.q.schedule('a800_1',0,self.root,'frozen',profiles)['job']['requests']),32)

    def test_commit_opens_two_chains_and_binds_production_path(self):
        try:from PIL import Image
        except ImportError:self.skipTest('Pillow required for RGB transaction fixture')
        import json
        from lance_mice.imug_data import ImugSample,history_spec,write,sha
        from lance_mice.images import image_hash
        s=dict(session_id='Weather/test/1',turns=2,target_size=[16,16],instructions=['first','second'],source_rgb='source')
        self.adopt['physical_memory_guard']=True
        self.q.initialize([s],self.adopt,self.identity)
        profile={'a800_0':{'0':{'A/16x16':[dict(max_turn=2,batch_size=1,images_per_hour=1)]}}}
        job=self.q.schedule('a800_0',0,self.root,'frozen',profile);batch=Path(job['job']['output_directory']);batch.mkdir(parents=True)
        im=Image.new('RGB',(16,16),(12,34,56));im.save(batch/'0.png')
        sample=ImugSample(s['session_id'],Path('/unused'),tuple(s['instructions']),'test')
        h=history_spec(sample,'shared',1,['source'])
        trace=[dict(kind=k,image_index=0) for k in ['vit','vae']]
        record=dict(index=0,request=h,size=[16,16],output_hash=image_hash(im),file_sha256=sha(batch/'0.png'),
            backend=dict(seed=h['seed'],input_hashes=['source'],audit={'status':'passed'},negative_trace=trace,
            positive_trace=trace+[dict(kind='text',role='current',turn=1,text='first')]))
        write(batch/'batch.receipt.json',dict(records=[record],run_fingerprint='frozen'))
        write(batch/'validation.json',dict(status='passed',receipt_sha256=sha(batch/'batch.receipt.json')))
        write(batch/'gpu_memory.json',dict(output=str(batch),start_observed=True,min_free_bytes=2**30))
        with self.assertRaisesRegex(ValueError,'physical memory guard failed'):
            self.q.commit(job['id'],batch)
        recovery=dict(reason='allocator_high_water_after_successful_generation',memory_sha256='wrong',
            receipt_sha256=sha(batch/'batch.receipt.json'),released_gpu_memory_mib=0)
        write(batch/'resource_recovery.json',recovery)
        with self.assertRaisesRegex(ValueError,'Invalid resource recovery'):
            self.q.commit(job['id'],batch)
        recovery['memory_sha256']=sha(batch/'gpu_memory.json');recovery['released_gpu_memory_mib']=1024
        write(batch/'resource_recovery.json',recovery,replace=True)
        with self.assertRaisesRegex(ValueError,'Invalid resource recovery'):
            self.q.commit(job['id'],batch)
        recovery['released_gpu_memory_mib']=0
        write(batch/'resource_recovery.json',recovery,replace=True)
        self.q.commit(job['id'],batch,production_directory=Path('/production/batch'))
        self.assertEqual(self.q.counts(),{'complete':1,'ready':2})
        prior=self.q.history(s['session_id'],'B',2)[0]
        self.assertEqual(prior['image'],str(batch/'0.png'))
        self.assertEqual(json.loads(prior['record'])['production_path'],'/production/batch/0.png')
        (batch/'0.png').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):self.q.history(s['session_id'],'A',2)
        self.assertIn(s['session_id'],self.q.reconcile())
        self.assertEqual(self.q.counts(),{'paused':3})

    def test_complete_mixed_length_queue_and_resume(self):
        try:from PIL import Image
        except ImportError:self.skipTest('Pillow required for synthetic transaction fixture')
        from lance_mice.imug_data import ImugSample,history_spec,negative_spec,write,sha
        from lance_mice.images import image_hash
        samples=[dict(session_id=f'Weather/test/{i}',turns=n,target_size=[16,16],instructions=[f'edit {t}' for t in range(n)],source_rgb=f'source{i}') for i,n in enumerate((5,2,5))]
        self.adopt['session_hosts']={s['session_id']:('a800_1' if s['turns']==2 else 'a800_0') for s in samples}
        self.q.initialize(samples,self.adopt,self.identity)
        profiles={host:{str(gpu):{f'{g}/16x16':[dict(min_turn=1,max_turn=5,batch_size=b,images_per_hour=b) for b in (1,2)] for g in 'AB'} for gpu in (0,1)} for host in ('a800_0','a800_1')}
        sources={s['session_id']:s for s in samples};outputs=0
        for step in range(30):
            for host in profiles:
                for gpu in (0,1):
                    item=self.q.schedule(host,gpu,self.root,'frozen',profiles)
                    if item is None:continue
                    batch=Path(item['job']['output_directory']);batch.mkdir(parents=True);records=[]
                    for i,spec in enumerate(item['job']['requests']):
                        s=sources[spec['session_id']];t=spec['turn'];g=spec['group']
                        sample=ImugSample(s['session_id'],Path('/unused'),tuple(s['instructions']),'test')
                        h=history_spec(sample,g,t,spec['input_hashes'])
                        def trace(images,texts):
                            return [dict(kind=k,image_index=j) for j in images for k in ('vit','vae')]+[dict(kind='text',role='current' if j==t else 'history',turn=j,text=s['instructions'][j-1]) for j in texts]
                        negative=negative_spec(t,h['negative_mode']);im=Image.new('RGB',(16,16),(t,ord(g[0]),outputs));im.save(batch/f'{i}.png');outputs+=1
                        records.append(dict(index=i,request=h,size=[16,16],output_hash=image_hash(im),file_sha256=sha(batch/f'{i}.png'),backend=dict(seed=h['seed'],input_hashes=h['image_hashes'],audit={'status':'passed'},positive_trace=trace(range(t),range(1,t+1)),negative_trace=trace(negative['images'],negative['instructions']))))
                    write(batch/'batch.receipt.json',dict(records=records,run_fingerprint='frozen'))
                    write(batch/'validation.json',dict(status='passed',receipt_sha256=sha(batch/'batch.receipt.json')))
                    self.q.commit(item['id'],batch)
            if step==1:
                self.q.db.close();self.q=Queue(self.root/'queue.sqlite3');self.q.initialize(samples,self.adopt,self.identity)
                self.assertEqual(self.q.reconcile(),{})
            if self.q.counts()=={'complete':21}:break
        self.assertEqual(self.q.counts(),{'complete':21});self.assertEqual(outputs,21)
        self.assertEqual(self.q.db.execute("SELECT COUNT(*) FROM tasks WHERE grp='shared'").fetchone()[0],3)
        a=self.q.history(samples[0]['session_id'],'A',5);b=self.q.history(samples[0]['session_id'],'B',5)
        self.assertEqual(a[0]['rgb'],b[0]['rgb']);self.assertNotEqual(a[-1]['rgb'],b[-1]['rgb'])

if __name__=='__main__':unittest.main()

"""CPU contract tests for independent pairing, first-response recovery and batching."""
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import numpy as np
from analysis.edival_intervention_effects.common import read,write,response_object,identity
from analysis.edival_intervention_effects.prepare import pixel_mae
from analysis.edival_intervention_effects.batching import BatchBroker,PreservedTrace
from analysis.edival_intervention_effects.statistics import cluster_weights,condition_summary
from analysis.edival_intervention_effects.benchmark import choose_config


def params(tokens=1024):
    return SimpleNamespace(temperature=0.,max_tokens=tokens,min_tokens=1,top_p=1.,top_k=-1,
        presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.,seed=None,n=1,ignore_eos=False)


class BrokerRestartTests(unittest.TestCase):
    def test_restart_appends_without_overwriting_pilot_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for key in ('pilot','full'):
                broker=BatchBroker(FakeModel(),1,root)
                trace=PreservedTrace(broker,root,key)
                trace.chat(messages=[{'role':'user','content':key}],sampling_params=params())
                broker.close()
            receipts=sorted((root/'batches').glob('[0-9]*.json'))
            receipts=[p for p in receipts if p.name.count('.')==1]
            self.assertEqual([p.name for p in receipts],['0000000.json','0000001.json'])
            self.assertEqual([read(p)['requests'][0]['key'] for p in receipts],['pilot','full'])


class FakeModel:
    def __init__(self):self.batches=[]
    def chat(self,messages,sampling_params,use_tqdm=False):
        multi=isinstance(messages[0],list)
        ms=messages if multi else [messages];ps=sampling_params if multi else [sampling_params]
        self.batches.append((ms,ps))
        return [response_object(dict(response=m[0]['content'],prompt_token_ids=[i],
            output_token_ids=[p.max_tokens],finish_reason='stop')) for i,(m,p) in enumerate(zip(ms,ps))]


class EffectsTests(unittest.TestCase):
    def test_rgb_unsigned_extremes(self):
        a=np.zeros((2,3,3),dtype=np.uint8);b=np.full_like(a,255)
        self.assertEqual(pixel_mae(a,a),0);self.assertEqual(pixel_mae(a,b),255)
        self.assertEqual(pixel_mae(b,a),255)
        with self.assertRaises(ValueError):pixel_mae(a,b[:1])

    def test_atomic_first_write_and_progress(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';write(p,{'x':1})
            with self.assertRaises(FileExistsError):write(p,{'x':2})
            self.assertEqual(read(p),{'x':1});write(p,{'x':3},replace=True)
            self.assertEqual(read(p),{'x':3})

    def test_batch_mixed_parameters_tail_and_binding(self):
        with tempfile.TemporaryDirectory() as d:
            model=FakeModel();broker=BatchBroker(model,3,d)
            futures=[broker.submit([dict(role='user',content=str(i))],params(20 if i%2 else 1024),
                {'key':str(i),'call_index':0,'request_identity':str(i)}) for i in range(5)]
            values=[f.result(timeout=3) for f in futures];broker.close()
            self.assertEqual([r.outputs[0].text for r,_ in values],list(map(str,range(5))))
            self.assertEqual([len(m) for m,p in model.batches],[3,2])
            self.assertEqual([r.outputs[0].token_ids[0] for r,_ in values],[1024,20,1024,20,1024])
            for i,(r,binding) in enumerate(values):
                batch=read(binding['path']);self.assertEqual(batch['requests'][binding['index']]['key'],str(i))

    def test_first_response_replay_and_unresolved(self):
        with tempfile.TemporaryDirectory() as d:
            model=FakeModel();broker=BatchBroker(model,2,Path(d)/'model')
            tr=PreservedTrace(broker,d,'task');kw=dict(messages=[dict(role='user',content='YES')],sampling_params=params())
            self.assertEqual(tr.chat(**kw)[0].outputs[0].text,'YES')
            count=len(model.batches)
            tr2=PreservedTrace(broker,d,'task');tr2.chat(**kw)
            self.assertEqual(len(model.batches),count)
            # Durable batch exists but per-call publication was interrupted.
            (Path(d)/'calls/task/0000.json').unlink()
            PreservedTrace(broker,d,'task').chat(**kw)
            self.assertEqual(len(model.batches),count)
            p=Path(d)/'calls/lost/0000.submitted.json';p.parent.mkdir(parents=True)
            prior=read(Path(d)/'calls/task/0000.submitted.json');prior['key']='lost';write(p,prior)
            with self.assertRaisesRegex(RuntimeError,'UNRESOLVED'):PreservedTrace(broker,d,'lost').chat(**kw)
            broker.close()

    def test_shared_cluster_resampling(self):
        w=cluster_weights(['a','a','b'],reps=100)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w,cluster_weights(['a','a','b'],reps=100))

    def test_transition_identity_and_cc_pairing(self):
        key='object_dinov3_consistency_mean'
        rows=[]
        for old,new,a,b in [(0,1,.6,.8),(1,0,None,.2),(1,1,.7,None),(0,0,None,None)]:
            base={k:None for k in ('object_dinov3_consistency_mean','background_dinov3_consistency','object_l1_consistency_mean','background_l1_consistency')}
            cc=dict(base);base[key]=a;cc[key]=b
            rows.append(dict(mae=2,baseline_if=old,if_score=new,baseline_cc=base,cc=cc))
        s=condition_summary(rows,cluster_weights(['a','b','c','d'],reps=100))
        self.assertEqual(s['delta_if_pp']['mean'],0)
        self.assertEqual(s['transitions'],{'00':1,'01':1,'10':1,'11':1})
        self.assertEqual([s['cc'][key][k] for k in ('paired','baseline_only','intervention_only','neither')],[1,1,1,1])
        self.assertAlmostEqual(s['cc'][key]['delta']['mean'],.2)

    def test_throughput_tie_uses_smaller_batch(self):
        rows=[dict(status='passed',concurrency=1,images_per_hour=90),dict(status='passed',concurrency=4,images_per_hour=99),dict(status='passed',concurrency=8,images_per_hour=100)]
        self.assertEqual(choose_config(rows)['concurrency'],4)


class BatchFailureTests(unittest.TestCase):
    def test_reordered_backend_results_are_rejected(self):
        class Reordered(FakeModel):
            def chat(self,**kwargs):
                results=super().chat(**kwargs)
                for i,r in enumerate(results):r.request_id=str(i)
                return list(reversed(results))
        with tempfile.TemporaryDirectory() as d:
            broker=BatchBroker(Reordered(),2,d)
            fs=[broker.submit([{'role':'user','content':str(i)}],params(),{'key':str(i)}) for i in range(2)]
            for f in fs:
                with self.assertRaisesRegex(RuntimeError,'reordered'):f.result(timeout=3)
            broker.close()

    def test_swallowed_upstream_error_is_observable(self):
        import io
        from analysis.edival_intervention_effects.scoring import TaskOutput
        stream=TaskOutput(io.StringIO());stream.bind()
        stream.write('VLM Response: no\n');self.assertEqual(stream.local.errors,[])
        stream.write('Error querying VLM: engine ');stream.write('failed\n')
        self.assertEqual(stream.local.errors,['Error querying VLM: engine failed'])

    def test_completed_source_mutation_is_rejected(self):
        from analysis.edival_intervention_effects.common import sha,check
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'image';p.write_bytes(b'original');original=sha(p)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed input'):check(p,original)


class DependencyTests(unittest.TestCase):
    def test_dependent_calls_keep_their_task_identity(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as d:
            model=FakeModel();broker=BatchBroker(model,2,Path(d)/'model')
            def task(key):
                trace=PreservedTrace(broker,d,key)
                first=trace.chat(messages=[dict(role='user',content=key)],sampling_params=params(20))[0].outputs[0].text
                second=trace.chat(messages=[dict(role='user',content=first+'_next')],sampling_params=params())[0].outputs[0].text
                return second,trace.calls
            with ThreadPoolExecutor(2) as pool:results=list(pool.map(task,['left','right']))
            broker.close()
            self.assertEqual([r[0] for r in results],['left_next','right_next'])
            for key,(_,calls) in zip(['left','right'],results):
                self.assertEqual([c['key'] for c in calls],[key,key])
                self.assertEqual([c['call_index'] for c in calls],[0,1])

class SharedImageTests(unittest.TestCase):
    def test_parallel_identical_jpeg_is_published_atomically(self):
        import base64,io
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        from analysis.edival_intervention_effects.batching import archive_messages
        stream=io.BytesIO();Image.new('RGB',(512,512),'orange').save(stream,format='JPEG')
        url='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()
        messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=url))])]
        with tempfile.TemporaryDirectory() as d:
            with ThreadPoolExecutor(32) as pool:results=list(pool.map(lambda _:archive_messages(messages,d),range(64)))
            self.assertTrue(all(x==results[0] for x in results))
            self.assertEqual(len(list((Path(d)/'evidence/if_images').iterdir())),1)

class DifferenceClassificationTests(unittest.TestCase):
    def test_only_explicit_binary_format_is_classified(self):
        from analysis.edival_intervention_effects.compatibility import binary_format_equivalent
        ref=dict(messages=[dict(role='user',content='Please answer only YES or NO.')],response='Yes.')
        self.assertTrue(binary_format_equivalent(ref,dict(response='YES')))
        self.assertFalse(binary_format_equivalent(ref,dict(response='NO')))
        self.assertFalse(binary_format_equivalent(ref,dict(response='Yes, but not entirely.')))
        ocr=dict(messages=[dict(role='user',content='What text do you see? Output only the text.')],response='Yes.')
        self.assertFalse(binary_format_equivalent(ocr,dict(response='YES')))

if __name__=='__main__':unittest.main()

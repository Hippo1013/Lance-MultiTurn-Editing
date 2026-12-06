import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from lance_mice.focus import focus_keys
from lance_mice.focus_selector import FocusSelector
from lance_mice.intervention import InterventionConfig
from dataclasses import asdict

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('quality_focus',PROJECT/'scripts/quality_focus.py')
q=importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


class FakeLance:
    def __init__(self):self.calls=[]
    def edit(self,sid,images,instructions,intervention,**kwargs):
        self.calls.append([q.image_hash(im) for im in images])
        traces={}
        for name,positive in [('positive_trace',True),('negative_trace',False)]:
            trace=[];start=1
            for segment in q.baseline.segments(instructions,False):
                if segment.kind=='image':
                    for kind in ('vit','vae'):
                        spatial=[start+1,start+5] if kind=='vit' else [start+2,start+6]
                        trace.append(dict(kind=kind,image_index=segment.image_index,tokens=[start,start+6],
                            spatial_tokens=spatial,marker_key_positions=([start,start+5] if kind=='vit' else [start,start+1]),
                            grid_hw=[2,2],source_size=list(images[segment.image_index].size),cache_identity_verified=True,
                            geometry=dict(source_crop_box=[0,0,*images[segment.image_index].size],resized_size=[100,100],
                                          post_resize_crop_box=[0,0,100,100],encoded_size=[100,100])))
                        start+=6
                elif positive or segment.role!='current':
                    row=dict(kind='text',role=segment.role,turn=segment.turn,text=segment.text,tokens=[start,start+len(segment.text)])
                    if segment.role in ('current','history'):
                        row.update(token_ids=list(range(len(segment.text))),offsets=[[i,i+1] for i in range(len(segment.text))])
                    trace.append(row);start+=len(segment.text)
            traces[name]=trace
        keys,counts,mapping=focus_keys(traces['positive_trace'],intervention['focus'])
        t=len(instructions)
        backend=dict(quality_protocol=q.baseline.VERSION,system_prompt_sha256=q.baseline.SYSTEM_SHA256,
            system_segments=list(q.baseline.strings(t,False)),seed=q.derive_seed(42,sid,'noise',t),
            image_hashes=self.calls[-1],prefill_identity_audit=dict(layers=list(range(36))),**traces,
            intervention=dict(config=asdict(InterventionConfig.parse(intervention)),key_positions=keys.tolist(),
                object_token_counts=counts,focus_mapping=mapping,branch='positive',status='passed',
                unselected_output_exact=True,selected_positions=1080))
        return Image.new('RGB',(768,768),(int(intervention['alpha']),t,42)),backend


class FocusRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'])
        self.root=Path(self.temporary.name)
        self.source=self.root/'input.png';Image.new('RGB',(100,100)).save(self.source)
        self.selector=FocusSelector('http://127.0.0.1:1234/v1',{'revision':'test'})
        self.sample=q.Sample('lme','test',self.source,tuple('Edit cup '+str(i) for i in range(1,11)))
        self.item=dict(session_id=self.sample.session_id,instructions=list(self.sample.instructions),
                       source_hash=q.image_hash(self.sample.read_source()),source_size=[100,100],numbered_images=False)
        self.plan=dict(fingerprint='test',base_url='http://127.0.0.1:1234/v1',selector=self.selector.config,
                       selector_identity=self.selector.identity,alpha=5.,recompute_noop=False,query_chunk=q.QUERY_CHUNK)
        self.requests=[]

    def tearDown(self):self.temporary.cleanup()

    def endpoint(self,request,**kwargs):
        payload=json.loads(request.data);self.requests.append(payload)
        n=sum(x['type']=='image_url' for x in payload['messages'][1]['content'])
        focus=dict(images=[dict(image_id=f'I{n-1}',boxes=[[100,100,500,500]],reason='cup')],
                   texts=[dict(instruction_id=f'T{n}',spans=[dict(quote='cup',occurrence=1)])])
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(focus)))])).encode()
        return Response()

    def test_ten_turn_resume_reuses_focus_and_own_history(self):
        fake=FakeLance();backend=q.FocusBackend(fake,self.selector,self.root,5.)
        with patch('urllib.request.urlopen',side_effect=self.endpoint):
            q.run_session(self.sample,self.root,q.SETTINGS,backend,run_id='test',max_turns=3)
            self.assertEqual(len(q.validate_session(self.root,self.item,self.plan,False)),3)
            directory=self.root/self.sample.session_id
            frozen={str(p):p.read_bytes() for p in directory.rglob('*') if p.is_file()}
            q.run_session(self.sample,self.root,q.SETTINGS,backend,run_id='test',max_turns=10,resume=True)
            self.assertEqual(len(q.validate_session(self.root,self.item,self.plan)),10)
            self.assertEqual(len(self.requests),10)
            for path,contents in frozen.items():self.assertEqual(Path(path).read_bytes(),contents)
            self.assertEqual(fake.calls[3][1],q.image_hash(Image.new('RGB',(768,768),(5,1,42))))
            before=len(self.requests)
            q.run_session(self.sample,self.root,q.SETTINGS,backend,run_id='test',max_turns=10,resume=True)
            self.assertEqual(len(self.requests),before)

    def test_changed_focus_and_old_image_rejected(self):
        backend=q.FocusBackend(FakeLance(),self.selector,self.root,5.)
        with patch('urllib.request.urlopen',side_effect=self.endpoint):
            q.run_session(self.sample,self.root,q.SETTINGS,backend,run_id='test',max_turns=2)
        focus_path=self.root/self.sample.session_id/'focus/2/focus.json'
        original=focus_path.read_bytes()
        selected=json.loads(original);selected['focus']['images'][0]['boxes']=[[0,0,1000,1000]]
        focus_path.write_text(json.dumps(selected))
        with self.assertRaises(ValueError):q.validate_session(self.root,self.item,self.plan,False)
        focus_path.write_bytes(original)
        Image.new('RGB',(768,768),'red').save(self.root/self.sample.session_id/'turn_1.png')
        with self.assertRaises(ValueError):q.validate_session(self.root,self.item,self.plan,False)

    def test_one_invalid_selection_does_not_stop_next_session(self):
        items=[]
        for name,text in [('bad','bad cup'),('good','Edit cup')]:
            items.append(dict(self.item,session_id='lme/'+name,dataset='lme',id=name,
                              source_image='input.png',instructions=[text]))
        plan=dict(self.plan,dataset=str(self.root));args=SimpleNamespace(output=self.root,resume=True,max_turns=10)
        fake=FakeLance();backend=q.FocusBackend(fake,self.selector,self.root/'results',5.)
        original=self.endpoint
        def endpoint(request,**kwargs):
            if 'bad cup' in request.data.decode():
                class BadResponse:
                    def __enter__(self):return self
                    def __exit__(self,*args):pass
                    def read(self):return json.dumps(dict(choices=[dict(finish_reason='stop',message=dict(content='{"images":[],"texts":"unfinished'))])).encode()
                return BadResponse()
            return original(request,**kwargs)
        with patch('urllib.request.urlopen',side_effect=endpoint):
            failures=q.execute_sessions(args,items,plan,self.root/'results',backend)
        self.assertEqual([x['session'] for x in failures],['lme/bad'])
        self.assertTrue((self.root/'results/lme/good/turn_1.png').exists())
        self.assertFalse((self.root/'results/lme/bad/turn_1.png').exists())
        self.assertTrue((self.root/'results/lme/bad/focus/1/response.json').exists())
        self.assertEqual(len(fake.calls),1)


if __name__=='__main__':unittest.main()

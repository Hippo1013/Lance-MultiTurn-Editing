"""Actual single-image chaining and crash-safe commit behavior without CUDA."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
from lance_mice.edival_multipass import read, write, sha, PROTOCOL
from lance_mice.images import image_hash

spec=importlib.util.spec_from_file_location('mp_driver',Path(__file__).parents[1]/'scripts/edival_multipass.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)

class Sample:
    sample_id='7';session_id='edival/7';instructions=('Add a fish.','Make the fish glass.','Remove the fish.')
    def read_source(self):return Image.new('RGB',(512,512),(10,20,30))

class FakeEngine:
    def __init__(self):self.calls=[]
    def batch(self,rr,d,observe):
        d.mkdir(parents=True)
        rows=[]
        for i,(r,path) in enumerate(rr):
            with Image.open(path) as im:pixel=image_hash(im)
            if pixel!=r['input_hash']:raise ValueError('Changed image')
            self.calls.append((r,path,pixel))
            im=Image.new('RGB',(512,512),(r['turn']*40,30,20));im.save(d/f'{i}.png')
            rows.append(dict(request=r,output_hash=image_hash(im),backend=dict(attention=None)))
        ev=dict(status='passed',records=rows);write(d/'batch.receipt.json',ev);return ev

class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='umm-multipass-test.');self.root=Path(self.temp.name)
        self.plan=dict(fingerprint='frozen',engineering_ids=['7']);self.sample=Sample()
    def tearDown(self):self.temp.cleanup()
    def test_current_image_is_saved_previous_output_and_resume_does_not_regenerate(self):
        engine=FakeEngine()
        with patch.object(driver,'validate_plan',return_value=self.plan),patch.object(driver,'samples',return_value={'7':self.sample}):
            driver.inference(self.root,engine,['7'],'fixture',1)
            self.assertEqual([r[0]['turn'] for r in engine.calls],[1,2,3])
            folder=self.root/'fixture/run/edival/7'
            for r,path,pixel in engine.calls:
                expected=folder/('turn_0_input.png' if r['turn']==1 else f'turn_{r["turn"]-1}.png')
                self.assertEqual(path,expected)
                self.assertEqual(r['source_image_turn'],r['turn']-1)
            resumed=FakeEngine();driver.inference(self.root,resumed,['7'],'fixture',1)
            self.assertEqual(resumed.calls,[])
            Image.new('RGB',(512,512),'white').save(folder/'turn_1.png')
            with self.assertRaisesRegex(ValueError,'Saved output changed'):
                driver.inference(self.root,FakeEngine(),['7'],'fixture',1)
    def test_incomplete_first_transaction_is_preserved_and_not_resampled(self):
        tx=self.root/'fixture/transactions/000000';tx.mkdir(parents=True)
        Image.new('RGB',(512,512),'red').save(tx/'0.png');initial=sha(tx/'0.png');engine=FakeEngine()
        with patch.object(driver,'validate_plan',return_value=self.plan),patch.object(driver,'samples',return_value={'7':self.sample}):
            with self.assertRaisesRegex(ValueError,'Interrupted first images require audit'):
                driver.inference(self.root,engine,['7'],'fixture',1)
        self.assertEqual(engine.calls,[]);self.assertEqual(sha(tx/'0.png'),initial)

if __name__=='__main__':unittest.main()

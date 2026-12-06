import importlib.util,json,pathlib,tempfile,unittest
from unittest.mock import patch
p=pathlib.Path(__file__).resolve().parents[1]/'scripts/quality_judge_pilot.py'
spec=importlib.util.spec_from_file_location('quality_judge_pilot',p);pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
class FirstAnswerTests(unittest.TestCase):
 def test_resume_keeps_pending_first_answer_without_http(self):
  with tempfile.TemporaryDirectory(prefix='umm-pilot-test-') as tmp:
   root=pathlib.Path(tmp);item={'id':'mice/case/turn_1','sha256':['image-sha']}
   pilot.write(root/'manifest.json',{'items':[item],'prompt_sha256':'prompt-sha'})
   out=root/'qwen38';first={'input_sha256':['image-sha'],'prompt_sha256':'prompt-sha','status':'pending_review','raw':{'choices':[{'finish_reason':'length','message':{'content':'partial'}}]}}
   target=out/'mice__case__turn_1.json';pilot.write(target,first);before=target.read_bytes()
   with patch.object(pilot,'RUN',root),patch.object(pilot.urllib.request,'Request',side_effect=AssertionError('Must not resample')):
    pilot.score('qwen38','http://invalid')
   self.assertEqual(before,target.read_bytes())
 def test_ambiguous_transport_failure_needs_review(self):
  with tempfile.TemporaryDirectory(prefix='umm-pilot-test-') as tmp:
   root=pathlib.Path(tmp);item={'id':'lme/case/turn_1','sha256':['image-sha']}
   pilot.write(root/'manifest.json',{'items':[item],'prompt_sha256':'prompt-sha'})
   pilot.write(root/'qwen38/lme__case__turn_1.json',{'input_sha256':['image-sha'],'prompt_sha256':'prompt-sha','status':'transport_error'})
   with patch.object(pilot,'RUN',root),patch.object(pilot.urllib.request,'Request',side_effect=AssertionError('Must not resample')):
    with self.assertRaisesRegex(RuntimeError,'ambiguous transport'):pilot.score('qwen38','http://invalid')
 def test_input_identity_change_refuses_resume(self):
  with tempfile.TemporaryDirectory(prefix='umm-pilot-test-') as tmp:
   root=pathlib.Path(tmp);item={'id':'lme/case/turn_1','sha256':['new-sha']}
   pilot.write(root/'manifest.json',{'items':[item],'prompt_sha256':'prompt-sha'})
   pilot.write(root/'qwen38/lme__case__turn_1.json',{'input_sha256':['old-sha'],'prompt_sha256':'prompt-sha','status':'valid'})
   with patch.object(pilot,'RUN',root):
    with self.assertRaises(AssertionError):pilot.score('qwen38','http://invalid')
 def test_cancelled_model_cannot_issue_a_request(self):
  with patch.object(pilot.urllib.request,'Request',side_effect=AssertionError('Cancelled model must not run')):
   with self.assertRaisesRegex(ValueError,'Inactive judge model'):pilot.score('qwen35','http://invalid')
if __name__=='__main__':unittest.main()

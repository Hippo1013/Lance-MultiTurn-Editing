import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('quality_scoring',Path(__file__).parents[1]/'scripts/quality_scoring.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
class ScoringTests(unittest.TestCase):
 def test_resume_replays_without_resampling(self):
  with tempfile.TemporaryDirectory(prefix='umm-score-test-') as d:
   payload={'model':'qwen38','messages':[]};answer={'choices':[{'message':{'content':'False'}}]}
   with patch.object(q,'post',return_value=answer) as call:
    self.assertEqual(q.Ledger(d,'http://unused').call('/v1/chat/completions',payload),answer);self.assertEqual(call.call_count,1)
   with patch.object(q,'post',side_effect=AssertionError('must replay')):
    self.assertEqual(q.Ledger(d,'http://unused').call('/v1/chat/completions',payload),answer)
 def test_cached_native_stage_can_be_skipped_and_ambiguous_is_local(self):
  with tempfile.TemporaryDirectory(prefix='umm-score-test-') as d:
   with patch.object(q,'post',return_value={'choices':[]}):q.Ledger(d,'http://unused').call('/v1/chat/completions',{'model':'qwen38'})
   with patch.object(q,'post',return_value={'second':True}):q.Ledger(d,'http://unused').call('/v1/chat/completions',{'model':'qwen38','messages':[{'role':'user','content':'second'}]})
   with patch.object(q,'post',side_effect=AssertionError('must replay cached stage')):
    self.assertEqual(q.Ledger(d,'http://unused').call('/v1/chat/completions',{'model':'qwen38','messages':[{'role':'user','content':'second'}]}),{'second':True})
   (Path(d)/'00001/response.json').unlink()
   with self.assertRaisesRegex(RuntimeError,'Ambiguous'):q.Ledger(d,'http://unused').call('/v1/chat/completions',{'model':'qwen38'})
 def test_native_body_preserved_while_responses_default_adapted(self):
  with tempfile.TemporaryDirectory(prefix='umm-score-test-') as d:
   p={'model':'original','input':[{'content':[{'type':'input_image','image_url':'data:original'}]}]}
   with patch.object(q,'post',return_value={}) as call:q.Ledger(d,'http://unused').call('/v1/responses',p)
   self.assertNotIn('detail',p['input'][0]['content'][0]);self.assertEqual(call.call_args.args[1]['input'][0]['content'][0]['detail'],'auto')
 def test_i2e_task_routing(self):
  self.assertEqual(q.kinds({'dataset':'i2ebench','session':'i2e-StyleAlteration-1'}),['metrics']);self.assertEqual(q.kinds({'dataset':'i2ebench','session':'i2e-Counting-1'}),['vlm'])
if __name__=='__main__':unittest.main()

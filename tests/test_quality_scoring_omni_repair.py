import gzip,hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS=Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
import quality_scoring as q
import quality_scoring_omni_repair as repair

class OmniRepairTests(unittest.TestCase):
 def test_preserves_valid_answers_and_constrains_only_unresolved(self):
  with tempfile.TemporaryDirectory(prefix='umm-omni-repair-') as directory:
   root=Path(directory);task='baseline/omni/example';folder=root/'tasks'/task
   image=root/'image.png';image.write_bytes(b'unchanged image bytes')
   session={'dataset':'omni','session_id':'omni/example','turn_count':1,'images':[str(image),str(image)],'sha256':[q.sha(image)]*2}
   q.write(folder/'manifest.json',{'sessions':[session]});q.write(folder/'manifest-identity.json',{'sha256':q.sha(folder/'manifest.json')})
   pairs=[{'question':str(i),'correct_answer':'yes'} for i in range(3)]
   key=hashlib.sha256(b'omni/example:1').hexdigest();bank=root/'qa-bank';q.write(bank/(key+'.json'),{'qa_pairs':pairs});q.write(bank/'identity.json',{'files':{key+'.json':q.sha(bank/(key+'.json'))}})
   for item,answer in zip(pairs,['True','Looking at the image']):
    payload={'model':'qwen38','messages':[{'role':'user','content':[q.image_part(image),{'type':'text','text':q.QA_PROMPT.format(**item)}]}],'temperature':0,'max_tokens':16}
    with patch.object(q,'post',return_value={'choices':[{'message':{'content':answer}}]}):q.Ledger(folder/'requests/vlm','http://unused').call('/v1/chat/completions',payload)
   before=repair.evidence(folder)
   with patch.object(q,'post',return_value={'choices':[{'message':{'content':'False'}}]}) as sender:
    result=repair.repair_one({'run':str(root),'endpoint':'http://unused'},task)
    self.assertEqual(sender.call_count,2)
    for call in sender.call_args_list:self.assertEqual(call.args[1]['structured_outputs'],{'choice':['True','False']})
   self.assertEqual(result['reused'],1);self.assertEqual(result['replaced_unparseable'],1);self.assertEqual(result['new_first_questions'],1)
   self.assertEqual(before,repair.evidence(folder));self.assertEqual(q.read(q.get_qa_score(folder))['rows'][0]['QA'],0)
   with patch.object(q,'post',side_effect=AssertionError('must replay')):repair.repair_one({'run':str(root),'endpoint':'http://unused'},task)
   q.write(root/'manifest.json',{'tasks':[{'task':task,'dataset':'omni','group':'baseline','session':'omni/example','turns':1}],'pending':[]})
   q.write(root/'config.json',{'run':str(root)})
   with patch.object(q.subprocess,'run',side_effect=AssertionError('completed repair must not restart its original worker')):q.run(root/'config.json','vlm',1,0,1)
   repaired=q.get_qa_score(folder);repaired.write_text('{}');self.assertIsNone(q.get_qa_score(folder))

if __name__=='__main__':unittest.main()

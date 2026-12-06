"""A requested pause must prevent formal inference and scoring dispatch."""
import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from lance_mice.edival_multipass import write, read

spec=importlib.util.spec_from_file_location('mp_lifecycle',Path(__file__).parents[1]/'scripts/edival_multipass_lifecycle.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class PauseTests(unittest.TestCase):
    def exercise(self,flag,marker):
        with tempfile.TemporaryDirectory(prefix='umm-mp-pause-test.') as tmp:
            base=Path(tmp);(base/'logs').mkdir()
            write(base/'engineering/baseline/completion.json',{'state':'completed'})
            write(base/'engineering/baseline/reproduction.json',{'status':'passed'})
            for b in (4,8,12,16,24):write(base/f'engineering/batch{b}/summary.json',{'status':'passed'})
            if marker:write(base/'pause_before_formal.json',{'requested':True})
            args=argparse.Namespace(base=base,runtime=base/'runtime',host=0,baseline_session='unused',pause_before_formal=flag,attach_current_batch4=False)
            with patch.object(module,'release'),patch.object(module,'wait_free'),patch.object(module,'restore',return_value={'status':'loaded'}),patch.object(module.subprocess,'run'),patch.object(module.subprocess,'call',return_value=0),patch.object(module.subprocess,'Popen') as popen:
                module.run(args)
                popen.assert_not_called()
            status=read(base/'lifecycle.json')
            self.assertEqual(status['state'],'paused_before_formal')
            self.assertFalse((base/'formal').exists())
            self.assertFalse((base/'scoring').exists())
            self.assertEqual(set(status['burn']),{'0','1'})
    def test_explicit_pause_flag(self):self.exercise(True,False)
    def test_persistent_pause_marker(self):self.exercise(False,True)

if __name__=='__main__':unittest.main()

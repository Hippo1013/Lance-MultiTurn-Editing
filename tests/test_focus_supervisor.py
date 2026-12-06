import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock

spec=importlib.util.spec_from_file_location('focus_supervisor',Path(__file__).resolve().parents[1]/'scripts/run_focus_full.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


class SupervisorTests(unittest.TestCase):
    def execute(self,temporary,*,pending=False,transient=False,summary_ok=True):
        job=Path(temporary);groups=[]
        for alpha in (5,10):
            out=job/f'out{alpha}';out.mkdir()
            s.write(out/'status.json',dict(pending_sessions=['lme/bad'] if pending and alpha==5 else []))
            s.write(out/'validation.json',dict(status='passed',complete=True,turns=874))
            groups.append(dict(output=str(out),alpha=alpha,command=['fake-worker',str(alpha)]))
        ready=dict(groups=groups,runtime='/frozen/runtime')
        if transient:(job/'alpha5.log').write_text('CUDA out of memory\n')
        codes=([1,0,0] if transient else [0,0])
        children=[Mock(wait=Mock(return_value=code)) for code in codes]
        response=io.StringIO(json.dumps(dict(data=[dict(id='Qwen/Qwen3.8-Flash-Next-FP8')])))
        def report(command,*_):return summary_ok or command[2]!='summarize'
        with patch.object(s.urllib.request,'urlopen',return_value=response),patch.object(s.signal,'signal'),\
             patch.object(s.subprocess,'Popen',side_effect=children) as popen,patch.object(s,'stop') as stop,\
             patch.object(s,'retry_command',side_effect=report),patch.object(s.time,'sleep'):
            if pending:
                with self.assertRaisesRegex(RuntimeError,'pending sessions'):s.coordinate(job,ready)
            else:s.coordinate(job,ready)
        return popen,stop

    def test_transient_worker_retry_releases_attempt_before_resume(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            popen,stop=self.execute(temporary,transient=True)
            self.assertEqual(popen.call_count,3)
            self.assertGreaterEqual(stop.call_count,3)
            self.assertTrue(all(c.kwargs['start_new_session'] for c in popen.call_args_list))
            self.assertEqual(s.read(Path(temporary)/'state.json')['state'],'complete')
            self.assertTrue((Path(temporary)/'alpha5-retry-1.json').exists())

    def test_summary_failure_does_not_stop_validated_group_transition(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            popen,_=self.execute(temporary,summary_ok=False)
            self.assertEqual(popen.call_count,2)
            self.assertEqual(s.read(Path(temporary)/'state.json')['turns'],1748)
            self.assertTrue((Path(temporary)/'alpha5-summary-warning.json').exists())

    def test_pending_session_never_becomes_complete_or_starts_next_alpha(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            popen,_=self.execute(temporary,pending=True)
            self.assertEqual(popen.call_count,1)
            self.assertEqual(s.read(Path(temporary)/'state.json')['state'],'failed')
            self.assertTrue((Path(temporary)/'stop').exists())


if __name__=='__main__':unittest.main()

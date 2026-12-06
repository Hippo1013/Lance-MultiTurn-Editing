import json
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError
from PIL import Image
from lance_mice.focus_json import decode_focus_json
from lance_mice.focus_selector import FocusSelector,FocusSelectionError


class RecoveryTests(unittest.TestCase):
    def test_only_append_container_delimiters(self):
        value={'images':[{'image_id':'I0','boxes':[[355,555,720,725]],'reason':'a ] } "quoted" object'}],
               'texts':[{'instruction_id':'T1','spans':[{'quote':'white and red fish','occurrence':1}]}]}
        text=json.dumps(value)
        for missing in (1,2,3):
            parsed,repair=decode_focus_json(text[:-missing]);self.assertEqual(parsed,value)
            self.assertEqual(text[:-missing]+repair['appended_suffix'],text)
        self.assertIsNone(decode_focus_json(text)[1])
        for bad in ['{"x":"unfinished','{"x":[1,','{"x":1 "y":2','{"x":[1}','```json\n{"x":1']:
            with self.subTest(value=bad),self.assertRaises(ValueError):decode_focus_json(bad)

    def test_saved_first_reply_repaired_without_http_or_overwrite(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            root=Path(temporary);selector=FocusSelector('http://127.0.0.1:1234/v1',{'revision':'test'})
            focus={'images':[],'texts':[{'instruction_id':'T1','spans':[{'quote':'cup','occurrence':1}]}]}
            content=json.dumps(focus)[:-3]
            class Response:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def read(self):return json.dumps({'choices':[{'finish_reason':'stop','message':{'content':content}}]}).encode()
            with patch('urllib.request.urlopen',return_value=Response()) as endpoint:
                first=selector.select('test',[Image.new('RGB',(3,3))],['Edit cup'],root)
                raw=(root/'response.json').read_bytes()
                again=selector.select('test',[Image.new('RGB',(3,3))],['Edit cup'],root)
                self.assertEqual(first,again);self.assertEqual(endpoint.call_count,1)
                self.assertEqual((root/'response.json').read_bytes(),raw)
                self.assertEqual(json.loads(raw)['response']['choices'][0]['message']['content'],content)
                self.assertEqual(json.loads((root/'response-format-repair.json').read_text())['appended_suffix'],'}]}')

    def test_retry_only_connection_refused_before_dispatch(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            root=Path(temporary);selector=FocusSelector('http://127.0.0.1:1234/v1',{'revision':'test'})
            with patch('urllib.request.urlopen',side_effect=URLError(OSError(errno.ECONNREFUSED,'refused'))) as endpoint,patch('time.sleep'):
                with self.assertRaises(FocusSelectionError):selector.select('test',[Image.new('RGB',(3,3))],['Edit cup'],root/'connect')
                self.assertEqual(endpoint.call_count,30)
            with patch('urllib.request.urlopen',side_effect=URLError(TimeoutError('ambiguous response timeout'))) as endpoint:
                with self.assertRaises(FocusSelectionError):selector.select('test',[Image.new('RGB',(3,3))],['Edit cup'],root/'timeout')
                self.assertEqual(endpoint.call_count,1)
                with self.assertRaises(FocusSelectionError):selector.select('test',[Image.new('RGB',(3,3))],['Edit cup'],root/'timeout')
                self.assertEqual(endpoint.call_count,1)


if __name__=='__main__':unittest.main()

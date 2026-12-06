"""Focus contract, transforms, marker exclusion and identity-bound replay."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from lance_mice.focus import resolve_focus, box_patches, focus_keys
from lance_mice.focus_selector import FocusSelector, messages


def selection():
    return dict(images=[dict(image_id='I0',boxes=[[0,0,500,500]],reason='cup')],
                texts=[dict(instruction_id='T1',spans=[dict(quote='cup',occurrence=2)])])


def geometry(kind='vit'):
    return dict(kind=kind,image_index=0,tokens=[0,6],spatial_tokens=([1,5] if kind=='vit' else [2,6]),
                marker_key_positions=([0,5] if kind=='vit' else [0,1]),cache_identity_verified=True,
                source_size=[100,100],grid_hw=[2,2],geometry=dict(source_crop_box=[0,0,100,100],
                resized_size=[100,100],post_resize_crop_box=[0,0,100,100],encoded_size=[100,100]))


class FocusTests(unittest.TestCase):
    def test_multiple_history_images_and_semantic_regions(self):
        boxes=[[0,0,500,500],[500,0,1000,500],[0,500,500,1000]]
        raw=dict(images=[dict(image_id=f'I{i}',boxes=boxes,reason='edit space and references')
                         for i in range(3)],
                 texts=[dict(instruction_id='T3',spans=[dict(quote='edit',occurrence=1)])])
        focus=resolve_focus(raw,['first','second','edit'])
        trace=[]
        expected=[]
        for i in range(3):
            for kind in ('vit','vae'):
                row=geometry(kind);start=len(trace)*6
                offset=1 if kind=='vit' else 2
                row.update(image_index=i,tokens=[start,start+6],
                           spatial_tokens=[start+offset,start+offset+4],
                           marker_key_positions=([start,start+5] if kind=='vit' else [start,start+1]))
                trace.append(row)
                expected.extend(start+offset+p for p in (0,1,2))
        for turn,text in enumerate(('first','second','edit'),1):
            start=36+turn-1
            trace.append(dict(kind='text',role='current' if turn==3 else 'history',turn=turn,
                              text=text,tokens=[start,start+1],token_ids=[turn],offsets=[[0,len(text)]]))
        keys,counts,_=focus_keys(trace,focus)
        self.assertEqual(keys.tolist(),sorted(expected+[38]))
        self.assertEqual(counts['T3'],1)
        self.assertEqual(len(focus['images']),3)
        for item in focus['images']:
            self.assertEqual(len(item['boxes']),3)
        raw['images'][2]['image_id']='I1'
        with self.assertRaises(ValueError):resolve_focus(raw,['first','second','edit'])

    def test_exact_occurrences_and_current_requirement(self):
        resolved=resolve_focus(selection(),['cup and cup blue'])
        self.assertEqual(resolved['texts'][0]['spans'][0]['start'],8)
        for change in ('wrong_quote','missing_current','future_image','nonfinite','missing_latest'):
            value=selection()
            if change=='wrong_quote':value['texts'][0]['spans'][0]['quote']='Cup'
            if change=='missing_current':value['texts']=[]
            if change=='future_image':value['images'][0]['image_id']='I1'
            if change=='nonfinite':value['images'][0]['boxes'][0][0]=float('nan')
            with self.subTest(change=change),self.assertRaises(ValueError):
                resolve_focus(value,['cup and cup blue'] if change!='missing_latest' else ['cup and cup blue','next'])

    def test_spatial_mapping_fallback_and_union(self):
        row=geometry()
        self.assertEqual(box_patches([0,0,500,500],row)[0],[0])
        self.assertEqual(box_patches([0,0,1000,1000],row)[0],[0,1,2,3])
        patches, evidence=box_patches([1,1,2,2],row)
        self.assertEqual(patches,[0]);self.assertTrue(evidence['fallback'])
        vae=geometry('vae');vae['tokens']=[6,12];vae['spatial_tokens']=[8,12];vae['marker_key_positions']=[6,7]
        text=dict(kind='text',role='current',turn=1,text='cup and cup blue',tokens=[12,16],
                  token_ids=[1,2,3,4],offsets=[[0,3],[3,8],[8,11],[11,16]])
        value=selection();value['images'][0]['boxes']*=2
        keys,counts,_=focus_keys([row,vae,text],resolve_focus(value,[text['text']]))
        self.assertEqual(keys.tolist(),[1,8,14]);self.assertEqual(counts,{'T1':1,'I0_vit':1,'I0_vae':1})
        vae['spatial_tokens']=[7,11]
        with self.assertRaises(ValueError):focus_keys([row,vae,text],resolve_focus(value,[text['text']]))

    def test_crop_and_post_resize_crop(self):
        row=geometry();row['source_size']=[200,100]
        row['geometry']['source_crop_box']=[50,0,150,100]
        self.assertTrue(box_patches([0,0,200,1000],row)[1]['unavailable'])
        self.assertEqual(box_patches([250,0,750,1000],row)[0],[0,1,2,3])
        row['geometry'].update(post_resize_crop_box=[25,0,75,100],encoded_size=[50,100])
        self.assertEqual(box_patches([250,0,500,1000],row)[0],[0,2])

    def test_aspect_buckets_and_last_patch(self):
        for width,height in [(768,768),(896,672),(672,896),(1024,576),(576,1024)]:
            for patch in (16,28):
                row=geometry();row['source_size']=[width,height]
                ew,eh=width-width%patch,height-height%patch
                left,top=(width-ew)//2,(height-eh)//2
                row['grid_hw']=[eh//patch,ew//patch]
                row['geometry']=dict(source_crop_box=[0,0,width,height],resized_size=[width,height],
                    post_resize_crop_box=[left,top,left+ew,top+eh],encoded_size=[ew,eh])
                with self.subTest(size=(width,height),patch=patch):
                    self.assertEqual(len(box_patches([0,0,1000,1000],row)[0]),(ew//patch)*(eh//patch))
                    # The right/bottom edge of the retained crop, not the removed source edge.
                    box=[(left+ew-1)*1000/width,(top+eh-1)*1000/height,
                         (left+ew)*1000/width,(top+eh)*1000/height]
                    self.assertEqual(box_patches(box,row)[0],[(ew//patch)*(eh//patch)-1])

    def test_offsets_subtokens_and_tampering(self):
        text=dict(kind='text',role='current',turn=1,text='蓝色 cup',tokens=[10,15],
                  token_ids=[1,2,3,4,5],offsets=[[0,1],[0,1],[1,2],[2,3],[3,6]])
        raw=dict(images=[],texts=[dict(instruction_id='T1',spans=[dict(quote='蓝色',occurrence=1)])])
        value=resolve_focus(raw,[text['text']])
        self.assertEqual(focus_keys([text],value)[0].tolist(),[10,11,12])
        value['texts'][0]['spans'][0]['start']=1
        with self.assertRaises(ValueError):focus_keys([text],value)

    def test_first_response_reuse_and_failure_preservation(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
            root=Path(temporary)
            selector=FocusSelector('http://127.0.0.1:1234/v1',{'revision':'test'})
            response=dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(selection())))])
            class Response:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def read(self):return json.dumps(response).encode()
            images=[Image.new('RGB',(100,100))]
            with patch('urllib.request.urlopen',return_value=Response()) as endpoint:
                first=selector.select('test',images,['cup and cup blue'],root/'focus')
                second=selector.select('test',images,['cup and cup blue'],root/'focus')
                self.assertEqual(endpoint.call_count,1);self.assertEqual(first,second)
                with self.assertRaises(ValueError):selector.select('test',images,['changed'],root/'focus')
            response['choices'][0]['finish_reason']='length'
            with patch('urllib.request.urlopen',return_value=Response()):
                with self.assertRaises(ValueError):selector.select('test',images,['cup and cup blue'],root/'invalid')
            self.assertTrue((root/'invalid/response.json').exists())
            self.assertFalse((root/'invalid/focus.json').exists())

    def test_weave_messages_preserve_original_text(self):
        original='Restore Image #1.\nKeep the cup blue.'
        content=messages([Image.new('RGB',(4,4))],[original],True)[1]['content']
        self.assertIn('Image #1',content[0]['text'])
        self.assertTrue(content[-1]['text'].endswith(original))


if __name__=='__main__':unittest.main()

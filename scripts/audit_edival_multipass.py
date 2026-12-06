#!/usr/bin/env python3
"""Independent read-back of saved image chains, v2 arrays and original transactions."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from lance_mice.edival_multipass import PROTOCOL, request, read, write, sha
from lance_mice.edival_dataset import load_edival, source_identity
from lance_mice.images import image_hash
from lance_mice.attention_regions_v2 import validate_attention

def audit(base,shard):
    plan=read(base/'plan.json');dataset=Path('/home/chs/dataset/EdiVal')
    if source_identity(dataset)!=plan['dataset']:raise ValueError('Dataset changed')
    ss={s.sample_id:s for s in load_edival(dataset,'all')}
    ids=plan['shards'][shard];root=base/f'formal/shard{shard}'
    hashes={};records=[]
    for sid in ids:
        folder=root/'run/edival'/sid;s=ss[sid];spec=read(folder/'session.json')
        if spec['instructions']!=list(s.instructions) or spec['protocol']!=PROTOCOL:raise ValueError('Session identity')
        previous=image_hash(s.read_source())
        with Image.open(folder/'turn_0_input.png') as im:
            if image_hash(im)!=previous or im.size!=(512,512):raise ValueError('Source image')
        for t,inst in enumerate(s.instructions,1):
            meta=read(folder/f'turn_{t}.json');b=meta['backend'];r=request(s.session_id,t,inst,previous)
            if meta['instruction']!=inst or meta['input_hashes']!=[previous] or meta['session_fingerprint']!=spec['fingerprint']:raise ValueError('Saved sequential chain')
            if b['seed']!=r['seed'] or b['source_image_turn']!=t-1 or b['current_instruction_turn']!=t or b['prefix_segments_reused']!=0:raise ValueError('Real round or cache identity')
            trace=b['positive_trace'];image=[x for x in trace if x['kind'] in ('vit','vae')]
            text=[x for x in trace if x.get('role') in ('history','current')]
            if len(image)!=2 or {x['kind'] for x in image}!={'vit','vae'} or any(x['image_index']!=0 for x in image):raise ValueError('More than one input image')
            if len(text)!=1 or text[0]['role']!='current' or text[0]['text']!=inst:raise ValueError('Historical instruction leaked')
            if any(x.get('role')=='current' for x in b['negative_trace']):raise ValueError('Negative CFG includes current instruction')
            if b['cache_identity_audit']['status']!='passed' or b['cache_identity_audit']['layers']!=36 or b['cache_identity_audit']['steps']!=30:raise ValueError('Tensor audit coverage')
            path=folder/f'turn_{t}.png'
            with Image.open(path) as im:
                if im.size!=(512,512):raise ValueError('Output size')
                previous=image_hash(im)
            if previous!=meta['output_hash']:raise ValueError('Output identity')
            att=folder/f'turn_{t}.attention.npz'
            validate_attention(att,b['attention'],trace,b['positive_kv_tokens'],30)
            with np.load(att,allow_pickle=False) as z:
                if z['region_mean'].shape!=(30,36,16,1,2,8,8):raise ValueError('Region axes')
                if z['text_mean'].shape[:3]!=(30,36,16):raise ValueError('Text axes')
            tx=Path(meta['batch']['path']);ev=read(tx/'batch.receipt.json');i=meta['batch']['index'];row=ev['records'][i]
            if sha(tx/'batch.receipt.json')!=meta['batch']['sha256'] or row['request']!=r or row['output_hash']!=previous:raise ValueError('Original batch identity')
            if sha(tx/f'{i}.png')!=sha(path) or sha(tx/f'{i}.attention.npz')!=sha(att):raise ValueError('First artifact identity')
            for p in [path,att,folder/f'turn_{t}.json']:hashes[str(p)]=sha(p)
            records.append(dict(session_id=s.session_id,turn=t,output_hash=previous))
    result=dict(status='passed',protocol=PROTOCOL,shard=shard,sessions=len(ids),turns=len(records),attention=len(records),
        source_manifest=plan['source_manifest'],artifact_sha256=hashes,records=records)
    write(root/'independent_audit.json',result,exclusive=True)
    print({'status':'passed','shard':shard,'sessions':len(ids),'turns':len(records)},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--shard',type=int,choices=range(4),required=True);a=p.parse_args();audit(a.base,a.shard)

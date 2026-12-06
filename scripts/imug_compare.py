#!/usr/bin/env python3
"""Compare fixed-history engineering outputs; never choose a nicer image."""
import argparse,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from lance_mice.imug_data import read,write,sha

def compare(reference,candidate):
    pairs=[]
    refs={r['request']['request_key']:(reference,r) for r in read(reference/'batch.receipt.json')['records']}
    for r in read(candidate/'batch.receipt.json')['records']:
        key=r['request']['request_key']
        if key not in refs:continue
        directory,ref=refs[key]
        if ref['request']!=r['request']:raise ValueError('Paired input mismatch')
        aa=directory/f"{ref['index']}.png";bb=candidate/f"{r['index']}.png"
        if sha(aa)!=ref['file_sha256'] or sha(bb)!=r['file_sha256']:raise ValueError('Image hash mismatch')
        with Image.open(aa) as im:a=np.asarray(im.convert('RGB')).astype(np.float32)
        with Image.open(bb) as im:b=np.asarray(im.convert('RGB')).astype(np.float32)
        d=np.abs(a-b);mse=float(((a-b)**2).mean())
        pairs.append(dict(request_key=key,reference=str(aa),candidate=str(bb),reference_sha256=sha(aa),candidate_sha256=sha(bb),
            mae=float(d.mean()),rmse=math.sqrt(mse),max_abs=float(d.max()),p99_abs=float(np.quantile(d,.99)),
            changed_pixel_fraction=float(np.any(a!=b,axis=2).mean()),psnr_db=None if not mse else 10*math.log10(255**2/mse)))
    if not pairs:raise ValueError('No same-input comparison')
    return pairs

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    pairs=compare(a.reference,a.candidate)
    write(a.output,dict(status='measured',pairs=pairs,maximum_mae=max(pairs,key=lambda r:r['mae']),
        candidate_performance=read(a.candidate/'validation.json'),reference_performance=read(a.reference/'validation.json')))

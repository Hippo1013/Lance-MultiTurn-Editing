#!/usr/bin/env python3
"""Index explicit committed engineering chains, with no quality-based selection."""
import argparse
from pathlib import Path
from lance_mice.imug_data import read,write,sha,validate_record

def add(root,batches):
    indices={g:read(root/f'view_{g}.json') if (root/f'view_{g}.json').exists() else dict(group=g,entries={}) for g in ('A','B')}
    for batch in batches:
        receipt=read(batch/'batch.receipt.json');v=read(batch/'validation.json')
        if v['status']!='passed' or sha(batch/'batch.receipt.json')!=v['receipt_sha256']:raise ValueError('Uncommitted batch')
        for r in receipt['records']:
            h=r['request'];validate_record(r,h);turn=len(h['instructions']);g=h['group'];sid=h['session_id']
            if g not in indices:raise ValueError('Explicit group required for engineering catalog')
            p=(batch/f"{r['index']}.png").resolve()
            if not p.is_relative_to(root.resolve()) or sha(p)!=r['file_sha256']:raise ValueError('Catalog image identity')
            rows=indices[g]['entries'].setdefault(sid,{})
            if str(turn) in rows:
                if rows[str(turn)]['file_sha256']!=r['file_sha256']:raise ValueError('Cannot replace first catalog output')
                continue
            prior=[rows.get(str(t)) for t in range(1,turn)]
            if any(x is None for x in prior) or [x['output_hash'] for x in prior]!=h['image_hashes'][1:]:raise ValueError('Catalog history chain')
            rows[str(turn)]=dict(session_id=sid,group=g,turn=turn,status='complete',phase='engineering',
                image_path=str(p),file_sha256=r['file_sha256'],output_hash=r['output_hash'],shared_first=False,
                receipt=str(batch/'batch.receipt.json'),run_fingerprint=receipt['run_fingerprint'])
    for g,index in indices.items():write(root/f'view_{g}.json',index,replace=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('batches',type=Path,nargs='+');a=p.parse_args();add(a.root,a.batches)

#!/usr/bin/env python3
"""Reuse identical first-turn selector answers for a matched-strength control.

Only initial source images and selector answers are copied. Generated histories
remain independent. The frozen run validator checks the initialized sessions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.runtime/'scripts'))
    import quality_focus as q
    source,source_items=q.checked_plan(args.source)
    target,items=q.checked_plan(args.target)
    q.require(q.baseline.read(args.source/'validation.json')['status']=='passed','Validate the source run first')
    for key in ('sessions','dataset_fingerprint','settings','model_files','selector_identity'):
        q.require(source[key]==target[key],f'Incompatible paired run: {key}')
    q.require(source['alpha']==5 and target['alpha']==10,'This control pairs alpha5 and alpha10')
    root=args.target/'results'
    q.require(not root.exists(),'Target results must be fresh')
    rows=[]
    for item in items:
        sid=item['session_id']
        q.validate_session(args.source/'results',item,source)
        sample=q.Sample(item['dataset'],item['id'],Path(target['dataset'])/item['source_image'],tuple(item['instructions']))
        image=sample.read_source()
        q.require(q.image_hash(image)==item['source_hash'],'Initial image changed')
        directory=root/sid
        directory.mkdir(parents=True)
        fingerprint=q.digest([sid,sample.instructions,item['source_hash'],q.SETTINGS.identity(),target['fingerprint']])
        q.write_json(directory/'session.json',dict(fingerprint=fingerprint,session_id=sid,source=str(sample.image),
            source_hash=item['source_hash'],instructions=list(sample.instructions),settings=q.SETTINGS.identity()))
        image.save(directory/'turn_0_input.png')
        origin=args.source/'results'/sid/'focus'/'1'
        destination=directory/'focus'/'1'
        destination.mkdir(parents=True)
        hashes={}
        for name in ('request.json','response.json','focus.json'):
            shutil.copyfile(origin/name,destination/name)
            hashes[name]=hashlib.sha256((destination/name).read_bytes()).hexdigest()
        # Validates request identity and exact quotations without another HTTP call.
        selected=q.selector_for(target).select(sid,[image],[item['instructions'][0]],destination)
        q.validate_session(root,item,target,complete=False)
        rows.append(dict(session=sid,input_hash=item['source_hash'],focus_sha256=selected['focus_sha256'],files=hashes))
    receipt=dict(status='passed',purpose='identical input and VLM focus across alpha5/alpha10 first turns',
        source=str(args.source),target=str(args.target),source_fingerprint=source['fingerprint'],
        target_fingerprint=target['fingerprint'],generated_history_copied=False,rows=rows,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    q.write_json(args.target/'matched-first-turn-cache.json',receipt)
    print(json.dumps(dict(status='passed',matched_first_turns=len(rows),generated_history_copied=False)))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Independent disk readback, exact coverage, source chain and queue acceptance."""
import argparse
import collections
import json
from pathlib import Path
import time
from lance_mice.global_intervention import (Queue, read, result_dir, sha, validate_result, verify_inputs, write)


def validate(root,host=None):
    plan=read(root/'plan.json'); manifest=read(root/'runtime_manifest.json'); runtime=Path(manifest['runtime'])
    for rel,expected in manifest['files'].items():assert sha(runtime/rel)==expected,rel
    assert sha(root/'runtime_manifest.json')==plan['runtime_manifest_sha256']
    assert sha(root/'baseline_manifest.json')==plan['baseline_manifest_sha256']
    total=len(plan['config']['conditions'])*572
    assert len(plan['tasks'])==len({t['key'] for t in plan['tasks']})==total
    assert len(plan['sessions'])==572
    for entry in plan['sessions'].values():
        folder=Path(entry['folder']) if host!='a800_1' else root/'inputs/edival'/entry['id']
        verify_inputs(folder,entry)
    records=[]; coverage=collections.Counter(); seen=set()
    for task in plan['tasks']:
        folders=[result_dir(root,h,task) for h in ([host] if host else ['a800_0','a800_1'])]
        available=[p for p in folders if (p/'turn_3.json').exists()]
        if host and not available:continue
        assert len(available)==1,(task['key'],available)
        folder=available[0]; assert task['key'] not in seen; seen.add(task['key'])
        row=validate_result(folder,task,plan['sessions'][task['id']],plan['config']['conditions'][task['condition']],sha(root/'plan.json'))
        if row['origin']['kind']=='pilot_reuse':
            origin=row['origin']; src=Path(origin['path'])
            assert sha(src/'output.png')==origin['png_sha256']==row['png_sha256']
            assert sha(src/'receipt.json')==origin['receipt_sha256']
            assert sha(src/'request.json')==origin['request_sha256']
            assert sha(src.parents[1]/'validation.json')==origin['validation_sha256']
            assert sha(src.parents[1]/'final_receipt.json')==origin['final_receipt_sha256']
        records.append(row); coverage[task['condition']]+=1
    if host is None:
        assert len(records)==total and set(coverage.values())=={572}
        status=Queue(root/'scheduler/queue.sqlite').status()
        assert status['counts']=={'done':total},status['counts']
        with Queue(root/'scheduler/queue.sqlite').connect() as db:
            committed={row['key']:json.loads(row['receipt']) for row in db.execute('SELECT key,receipt FROM tasks')}
        assert all(committed[row['key']]==row for row in records)
    base=root/'hosts'/host if host else root
    # Include every result in a local source/receipt binding; manifests stay server-side.
    validation=dict(status='passed',time=time.time(),scope=host or 'all',count=len(records),coverage=dict(coverage),
        reused=sum(r['origin']['kind']=='pilot_reuse' for r in records),
        max_formula_error=max(r['formula_error'] for r in records),max_normalization_error=max(r['normalization_error'] for r in records),
        plan_sha256=sha(root/'plan.json'),runtime_manifest_sha256=sha(root/'runtime_manifest.json'),records=records)
    write(base/'validation/validation.json',validation)
    summary={k:v for k,v in validation.items() if k!='records'}
    write(base/'completion.json' if not host else base/'validation/completion.json',summary)
    if host is None:Queue(root/'scheduler/queue.sqlite').event('validation_complete',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--host',choices=['a800_0','a800_1']);args=parser.parse_args();validate(args.root,args.host)

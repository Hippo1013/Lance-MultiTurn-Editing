#!/usr/bin/env python3
"""Authorize a decoder/runner-only upgrade without rebinding existing outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-runtime',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.runtime/'scripts'));import quality_focus as q
    plan=q.baseline.read(a.output/'plan.json');source=q.source_identity()
    assert q.digest({k:v for k,v in plan.items() if k!='fingerprint'})==plan['fingerprint']
    assert all(q.baseline.sha(a.original_runtime/name)==sha for name,sha in plan['source'].items())
    changed=sorted(k for k in set(source)|set(plan['source']) if source.get(k)!=plan['source'].get(k))
    assert set(changed)=={'src/lance_mice/focus_json.py','src/lance_mice/focus_selector.py','scripts/quality_focus.py'}
    preserved={str(p.relative_to(a.output)):q.baseline.sha(p) for p in (a.output/'results').rglob('*') if p.is_file()}
    legacy={k:v for k,v in preserved.items() if Path(k).name.startswith('turn_') and k.endswith('.json')}
    rec=dict(policy='append-missing-container-closers-v1',created_at=time.time(),original_runtime=str(a.original_runtime),
        runtime=str(a.runtime),original_plan_fingerprint=plan['fingerprint'],runtime_source=source,changed_files=changed,
        preserved_files=preserved,legacy_output_metadata=legacy,
        authorization='2026-10-30 user: only append missing closing delimiters, preserve VLM content/raw responses/8 images, resume; isolate case errors and recover transient failures')
    rec['identity']=q.digest(rec);path=a.output/'recovery.json';assert not path.exists();q.write_json(path,rec)
    checked,items=q.checked_plan(a.output)
    rows=[]
    for item in items:
        if (a.output/'results'/item['session_id']/'session.json').exists():rows+=q.validate_session(a.output/'results',item,checked,False)
    q.write_json(a.output/'recovery-preflight.json',dict(status='passed',preserved_files=len(preserved),legacy_outputs=len(rows),
        original_plan_unchanged=True,recovery_identity=rec['identity']))
    print(json.dumps(dict(status='passed',preserved_files=len(preserved),legacy_outputs=len(rows),recovery_identity=rec['identity'])))


if __name__=='__main__':main()

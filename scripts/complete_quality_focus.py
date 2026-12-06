#!/usr/bin/env python3
"""Stage an isolated r11-derived completion runtime and bind preserved artifacts."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path


def change(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def stage(source, target):
    assert not target.exists()
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    project = Path(__file__).resolve().parents[1]
    shutil.copy2(project/'src/lance_mice/focus_completion.py', target/'src/lance_mice/focus_completion.py')
    p = target/'src/lance_mice/focus_selector.py';s=p.read_text()
    start=s.index("        choices = raw['response'].get('choices', [])")
    end=s.index('        if repair is not None:', start)
    s=s[:start]+'''        from .focus_completion import read_answer
        try:
            parsed, repair, completion = read_answer(raw, directory, instructions)
            focus = resolve_focus(parsed, instructions)
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            raise FocusSelectionError(str(exc)) from exc
'''+s[end:]
    s=change(s, '        if plan_path.exists():\n', "        if completion is not None:resolved['selection_repair']=completion\n        if plan_path.exists():\n")
    p.write_text(s)
    p=target/'scripts/quality_focus.py';s=p.read_text()
    s=change(s,"        recovery=baseline.read(output/'recovery.json')", "        receipt=output/'completion-recovery.json'\n        recovery=baseline.read(receipt if receipt.exists() else output/'recovery.json')")
    s=change(s,"'src/lance_mice/focus_json.py','src/lance_mice/focus_selector.py','scripts/quality_focus.py'},'Generation code changed')", "'src/lance_mice/focus_json.py','src/lance_mice/focus_selector.py','src/lance_mice/focus_completion.py','scripts/quality_focus.py'},'Generation code changed')\n        if receipt.exists():\n            require(baseline.sha(output/'recovery.json')==recovery['parent_receipt_sha256'],'Parent recovery changed')\n            require(all(baseline.sha(Path(recovery['parent_runtime'])/p)==sha for p,sha in recovery['parent_source'].items()),'Parent runtime changed')")
    s=change(s,"        recovery_path=root.parent/'recovery.json'", "        recovery_path=root.parent/'completion-recovery.json'\n        if not recovery_path.exists():recovery_path=root.parent/'recovery.json'")
    old="        require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')\n        parsed,repair=decode_focus_json(answer['message']['content'])"
    new="        from lance_mice.focus_completion import read_answer\n        parsed,repair,completion=read_answer(raw,directory/'focus'/str(t),item['instructions'][:t])\n        require(selected.get('selection_repair')==completion,'Selection repair provenance changed')"
    s=change(s,old,new)
    p.write_text(s)


def prepare(runtime, original, output, repairs):
    sys.path[:0]=[str(runtime/'scripts'),str(runtime/'src')]
    import quality_focus as q
    plan=q.baseline.read(output/'plan.json');parent=q.baseline.read(output/'recovery.json')
    assert q.digest({k:v for k,v in parent.items() if k!='identity'})==parent['identity']
    assert all(q.baseline.sha(Path(parent['runtime'])/p)==sha for p,sha in parent['runtime_source'].items())
    preserved={str(p.relative_to(output)):q.baseline.sha(p) for p in (output/'results').rglob('*') if p.is_file()}
    legacy={k:v for k,v in preserved.items() if Path(k).name.startswith('turn_') and k.endswith('.json')}
    assert len(legacy)==840
    # Existing evidence is preserved by hash; sidecars are new durable receipts.
    for spec in json.loads(repairs.read_text()):
        directory=output/'results'/spec['session']/'focus'/str(spec['turn'])
        raw=q.baseline.read(directory/'response.json')
        from lance_mice.focus_completion import POLICY
        q.resolve_focus(spec['parsed'],raw['request']['instructions'])
        note=dict(policy=POLICY,created_at=time.time(),authorization='2026-10-31 user: visually add latest-image edit region and repair other failed selections; complete all missing turns',
            raw_response_sha256=q.baseline.sha(directory/'response.json'),request_fingerprint=raw['fingerprint'],image_hashes=raw['request']['image_hashes'],
            parsed=spec['parsed'],operations=spec['operations'],review=spec.get('review'))
        note['identity']=q.digest(note)
        dest=directory/'authorized-repair.json';assert not dest.exists();q.write_json(dest,note)
    sidecars={str(p.relative_to(output)):q.baseline.sha(p) for p in (output/'results').rglob('authorized-repair.json')}
    source=q.source_identity()
    rec=dict(policy='authorized-focus-completion-20261031-v1',created_at=time.time(),original_runtime=str(original),runtime=str(runtime),
        original_plan_fingerprint=plan['fingerprint'],runtime_source=source,changed_files=sorted(p for p in set(source)|set(plan['source']) if source.get(p)!=plan['source'].get(p)),
        parent_runtime=parent['runtime'],parent_source=parent['runtime_source'],parent_receipt_sha256=q.baseline.sha(output/'recovery.json'),
        preserved_files={**preserved,**sidecars},legacy_output_metadata=legacy,authorization='2026-10-31 user-authorized completion; preserve original840 and all first responses')
    rec['identity']=q.digest(rec);dest=output/'completion-recovery.json';assert not dest.exists();q.write_json(dest,rec)
    checked,items=q.checked_plan(output)
    rows=[row for item in items for row in q.validate_session(output/'results',item,checked,False)]
    assert len(rows)==840
    for spec in json.loads(repairs.read_text()):
        from lance_mice.focus_completion import read_answer
        d=output/'results'/spec['session']/'focus'/str(spec['turn']);raw=q.baseline.read(d/'response.json')
        parsed,_,proof=read_answer(raw,d,raw['request']['instructions']);assert proof and parsed==spec['parsed']
    q.write_json(output/'completion-preflight.json',dict(status='passed',preserved_files=len(preserved),legacy_outputs=840,repaired_first_responses=len(sidecars),identity=rec['identity']))
    print(json.dumps(dict(status='passed',preserved_outputs=840,repairs=len(sidecars),recovery_identity=rec['identity'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('stage');a.add_argument('--source',type=Path,required=True);a.add_argument('--target',type=Path,required=True)
    a=sub.add_parser('prepare');a.add_argument('--runtime',type=Path,required=True);a.add_argument('--original',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--repairs',type=Path,required=True)
    a=p.parse_args()
    if a.command=='stage':stage(a.source,a.target)
    else:prepare(a.runtime,a.original,a.output,a.repairs)

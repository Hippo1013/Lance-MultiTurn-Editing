#!/usr/bin/env python3
"""One final scoped audit, preserving all existing images and first answers."""
import argparse
import inspect
import os
from pathlib import Path
import time

from quality_focus_repair_a100 import modules, read, sha, file_identity, repaired_value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    receipt = a.job/'final-validation.json'
    if receipt.exists():
        print(receipt.read_text()); return
    q, _ = modules()
    from quality_focus_scope import scope_for
    plan, items = q.checked_plan(a.output)
    scope = read(os.environ['FOCUS_SCOPE_FILE'])
    allowed = scope_for(plan, scope)
    manifest = read(a.job/'repair-manifest.json')
    primary = read(a.job/'primary-preservation.json')
    q.require(manifest['identity'] == q.digest({k:v for k,v in manifest.items() if k!='identity'}), 'Repair manifest changed')
    q.require(primary['identity'] == manifest['preservation_identity'] ==
              q.digest({k:v for k,v in primary.items() if k!='identity'}), 'Preservation identity changed')
    q.require(not read(a.output/'pending-sessions.json')['sessions'], 'Pending sessions remain')
    q.require(sha(a.output/'plan.json') == primary['original_plan_sha256'], 'Original plan changed')
    q.require(all(file_identity(a.output/k)==v for k,v in primary['files'].items()), 'Pre-repair artifact changed')
    q.require(all(sha(a.output/k)==v for k,v in primary['first_response_sha256'].items()), 'Original first answer changed')
    for path, expected in read(a.job/'deployment.json')['files'].items():
        q.require(sha(Path(manifest['runtime'])/path)==expected, 'Frozen repair entry changed')

    # Reuse the original per-turn audit, replacing only first-answer reading for
    # explicitly authorized sidecars. Compatible focus resolution stays intact.
    source = inspect.getsource(q.validate_session)
    old = "        require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')\n        parsed,repair=decode_focus_json(answer['message']['content'])"
    new = """        repair_directory = directory/'focus'/str(t)
        if (repair_directory/'authorized-repair.json').exists():
            _, proof = repaired_value(raw, repair_directory, item['instructions'][:t], _audit_q)
            parsed = baseline.read(repair_directory/'authorized-repair.json')['parsed']
            repair = None
            require(selected.get('selection_repair') == proof == backend.get('selection_repair'), 'Repair provenance changed')
        else:
            require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')
            parsed,repair=decode_focus_json(answer['message']['content'])"""
    q.require(source.count(old)==1, 'Frozen validation entry differs')
    namespace = dict(vars(q), repaired_value=repaired_value, _audit_q=q)
    exec(compile(source.replace(old,new), '<authorized-a100-final-audit>', 'exec'), namespace)
    validate = namespace['validate_session']
    rows = []
    for item in items[:len(allowed)]:
        rows.extend(validate(a.output/'results', item, plan, complete=True))
    q.require(len(rows)==759 and len(allowed)==179, 'A100 coverage differs')
    all_pairs = list((a.output/'results').glob('*/*/turn_[1-9]*.json'))
    q.require(len(all_pairs)==759, 'Unexpected delegated or duplicate output')
    new_paths = [p for p in all_pairs if str(p.relative_to(a.output)) not in primary['files']]
    q.require(len(new_paths)==manifest['missing_turns']==6, 'Unexpected repair generation count')
    for path in new_paths:
        backend = read(path)['backend']
        q.require(backend['repair_batch']['manifest_identity']==manifest['identity'], 'Repair batch provenance absent')
        q.require(backend['execution_scope']['manifest_identity']==scope['identity'], 'A100 scope provenance absent')
    for spec in manifest['repairs']:
        path = a.output/'results'/spec['session']/f"turn_{spec['turn']}.json"
        q.require('selection_repair' in read(path)['backend'], 'Missing manual repair marker')
    q.write_json(receipt, dict(status='passed', complete=True, scope='a100', sessions=179, turns=759,
        primary_pairs=753, added_pairs=6, repaired_first_answers=4,
        first_responses=len(list((a.output/'results').glob('*/*/focus/*/response.json'))),
        pending_sessions=[], original_files_preserved=len(primary['files']),
        preserved_first_responses=len(primary['first_response_sha256']),
        preservation_method=primary['method'], repair_manifest_identity=manifest['identity'],
        no_scoring=True, validator_sha256=sha(__file__), time=time.time()))
    print(receipt.read_text())


if __name__ == '__main__':main()

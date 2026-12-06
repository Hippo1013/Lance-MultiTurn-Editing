#!/usr/bin/env python3
"""Apply an execution scope around an unchanged frozen A100 inference entry."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def scope_for(plan, manifest):
    identity = manifest['identity']
    assert digest({k: v for k, v in manifest.items() if k != 'identity'}) == identity
    assert plan['fingerprint'] == manifest['original_plan_fingerprint']
    stop = manifest['a100_last_index_1based']
    allowed = plan['sessions'][:stop]
    delegated = [row['session'] for row in manifest['a800_sessions']]
    assert allowed[-1] == manifest['a100_last_session']
    assert delegated == plan['sessions'][stop:]
    assert not set(allowed).intersection(delegated)
    assert len(allowed) == manifest['a100_assigned_sessions_total']
    return allowed


def main():
    runtime = Path(os.environ['FOCUS_FROZEN_RUNTIME']).resolve()
    scope_path = Path(os.environ['FOCUS_SCOPE_FILE']).resolve()
    manifest = json.loads(scope_path.read_text())
    output = Path(manifest['original_output'])
    plan_path = output / 'plan.json'
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == manifest['original_plan_sha256']
    plan = json.loads(plan_path.read_text())
    allowed = scope_for(plan, manifest)
    expected = manifest['a100_assigned_turns_total']
    assert expected == manifest['a100_assigned_turns_total']
    assert len(allowed) == manifest['a100_assigned_sessions_total']
    # The original module keeps its original PROJECT and all source identities.
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    import quality_focus_a100 as frozen
    q = frozen.q
    original_execute = q.execute_sessions
    original_write = q.write_json
    original_edit = q.FocusBackend.edit
    provenance = dict(schema='quality-focus-execution-scope-v1', role='a100',
        manifest_identity=manifest['identity'], original_plan_fingerprint=plan['fingerprint'],
        original_runtime=str(runtime), control_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        assigned_sessions=len(allowed), assigned_turns=expected, last_session=allowed[-1],
        delegated_sessions=len(manifest['a800_sessions']), delegated_turns=manifest['a800_assigned_turns'])

    def write(path, value):
        if Path(path) == Path(os.environ['FOCUS_A100_JOB']) / 'state.json':
            value = dict(value, expected_turns=expected, full_experiment_turns=874, scope='a100')
        return original_write(path, value)

    def execute(args, items, active_plan, root, backend):
        assert scope_for(active_plan, manifest) == allowed
        assert [item['session_id'] for item in items] == active_plan['sessions']
        scoped = items[:len(allowed)]
        assert [item['session_id'] for item in scoped] == allowed
        original_write(args.output / 'execution-scope.json', dict(provenance,
            state='running', sessions=allowed, time=time.time()))
        failures = original_execute(args, scoped, active_plan, root, backend)
        original_write(args.output / 'execution-scope.json', dict(provenance,
            state='assigned_sessions_finished', sessions=allowed,
            pending_sessions=failures, time=time.time()))
        return failures

    def edit(self, sid, images, instructions, **kwargs):
        assert sid in allowed, 'Session belongs to the delegated scope'
        result, diagnostics = original_edit(self, sid, images, instructions, **kwargs)
        diagnostics['execution_scope'] = provenance
        return result, diagnostics

    q.write_json = write
    q.execute_sessions = execute
    q.FocusBackend.edit = edit
    q.main()


if __name__ == '__main__':
    main()

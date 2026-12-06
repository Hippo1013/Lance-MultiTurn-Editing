#!/usr/bin/env python3
"""Accept the first saved alpha2 A800 session without new model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    args = p.parse_args()
    job = args.job.resolve()
    launch = json.loads((job / 'launch.json').read_text())
    runtime = Path(launch['runtime'])
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    import quality_focus as q
    output = Path(launch['groups'][0]['output']).resolve()
    plan, items = q.checked_plan(output)
    first = items[0]
    directory = output / 'results' / first['session_id']
    if not (directory / 'turn_2.json').exists():
        print(json.dumps(dict(state='waiting_for_two_saved_turns')))
        return
    rows = q.validate_session(output / 'results', first, plan, complete=False)
    assert len(rows) >= 2 and plan['alpha'] == 2
    # Each turn validation checks PNG pixels, all actual input history hashes,
    # original selector response, seed, key mapping and all 30x36 interventions.
    row_proofs = []
    for row in rows[:2]:
        backend = row['backend']
        evidence = backend['intervention']
        assert evidence['config']['alpha'] == 2
        assert evidence['selected_positions'] == 1080
        assert evidence['unselected_output_exact'] and evidence['branch'] == 'positive'
        row_proofs.append(dict(turn=row['turn'], output_hash=row['output_hash'],
            input_hashes=row['input_hashes'], positions=evidence['selected_positions'],
            isolation=evidence['unselected_output_exact']))
    assert rows[1]['input_hashes'][-1] == rows[0]['output_hash']
    receipt = dict(status='passed', time=time.time(), alpha=2,
        session=first['session_id'], checked_turns=2, assigned_sessions=len(items),
        assigned_turns=plan['turns'], plan_fingerprint=plan['fingerprint'],
        source_identity=q.source_identity(), prompt_sha256=plan['selector']['prompt_sha256'],
        first_png_history_checked=True, original_settings_checked=True,
        all_layer_prefill_checked=True, first_responses_preserved=True, rows=row_proofs,
        acceptance_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    q.write_json(job / 'startup-acceptance.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('status', 'alpha', 'session', 'checked_turns', 'assigned_turns')}))


if __name__ == '__main__':
    main()

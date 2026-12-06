#!/usr/bin/env python3
"""Accept the first real alpha2 batch-repair output and original-file identity."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
JOB = BASE/'outputs/quality_focus_alpha2_a800_20261031_v1'
OUTPUT = BASE/'outputs/quality_focus_alpha2_a800_results_20261031_v1'
RUNTIME = BASE/'runtime/quality_focus_alpha2_a800_20261031_v1'
SESSION = 'i2ebench/i2e-StyleAlteration-0004_jpg'
TURN = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    directory = OUTPUT/'results'/SESSION
    if not (directory/f'turn_{TURN}.json').exists():
        print(json.dumps(dict(state='waiting_for_first_repaired_png',session=SESSION,turn=TURN)))
        return
    sys.path[:0] = [str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus as q
    snapshot = q.baseline.read(JOB/'batch-1-preservation.json')
    publication = q.baseline.read(JOB/'batch-1-repair-publication.json')
    assert publication['status'] == 'published' and len(publication['repairs']) == 10
    assert publication['preservation_identity'] == snapshot['identity']
    assert snapshot['identity'] == q.digest({k:v for k,v in snapshot.items() if k != 'identity'})
    assert snapshot['generated_pngs'] == 410 and snapshot['first_responses'] == 420
    assert all(sha(OUTPUT/p) == value for p,value in snapshot['preserved_files'].items())
    state = q.baseline.read(JOB/'state.json')
    assert state['state'] == 'running' and state['batch'] == 2 and state['alpha'] == 2
    plan,items = q.checked_plan(OUTPUT)
    item = next(item for item in items if item['session_id'] == SESSION)
    rows = q.validate_session(OUTPUT/'results',item,plan,complete=False)
    meta = next(row for row in rows if row['turn'] == TURN)
    backend = meta['backend']
    assert backend['focus_response_reused'] is True
    note = q.baseline.read(directory/'focus'/str(TURN)/'authorized-repair.json')
    proof = backend['focus_selection']['selection_repair']
    assert proof['identity'] == note['identity']
    raw_path = directory/'focus'/str(TURN)/'response.json'
    assert sha(raw_path) == note['raw_response_sha256'] == snapshot['preserved_files'][str(raw_path.relative_to(OUTPUT))]
    assert str((directory/f'turn_{TURN}.png').relative_to(OUTPUT)) not in snapshot['preserved_files']
    evidence = backend['intervention']
    assert evidence['config']['alpha'] == 2 and evidence['branch'] == 'positive'
    assert evidence['status'] == 'passed' and evidence['selected_positions'] == 1080
    assert evidence['unselected_output_exact']
    process_rows = [r.strip().split(None,2) for r in subprocess.check_output(['ps','-eo','pid=,ppid=,args='],text=True).splitlines()]
    workers = [r for r in process_rows if len(r) == 3 and int(r[1]) == state['pid']
        and str(RUNTIME/'scripts/run_quality_focus.sh') in r[2] and '--resume' in r[2]]
    assert len(workers) == 1, 'Resident coordinator must own the only resumed worker'
    children = [r for r in process_rows if len(r) == 3 and int(r[1]) == int(workers[0][0])]
    assert children
    receipt = dict(status='passed',time=time.time(),batch=2,alpha=2,session=SESSION,turn=TURN,
        preserved_files=len(snapshot['preserved_files']),preserved_formal_pngs=410,preserved_first_responses=420,
        all_original_sha_unchanged=True,original_response_reused=True,
        raw_response_sha256=sha(raw_path),repair_identity=note['identity'],
        current_png_sha256=sha(directory/f'turn_{TURN}.png'),metadata_sha256=sha(directory/f'turn_{TURN}.json'),
        current_png_pixel_hash=meta['output_hash'],actual_input_hashes=meta['input_hashes'],
        selected_positions=1080,unselected_output_exact=True,full_history_and_mapping_checked=True,
        coordinator_pid=state['pid'],worker=workers[0],worker_children=children,
        generated_pngs=len(list((OUTPUT/'results').rglob('turn_[1-9]*.png'))),
        no_manual_worker_started=True,scoring_started=False,selector_release_requested=False,
        preservation_identity=snapshot['identity'],source_sha256=sha(__file__))
    q.write_json(JOB/'batch-2-startup-acceptance.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('status','batch','session','turn','generated_pngs','original_response_reused','preserved_formal_pngs','preserved_first_responses')}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Accept the first real batch3 output, retaining both previous file snapshots."""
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
SESSION,TURN = 'lme/lme-0009',10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    directory = OUTPUT/'results'/SESSION
    if not (directory/f'turn_{TURN}.json').exists():
        print(json.dumps(dict(state='waiting_for_first_batch3_png',session=SESSION,turn=TURN)))
        return
    sys.path[:0] = [str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus as q
    snapshots = [q.baseline.read(JOB/f'batch-{b}-preservation.json') for b in (1,2)]
    for snapshot in snapshots:
        assert snapshot['identity'] == q.digest({k:v for k,v in snapshot.items() if k != 'identity'})
        assert all(sha(OUTPUT/p) == expected for p,expected in snapshot['preserved_files'].items())
    first,second = snapshots
    assert first['generated_pngs'] == 410 and first['first_responses'] == 420
    assert second['generated_pngs'] == 433 and second['first_responses'] == 435
    publication = q.baseline.read(JOB/'batch-2-repair-publication.json')
    assert publication['status'] == 'published' and len(publication['repairs']) == 2
    assert publication['preservation_identity'] == second['identity']
    state = q.baseline.read(JOB/'state.json')
    assert state['state'] == 'running' and state['batch'] == 3 and state['alpha'] == 2
    plan,items = q.checked_plan(OUTPUT)
    item = next(item for item in items if item['session_id'] == SESSION)
    rows = q.validate_session(OUTPUT/'results',item,plan,complete=False)
    meta = next(row for row in rows if row['turn'] == TURN)
    backend = meta['backend']
    assert backend['focus_response_reused'] is True
    focus = directory/'focus'/str(TURN)
    note = q.baseline.read(focus/'authorized-repair.json')
    assert any(row['session'] == SESSION and row['turn'] == TURN and row['identity'] == note['identity']
        for row in publication['repairs'])
    assert note['repair_kind'] == 'manual_visual_box_coarsening'
    assert note['coarsening']['added_area'] == 186875 and note['coarsening']['added_area_percent'] == 18.6875
    assert backend['focus_selection']['selection_repair']['identity'] == note['identity']
    assert sha(focus/'response.json') == note['raw_response_sha256'] == second['preserved_files'][str((focus/'response.json').relative_to(OUTPUT))]
    assert str((directory/f'turn_{TURN}.png').relative_to(OUTPUT)) not in second['preserved_files']
    evidence = backend['intervention']
    assert evidence['config']['alpha'] == 2 and evidence['branch'] == 'positive'
    assert evidence['status'] == 'passed' and evidence['selected_positions'] == 1080 and evidence['unselected_output_exact']
    process_rows = [r.strip().split(None,2) for r in subprocess.check_output(['ps','-eo','pid=,ppid=,args='],text=True).splitlines()]
    workers = [r for r in process_rows if len(r) == 3 and int(r[1]) == state['pid']
        and str(RUNTIME/'scripts/run_quality_focus.sh') in r[2] and '--resume' in r[2]]
    assert len(workers) == 1
    children = [r for r in process_rows if len(r) == 3 and int(r[1]) == int(workers[0][0])]
    assert children
    receipt = dict(status='passed',time=time.time(),batch=3,alpha=2,session=SESSION,turn=TURN,
        preserved_batches=[dict(batch=s['batch'],identity=s['identity'],files=len(s['preserved_files']),
            generated_pngs=s['generated_pngs'],first_responses=s['first_responses']) for s in snapshots],
        all_original_sha_unchanged=True,original_response_reused=True,
        raw_response_sha256=sha(focus/'response.json'),repair_identity=note['identity'],repair_kind=note['repair_kind'],
        published_repair_identity_matched=True,
        current_png_sha256=sha(directory/f'turn_{TURN}.png'),metadata_sha256=sha(directory/f'turn_{TURN}.json'),
        current_png_pixel_hash=meta['output_hash'],actual_input_hashes=meta['input_hashes'],
        selected_positions=1080,unselected_output_exact=True,full_history_and_mapping_checked=True,
        source_coarsening=note['coarsening'],coordinator_pid=state['pid'],worker=workers[0],worker_children=children,
        generated_pngs=len(list((OUTPUT/'results').rglob('turn_[1-9]*.png'))),
        no_manual_worker_started=True,scoring_started=False,selector_release_requested=False,source_sha256=sha(__file__))
    q.write_json(JOB/'batch-3-startup-acceptance.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('status','batch','session','turn','generated_pngs','original_response_reused','all_original_sha_unchanged')}))


if __name__ == '__main__':
    main()

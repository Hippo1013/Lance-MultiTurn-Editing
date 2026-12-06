#!/usr/bin/env python3
"""Batch2-only publisher extension for explicitly reviewed box coarsening.

The immutable batch1 publisher is reused without editing it. Only an explicit
publish command can write sidecars, after its normal batch-end checks.
"""
import copy
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import quality_focus_alpha2_batch_repair as base

ENTRY = Path(__file__).resolve()
BASE_SOURCE = Path(base.__file__).resolve()
BASE_SHA = 'e8290ff834fd6e0d6174a26ce16436b6dacf1ddae19425a574c3cd51fa94bdbf'
PACK1_SHA = '2ab7a00eccdaa76e0656c4beceb6e5105be6e925568b1c69d2eed7a2a01663fe'
PACK1_ID = '89476efb7fd7722a15ee444205410cd94cd22b57d9ff68ff0a6b9bb6aab03a08'
OLD_BOOTSTRAP, OLD_STATE, OLD_PACK, OLD_NOTE = base.bootstrap, base.batch_state, base.load_pack, base.make_note


def union_area(boxes):
    xs = sorted({x for box in boxes for x in (box[0],box[2])})
    area = 0
    for left,right in zip(xs,xs[1:]):
        intervals = sorted((box[1],box[3]) for box in boxes if box[0] < right and box[2] > left)
        total,stop = 0,None
        for low,high in intervals:
            if stop is None or low > stop:
                total += high-low
                stop = high
            elif high > stop:
                total += high-stop
                stop = high
        area += (right-left)*total
    return area


def geometry(original,parsed):
    assert len(original['images']) == len(parsed['images']) == 1
    old,new = original['images'][0],parsed['images'][0]
    assert old['image_id'] == new['image_id'] == 'I9'
    assert new['reason'] == old['reason'] and parsed['texts'] == original['texts']
    assert old['boxes'] == [[600,90,925,345],[55,490,320,760],[545,715,775,930]]
    merged = [min(old['boxes'][i][0] for i in (0,2)),min(old['boxes'][i][1] for i in (0,2)),
        max(old['boxes'][i][2] for i in (0,2)),max(old['boxes'][i][3] for i in (0,2))]
    assert merged == [545,90,925,930]
    assert new['boxes'] == [old['boxes'][1],merged]
    assert all(any(c[0] <= box[0] and c[1] <= box[1] and c[2] >= box[2] and c[3] >= box[3]
        for c in new['boxes']) for box in old['boxes'])
    old_area,new_area = union_area(old['boxes']),union_area(new['boxes'])
    assert old_area == 203875 and new_area == 390750 and new_area-old_area == 186875
    return dict(original_union_area=old_area,new_union_area=new_area,added_area=186875,
        full_image_normalized_area=1000000,added_area_fraction=0.186875,added_area_percent=18.6875,
        merged_right_rectangle_area=319200,original_right_rectangle_areas=[82875,49450],
        all_original_rectangles_contained=True,exact_original_union_preserved=False,
        units='Area in normalized 0..1000 source-image coordinates; not measured attention or discrete PNG pixel counts',
        source='Explicit primary-agent manual visual box coarsening; added gap includes turtle/background')


def bootstrap(job):
    assert base.sha(BASE_SOURCE) == BASE_SHA, 'Batch1 publisher must remain immutable'
    result = OLD_BOOTSTRAP(job)
    q = result[0]
    assert base.read(base.JOB/'state.json')['batch'] == 2
    pack1_path = base.JOB/'batch-1-reviewed-repairs.json'
    pack1 = base.read(pack1_path)
    assert base.sha(pack1_path) == PACK1_SHA and pack1['identity'] == PACK1_ID
    assert q.digest({k:v for k,v in pack1.items() if k != 'identity'}) == PACK1_ID
    snapshot1 = base.read(base.JOB/'batch-1-preservation.json')
    assert snapshot1['generated_pngs'] == 410 and snapshot1['first_responses'] == 420
    base.verify_preservation(q,snapshot1)
    release = base.read(base.JOB/'batch-1-repair-release.json')
    assert release['identity'] == q.digest(release['notes']) and len(release['notes']) == 10
    for row in release['notes']:
        sidecar = base.OUTPUT/'results'/row['session']/'focus'/str(row['turn'])/'authorized-repair.json'
        assert base.sha(sidecar) == row['repair']['sidecar_sha256']
        assert base.read(sidecar)['identity'] == row['repair']['identity']
    return result


def batch_state():
    batch = OLD_STATE()
    assert batch == 2
    return batch


def load_pack(q,path):
    pack = OLD_PACK(q,path)
    assert pack['batch'] == 2
    assert pack['batch1_binding']['pack_identity'] == PACK1_ID
    assert pack['batch1_binding']['pack_sha256'] == PACK1_SHA
    assert pack['batch1_binding']['publisher_sha256'] == BASE_SHA
    return pack


def make_note(q,policy,plan,entry,authorization):
    if entry['kind'] != 'manual_visual_box_coarsening':
        return OLD_NOTE(q,policy,plan,entry,authorization)
    spec,raw,focus = base.prepared(q,entry['prepared_path'],entry['prepared_identity'],plan)
    assert spec['schema'] == 'quality-focus-alpha2-pending-box-limit-review-v1'
    assert spec['session'] == 'lme/lme-0009' and spec['turn'] == 10
    visual_path = Path(entry['visual_specification_path']).resolve()
    assert visual_path.parent == base.JOB/'visual-specifications-batch2'
    visual = base.read(visual_path)
    assert visual['identity'] == q.digest({k:v for k,v in visual.items() if k != 'identity'}) == entry['visual_specification_identity']
    assert visual['status'] == 'prepared_not_applied' and visual['kind'] == entry['kind']
    assert visual['prepared_identity'] == spec['identity'] and visual['prepared_path'] == entry['prepared_path']
    assert visual['plan_fingerprint'] == base.PLAN_ID and visual['plan_sha256'] == base.sha(base.OUTPUT/'plan.json')
    assert visual['raw_response_sha256'] == spec['raw_response_sha256']
    assert visual['source_identity'] == plan['source']
    parsed,review = copy.deepcopy(entry['parsed']),copy.deepcopy(entry['review'])
    assert parsed == visual['parsed'] and review == visual['review']
    assert entry['operations'] == visual['operations'] == ['manual_visual_box_coarsening']
    metrics = geometry(spec['original_parsed'],parsed)
    assert metrics == visual['coarsening']
    assert review['method'] == 'browser_actual_png' and review['reviewer'] == 'primary_agent_visual_review'
    assert review['notes'].strip() and len(review['images']) == 1
    image = review['images'][0]
    history = spec['actual_history'][-1]
    assert image['image_id'] == 'I9' and image['boxes'] == parsed['images'][0]['boxes']
    assert image['file_sha256'] == history['sha256'] and image['image_hash'] == history['image_hash']
    assert image['observation'].strip()
    url = urlsplit(image['url'])
    assert url.scheme == 'http' and url.netloc == '127.0.0.1:18842' and url.path == '/lme/lme-0009/turn_9.png'
    log = Path(review['evidence']['server_log_path']).resolve()
    assert log == base.JOB/'visual-review-batch2-server.log'
    assert base.sha(log) == review['evidence']['server_log_sha256']
    assert f'GET {url.path} HTTP/1.1" 200 ' in log.read_text()
    q.resolve_focus(parsed,raw['request']['instructions'])
    note = dict(policy=policy,created_at=time.time(),authorization=authorization,
        raw_response_sha256=spec['raw_response_sha256'],request_fingerprint=raw['fingerprint'],
        image_hashes=raw['request']['image_hashes'],parsed=parsed,
        operations=entry['operations'],review=review,repair_kind=entry['kind'],
        original_first_answer_selection=spec['original_parsed'],coarsening=metrics,
        semantic_boundary='Actual latest image has three fish; original T10 says two fish and remains unchanged. Added rectangle gap includes turtle/background. This does not establish a semantic correction, exact segmentation, or an alpha-only effect.',
        prepared_path=entry['prepared_path'],prepared_identity=spec['identity'],
        visual_specification=dict(path=str(visual_path),identity=visual['identity'],sha256=base.sha(visual_path)),
        plan_fingerprint=base.PLAN_ID,plan_sha256=base.sha(base.OUTPUT/'plan.json'),
        batch1_binding=dict(pack_identity=PACK1_ID,pack_sha256=PACK1_SHA,publisher_sha256=BASE_SHA,
            preservation_identity=base.read(base.JOB/'batch-1-preservation.json')['identity'],
            release_sha256=base.sha(base.JOB/'batch-1-repair-release.json')))
    note['identity'] = q.digest(note)
    return dict(session=spec['session'],turn=spec['turn'],focus=str(focus),raw=raw,note=note)


def main():
    assert len(sys.argv) > 1 and sys.argv[1] in {'pack-check','capture','check','publish'}
    base.bootstrap,base.batch_state,base.load_pack,base.make_note = bootstrap,batch_state,load_pack,make_note
    # Base receipt functions resolve their global __file__; bind new receipts
    # to this extension while keeping the actual batch1 source file unchanged.
    base.__file__ = str(ENTRY)
    if sys.argv[1] == 'pack-check':
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('command',choices=['pack-check'])
        parser.add_argument('--job',type=Path,default=base.JOB)
        parser.add_argument('--specifications',type=Path,required=True)
        args = parser.parse_args()
        q,policy,read_answer,plan = bootstrap(args.job)
        pack = load_pack(q,args.specifications)
        rows = [make_note(q,policy,plan,entry,pack['authorization']) for entry in pack['repairs']]
        pending = base.pending_turns()
        assert len(rows) == len(pending) and len({row['session'] for row in rows}) == len(rows)
        assert {row['session']:row['turn'] for row in rows} == pending
        proofs = base.stage_all(q,read_answer,rows)
        receipt = dict(status='passed',command='pack-check',batch=2,time=time.time(),repairs=proofs,
            specifications_sha256=base.sha(args.specifications),published=False,no_model_calls=True,
            source_sha256=base.sha(ENTRY),batch1_publisher_sha256=BASE_SHA,
            batch1_originals_and_published_sidecars_unchanged=True,batch_capture_not_performed=True)
        q.write_json(base.JOB/'batch-2-pack-staging-validation.json',receipt)
        print(json.dumps(dict(status='passed',checked=len(rows),published=False,
            receipt=str(base.JOB/'batch-2-pack-staging-validation.json'))))
        return
    base.main()


if __name__ == '__main__':
    main()

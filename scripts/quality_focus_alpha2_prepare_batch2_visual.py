#!/usr/bin/env python3
"""Prepare the explicit primary-agent T10 visual coarsening; never publish."""
import copy
from pathlib import Path
import time

import quality_focus_alpha2_batch2_repair as control


def main():
    b = control.base
    q,_,_,plan = control.bootstrap(b.JOB)
    prepared_path = b.JOB/'pending-review/lme__lme-0009__turn_10.json'
    source = b.read(prepared_path)
    spec,raw,_ = b.prepared(q,prepared_path,source['identity'],plan)
    assert spec['identity'] == 'f24eb24f574b0af7d4894dc4452c76151f465ad8fb4e208bf86809a65b1510a7'
    parsed = copy.deepcopy(spec['original_parsed'])
    parsed['images'][0]['boxes'] = [[55,490,320,760],[545,90,925,930]]
    metrics = control.geometry(spec['original_parsed'],parsed)
    q.resolve_focus(parsed,raw['request']['instructions'])
    history = spec['actual_history'][-1]
    log = b.JOB/'visual-review-batch2-server.log'
    assert 'GET /lme/lme-0009/turn_9.png HTTP/1.1" 200 ' in log.read_text()
    review = dict(method='browser_actual_png',reviewer='primary_agent_visual_review',
        notes='The primary agent explicitly inspected actual I9 and approved this two-rectangle coarsening as manual visual intervention, not a format repair or an exact union. The original three boxes, reason, text and mismatched instruction remain in the audit record.',
        images=[dict(image_id='I9',url='http://127.0.0.1:18842/lme/lme-0009/turn_9.png',
            file_sha256=history['sha256'],image_hash=history['image_hash'],boxes=parsed['images'][0]['boxes'],
            observation='Black background with a central turtle, a large upper-right fish, a lower-left fish, and a small bottom fish: three fish are visible. The enlarged right rectangle includes some turtle/background between the original upper and bottom fish boxes.')],
        evidence=dict(server_log_path=str(log),server_log_sha256=b.sha(log),
            review_reference='Primary agent /root CUA actual PNG review and explicit manual two-box specification on 2026-11-01',
            screenshot_boundary='Screenshots are only in the parent chat CUA tool result; no local image or standalone screenshot files were saved',
            services='Primary agent confirmed closing remote server357531 and local forward76036',
            preparation_source_path=str(Path(__file__).resolve()),preparation_source_sha256=b.sha(__file__)))
    operations = ['manual_visual_box_coarsening']
    visual = dict(schema='quality-focus-alpha2-prepared-box-coarsening-visual-v1',
        status='prepared_not_applied',time=time.time(),batch=2,session=spec['session'],turn=spec['turn'],
        kind='manual_visual_box_coarsening',prepared_path=str(prepared_path),prepared_identity=spec['identity'],
        raw_response_sha256=spec['raw_response_sha256'],request_sha256=spec['request_sha256'],
        request_fingerprint=spec['request_fingerprint'],image_hashes=spec['image_hashes'],
        plan_fingerprint=spec['plan_fingerprint'],plan_sha256=spec['plan_sha256'],source_identity=spec['source_identity'],
        original_first_answer_selection=spec['original_parsed'],parsed=parsed,operations=operations,
        review=review,coarsening=metrics,no_sidecar_published=True,preparation_source_sha256=b.sha(__file__))
    visual['identity'] = q.digest(visual)
    visual_path = b.JOB/'visual-specifications-batch2/lme__lme-0009__turn_10.json'
    assert not visual_path.exists()
    q.write_json(visual_path,visual)
    pack = dict(schema='quality-focus-alpha2-reviewed-repairs-v1',status='prepared_not_applied',batch=2,time=time.time(),
        authorization='The primary agent explicitly inspected actual I9 and approved preparation of the stated manual box coarsening, with unchanged original reason/text/instruction and full three-box audit. Publication requires a separate explicit command after batch2 independent sessions finish.',
        batch1_binding=dict(pack_identity=control.PACK1_ID,pack_sha256=control.PACK1_SHA,publisher_sha256=control.BASE_SHA),
        repairs=[dict(prepared_path=str(prepared_path),prepared_identity=spec['identity'],
            kind='manual_visual_box_coarsening',parsed=parsed,operations=operations,review=review,
            visual_specification_path=str(visual_path),visual_specification_identity=visual['identity'])],
        preparation_source_sha256=b.sha(__file__))
    pack['identity'] = q.digest(pack)
    pack_path = b.JOB/'batch-2-reviewed-repairs.json'
    assert not pack_path.exists()
    q.write_json(pack_path,pack)
    import json
    print(json.dumps(dict(status='prepared_not_applied',visual_path=str(visual_path),visual_identity=visual['identity'],
        pack_path=str(pack_path),pack_identity=pack['identity'],added_area=metrics['added_area'],added_percent=18.6875)))


if __name__ == '__main__':
    main()

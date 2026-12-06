#!/usr/bin/env python3
"""Prepare the primary agent's explicit MSE visual content recovery, unpublished."""
import copy
import json
from pathlib import Path
import time

import quality_focus_alpha2_batch2_repair_v2 as control


def main():
    b = control.base
    q,_,_,plan = control.bootstrap(b.JOB)
    prepared_path = b.JOB/'pending-review/mse__mse-097__turn_3.json'
    source = b.read(prepared_path)
    spec,raw,_ = b.prepared(q,prepared_path,source['identity'],plan)
    assert spec['identity'] == 'be2b306f7f7b69062220af9f7e2b64642ba71426ca5690a005ea37815ada163c'
    parsed = copy.deepcopy(spec['complete_provisional_candidate'])
    parsed['images'][0] = dict(image_id='I2',boxes=[[0,0,1000,1000]],reason=control.LATEST_REASON)
    assert parsed['images'][1]['boxes'] == [[15,80,630,495]]
    q.resolve_focus(parsed,raw['request']['instructions'])
    log = b.JOB/'visual-review-mse3-server.log'
    images = []
    observations = {
        'I2':'主agent实际看到中央大白杯、杯碟、蒸汽与蓝白条纹布，完全看不到蛋挞；整幅最新图仅作为真实上下文，不能当作蛋挞定位。',
        'I1':'主agent实际看到左上明确蛋挞；保存临时候选I1[15,80,630,495]吻合，该框及原reason来自非final的reasoning提案。'}
    for selected in parsed['images']:
        name = selected['image_id']
        t = int(name[1:])
        history = spec['actual_history'][t]
        assert f'GET /mse/mse-097/turn_{t}.png HTTP/1.1" 200 ' in log.read_text()
        images.append(dict(image_id=name,url=f'http://127.0.0.1:18842/mse/mse-097/turn_{t}.png',
            file_sha256=history['sha256'],image_hash=history['image_hash'],boxes=selected['boxes'],observation=observations[name]))
    review = dict(method='browser_actual_png',reviewer='primary_agent_visual_review',
        target_absent_in_actual_latest=True,latest_full_image_context_only=True,not_a_unique_reasoning_final=True,
        notes='主agent实际CUA观察并明确指定人工内容恢复：I1保留非final临时候选参考框与reason，I2整图仅作真实最新上下文。未采用互相冲突的I2放置候选，未虚构蛋挞位置，未改PNG或指令，未宣称恢复唯一答案或自动正确性。',
        images=images,evidence=dict(server_log_path=str(log),server_log_sha256=b.sha(log),
            review_reference='Primary agent /root actual CUA review of I2 and I1 at the precise localhost PNG URLs and explicit manual_visual_content_recovery instruction on 2026-11-01',
            screenshot_boundary='Screenshots are only in the parent chat CUA tool result; no local image or standalone screenshot files were saved',
            preparation_source_path=str(Path(__file__).resolve()),preparation_source_sha256=b.sha(__file__)))
    operations = ['manual_visual_content_recovery']
    visual = dict(schema='quality-focus-alpha2-prepared-manual-content-visual-v1',
        status='prepared_not_applied',time=time.time(),batch=2,session=spec['session'],turn=spec['turn'],
        kind='manual_visual_content_recovery',prepared_path=str(prepared_path),prepared_identity=spec['identity'],
        raw_response_sha256=spec['raw_response_sha256'],request_sha256=spec['request_sha256'],
        request_fingerprint=spec['request_fingerprint'],image_hashes=spec['image_hashes'],
        plan_fingerprint=spec['plan_fingerprint'],plan_sha256=spec['plan_sha256'],source_identity=spec['source_identity'],
        original_saved_reasoning_provisional_selection=spec['complete_provisional_candidate'],
        original_unresolved_reasoning_proposals=spec['recoverable_source_proposals'],
        parsed=parsed,operations=operations,review=review,no_sidecar_published=True,preparation_source_sha256=b.sha(__file__))
    visual['identity'] = q.digest(visual)
    visual_path = b.JOB/'visual-specifications-batch2/mse__mse-097__turn_3.json'
    assert not visual_path.exists()
    q.write_json(visual_path,visual)
    prior_pack = b.read(b.JOB/'batch-2-reviewed-repairs.json')
    pack = dict(schema='quality-focus-alpha2-reviewed-repairs-v1',status='prepared_not_applied',batch=2,time=time.time(),
        authorization='Primary agent explicitly reviewed the actual LME I9 and MSE I2/I1 PNGs and specified the stated manual box coarsening and manual visual content recovery. Publish is not authorized by preparation: check must pass after batch2 exits, then await a separate primary-agent publish instruction.',
        batch1_binding=prior_pack['batch1_binding'],
        prior_batch2_binding=dict(pack_identity=control.PRIOR_PACK_ID,pack_sha256=control.PRIOR_PACK_SHA,publisher_sha256=control.PRIOR_SHA),
        repairs=copy.deepcopy(prior_pack['repairs'])+[dict(prepared_path=str(prepared_path),prepared_identity=spec['identity'],
            kind='manual_visual_content_recovery',parsed=parsed,operations=operations,review=review,
            visual_specification_path=str(visual_path),visual_specification_identity=visual['identity'])],
        preparation_source_sha256=b.sha(__file__))
    pack['identity'] = q.digest(pack)
    pack_path = b.JOB/'batch-2-reviewed-repairs-v2.json'
    assert not pack_path.exists()
    q.write_json(pack_path,pack)
    print(json.dumps(dict(status='prepared_not_applied',visual_path=str(visual_path),visual_identity=visual['identity'],
        pack_path=str(pack_path),pack_identity=pack['identity'],repairs=len(pack['repairs']))))


if __name__ == '__main__':
    main()

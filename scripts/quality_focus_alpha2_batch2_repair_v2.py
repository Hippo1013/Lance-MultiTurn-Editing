#!/usr/bin/env python3
"""Batch2 v2 controller for reviewed coarsening and manual content recovery."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import quality_focus_alpha2_batch2_repair as prior

base = prior.base
ENTRY = Path(__file__).resolve()
PRIOR_SOURCE = Path(prior.__file__).resolve()
PRIOR_SHA = '00069e10ab9ff8c675107dd9aed00b106817a19f36951d147d33a277b26eb060'
PRIOR_PACK_SHA = 'e34ae75d5e28e0437dce0ee6c492b1133ed75152cd3eccf960357d6f983e558f'
PRIOR_PACK_ID = 'b2b079a9762e5019228cd88211f2193f543845af6daace39f4b09bf5f63fb10a'
LATEST_REASON = '实际I2仅茶杯，无可见蛋挞，选择整幅最新输入作为上下文；非蛋挞定位/非VLM原final'


def bootstrap(job):
    assert base.sha(PRIOR_SOURCE) == PRIOR_SHA
    result = prior.bootstrap(job)
    q = result[0]
    path = base.JOB/'batch-2-reviewed-repairs.json'
    pack = base.read(path)
    assert base.sha(path) == PRIOR_PACK_SHA and pack['identity'] == PRIOR_PACK_ID
    assert q.digest({k:v for k,v in pack.items() if k != 'identity'}) == PRIOR_PACK_ID
    assert len(pack['repairs']) == 1
    return result


def load_pack(q,path):
    pack = prior.load_pack(q,path)
    binding = pack['prior_batch2_binding']
    assert binding['pack_identity'] == PRIOR_PACK_ID
    assert binding['pack_sha256'] == PRIOR_PACK_SHA and binding['publisher_sha256'] == PRIOR_SHA
    assert pack['repairs'][0] == base.read(base.JOB/'batch-2-reviewed-repairs.json')['repairs'][0]
    return pack


def make_note(q,policy,plan,entry,authorization):
    if entry['kind'] != 'manual_visual_content_recovery':
        return prior.make_note(q,policy,plan,entry,authorization)
    spec,raw,focus = base.prepared(q,entry['prepared_path'],entry['prepared_identity'],plan)
    assert spec['schema'] == 'quality-focus-alpha2-pending-ambiguous-reasoning-review-v1'
    assert spec['session'] == 'mse/mse-097' and spec['turn'] == 3
    assert not spec['unique_last_complete_selection_supported']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'length' and not choice['message'].get('content')
    reasoning = choice['message'].get('reasoning') or choice['message'].get('reasoning_content') or ''
    import hashlib
    assert hashlib.sha256(reasoning.encode()).hexdigest() == spec['reasoning_sha256']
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
    assert visual['parsed'] == parsed and visual['review'] == review
    assert entry['operations'] == visual['operations'] == ['manual_visual_content_recovery']
    provisional = spec['complete_provisional_candidate']
    assert parsed['texts'] == provisional['texts']
    assert len(parsed['images']) == 2 and [row['image_id'] for row in parsed['images']] == ['I2','I1']
    assert parsed['images'][0] == dict(image_id='I2',boxes=[[0,0,1000,1000]],reason=LATEST_REASON)
    assert parsed['images'][1] == provisional['images'][1]
    assert parsed['images'][1]['boxes'] == [[15,80,630,495]]
    assert review['method'] == 'browser_actual_png' and review['reviewer'] == 'primary_agent_visual_review'
    assert review['target_absent_in_actual_latest'] is True and review['latest_full_image_context_only'] is True
    assert review['not_a_unique_reasoning_final'] is True and review['notes'].strip()
    assert len(review['images']) == 2
    log = Path(review['evidence']['server_log_path']).resolve()
    assert log == base.JOB/'visual-review-mse3-server.log'
    assert base.sha(log) == review['evidence']['server_log_sha256']
    seen = set()
    for image in review['images']:
        name = image['image_id']
        assert name in {'I1','I2'} and name not in seen
        seen.add(name)
        history = spec['actual_history'][int(name[1:])]
        assert image['file_sha256'] == history['sha256'] and image['image_hash'] == history['image_hash']
        expected = next(row for row in parsed['images'] if row['image_id'] == name)
        assert image['boxes'] == expected['boxes'] and image['observation'].strip()
        url = urlsplit(image['url'])
        assert url.scheme == 'http' and url.netloc == '127.0.0.1:18842'
        assert url.path == f'/mse/mse-097/turn_{int(name[1:])}.png'
        assert f'GET {url.path} HTTP/1.1" 200 ' in log.read_text()
    assert seen == {'I1','I2'}
    q.resolve_focus(parsed,raw['request']['instructions'])
    note = dict(policy=policy,created_at=time.time(),authorization=authorization,
        raw_response_sha256=spec['raw_response_sha256'],request_fingerprint=raw['fingerprint'],
        image_hashes=raw['request']['image_hashes'],parsed=parsed,operations=entry['operations'],
        review=review,repair_kind=entry['kind'],
        original_saved_reasoning_provisional_selection=provisional,
        original_unresolved_reasoning_proposals=spec['recoverable_source_proposals'],
        unresolved_discussion_evidence=spec['subsequent_unresolved_discussion'],
        semantic_boundary='Final content is empty and the reasoning has conflicting latest-image candidates. I2 has no visible tart according to actual primary-agent visual review; full I2 is context only. This is explicit manual visual content recovery, not a unique recovered final, tart localization, automatic correctness, or an alpha-only effect. Original PNGs and instructions remain unchanged.',
        prepared_path=entry['prepared_path'],prepared_identity=spec['identity'],
        visual_specification=dict(path=str(visual_path),identity=visual['identity'],sha256=base.sha(visual_path)),
        plan_fingerprint=base.PLAN_ID,plan_sha256=base.sha(base.OUTPUT/'plan.json'),
        batch1_binding=dict(pack_identity=prior.PACK1_ID,pack_sha256=prior.PACK1_SHA,publisher_sha256=prior.BASE_SHA,
            preservation_identity=base.read(base.JOB/'batch-1-preservation.json')['identity'],
            release_sha256=base.sha(base.JOB/'batch-1-repair-release.json')),
        prior_batch2_binding=dict(pack_identity=PRIOR_PACK_ID,pack_sha256=PRIOR_PACK_SHA,publisher_sha256=PRIOR_SHA))
    note['identity'] = q.digest(note)
    return dict(session=spec['session'],turn=spec['turn'],focus=str(focus),raw=raw,note=note)


def main():
    assert len(sys.argv) > 1 and sys.argv[1] in {'pack-check','capture','check','publish'}
    base.bootstrap,base.batch_state,base.load_pack,base.make_note = bootstrap,prior.batch_state,load_pack,make_note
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
            source_sha256=base.sha(ENTRY),batch1_publisher_sha256=prior.BASE_SHA,
            prior_batch2_publisher_sha256=PRIOR_SHA,batch1_originals_and_published_sidecars_unchanged=True,
            batch_capture_not_performed=True)
        path = base.JOB/'batch-2-v2-pack-staging-validation.json'
        q.write_json(path,receipt)
        print(json.dumps(dict(status='passed',checked=len(rows),published=False,receipt=str(path))))
        return
    base.main()


if __name__ == '__main__':
    main()

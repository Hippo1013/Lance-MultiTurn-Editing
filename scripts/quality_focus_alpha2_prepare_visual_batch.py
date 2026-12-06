#!/usr/bin/env python3
"""Record the primary agent's actual Browser review without publishing sidecars."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
JOB = BASE/'outputs/quality_focus_alpha2_a800_20261031_v1'
RUNTIME = BASE/'runtime/quality_focus_alpha2_a800_20261031_v1'
CASES = [
    ('lme-0009',8,'I6','I7','I7仍为中央乌龟，背景黑化；原框覆盖龟与周边。'),
    ('lme-0019',9,'I7','I8','I8为橙背景像素蛋糕和黑边托盘；原框仍覆盖托盘/下部，不能证明其为silver。'),
    ('lme-0031',8,'I6','I7','I7顶部紫色天空/树冠、下部凳子；复制的原范围仍粗，不能当作精确分割。'),
    ('lme-0038',8,'I6','I7','I7黑背景，上方大红相机、右下小相机；原框仍覆盖大相机镜头区域，final坐标660保持。'),
    ('lme-0089',6,'I4','I5','I5蓝色地球海洋、右侧仍3本书；原框覆盖书堆，不能把3本说成4/5，原fifth book语义局限保留。'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    sys.path[:0] = [str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus as q
    output = BASE/'outputs/quality_focus_alpha2_a800_results_20261031_v1'
    plan,_ = q.checked_plan(output)
    log = JOB/'visual-review-server.log'
    log_text = log.read_text()
    evidence = dict(server_log_path=str(log),server_log_sha256=sha(log),
        review_reference='Primary agent /root explicitly reported actual CUA Browser inspection of these 11 PNGs on 2026-11-01',
        screenshot_boundary='Screenshots exist only in the parent chat CUA tool results; no standalone screenshot/image files were saved locally',
        services='Primary agent reported closing server PID349474 and local forwarding PID51000 after review',
        preparation_source_path=str(Path(__file__).resolve()),preparation_source_sha256=sha(__file__))
    entries = []

    def record(sid,turn,kind,prepared_path,spec,parsed,operations,observations):
        assert spec['identity'] == q.digest({k:v for k,v in spec.items() if k != 'identity'})
        assert spec['plan_fingerprint'] == plan['fingerprint']
        images = []
        for name,observation in observations:
            t = int(name[1:])
            history = spec['actual_history'][t]
            url = f'http://127.0.0.1:18842/{sid}/turn_{t}.png'
            assert f'GET /{sid}/turn_{t}.png HTTP/1.1" 200 ' in log_text
            selected = next(row for row in parsed['images'] if row['image_id'] == name)
            images.append(dict(image_id=name,url=url,file_sha256=history['sha256'],
                image_hash=history['image_hash'],boxes=selected['boxes'],observation=observation))
        review = dict(method='browser_actual_png',reviewer='primary_agent_visual_review',
            notes='Primary-agent observations are human/assistant visual provenance, not a VLM first-answer selection or measured attention.',
            images=images,evidence=evidence)
        q.resolve_focus(parsed,q.baseline.read(spec['raw_response_path'])['request']['instructions'])
        visual = dict(schema='quality-focus-alpha2-prepared-visual-specification-v1',
            status='prepared_not_applied',time=time.time(),session=sid,turn=turn,kind=kind,
            prepared_path=str(prepared_path),prepared_identity=spec['identity'],
            raw_response_sha256=spec['raw_response_sha256'],request_sha256=spec['request_sha256'],
            request_fingerprint=spec['request_fingerprint'],image_hashes=spec['image_hashes'],
            plan_fingerprint=spec['plan_fingerprint'],plan_sha256=spec['plan_sha256'],
            source_identity=spec['source_identity'],parsed=parsed,operations=operations,
            review=review,no_sidecar_published=True,preparation_source_sha256=sha(__file__))
        visual['identity'] = q.digest(visual)
        destination = JOB/'visual-specifications'/(sid.replace('/','__')+f'__turn_{turn}.json')
        assert not destination.exists()
        q.write_json(destination,visual)
        entries.append(dict(prepared_path=str(prepared_path),prepared_identity=spec['identity'],
            kind=kind,parsed=parsed,operations=operations,review=review,
            visual_specification_path=str(destination),visual_specification_identity=visual['identity']))

    for name,turn,old,latest,observation in CASES:
        sid = 'lme/'+name
        prepared_path = JOB/'pending-review'/(sid.replace('/','__')+f'__turn_{turn}.json')
        spec = q.baseline.read(prepared_path)
        parsed = copy.deepcopy(spec['preserve_existing_selections'])
        original = next(row for row in parsed['images'] if row['image_id'] == old)
        parsed['images'].append(dict(image_id=latest,boxes=copy.deepcopy(original['boxes']),
            reason='primary_agent_visual_review：'+observation+'复制原首答'+old+'框以补充实际最新图；此条目为人工视觉补充。'))
        record(sid,turn,'manual_visual',prepared_path,spec,parsed,
            ['human_visual_add_latest_image_region'],[(old,'主agent实际查看本原选历史图与最新图；本图原框、reason和所有文字选择保持。'),(latest,observation)])

    sid,turn = 'lme/lme-0063',9
    prepared_path = JOB/'pending-review/lme__lme-0063__turn_9.json'
    spec = q.baseline.read(prepared_path)
    parsed = copy.deepcopy(spec['saved_reasoning_candidate'])
    record(sid,turn,'saved_reasoning_content_restoration',prepared_path,spec,parsed,
        ['restore_explicit_saved_reasoning_proposal'],
        [('I8','主agent实际看到男孩站码头，鱼竿从左上向手套斜下，水面与日落；保存reasoning最后候选框覆盖现有杆/手区域。候选文字和reason均抄自最后明确reasoning方案，不称VLM final。')])
    for path in sorted((JOB/'repair-specifications').glob('*.json')):
        spec = q.baseline.read(path)
        assert spec['identity'] == q.digest({k:v for k,v in spec.items() if k != 'identity'})
        entries.append(dict(prepared_path=str(path),prepared_identity=spec['identity'],kind='format'))
    assert len(entries) == 10
    pack = dict(schema='quality-focus-alpha2-reviewed-repairs-v1',time=time.time(),
        authorization='User authorized the full alpha2 ablation workflow; on 2026-11-01 the primary agent explicitly reviewed the 11 actual PNGs and instructed preparation of these exact visual additions and saved-reasoning restoration. Publication remains a separate explicit command after the batch exits.',
        repairs=entries,preparation_source_sha256=sha(__file__),status='prepared_not_applied')
    pack['identity'] = q.digest(pack)
    path = JOB/'batch-1-reviewed-repairs.json'
    assert not path.exists()
    q.write_json(path,pack)
    print(json.dumps(dict(status='prepared_not_applied',path=str(path),identity=pack['identity'],
        visual_specs=6,total_repairs=len(entries))))


if __name__ == '__main__':
    main()

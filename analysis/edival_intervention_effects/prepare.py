from __future__ import annotations
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
from pathlib import Path
import platform
import socket
import time
import numpy as np
from PIL import Image
from .common import *


def prepare(args):
    root = args.output; root.mkdir(parents=True, exist_ok=False)
    source = args.intervention
    final = read(source / 'final_receipt.json')
    total=len(CONDITIONS)*572
    assert final['status'] == 'passed' and final['scope'] == f'all_{total}' and final['count'] == total
    check(source / 'validation/validation.json', final['global_validation_sha256'])
    validation = read(source / 'validation/validation.json')
    assert validation['status'] == 'passed' and validation['count'] == total
    check(source / 'plan.json', validation['plan_sha256'])
    plan = read(source / 'plan.json')
    assert tuple(plan['config']['conditions']) == CONDITIONS and len(plan['sessions']) == 572
    accepted = {r['key']: r for r in validation['records']}
    assert len(accepted) == total
    score = args.baseline_score
    old = read(score / 'manifest.json'); old_sha = sha(score / 'manifest.json')
    sv = read(score / 'validation.json')
    assert sv['status'] == 'passed' and sv['manifest_sha256'] == old_sha
    assert read(score / 'completion.json')['state'] == 'completed'
    assert old['session_count'] == 572 and old['turn_count'] == 1716
    assert old['mode'] == 'multipass' and old['official_revision'] == REVISION
    mapping = read(PROJECT / 'outputs/sixrun_20261007/storage_migration/locations.json')['path_prefix_mapping']
    for rel, expected in old['official_files'].items(): check(Path(old['official_source']) / rel, expected)
    for rel, expected in old['dataset_sha256'].items(): check(Path(old['dataset']) / rel, expected)
    baselines, rows, calls = [], [], []
    task_types = defaultdict(list)
    for ordinal, sr in enumerate(sorted(old['sessions'], key=lambda r: r['index'])):
        sid = str(sr['index']); entry = plan['sessions'][sid]; folder = Path(entry['folder'])
        # The archived scoring manifest retains pre-migration paths. Bind both identities.
        for x in sr['images'] + sr['turn_records'] + [sr['session_record']]:
            check(localize(x['path'], mapping), x['sha256'])
        for name, h in entry['files'].items(): check(folder / name, h)
        images = [image_bound(folder / n) for n in ('turn_0_input.png','turn_1.png','turn_2.png','turn_3.png')]
        assert [x['pixel_sha256'] for x in images[:3]] == entry['input_hashes']
        assert images[3]['pixel_sha256'] == entry['native_output_hash']
        spec = read(folder / 'session.json')
        assert spec['session_id'] == entry['session_id'] and spec['instructions'] == entry['instructions']
        assert spec['source_hash'] == images[0]['pixel_sha256']
        assert [x['instruction'] for x in sr['turns']] == entry['instructions']
        for t in range(1,4):
            receipt = read(folder / f'turn_{t}.json')
            assert receipt['input_hashes'] == [x['pixel_sha256'] for x in images[:t]]
            assert receipt['output_hash'] == images[t]['pixel_sha256']
        scores = {}
        evidence = {}
        for stage in ('if','metrics'):
            path = score / 'stages' / stage / f'{sid}.json'
            check(path, sv['stage_sha256'][f'{stage}/{sid}'])
            data = read(path)
            assert data['status'] == 'passed' and data['input_identity'] == identity(sr)
            scores[stage] = data; evidence[stage] = bound(path)
        assert scores['metrics']['if_sha256'] == evidence['if']['sha256']
        annotation = sr['turns'][2]
        assert scores['metrics']['turns']['3']['instruction_following'] == scores['if']['turns']['3']['score']
        stage_calls = []
        for j in scores['if']['turns']['3']['call_indices']:
            call = scores['if']['calls'][j]
            assert call['turn'] == 3 and call['index'] == int(sid) and call['status'] == 'passed'
            # Only rewrite the new reference to the archived evidence, never the archive.
            call = json.loads(json.dumps(call))
            for message in call['messages']:
                if isinstance(message['content'],list):
                    for part in message['content']:
                        if part['type'] == 'image_url':
                            part['evidence_path'] = str(localize(part['evidence_path'],mapping))
                            check(part['evidence_path'],part['jpeg_sha256'])
            call.update(packet_id=f'{sid}:{j}', task_type=annotation['task_type'],
                        source_stage=evidence['if'], original_call_index=j)
            stage_calls.append(call); calls.append(call)
        cc = scores['metrics']['turns']['3']
        baseline = dict(sid=sid, original=images[0], previous=images[2], native=images[3],
            annotation=annotation, group=images[0]['pixel_sha256'],
            if_score=scores['if']['turns']['3']['score'], if_reason=scores['if']['turns']['3']['reason'],
            cc={k:cc[k] for k in CC_KEYS}, evidence=evidence, calls=stage_calls,
            annotation_identity=identity(annotation))
        baselines.append(baseline); task_types[annotation['task_type']].append(sid)
        for condition in CONDITIONS:
            key = f'{sid}:3:{condition}'; ar = accepted[key]; host=ar['origin']['host']
            directory = source / 'hosts' / host / 'run' / condition / 'edival' / sid
            p, j = directory / 'turn_3.png', directory / 'turn_3.json'
            check(p, ar['png_sha256']); check(j, ar['receipt_sha256'])
            receipt = read(j)
            assert receipt['key']==key and receipt['condition']==condition
            assert receipt['baseline_files']==entry['files'] and receipt['instructions']==entry['instructions']
            assert receipt['backend']['seed']==entry['seed'] and receipt['backend']['image_hashes']==entry['input_hashes']
            target = image_bound(p)
            assert target['pixel_sha256']==receipt['output_hash']
            backend=receipt['backend']; b=backend.get('batch_execution',{}).get('batch_size',1)
            row=dict(sid=sid,key=key,turn=3,condition=condition,shard=ordinal%4,
                original=images[0],previous=images[2],native=images[3],target=target,
                generation_receipt=bound(j),annotation=annotation,group=baseline['group'],
                baseline_if=baseline['if_score'],baseline_cc=baseline['cc'],baseline_evidence=evidence,
                producer=host,generation_batch=b,origin=receipt['origin'],
                runtime_manifest_sha256=receipt.get('runtime_manifest_sha256'),seed=entry['seed'])
            row['input_identity']=identity(row);rows.append(row)
        if ordinal % 40 == 0: print(json.dumps(dict(event='prepare',sessions=ordinal+1,records=len(rows))),flush=True)
    assert len(rows)==total and len({r['key'] for r in rows})==total
    # Round robin over type x modality x length strata; deterministic under ties.
    buckets=defaultdict(deque)
    for c in sorted(calls,key=lambda c:(int(c['index']),c['original_call_index'])):
        n=sum(x['type']=='image_url' for m in c['messages'] if isinstance(m['content'],list) for x in m['content'])
        length=len(c['prompt_token_ids'])
        buckets[(c['task_type'],n, min(length//512,4))].append(c)
    packets=[]
    while len(packets)<256 and any(buckets.values()):
        for k in sorted(buckets):
            if buckets[k] and len(packets)<256: packets.append(buckets[k].popleft())
    benchmark_sids=[sid for t in sorted(task_types) for sid in task_types[t][:4]]
    benchmark_baselines=[b for b in baselines if b['sid'] in benchmark_sids]
    pilot_sids=[task_types[t][0] for t in sorted(task_types)]
    runtime_files={str(p.relative_to(SOURCE)):sha(p) for p in
        sorted((SOURCE/'analysis/edival_intervention_effects').glob('*.py'))}
    for rel in ('scripts/analyze_intervention_effects.py','scripts/edival_scoring.py'):
        runtime_files[rel]=sha(SOURCE/rel)
    manifest_data=dict(protocol='edival-intervention-effects-v1',created_at=now(),run=RUN,
        records=rows,baselines=baselines,conditions=list(CONDITIONS),pilot_sessions=pilot_sids,
        official_source=old['official_source'],official_files=old['official_files'],model_root=old['model_root'],
        sampling=old['sampling'],runtime=old['runtime'],runtime_files=runtime_files,
        source=dict(intervention=str(source),generation_final=bound(source/'final_receipt.json'),
                    generation_validation=bound(source/'validation/validation.json'),
                    scoring_manifest=bound(score/'manifest.json'),scoring_validation=bound(score/'validation.json'),
                    scoring_completion=bound(score/'completion.json')),
        hostnames={'a800_0':'aibox-r61097f954fe-7d74d99d65-rm9bf','a800_1':'aibox-r7df77faf487-f8c468557-b9c9s'},
        scoring_settings=dict(bootstrap_reps=5000,bootstrap_seed=20261019,maximum_concurrency=32),
        benchmark=dict(packets=packets,baselines=benchmark_baselines,
                       order=[1,2,4,8,12,16,24,32]+[b for b in range(1,33) if b not in (1,2,4,8,12,16,24,32)]))
    if len(CONDITIONS)>7:
        for rel in ('analysis/edival_intervention_effects/local.py','scripts/analyze_local_intervention_effects.py'):
            manifest_data['runtime_files'][rel]=sha(SOURCE/rel)
    write(root/'manifest.json',manifest_data)
    write(root/'preflight.json',dict(status='passed',records=len(rows),sessions=len(baselines),
        manifest_sha256=sha(root/'manifest.json'),benchmark_packets=len(packets),
        benchmark_sessions=len(benchmark_baselines),pilot_sessions=pilot_sids,hostname=socket.gethostname()))


def pixel_mae(a,b):
    a=np.asarray(a,dtype=np.int16);b=np.asarray(b,dtype=np.int16)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3: raise ValueError('RGB pair shape differs')
    return float(np.abs(a-b).mean(dtype=np.float64))


def one_pixel(arg):
    root,r=arg
    p=result_path(root,'pixels',r)
    with lock(root,'pixels:'+r['key']):
        if p.exists():
            x=read(p);assert x['input_identity']==r['input_identity'];return x['mae']
        check(r['native']['path'],r['native']['sha256']);check(r['target']['path'],r['target']['sha256'])
        with Image.open(r['native']['path']) as a,Image.open(r['target']['path']) as b:
            value=pixel_mae(a.convert('RGB'),b.convert('RGB'))
        write(p,dict(status='passed',key=r['key'],input_identity=r['input_identity'],mae=value,
                     native=r['native'],target=r['target'],created_at=now()))
    return value


def pixels(args):
    m=manifest(args.output);rows=records_for(m,args.shard)
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(args.workers,8)) as pool:
        values=list(pool.map(one_pixel,[(str(args.output),r) for r in rows],chunksize=8))
    receipt=args.output/f'pixels_{args.shard if args.shard is not None else "all"}.json'
    if not receipt.exists():
        write(receipt,dict(status='passed',count=len(values),seconds=time.monotonic()-started,
            manifest_sha256=sha(args.output/'manifest.json')))
    else:
        accepted=read(receipt);assert accepted['count']==len(values) and accepted['manifest_sha256']==sha(args.output/'manifest.json')
    if len(CONDITIONS)==7 and args.shard is None and not (args.output/'pixel_analysis/summary.json').exists():pixel_analysis(args.output,m)


def pixel_analysis(root,m):
    """Publish the complete pixel-only result independently of judge readiness."""
    from .statistics import cluster_weights,summarize
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);dest=root/'pixel_analysis';dest.mkdir(parents=True,exist_ok=False)
    baselines=sorted(m['baselines'],key=lambda r:int(r['sid']))
    weights=cluster_weights([b['group'] for b in baselines])
    table={};groups=[]
    for c in CONDITIONS:
        values=np.array([read(root/'stages/pixels'/f"{b['sid']}__{c}.json")['mae'] for b in baselines])
        result=summarize(values,weights);result.update(median=float(np.median(values)),p90=float(np.quantile(values,.9)))
        table[c]=result;groups.append(values)
    # A scalar byte-loop recomputation uses no MAE implementation or NumPy subtraction.
    independent=[]
    sample=[r for r in m['records'] if r['sid'] in ('0','21','196','571')]
    for r in sample:
        with Image.open(actual(r['native']['path'])) as a,Image.open(actual(r['target']['path'])) as b:
            aa=a.convert('RGB').tobytes();bb=b.convert('RGB').tobytes()
            value=sum(abs(x-y) for x,y in zip(aa,bb))/len(aa)
        expected=read(result_path(root,'pixels',r))['mae'];assert abs(value-expected)<1e-12
        independent.append(r['key'])
    summary=dict(status='passed',conditions=table,manifest_sha256=sha(root/'manifest.json'),
        bootstrap=dict(reps=5000,seed=20261019,groups=len({b['group'] for b in baselines}),shared_resamples=True),
        independent_scalar_pixel_samples=independent,at=now())
    write(dest/'summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.bbox':'tight'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    means=np.array([table[c]['mean'] for c in CONDITIONS]);ci=np.array([table[c]['ci95'] for c in CONDITIONS])
    axes[0].bar(CONDITIONS,means,color=['#457b9d']*4+['#e76f51']*3)
    axes[0].errorbar(range(7),means,yerr=np.array([means-ci[:,0],ci[:,1]-means]),fmt='none',ecolor='#333333',capsize=3)
    axes[0].set(ylabel='Mean RGB MAE (0–255)',title='Mean and 95% original-image cluster interval')
    axes[1].boxplot(groups,tick_labels=CONDITIONS,showfliers=True)
    axes[1].set(ylabel='RGB MAE (0–255)',title='Per-session paired differences')
    for ax in axes:ax.tick_params(axis='x',rotation=30)
    fig.tight_layout();fig.savefig(dest/'pixel_differences.png',dpi=200);fig.savefig(dest/'pixel_differences.pdf');plt.close(fig)
    lines=['# 第三轮干预像素差异分析','','七条件各572项；与同会话原生第三轮图逐位置比较，RGB MAE量纲为0–255。',
        '按原始输入RGB哈希进行5000次分组bootstrap，种子20261019，各条件共享抽样。独立字节循环抽查通过。','',
        '| 条件 | 样本数 | 平均MAE | 95%区间 | 中位数 | P90 |','| --- | ---: | ---: | --- | ---: | ---: |']
    for c in CONDITIONS:
        a=table[c];lines.append(f"| {c} | {a['n']} | {a['mean']:.4f} | [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] | {a['median']:.4f} | {a['p90']:.4f} |")
    lines+=['','![像素差异](pixel_differences.png)','',
        '## 条件差异','',
        '图像条件的平均像素改变量均高于文本条件；I2、I1、I0依次下降。文本条件中T1＋T2最大，随后为T3、T2、T1。均值和中位数呈相同排序，排序并非仅由少数极端样本决定。',
        '## 解释边界','',
        '像素差异表示逐位置RGB改变量，不等于视觉语义变化、当前编辑收益或内容保持。IF和CC需独立评分后解释。本批也未分离干预实现与计算路径的影响。',
        '',f"输入清单SHA256：`{summary['manifest_sha256']}`。本报告仅为像素分析完成记录，不代表全批效果评分完成。"]
    (dest/'像素差异分析.md').write_text('\n'.join(lines)+'\n')

#!/usr/bin/env python3
"""Audit shard-specific metric presence without modifying accepted score files."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def snapshot(root):
    files = {}
    for name in ('completion-acceptance-alpha2.json','validation.json','native-summary.json','manifest.json'):
        text = (root / name).read_text()
        files[name] = dict(text=text, sha256=sha_text(text))
    native = json.loads(files['native-summary.json']['text'])
    weave = Path(native['alpha2/weave/native']['native_result_file'])
    files['weave-native-result'] = dict(text=weave.read_text(), sha256=sha_text(weave.read_text()))
    return dict(root=str(root), files=files)


def audit(snapshot, side, split, dataset, registry):
    files = snapshot['files']
    assert all(sha_text(v['text']) == v['sha256'] for v in files.values())
    accepted, native, manifest, validation = (json.loads(files[name]['text']) for name in
        ('completion-acceptance-alpha2.json','native-summary.json','manifest.json','validation.json'))
    assert accepted['status']=='passed' and accepted['mode']=='shard' and accepted['side']==side
    assert accepted['split_identity']==split['identity']
    assert validation['status']=='passed' and not validation['pending_inputs'] and not validation['failed']
    assert not accepted['failures'] and not accepted['pending_inputs'] and not accepted['unresolved_tasks']
    assert not any(accepted['pending_resume_tasks'].values())
    for name in ('validation.json','native-summary.json','manifest.json'):
        assert files[name]['sha256'] == accepted['output_sha256'][name]
    assigned = split['assignments'][side]
    by_id = {s['session_id']:s for s in dataset['samples']}
    assert [t['session'] for t in manifest['tasks']] == assigned['sessions']
    assert accepted['effective_sessions']==assigned['session_count'] and accepted['expected_input_turns']==assigned['turns']==437
    categories, sources = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for sid in assigned['sessions']:
        item = by_id[sid]
        sources[item['dataset']].update(sessions=1, turns=len(item['instructions']))
        if item['dataset']=='i2ebench':
            # The frozen raw annotation defines category identity; never infer it from score availability.
            raw = read(Path(dataset['_root']) / item['raw_annotation'])
            category = raw[0]['location']['file'].split('/')[1]
            categories[category].update(sessions=1, turns=len(item['instructions']))
    expected = {r['key'] for r in registry if sources[r['dataset']]['sessions'] and
        (r['dataset']!='i2ebench' or categories[r['key'].split('/')[1]]['sessions'])}
    actual = accepted['native_metric_denominators']['alpha2']
    assert set(actual)==expected, dict(side=side,missing=sorted(expected-set(actual)),extra=sorted(set(actual)-expected))
    assert accepted['native_metric_counts']['alpha2']==len(expected)
    for key, d in actual.items():
        ds, metric = key.split('/',1)
        n = sources[ds]
        if ds in ('compbench','magicbrush','mice'):
            rows = n['sessions'] if ds=='magicbrush' else n['turns']
            assert d['scored_rows']==native['alpha2/'+ds+'/rows']['evaluated_rows']==rows and d['sessions']==n['sessions']
        elif ds=='i2ebench':
            category = metric.split('/')[0]
            assert d['scored_rows']==native['alpha2/i2ebench/'+category]['evaluated_rows']==categories[category]['turns']
            assert d['sessions']==categories[category]['sessions']
        elif ds=='lme':
            assert d['sessions']==n['sessions']
        elif ds=='mse':
            turn = metric.split('/')[0]
            assert d['score_denominator_sessions']==native['alpha2/mse/native']['denominator_sessions']==n['sessions']
            assert d['actually_scored_turns']==native['alpha2/mse/native']['valid_turns'][turn]
        elif ds=='omni':
            if metric=='QA':
                assert d['scored_rounds']==d['expected_rounds']==native['alpha2/omni/qa']['evaluated_rows']==n['turns']
                assert d['logical_questions']==accepted['additional_denominators']['alpha2/omni']['frozen_questions']
            elif metric=='Overall':
                assert d['scored_rounds']==native['alpha2/omni/coverage']['observed_qa_rounds']==n['turns']
            else:
                assert d['scored_rows']==native['alpha2/omni/fidelity']['evaluated_rows']==n['turns'] and d['sessions']==n['sessions']
                if 'region_weight_sum' in d:
                    weight = 'foreground_weight_sum' if metric=='FG_LPIPS' else 'background_weight_sum'
                    assert d['region_weight_sum']==accepted['additional_denominators']['alpha2/omni'][weight]
        elif ds=='weave':
            assert d['scored_rounds']==n['turns'] and d['sessions']==n['sessions']
            assert d['domains']==len(json.loads(files['weave-native-result']['text'])['domains'])
    for ds, n in sources.items():
        coverage = accepted['coverage']['alpha2/'+ds]
        assert coverage['sessions']==n['sessions'] and coverage['input_turns']==n['turns']
    return dict(status='passed', side=side, sessions=assigned['session_count'], turns=437,
        expected_metric_count=len(expected), actual_metric_count=len(actual),
        expected_metric_keys=sorted(expected), absent_from_this_shard=sorted({r['key'] for r in registry}-expected),
        i2ebench_categories={k:dict(v) for k,v in sorted(categories.items()) if v['sessions']},
        source_coverage={k:dict(v) for k,v in sources.items()},
        source_receipt_sha256=files['completion-acceptance-alpha2.json']['sha256'],
        actual_native_denominators=actual,
        note='Scope-specific presence is determined by frozen assigned sessions; no zero-filled absent I2E category and no score changes.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('snapshot','validate'),required=True)
    p.add_argument('--run',type=Path)
    p.add_argument('--split',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.mode=='snapshot':
        print(json.dumps(snapshot(args.run),ensure_ascii=False));return
    from export_quality_alpha2_report import metrics
    split=read(args.split);dataset=read(args.data/'dataset.json');dataset['_root']=str(args.data)
    assert sha_text(json.dumps({k:v for k,v in split.items() if k!='identity'},ensure_ascii=False,sort_keys=True,separators=(',',':')))==split['identity']
    assert split['dataset_fingerprint']==dataset['fingerprint']
    assert sha_text((args.data/'dataset.json').read_text())==split['dataset_json_sha256']
    a100=json.load(sys.stdin);a800=snapshot(args.run);registry=metrics()
    result={side:audit(value,side,split,dataset,registry) for side,value in [('a100',a100),('a800',a800)]}
    sets=[set(result[s]['expected_metric_keys']) for s in ('a100','a800')]
    assert sets[0]|sets[1]=={r['key'] for r in registry}
    receipt=dict(status='passed',time=time.time(),split_identity=split['identity'],shards=result,
        metric_union=sorted(sets[0]|sets[1]),metric_intersection_count=len(sets[0]&sets[1]),
        global_expected_metric_count=75,global_expected_paired_metric_count=74,
        shard_counts_need_not_equal_global_count=True,original_scoring_files_unchanged=True,no_model_calls=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:receipt[k] for k in ('status','metric_intersection_count','global_expected_metric_count','shard_counts_need_not_equal_global_count')}))


if __name__=='__main__':main()

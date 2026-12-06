#!/usr/bin/env python3
"""Scope the frozen native acceptance checks and audit effective score evidence."""
from __future__ import annotations
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def expected_scope(args, config):
    split = read(args.split)
    assert split['identity'] == hashlib.sha256(canonical({k: v for k, v in split.items() if k != 'identity'}).encode()).hexdigest()
    data = read(Path(config['data']) / 'dataset.json')
    assert data['fingerprint'] == split['dataset_fingerprint']
    assert sha(Path(config['data']) / 'dataset.json') == split['dataset_json_sha256']
    by_id = {s['session_id']: s for s in data['samples']}
    assert len(by_id) == 213 and sum(len(s['instructions']) for s in by_id.values()) == 874
    if args.mode == 'shard':
        assert args.side in ('a100', 'a800')
        assignment = split['assignments'][args.side]
        sessions = {'alpha2': assignment['sessions']}
        assert assignment['turns'] == 437 and len(sessions['alpha2']) == (107 if args.side == 'a100' else 106)
    else:
        groups = ['baseline', 'alpha5', 'alpha10']
        if args.mode == 'four-groups':
            groups.insert(1, 'alpha2')
        sessions = {group: list(by_id) for group in groups}
    tasks = {group + '/' + sid: (group, by_id[sid]) for group, ids in sessions.items() for sid in ids}
    turns = {group: sum(len(by_id[sid]['instructions']) for sid in ids) for group, ids in sessions.items()}
    return split, tasks, turns


def frozen_native_accept(args, config, tasks, group_turns):
    """Only scope constants change; every source-specific acceptance check stays."""
    path = args.runtime / 'scripts/quality_scoring_accept.py'
    source = path.read_text()
    replacements = {
        "if len(manifest['tasks'])!=639 or manifest['pending']": "if len(manifest['tasks'])!=_expected_tasks or manifest['pending']",
        "'Manifest coverage is not 639 complete inputs'": "'Manifest coverage differs from the exact requested scope'",
        "for group in ['baseline','alpha5','alpha10']:": "for group in _group_turns:",
        "if k.startswith(group+'/'))!=874:": "if k.startswith(group+'/'))!=_group_turns[group]:",
        "'expected_sessions':639": "'expected_sessions':_expected_tasks",
    }
    for old, new in replacements.items():
        assert source.count(old) == 1, 'Frozen acceptance source differs: ' + old
        source = source.replace(old, new)
    namespace = {'__name__': 'scoped_native_acceptance', '__file__': str(path),
                 '_expected_tasks': len(tasks), '_group_turns': group_turns}
    exec(compile(source, str(path) + ':scoped', 'exec'), namespace)
    original_sha = namespace['sha']
    root = Path(config['run'])
    bank = args.qa_bank or root / 'qa-bank'
    namespace['sha'] = lambda p: original_sha(bank / 'identity.json') if Path(p) == root / 'qa-bank/identity.json' else original_sha(p)
    namespace['write'] = lambda *_: None  # The frozen routine never writes its own output.
    result = namespace['accept'](config)
    result['scope_adapter'] = dict(source=str(path), source_sha256=sha(path),
        scope_only_replacements=list(replacements), native_checks_unchanged=True)
    return result


def owners(task, primary, evidence_roots):
    found = []
    for root in [primary] + evidence_roots:
        path = root / 'tasks' / task
        if path.is_dir() and path.resolve() not in [p.resolve() for p in found]:
            found.append(path)
    return found


def task_ledgers(folder):
    """Include independently named repair streams as well as the original vlm stream."""
    root = folder / 'requests'
    return [p for p in root.iterdir() if p.is_dir() and any(p.glob('*/receipt.json'))] if root.is_dir() else []


def response_audit(folder, owner_folders, scorer):
    counters = collections.Counter()
    failures, ledgers, allowed_missing = [], [], set()
    for owner in owner_folders:
        ledgers.extend(task_ledgers(owner))
        for marker_name in ('repair-valid.json', 'qa-repair-valid.json'):
            marker = owner / marker_name
            if not marker.exists():
                continue
            repair = read(marker)
            score = owner / repair['scores_relative']
            assert score.is_file() and sha(score) == repair['scores_sha256'], 'Effective repair score SHA differs'
            ledgers.extend(task_ledgers(score.resolve().parents[2]))
            if repair.get('authorization') and repair.get('all_prior_request_bytes_unchanged'):
                for item in repair.get('authorized_resends', []):
                    if item.get('identity') and item.get('has_response'):
                        allowed_missing.add(item['identity'])
    seen, answered, missing = set(), set(), []
    for ledger in ledgers:
        for receipt_path in sorted(ledger.glob('*/receipt.json')):
            if receipt_path.resolve() in seen:
                continue
            seen.add(receipt_path.resolve())
            receipt = read(receipt_path)
            request_path = receipt_path.with_name('request.json.gz')
            with gzip.open(request_path, 'rt') as stream:
                request = json.load(stream)
            identity = hashlib.sha256((receipt['path'] + '\n' + canonical(request)).encode()).hexdigest()
            assert identity == receipt['identity'], 'Request identity differs: ' + str(receipt_path)
            counters['request_receipts'] += 1
            response = receipt_path.with_name('response.json')
            if response.exists():
                value = read(response)
                assert isinstance(value, dict), 'Invalid saved response'
                if receipt.get('response_sha256'):
                    assert sha(response) == receipt['response_sha256'], 'Response SHA differs'
                answered.add(identity)
                counters['saved_responses'] += 1
            elif receipt_path.with_name('not-sent.json').exists():
                counters['known_not_sent'] += 1
            else:
                missing.append((identity, str(receipt_path)))
    for identity, path in missing:
        if identity in allowed_missing and identity in answered:
            counters['authorized_superseded_unanswered_requests'] += 1
        else:
            failures.append(dict(unresolved_request=path, identity=identity))
    if 'vlm' in scorer.kinds(dict(dataset=folder.parts[-2], session=str(folder))) and not counters['saved_responses']:
        failures.append('No owning original/repair VLM response evidence was found')
    return dict(counters), failures


def scoring_repair_evidence(task, folder, owner_folders):
    """Describe effective scoring repairs separately from inference selection sidecars."""
    records = []
    for marker_name in ('repair-valid.json', 'qa-repair-valid.json'):
        marker_path = folder / marker_name
        if not marker_path.exists():
            continue
        marker = read(marker_path)
        score = folder / marker['scores_relative']
        assert marker['status'] == 'valid' and marker['task'] == task['task']
        assert score.is_file() and sha(score) == marker['scores_sha256']
        if marker_name == 'qa-repair-valid.json' or marker.get('authorized_resends'):
            assert marker.get('authorization'), 'Constrained replacement/resend has no recorded authorization'
        assert marker.get('originals_unchanged'), 'Effective repair does not attest original preservation'
        candidates = [score.resolve().parents[2]]
        for owner in owner_folders:
            copy = owner / marker_name
            if copy.is_file() and sha(copy) == sha(marker_path):
                other_score = owner / marker['scores_relative']
                if other_score.is_file() and sha(other_score) == marker['scores_sha256']:
                    candidates.append(other_score.resolve().parents[2])
        reused = marker.get('reused_original_answers', marker.get('reused_original_responses', []))
        invalid_originals = [r['original_answer'] for r in marker.get('replaced_unparseable_answers', []) if r.get('original_answer')]
        for item in reused + invalid_originals:
            name = item.get('response_path', item.get('path'))
            expected = item.get('response_sha256', item.get('sha256'))
            assert name and expected and '/requests/' in name
            tail = name.split('/requests/', 1)[1]
            matching = [owner / 'requests' / tail for owner in owner_folders + candidates
                        if (owner / 'requests' / tail).is_file() and sha(owner / 'requests' / tail) == expected]
            assert matching, 'Referenced original/native-first answer identity differs'
            if item in invalid_originals and task['group']=='alpha2' and task['dataset']=='omni':
                original_answer = read(matching[0])
                choice = original_answer['choices'][0]
                assert (choice['message'].get('content') or '').strip().lower() not in ('true','false')
                assert choice['finish_reason'] in ('stop','length')
                assert original_answer.get('usage',{}).get('completion_tokens_details',{}).get('reasoning_tokens',0)==0
        counts = dict(reused_original_answers=len(reused),
            format_nonverdict_replacements=len(marker.get('replaced_unparseable_answers', [])),
            necessary_first_questions=len(marker.get('new_first_questions', [])),
            authorized_unanswered_resends=len(marker.get('authorized_resends', [])),
            other_necessary_first_calls=len(marker.get('new_necessary_first_calls', marker.get('new_native_calls', []))),
            new_repair_requests=0, true_false_choice_requests=0, unconstrained_requests=0)
        repair_root = max(candidates, key=lambda p: sum(len(list(stream.glob('*/receipt.json'))) for stream in task_ledgers(p)))
        request_evidence, seen = [], set()
        for ledger in task_ledgers(repair_root):
            for receipt_path in sorted(ledger.glob('*/receipt.json')):
                resolved = receipt_path.resolve()
                # Linked old answers are reused evidence, not new repair calls.
                if resolved in seen or not resolved.is_relative_to(repair_root):
                    continue
                seen.add(resolved)
                with gzip.open(receipt_path.with_name('request.json.gz'), 'rt') as stream:
                    payload = json.load(stream)
                record = read(receipt_path)
                assert record['identity'] == hashlib.sha256((record['path'] + '\n' + canonical(payload)).encode()).hexdigest()
                response = receipt_path.with_name('response.json')
                assert response.is_file() and record.get('response_sha256') == sha(response), 'New repair answer identity differs'
                choice = payload.get('structured_outputs', {}).get('choice')
                constrained = choice == ['True', 'False']
                if task['group']=='alpha2' and task['dataset']=='omni' and marker_name=='qa-repair-valid.json':
                    assert 'structured_outputs' not in payload or payload['structured_outputs']=={'choice':['True','False']}
                natural = {k:v for k,v in payload.items() if k != 'structured_outputs'}
                natural_identity = hashlib.sha256((record['path'] + '\n' + canonical(natural)).encode()).hexdigest()
                counts['new_repair_requests'] += 1
                counts['true_false_choice_requests'] += constrained
                counts['unconstrained_requests'] += 'structured_outputs' not in payload
                request_evidence.append(dict(stream=ledger.name, identity=record['identity'],
                    receipt_path=str(resolved), receipt_sha256=sha(receipt_path),
                    response_sha256=sha(response), request_sha256=sha(receipt_path.with_name('request.json.gz')),
                    true_false_choice=constrained, temperature=payload.get('temperature'), max_tokens=payload.get('max_tokens'),
                    original_payload_identity=natural_identity,
                    response_has_boolean=((read(response).get('choices') or [{}])[0].get('message',{}).get('content') or '').strip().lower() in ('true','false')))
        if task['group']=='alpha2' and task['dataset']=='omni' and marker_name=='qa-repair-valid.json':
            first = marker.get('new_first_questions', [])
            first_ids = {r['identity'] for r in first}
            bad_ids = {r['identity'] for r in invalid_originals}
            unconstrained_ids = {r['original_payload_identity'] for r in request_evidence if not r['true_false_choice']}
            constrained_ids = {r['original_payload_identity'] for r in request_evidence if r['true_false_choice']}
            assert unconstrained_ids == first_ids, 'Necessary first-question response evidence is missing or extra'
            expected_bad_ids = bad_ids | {r['original_payload_identity'] for r in request_evidence if not r['true_false_choice'] and not r['response_has_boolean']}
            assert constrained_ids == expected_bad_ids, 'Recorded nonverdict replacement evidence is missing or extra'
            assert counts['true_false_choice_requests']==counts['format_nonverdict_replacements']
            assert counts['unconstrained_requests']==counts['necessary_first_questions']
            for request in request_evidence:
                identity = request['original_payload_identity']
                assert request['temperature']==0 and request['max_tokens']==16
                if request['true_false_choice']:
                    # A newly asked QA may itself need a separately recorded format replacement.
                    saved_bad_first = any(r['original_payload_identity']==identity and not r['true_false_choice'] and not r['response_has_boolean'] for r in request_evidence)
                    assert identity in bad_ids or (identity in first_ids and saved_bad_first), 'Constraint is not bound to a saved nonverdict'
                else:
                    assert identity in first_ids, 'Unconstrained call is not a necessary first question'
        records.append(dict(group=task['group'], dataset=task['dataset'], task=task['task'],
            marker=marker_name, marker_path=str(marker_path.resolve()), marker_sha256=sha(marker_path),
            version=marker.get('version', Path(marker['scores_relative']).parts[1]),
            effective_scores_path=str(score.resolve()), scores_relative=marker['scores_relative'], scores_sha256=sha(score),
            authorization=marker.get('authorization'), originals_unchanged=True, counts=counts,
            repair_requests_root=str(repair_root),
            new_request_evidence=request_evidence,
            necessary_first_questions=marker.get('new_first_questions', []),
            format_replacements=marker.get('replaced_unparseable_answers', [])))
    return records


def additional_denominators(task, folder, scorer, bank):
    ds, n = task['dataset'], task['turns']
    out = collections.Counter()
    if ds == 'weave':
        return out
    path = scorer.get_repair_score(folder) or folder / 'results' / ds / 'scores.json'
    score = read(path)
    if ds == 'mice':
        details = score['native_cc_details']
        objects, backgrounds = details['object_results'], details['background_results']
        assert len(objects) == len(backgrounds) == n
        raw = read(folder / 'manifest.json')['sessions'][0]['raw']
        for i, (obj, bg) in enumerate(zip(objects, backgrounds)):
            a, b = obj['object_dinov3_consistency_mean'], bg['bg_dinov3_masked_similarity']
            use_bg = raw['bg_consistency'][i]
            expected = (a if a is not None else .5) if not use_bg else (sum(v for v in (a, b) if v is not None) / sum(v is not None for v in (a, b)) if any(v is not None for v in (a, b)) else .5)
            assert abs(score['rows'][i]['CC'] - expected) < 1e-10, 'Native CC combination differs'
            out['cc_object_none_rows'] += a is None
            out['cc_background_none_rows'] += b is None
            out['cc_background_disabled_rows'] += not use_bg
            out['cc_empty_metadata_native_skip_rows'] += not raw['unchanged_objects'][i] or not raw['all_objects'][i]
            out['cc_native_default_rows'] += a is None and (not use_bg or b is None)
        for row in score['rows']:
            for name in ('IF_details', 'GA_details'):
                assert not any(str(v).startswith('fallback:') for values in row[name].values() for v in values), 'MICE transport fallback is not valid scoring'
    if ds == 'omni':
        for row in score['rows']:
            out['background_weight_sum'] += row['_BG_Weight']
            out['foreground_weight_sum'] += row['_FG_Weight']
        qa = read(scorer.get_qa_score(folder))['rows']
        sid = task['session']
        for row in qa:
            key = hashlib.sha256((sid + ':' + str(row['turn'])).encode()).hexdigest() + '.json'
            frozen = read(bank / key)['qa_pairs']
            assert [d['qa'] for d in row['decisions']] == frozen, 'QA differs from frozen questions'
            out['frozen_questions'] += len(frozen)
            out['answered_questions'] += len(row['decisions'])
    return out


def metric_denominators(root, manifest, coverage, additional):
    summaries = read(root / 'native-summary.json')
    result = {}
    for group in sorted({t['group'] for t in manifest['tasks']}):
        rows = {}
        for ds in ('compbench', 'magicbrush', 'mice'):
            value = summaries.get(group + '/' + ds + '/rows')
            if value:
                for key in value['metrics']:
                    rows[ds + '/' + key] = dict(scored_rows=value['evaluated_rows'],
                        sessions=coverage[group + '/' + ds]['sessions'])
        for key, value in summaries.items():
            if key.startswith(group + '/i2ebench/'):
                category = key.split('/')[-1]
                sessions = 0
                for task in manifest['tasks']:
                    if task['group'] == group and task['dataset'] == 'i2ebench':
                        raw = read(root / 'tasks' / task['task'] / 'manifest.json')['sessions'][0]['raw']
                        sessions += raw[0]['location']['file'].split('/')[1] == category
                for metric in value['metrics']:
                    rows['i2ebench/' + category + '/' + metric] = dict(scored_rows=value['evaluated_rows'], sessions=sessions)
        lme = summaries.get(group + '/lme/native')
        if lme:
            for metric, values in lme.items():
                for turn in values:
                    rows['lme/' + metric + '/' + turn] = dict(sessions=coverage[group + '/lme']['sessions'])
        mse = summaries.get(group + '/mse/native')
        if mse:
            for row in mse['rows']:
                for metric in mse['columns'][1:]:
                    rows['mse/' + row[0] + '/' + metric] = dict(
                        score_denominator_sessions=mse['denominator_sessions'],
                        actually_scored_turns=mse['valid_turns'][row[0]],
                        skipped_suffix_policy='Official stop-at-first-failure; later native values zero-filled over the fixed session denominator')
        omni = summaries.get(group + '/omni/coverage')
        if omni:
            weights = additional[group + '/omni']
            for metric in omni['fidelity']['metrics']:
                denominator = dict(scored_rows=omni['fidelity']['evaluated_rows'], sessions=coverage[group + '/omni']['sessions'])
                if metric in ('BG_LPIPS', 'BG_CLIP_I'):
                    denominator['region_weight_sum'] = weights['background_weight_sum']
                elif metric == 'FG_LPIPS':
                    denominator['region_weight_sum'] = weights['foreground_weight_sum']
                rows['omni/' + metric] = denominator
            rows['omni/QA'] = dict(scored_rounds=omni['observed_qa_rounds'],
                expected_rounds=omni['expected_qa_rounds'], logical_questions=weights['frozen_questions'],
                aggregation='All frozen questions true within each round, then mean over rounds')
            if 'Overall' in omni:
                rows['omni/Overall'] = dict(scored_rounds=omni['observed_qa_rounds'],
                    aggregation='Existing Omni project-completion formula only; region weights retained; no cross-source overall')
        weave = summaries.get(group + '/weave/native')
        if weave:
            value = read(weave['native_result_file'])
            for metric in list(value['overall']['metrics']) + ['AVG']:
                rows['weave/' + metric] = dict(scored_rounds=coverage[group + '/weave']['scored_rows'],
                    sessions=coverage[group + '/weave']['sessions'], domains=len(value['domains']),
                    native_domain_aggregation=True, paired_session_metric_defined=metric != 'AVG')
        result[group] = rows
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--mode', choices=('shard', 'four-groups', 'historical-three'), required=True)
    p.add_argument('--side', choices=('a100', 'a800'))
    p.add_argument('--qa-bank', type=Path)
    p.add_argument('--evidence-root', type=Path, action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.runtime / 'scripts'))
    import quality_scoring as scorer
    config = read(args.config)
    root = Path(config['run'])
    if args.mode == 'historical-three':
        assert not args.output.resolve().is_relative_to(root.resolve()), 'Historical replay output must be outside the old run'
    split, expected, group_turns = expected_scope(args, config)
    manifest = read(root / 'manifest.json')
    assert manifest['dataset_fingerprint'] == split['dataset_fingerprint']
    assert manifest['source_commits'] == scorer.SOURCES
    assert manifest['model_revision'] == scorer.MODEL_REVISION
    failures = []
    actual = {t['task']: t for t in manifest['tasks']}
    if len(actual) != len(manifest['tasks']) or set(actual) != set(expected):
        failures.append('Task identities differ from the exact expected scope')
    for taskid in actual.keys() & expected.keys():
        group, item = expected[taskid]
        if actual[taskid] != dict(task=taskid, group=group, dataset=item['dataset'], session=item['session_id'], turns=len(item['instructions'])):
            failures.append(dict(task=taskid, error='Task metadata differs from frozen dataset'))
    bank = args.qa_bank or root / 'qa-bank'
    identity = read(bank / 'identity.json')
    assert identity['status'] == 'frozen' and identity['rounds'] == 73 and len(identity['files']) == 73
    assert sha(bank / 'identity.json') == '6c18f0d32d8ec1199ebaa10d9b8f893cc220c083b64048e6cec792da1367d431'
    assert all(sha(bank / name) == value for name, value in identity['files'].items())
    result = frozen_native_accept(args, config, expected, group_turns)
    failures.extend(result['failures'])
    detailed, ledgers, historical_errors = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), []
    repair_records = []
    for task in manifest['tasks']:
        folder = root / 'tasks' / task['task']
        try:
            detailed[task['group'] + '/' + task['dataset']].update(additional_denominators(task, folder, scorer, bank))
            owner_folders = owners(task['task'], root, args.evidence_root)
            audit, errors = response_audit(folder, owner_folders, scorer)
            repair_records.extend(scoring_repair_evidence(task, folder, owner_folders))
            ledgers[task['group']].update(audit)
            failures.extend(dict(task=task['task'], error=e) for e in errors)
            historical_errors.extend(str(owner / 'error.json') for owner in owner_folders if (owner / 'error.json').exists())
        except Exception as e:
            failures.append(dict(task=task['task'], error=type(e).__name__ + ': ' + str(e)))
    result.update(status='passed' if not failures else 'failed', failures=failures,
        mode=args.mode, side=args.side, expected_sessions=len(expected),
        expected_input_turns=sum(group_turns.values()), expected_group_input_turns=group_turns,
        split_identity=split['identity'], additional_denominators=dict(detailed),
        response_identity_audit=dict(ledgers), historical_error_files=historical_errors,
        no_model_requests=True, owning_task_outputs_unchanged=True,
        acceptance_adapter_sha256=sha(__file__), time=time.time())
    repair_counts = {group: collections.Counter() for group in group_turns}
    for item in repair_records:
        repair_counts[item['group']].update(item['counts'])
        repair_counts[item['group']]['effective_markers'] += 1
    for group, counts in repair_counts.items():
        counts['tasks_with_scoring_repairs'] = len({r['task'] for r in repair_records if r['group'] == group})
    result['scoring_repairs'] = repair_counts
    result['scoring_repair_evidence'] = repair_records
    current_status = scorer.status(config)
    result['pending_inputs'] = current_status['pending_inputs']
    result['unresolved_tasks'] = current_status['failed']
    result['pending_resume_tasks'] = {kind: [t['task'] for t in manifest['tasks']
        if kind in scorer.kinds(t) and not scorer.completed_kind(root / 'tasks' / t['task'], kind, t['dataset'])]
        for kind in ('vlm', 'metrics')}
    result['queue_counts'] = current_status['counts']
    try:
        result['native_metric_denominators'] = metric_denominators(root, manifest, result['coverage'], detailed)
        result['native_metric_counts'] = {group: len(values) for group, values in result['native_metric_denominators'].items()}
        if args.mode in ('four-groups', 'historical-three'):
            assert all(n == 75 for n in result['native_metric_counts'].values()), 'Missing native metric interfaces'
    except Exception as e:
        result['failures'].append(dict(metric_denominators=type(e).__name__ + ': ' + str(e)))
        result['status'] = 'failed'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(dict(status=result['status'], effective_sessions=result['effective_sessions'], expected_sessions=len(expected),
        expected_input_turns=result['expected_input_turns'], failures=len(failures), output=str(args.output)), ensure_ascii=False))
    raise SystemExit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()

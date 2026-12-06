#!/usr/bin/env python3
"""Export the accepted four-group, 75-metric alpha2 report without model calls."""
from __future__ import annotations
import argparse
import collections
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

GROUPS = ('baseline', 'alpha2', 'alpha5', 'alpha10')
LABELS = dict(baseline='无干涉', alpha2='α=2', alpha5='α=5', alpha10='α=10')
SOURCES = ('compbench', 'i2ebench', 'lme', 'magicbrush', 'mice', 'mse', 'omni', 'weave')
SOURCE_NAMES = dict(zip(SOURCES, ('CompBench', 'I2EBench', 'LME-Bench', 'MagicBrush', 'MICE-Bench', 'MSE-Bench', 'OmniIIEBench', 'WEAVE')))
SESSION_COUNTS = dict(zip(SOURCES, (11, 72, 44, 26, 24, 7, 25, 4)))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def metrics():
    rows = []
    def add(ds, key, label, direction='↑', paired=True):
        rows.append(dict(dataset=ds, key=ds + '/' + key, name=label, direction=direction, paired=paired))
    for key, label, direction in [('LPIPS','感知距离','↓'),('PSNR','峰值信噪比','↑'),('SSIM','结构相似性','↑'),('LC-T','编辑区域图文相似度','↑'),('LC-I','编辑区域图像相似度','↑')]:
        add('compbench', key, key + '（' + label + '）', direction)
    for category, label in [('BGReplacement','背景替换'),('ColorAlteration','颜色修改'),('Counting','计数'),('DirectionPerception','方向感知'),('ObjectRemoval','对象移除'),('Replacement','对象替换'),('StyleAlteration','风格修改')]:
        key = 'clip_score' if category == 'StyleAlteration' else 'accuracy'
        add('i2ebench', category + '/' + key, label + '／' + ('CLIP风格分数' if key == 'clip_score' else '准确率'))
    for key, label, direction in [('success_rate','成功率 SR','↑'),('collapse_rate','崩溃率 CR','↓')]:
        for turn in range(1, 11):
            add('lme', key + '/turn' + str(turn), f'第{turn}轮／{label}', direction)
    for key, label, direction in [('l2','像素均方误差','↓'),('clip-t_oracle','参考图与目标描述的相似度','↑'),('clip-t','生成图与目标描述的相似度','↑'),('clip-i','CLIP图像特征相似度','↑'),('l1','像素平均绝对误差','↓'),('dino','DINO图像特征相似度','↑')]:
        add('magicbrush', key, key + '（' + label + '）', direction)
    for key, label in [('CC','内容一致性'),('GA_CU','全局感知：上下文指代与指令遵循'),('IF','指令遵循')]:
        add('mice', key, key + '（' + label + '）')
    for turn in range(1, 6):
        for key, label in [('success_rate','成功率'),('prompt_following','指令遵循'),('consistency','一致性'),('overall','原生综合分')]:
            add('mse', f'turn{turn}/' + key, f'第{turn}轮／{label}')
    for key, label, direction in [('LPIPS','整图感知距离','↓'),('PSNR','峰值信噪比','↑'),('FG_CLIP_I','前景图像特征相似度','↑'),('CLIP_I','整图图像特征相似度','↑'),('SSIM','结构相似性','↑'),('BG_CLIP_I','背景图像特征相似度','↑'),('FG_LPIPS','前景感知距离','↓'),('BG_LPIPS','背景感知距离','↓'),('QA','轮级问答正确率','↑'),('Overall','本项目补全QA综合分','↑')]:
        add('omni', key, key + '（' + label + '）', direction)
    for key, label in [('key_point','关键点满足度'),('visual_consistency','视觉一致性'),('image_quality','图像质量'),('AVG','原生加权综合分')]:
        add('weave', key, key + '（' + label + '）', paired=key != 'AVG')
    assert len(rows) == 75 and len({r['key'] for r in rows}) == 75
    assert sum(r['paired'] for r in rows) == 74
    return rows


def value(summary, group, row):
    ds, key = row['dataset'], row['key'].split('/', 1)[1]
    if ds in ('compbench', 'magicbrush', 'mice'):
        result = summary[group + '/' + ds + '/rows']['metrics'][key]
    elif ds == 'i2ebench':
        category, metric = key.split('/')
        result = summary[group + '/i2ebench/' + category]['metrics'][metric]
    elif ds == 'lme':
        metric, turn = key.split('/')
        result = summary[group + '/lme/native'][metric][turn]
    elif ds == 'mse':
        turn, metric = key.split('/')
        native = summary[group + '/mse/native']
        result = next(r for r in native['rows'] if r[0] == turn)[native['columns'].index(metric)]
    elif ds == 'omni':
        result = (summary[group + '/omni/coverage']['Overall'] if key == 'Overall' else
                  summary[group + '/omni/qa']['metrics']['QA'] if key == 'QA' else
                  summary[group + '/omni/fidelity']['metrics'][key])
    else:
        native = read(summary[group + '/weave/native']['native_result_file'])['overall']
        result = native['AVG'] if key == 'AVG' else native['metrics'][key]
    assert math.isfinite(float(result)), 'Nonfinite native metric: ' + row['key']
    return result


def display(value, ds):
    if ds == 'mse' and isinstance(value, str):
        return value
    return f'{float(value):.3f}' if ds == 'weave' else f'{float(value):.6f}'


def denominator(d):
    if 'score_denominator_sessions' in d:
        return f"{d['score_denominator_sessions']}会话；实评{d['actually_scored_turns']}轮"
    if 'logical_questions' in d:
        return f"{d['scored_rounds']}轮／{d['logical_questions']}题"
    if 'region_weight_sum' in d:
        return f"{d['scored_rows']}轮；Σw={d['region_weight_sum']:.6f}"
    if 'scored_rows' in d:
        return f"{d['scored_rows']}行／{d['sessions']}会话"
    if 'scored_rounds' in d:
        text = f"{d['scored_rounds']}轮"
        if 'sessions' in d:
            text += f"／{d['sessions']}会话／{d['domains']}域"
        return text
    return f"{d['sessions']}会话"


def repair_provenance(global_root):
    index = read(global_root / 'inference-index-alpha2.json')
    counts = {side: collections.Counter() for side in ('a100', 'a800')}
    evidence = []
    for session in index:
        folder = global_root / session['directory']
        for turn in session['turns']:
            sidecar = folder / f"focus/{turn['turn']}/authorized-repair.json"
            if not sidecar.is_file():
                continue
            note = read(sidecar)
            assert sha(sidecar) == turn['selection_repair_sha256']
            assert hashlib.sha256(json.dumps({k:v for k,v in note.items() if k!='identity'}, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == note['identity']
            kind = note.get('repair_kind', note.get('kind'))
            counts[session['side']][kind] += 1
            if kind == 'manual_visual_box_coarsening':
                assert note['coarsening']['added_area_percent'] == 18.6875
                assert note['coarsening']['exact_original_union_preserved'] is False
            evidence.append(dict(side=session['side'], session=session['session'], turn=turn['turn'], kind=kind, sha256=sha(sidecar)))
    assert counts['a100'] == {'pure_json_format': 2}, 'A100 repair scope changed; review report limitations'
    assert counts['a800'] == {'format':4,'manual_visual':5,'saved_reasoning_content_restoration':1,'manual_visual_box_coarsening':1,'manual_visual_content_recovery':1}, 'A800 repair scope changed; review report limitations'
    return counts, evidence


def scoring_repair_provenance(acceptance):
    """Bind dynamic judge-repair statistics to effective markers and saved ledgers."""
    assert set(acceptance['scoring_repairs']) == set(GROUPS)
    records = acceptance['scoring_repair_evidence']
    totals = {g: collections.Counter() for g in GROUPS}
    seen = set()
    for item in records:
        assert (item['task'], item['marker']) not in seen
        seen.add((item['task'], item['marker']))
        marker = Path(item['marker_path'])
        assert sha(marker) == item['marker_sha256']
        source = read(marker)
        assert source['status'] == 'valid' and source['task'] == item['task']
        assert source.get('originals_unchanged') and item['originals_unchanged']
        assert sha(item['effective_scores_path']) == source['scores_sha256'] == item['scores_sha256']
        for request in item['new_request_evidence']:
            receipt = Path(request['receipt_path'])
            assert sha(receipt) == request['receipt_sha256']
            assert sha(receipt.with_name('request.json.gz')) == request['request_sha256']
            assert sha(receipt.with_name('response.json')) == request['response_sha256']
        totals[item['group']].update(item['counts'])
        totals[item['group']]['effective_markers'] += 1
    for group in GROUPS:
        totals[group]['tasks_with_scoring_repairs'] = len({r['task'] for r in records if r['group'] == group})
        assert dict(totals[group]) == acceptance['scoring_repairs'][group]
    return totals, records


def scoring_repair_section(acceptance):
    totals, records = scoring_repair_provenance(acceptance)
    lines = ['## 评分修复与有效结果来源', '',
        '本节统计最终有效评分marker及其已保存请求／原答，独立于后文14份推理选择侧记。未形成有效marker的运行尝试不冒充已完成修复。复用的有效原答不再询问；有完整原答但缺True/False终判的格式替代不作为第二票，不与原无终判答案平均或投票。原始答案、错误记录和有效修复结果分别保留。', '',
        '| 组别 | 有效修复会话 | 复用有效原答 | 无终判格式替代 | 必要首次QA | 其他必要首调 | 授权补发旧无答 | choice／无choice修复请求 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for group in GROUPS:
        c = totals[group]
        lines.append('| ' + ' | '.join([LABELS[group]] + [str(c[k]) for k in
            ('tasks_with_scoring_repairs','reused_original_answers','format_nonverdict_replacements','necessary_first_questions','other_necessary_first_calls','authorized_unanswered_resends')] +
            [f"{c['true_false_choice_requests']}／{c['unconstrained_requests']}"]) + ' |')
    lines += ['', '计数单位分别为会话、原答／问题、请求；必要首次QA若自身又出现已保存的格式失败，可能同时计入“格式替代”，不能简单相加当作独立问题数。choice仅指实际请求中的True/False选择约束；无choice表示原生首次或恢复请求没有structured_outputs字段。实际请求数量还受原生分支和历史修复方式影响，不替代73轮QA分母或其他原生有效分母。无可核验响应的歧义请求不会由本报告或验收脚本重发。', '',
        '| 组别／任务 | 有效marker与版本 | 有效结果来源 | marker SHA256 |',
        '| --- | --- | --- | --- |']
    for item in records:
        lines.append(f"| {LABELS[item['group']]}／`{item['task']}` | `{item['marker']}`／`{item['version']}` | `{item['effective_scores_path']}` | `{item['marker_sha256']}` |")
    alpha2_omni = [r for r in records if r['group']=='alpha2' and r['dataset']=='omni']
    if alpha2_omni:
        lines += ['', 'α=2的Omni有效修复记录如下。原prompt、图片、temperature=0和max_tokens=16保持；仅已保存的无终判格式失败使用True/False choice替代，未询问的问题先按原无choice协议首次调用。', '']
        for item in alpha2_omni:
            c = item['counts']
            lines.append(f"- `{item['task']}`：复用{c['reused_original_answers']}份有效原答，替代{c['format_nonverdict_replacements']}份已保存无终判，必要首次QA{c['necessary_first_questions']}项；实际choice请求{c['true_false_choice_requests']}次、无choice请求{c['unconstrained_requests']}次；版本`{item['version']}`，有效QA结果SHA256为`{item['scores_sha256']}`。")
        lines += ['', '上述格式替代改变的是输出格式约束，不能描述为追加裁判票或完全未经格式修复的自动评分。']
    lines.append('')
    return lines


def validated_inputs(run, global_root):
    acceptance = read(run / 'completion-acceptance-alpha2.json')
    assert acceptance['status'] == 'passed' and acceptance['mode'] == 'four-groups'
    assert acceptance['effective_sessions'] == acceptance['expected_sessions'] == 852
    assert acceptance['expected_input_turns'] == 3496
    assert not acceptance['failures'] and not acceptance['pending_inputs'] and not acceptance['unresolved_tasks']
    assert not any(acceptance['pending_resume_tasks'].values())
    assert acceptance['native_metric_counts'] == {g:75 for g in GROUPS}
    assert acceptance['expected_group_input_turns'] == {g:874 for g in GROUPS}
    for name, expected in acceptance['output_sha256'].items():
        assert sha(run / name) == expected, 'Accepted output identity changed: ' + name
    validation = read(run / 'validation.json')
    assert validation['status'] == 'passed' and not validation['pending_inputs'] and not validation['failed']
    assert all(r['completed_sessions'] == r['expected_sessions'] and r['completed_turns'] == r['expected_turns'] for r in validation['counts'].values())
    inference = read(global_root / 'inference-consolidation-acceptance.json')
    assert inference['status'] == 'passed' and inference['sessions'] == 213 and inference['turns'] == 874
    assert sha(global_root / 'inference-index-alpha2.json') == inference['index_sha256']
    assert read(global_root / 'alpha2-a100-transfer-acceptance.json')['status'] == 'passed'
    summary, paired = read(run / 'native-summary.json'), read(run / 'alpha2-paired-comparisons.json')
    baseline_pairs = read(run / 'paired-comparisons.json')
    alpha2_rows = {r['session']: r['differences'] for r in baseline_pairs['alpha2']['sessions']}
    rows = metrics()
    paired_keys = {r['key'] for r in rows if r['paired']}
    for group in GROUPS:
        assert set(acceptance['native_metric_denominators'][group]) == {r['key'] for r in rows}
        for row in rows:
            value(summary, group, row)
        coverage = [v for k,v in acceptance['coverage'].items() if k.startswith(group + '/')]
        assert sum(v['sessions'] for v in coverage) == 213 and sum(v['input_turns'] for v in coverage) == 874
        omni = summary[group + '/omni/coverage']
        assert omni['status'] == 'complete' and omni['expected_qa_rounds'] == omni['observed_qa_rounds'] == 73
        qa = acceptance['additional_denominators'][group + '/omni']
        assert qa['frozen_questions'] == qa['answered_questions'] == 118
    for reference in ('baseline', 'alpha5', 'alpha10'):
        item = paired['alpha2-minus-' + reference]
        assert set(item['metrics']) == paired_keys and len(item['sessions']) == 213
        assert len({r['session'] for r in item['sessions']}) == 213
        reference_rows = ({sid: {k:0 for k in v} for sid,v in alpha2_rows.items()}
                          if reference == 'baseline' else
                          {r['session']:r['differences'] for r in baseline_pairs[reference]['sessions']})
        for row in item['sessions']:
            a, b = alpha2_rows[row['session']], reference_rows[row['session']]
            assert set(row['differences']) == a.keys() & b.keys()
            assert all(abs(v - (a[k] - b[k])) < 1e-12 for k,v in row['differences'].items())
        for key, metric in item['metrics'].items():
            assert math.isfinite(metric['mean_difference']) and metric['paired_sessions'] > 0
            values = [r['differences'][key.split('/',1)[1]] for r in item['sessions']
                      if r['session'].startswith(key.split('/')[0] + '/') and key.split('/',1)[1] in r['differences']]
            assert len(values) == metric['paired_sessions']
            assert abs(sum(values) / len(values) - metric['mean_difference']) < 1e-10
    counts, repairs = repair_provenance(global_root)
    scoring_repair_provenance(acceptance)
    return summary, paired, acceptance, counts, repairs


def render(run, global_root):
    summary, paired, acceptance, counts, repairs = validated_inputs(run, global_root)
    lines = ['# 优质评测集 α=2 消融实验评分报告', '',
        '## 实验范围', '',
        '比较无干涉、α=2、α=5、α=10四组，每组213会话、874输入轮；共852会话、3496输入轮。旧三组有效分数直接复用，未重新推理或评分。生成式裁判固定Qwen3.8-Flash-Next-FP8 revision `236dfdf285828023ca3bcd3f37366c58a3469b13`，八来源保持各自原生协议。', '',
        '本报告列出75项原生指标和74项同会话配对指标，不合成跨来源总分。↑表示越高越好，↓表示越低越好；数值沿用保存结果，MSE和WEAVE的原生舍入不代表新增有效精度。结果属于本次固定样本与单次推理观察，不构成统计显著性或普遍收益结论。', '',
        '## 输入覆盖与原生分母', '',
        '| 来源 | 每组会话 | 每组输入轮 | 无干涉评分行 | α=2评分行 | α=5评分行 | α=10评分行 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for ds in SOURCES:
        cov = [acceptance['coverage'][g + '/' + ds] for g in GROUPS]
        assert all(c['sessions'] == SESSION_COUNTS[ds] for c in cov)
        lines.append('| ' + ' | '.join([SOURCE_NAMES[ds], str(cov[0]['sessions']), str(cov[0]['input_turns'])] + [str(c['scored_rows']) for c in cov]) + ' |')
    lines += ['', 'MagicBrush仅评各会话末轮，26行对应62输入轮，前36轮不独立计分。LME的440轮表示原生报告覆盖，不等于实际裁判请求数。MSE首次失败后停止后续评分，原生聚合仍以每组7会话为分母；有效执行轮数和跳过后缀另列，不能把跳过当作传输失败，也不能用有效轮数替换原生聚合分母。', '',
        '| 组别 | MSE实际评分轮 | MSE原生跳过后缀 | MICE原生空元数据CC轮 | MICE原生默认CC轮 | Omni QA轮／冻结题 |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for g in GROUPS:
        mse, mice, omni = acceptance['coverage'][g + '/mse'], acceptance['additional_denominators'][g + '/mice'], acceptance['additional_denominators'][g + '/omni']
        lines.append(f"| {LABELS[g]} | {mse['scored_rows']} | {mse['native_skipped_suffix_turns']} | {mice['cc_empty_metadata_native_skip_rows']} | {mice['cc_native_default_rows']} | 73／{omni['frozen_questions']} |")
    lines += ['', 'MICE保留原生CC组合规则：对象／背景不可用时使用原协议剩余分量或默认0.5，仍计入72轮分母；检测或HTTP失败回退不计为有效原生分数。Omni每轮所有冻结问题均正确才记QA=1，再按73轮平均，不能按118个问题或模型请求数替代该分母。背景LPIPS、背景CLIP及前景LPIPS保留区域权重；其他指标保持各自原生尺度。Omni Overall只表示本项目补全QA版本，WEAVE AVG只表示其原生域／维度加权综合分。', '',
        '## 原生指标比较', '',
        '有效分母列依次对应无干涉、α=2、α=5、α=10；四组相同时合并标记。区域权重Σw为原生区域比例权重之和，不是会话数、像素数或注意力测量。', '']
    all_metrics = metrics()
    for ds in SOURCES:
        lines += ['### ' + SOURCE_NAMES[ds], '', '| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |', '| --- | :---: | ---: | ---: | ---: | ---: | --- |']
        for row in [r for r in all_metrics if r['dataset'] == ds]:
            denoms = [denominator(acceptance['native_metric_denominators'][g][row['key']]) for g in GROUPS]
            label = denoms[0] + '（四组相同）' if len(set(denoms)) == 1 else '；'.join(LABELS[g] + '：' + n for g,n in zip(GROUPS,denoms))
            lines.append('| ' + ' | '.join([row['name'],row['direction']] + [display(value(summary,g,row),ds) for g in GROUPS] + [label]) + ' |')
        lines.append('')
    lines += ['## 同会话配对差值', '',
        'Δ为α=2减去对应比较组，括号内n为该项实际配对会话数。负差值对距离或崩溃率可能表示改善；不能一概解释为退化。配对均值先计算同会话差值再按会话平均，与区域加权、逐轮或域聚合的原生列权重不同，因此不必等于两个原生汇总数直接相减。以下不提供未经原协议定义的WEAVE AVG配对值。', '']
    for ds in SOURCES:
        lines += ['### ' + SOURCE_NAMES[ds], '', '| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |', '| --- | :---: | ---: | ---: | ---: |']
        for row in [r for r in all_metrics if r['dataset'] == ds]:
            values = []
            for g in ('baseline','alpha5','alpha10'):
                if row['paired']:
                    p = paired['alpha2-minus-' + g]['metrics'][row['key']]
                    values.append(f"{p['mean_difference']:+.6f} ({p['paired_sessions']})")
                else:
                    values.append('原生未定义')
            lines.append('| ' + ' | '.join([row['name'],row['direction']] + values) + ' |')
        lines.append('')
    lines += scoring_repair_section(acceptance)
    lines += ['## 执行差异与推理修复来源', '',
        'α=2按完整会话平均分配：A100为107会话437轮，A800为106会话437轮。A100沿用既有compatible解析、native sampler和2GiB KV配置，A800沿用原r12解析及双机服务；模型硬件、后端和解析差异不是由α控制的变量。各组使用自己的首次PNG历史，不能把跨端或跨组全部差异单独归因于α。', '',
        'A100有2份纯括号格式修复，原首答、图像及主批次完成记录保留。A800有12份已审阅侧记：4份表示／格式修复、5份人工补充最新图区域、1份保存reasoning候选恢复、1份人工框粗化、1份人工视觉内容恢复。人工补充及内容恢复不能当作原VLM自动选择，也不能视为纯格式修复。', '',
        'LME0009第10轮将两个原框合成粗框，新增面积占原图0–1000归一化坐标平面的18.6875%，包含间隙中的乌龟／背景；新框仍覆盖全部原框，但区域并集扩大，未保持原并集的精确形状。这不是实测attention或离散PNG像素面积。实际最新图有三条鱼，原指令中的“两条鱼”保持不变，此操作不构成语义纠正证据。MSE097第3轮实际最新图没有可见蛋挞，最新图全图框只作上下文；其首答content为空且reasoning候选冲突，恢复明确标记为人工视觉内容恢复，不能宣称唯一恢复原最终答案或定位不存在的蛋挞。', '',
        '历史组也包含各自已记录的格式、人工和内容修复；评分修复及原生QA补全版本按验收证据区分。Omni官方背景CLIP丢弃alpha掩码的问题按原算法保留。单次固定样本差异、工程验收和编辑质量收益属于不同证据层级；本报告不添加显著性、机制或普遍最优强度结论。', '',
        '## 验收与证据索引', '',
        f"生成时间：{datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）。", '',
        f"四组评分根：`{run}`。统一推理与归档根：`{global_root}`。", '',
        '| 文件 | SHA256 |', '| --- | --- |']
    for file in [run/'native-summary.json',run/'paired-comparisons.json',run/'alpha2-paired-comparisons.json',run/'validation.json',run/'completion-acceptance-alpha2.json',global_root/'inference-index-alpha2.json',global_root/'inference-consolidation-acceptance.json',global_root/'alpha2-a100-transfer-acceptance.json']:
        lines.append(f'| `{file}` | `{sha(file)}` |')
    lines += ['', '本报告生成门槛为四组native validation和有效分母验收均passed、852有效会话／3496输入轮、无未解决任务／输入／续跑项，且α2统一推理213／874与A100迁入验收passed。模型退出、GPU回收及定时跟进停止状态由主agent的终态资源回执另行报告，本报告不据评分文件推断实时资源状态。', '']
    return '\n'.join(lines), dict(native_metrics=75,paired_metrics=74,
        inference_repairs={s:dict(c) for s,c in counts.items()},inference_repair_evidence=repairs,
        scoring_repairs=acceptance['scoring_repairs'],scoring_repair_markers=len(acceptance['scoring_repair_evidence']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--global-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    text, receipt = render(args.run.resolve(), args.global_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(text)
    print(json.dumps(dict(status='exported',output=str(args.output),sha256=sha(args.output),**receipt),ensure_ascii=False))


if __name__ == '__main__':
    main()

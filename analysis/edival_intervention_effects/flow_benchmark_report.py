"""Complete-IF engineering throughput and score compatibility; no production approval."""
import argparse
from pathlib import Path
import statistics as py_statistics
from .common import *


def describe(r):
    diffs=r.get('differences',[])
    completed='images_per_hour' in r
    return dict(concurrency=r['concurrency'],status=r['status'],images=r.get('images'),
        images_per_hour=r.get('images_per_hour'),seconds=r.get('seconds'),
        IF_disagreements=sum('IF' in d['differences'] for d in diffs) if completed else None,
        branch_input_disagreements=sum(any(x=='branch_call_count' or x.startswith(('input:','sampling:','prompt_tokens:'))
            for x in d['differences']) for d in diffs) if completed else None,
        strict_difference_sessions=len(diffs) if completed else None,
        peak_gpu_memory_bytes=r.get('device_telemetry',{}).get('peak_gpu_memory_bytes'),error=r.get('error'))


def publish(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);m=manifest(root);source=root/'benchmark/full_flow_curve/card_0'
    raw=read(source/'flow_curve_summary.json')
    assert raw['manifest_sha256']==sha(root/'manifest.json')
    curves=[describe(r) for r in raw['curves']];assert {r['concurrency'] for r in curves}==set(range(1,33))
    curves.sort(key=lambda r:r['concurrency']);repeats=[]
    for r in raw['repeats']:
        ts=[describe(t) for t in r['trials']]
        repeats.append(dict(concurrency=r['concurrency'],median_images_per_hour=r['images_per_hour'],trials=ts))
    best=max((r for r in repeats if r['median_images_per_hour'] is not None),key=lambda r:r['median_images_per_hour'])
    baseline=next(r for r in repeats if r['concurrency']==1)['median_images_per_hour']
    dest=root/'flow_benchmark_report';dest.mkdir(exist_ok=False)
    summary=dict(status='engineering_only',production_configuration_selected=False,
        manifest_sha256=sha(root/'manifest.json'),raw_summary=bound(source/'flow_curve_summary.json'),
        curves=curves,repeats=repeats,raw_fastest_concurrency=best['concurrency'],
        raw_fastest_median_images_per_hour=best['median_images_per_hour'],speedup=best['median_images_per_hour']/baseline,
        runtime=runtime_identity(),at=now())
    write(dest/'summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.bbox':'tight'})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.3));xs=[r['concurrency'] for r in curves]
    rates=[r['images_per_hour'] if r['images_per_hour'] is not None else float('nan') for r in curves]
    axes[0].plot(xs,rates,'o-',markersize=3,color='#457b9d',label='Initial complete-IF pass')
    for r in repeats:
        values=[t['images_per_hour'] for t in r['trials'] if t['images_per_hour'] is not None]
        if len(values)==3:
            axes[0].vlines(r['concurrency'],min(values),max(values),color='#e76f51',lw=2)
            axes[0].scatter(r['concurrency'],r['median_images_per_hour'],color='#e76f51',zorder=3)
    axes[0].set(xlabel='Concurrent task limit (1–32)',ylabel='Completed IF images / hour',title='Detector, crops, dependent requests and evidence I/O')
    axes[0].legend(fontsize=8)
    axes[1].bar(xs,[r['strict_difference_sessions'] or 0 for r in curves],color='#adb5bd',label='Any strict replay difference')
    axes[1].bar(xs,[r['IF_disagreements'] or 0 for r in curves],color='#e76f51',label='Final IF disagreement')
    axes[1].set(xlabel='Concurrent task limit (1–32)',ylabel='Sessions / 36',title='Compatibility against frozen third-turn evidence');axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xticks(range(1,33,2));ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(dest/'full_if_throughput.png',dpi=200);fig.savefig(dest/'full_if_throughput.pdf');plt.close(fig)
    lines=['# 裁判完整IF流程批处理工程测试','',
        '每种第三轮编辑类型最多4个固定原生对照样本，共36会话。完整流程包括GroundingDINO、裁剪、多阶段裁判调用及证据落盘。只做工程测量，不替换原生首答或写入正式干预评分。',
        '',f"单次初测覆盖1–32全部整数并发；初测吞吐前三档及B1各复测3次。原始计时复测最高为B{best['concurrency']}，中位数{best['median_images_per_hour']:.2f}张/小时，B1为{baseline:.2f}张/小时，相对{best['median_images_per_hour']/baseline:.3f}倍。此处尚未赋予生产配置资格。",'',
        '![完整IF工程吞吐](full_if_throughput.png)','',
        '## 单次初测','',
        '| 并发 | 张/小时 | 最终IF差异会话 | 调用分支／输入差异会话 | 任意严格复现差异会话 | 设备采样峰值/GiB |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in curves:
        if r['images_per_hour'] is None:lines.append(f"| {r['concurrency']} | failed | NA | NA | NA | NA |")
        else:lines.append(f"| {r['concurrency']} | {r['images_per_hour']:.2f} | {r['IF_disagreements']} | {r['branch_input_disagreements']} | {r['strict_difference_sessions']} | {r['peak_gpu_memory_bytes']/2**30:.2f} |")
    lines+=['','## 三次计时复测','','| 并发 | 中位数／张每小时 | 三次吞吐 | 三次最终IF差异会话 |','| ---: | ---: | --- | --- |']
    for r in repeats:
        ts=r['trials'];rates=', '.join('failed' if t['images_per_hour'] is None else f"{t['images_per_hour']:.2f}" for t in ts)
        lines.append(f"| {r['concurrency']} | {r['median_images_per_hour']} | {rates} | {[t['IF_disagreements'] for t in ts]} |")
    lines+=['','## 适用范围','',
        '严格复现差异包含回答token、理由或其他分支差异，与最终IF差异分别计数。即使部分会话最终IF相同，也不能直接声明全部生成样本的评分不受batch影响。',
        '请求层256条测试已观察到个别并发度的YES／NO翻转，因此不能仅凭吞吐选择生产设置。用户已批准仅YES／NO大小写与句末标点容差；请求层其他文本差异仍阻止B2–32进入生产。各卡实际验收及正式运行状态以production/配置和最终回执为准。',
        '',f"输入manifest SHA256：`{summary['manifest_sha256']}`。原始逐次首答、batch映射及结果保留在服务器benchmark/full_flow_curve/card_0/。"]
    (dest/'裁判完整IF流程测试.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args();publish(a.output)

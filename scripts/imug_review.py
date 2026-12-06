#!/usr/bin/env python3
"""Publish hash-bound within-group B1/batch comparison pages on host 0."""
import argparse,html,json
from pathlib import Path
from lance_mice.imug_data import read,write,sha

def publish(root,group,comparisons):
    pairs=[];files={};rows=[]
    for path in comparisons:
        ev=read(path)
        for pair in ev['pairs']:
            if f'/{group}/turn_' not in pair['request_key']:raise ValueError('Wrong review group')
            pair={**pair,'performance':ev['candidate_performance']};pairs.append(pair)
    if not pairs:raise ValueError('Empty review')
    pairs.sort(key=lambda p:(-p['mae'],p['request_key']))
    for i,p in enumerate(pairs):
        images=[]
        for which,label in [('reference','单请求 B1'),('candidate',f"候选 B{p['performance']['batch_size']}")]:
            path=Path(p[which]).resolve()
            if not path.is_relative_to(root.resolve()) or sha(path)!=p[which+'_sha256']:raise ValueError('Review asset identity')
            url=f'/review-image/{group}/{i}/{which}.png';files[url]=dict(path=str(path),sha256=sha(path))
            images.append(f'<figure><figcaption>{label}</figcaption><a href="{url}"><img loading="lazy" src="{url}" alt="{label}"></a></figure>')
        perf=p['performance']
        physical=perf.get('nvml_min_free_gib')
        memory='NVML 未覆盖该次完整执行' if physical is None else f'NVML 最小空闲 {physical:.2f} GiB'+('（低于 4 GiB，容量不合格）' if physical<4 else '')
        rows.append(f'<section><h2>{html.escape(p["request_key"])}</h2><p>MAE {p["mae"]:.3f}/255 · RMSE {p["rmse"]:.3f} · 最大通道差 {p["max_abs"]:.0f} · 变化像素 {p["changed_pixel_fraction"]:.2%}</p><p>端到端 {perf["images_per_hour"]:.1f} 图/小时 · PyTorch 峰值保留 {perf["peak_reserved_gib"]:.2f} GiB · {memory}</p><div class="pair">'+''.join(images)+'</div></section>')
    body='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lance '+group+'组批处理数值差异</title><link rel="stylesheet" href="/review.css"><main><h1>Lance '+group+'组批处理数值差异</h1><p>输入历史、指令和随机种子固定。按 MAE 从大到小排列，首项为最大差异；这些图片仅属于工程验证。比较同一组的单请求和 batch，不进行 A／B 并排展示。</p>'+''.join(rows)+'</main></html>'
    write(root/f'review_{group}.json',dict(group=group,html=body,files=files,pairs=pairs),replace=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--group',choices=['A','B'],required=True);p.add_argument('comparisons',type=Path,nargs='+');a=p.parse_args();publish(a.root,a.group,a.comparisons)

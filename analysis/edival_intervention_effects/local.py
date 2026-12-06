"""Local-scope production qualification, simultaneous IF intervals and matrices."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .common import *

def simultaneous_intervals(deltas,weights):
    """Shared original-image bootstrap, unstudentized maximum absolute deviation."""
    d=np.asarray(deltas,float)
    if not np.isfinite(d).all() or weights.shape[1]!=d.shape[0]:raise ValueError('IF pairs must be complete')
    means=d.mean(axis=0);draws=(weights@d)/weights.sum(axis=1)[:,None]
    cutoff=float(np.quantile(np.max(np.abs(draws-means),axis=1),.95))
    return means,cutoff,np.stack([means-cutoff,means+cutoff],axis=1)

def augment(root,m,summary,rows,weights):
    from .statistics import summarize
    from lance_mice.local_intervention import SCOPES,OBJECTS
    sids=[r['sid'] for r in sorted(m['baselines'],key=lambda r:int(r['sid']))]
    lookup={(r['sid'],r['condition']):r for r in rows}
    ds=np.array([[(lookup[(sid,c)]['if_score']-lookup[(sid,c)]['baseline_if'])*100 for c in CONDITIONS] for sid in sids])
    means,cutoff,intervals=simultaneous_intervals(ds,weights)
    summary['simultaneous_if']=dict(method='shared cluster bootstrap maximum absolute centered deviation',
        family_size=len(CONDITIONS),confidence=.95,cutoff_pp=cutoff,
        intervals={c:intervals[i].tolist() for i,c in enumerate(CONDITIONS)})
    prior=PROJECT/'outputs/intervention_effects/edival_global_t3_a2_v1_effects_v1/summary/summary.json'
    summary['global_reference']=dict(source=bound(prior),conditions=read(prior)['conditions'])
    grouped={};contrasts={}
    metrics=('if',)+CC_KEYS
    global_rows=read(prior.parent/'paired_rows.json')
    gl={(r['sid'],r['condition']):r for r in global_rows}
    def metric(r,k):return r['if_score'] if k=='if' else r['cc'][k]
    for family,scopes in (('steps',list(SCOPES)[:3]),('layers',list(SCOPES)[3:])):
        for obj in OBJECTS:
            cs=[f'{scope}_{obj}_a2' for scope in scopes]
            for k in metrics:
                ids=[i for i,sid in enumerate(sids) if all(metric(lookup[(sid,c)],k) is not None for c in cs)
                     and (k=='if' or all(lookup[(sid,c)]['baseline_cc'][k] is not None for c in cs))]
                subset={}
                for c in cs:
                    vals=[(metric(lookup[(sids[i],c)],k)-(lookup[(sids[i],c)]['baseline_if'] if k=='if' else lookup[(sids[i],c)]['baseline_cc'][k]))*(100 if k=='if' else 1) for i in ids]
                    subset[c]=summarize(vals,weights[:,ids])
                grouped[f'{family}:{obj}:{k}']=dict(n=len(ids),conditions=subset)
                for a,b in ((cs[0],cs[1]),(cs[0],cs[2]),(cs[1],cs[2])):
                    vals=[(metric(lookup[(sids[i],a)],k)-metric(lookup[(sids[i],b)],k))*(100 if k=='if' else 1) for i in ids]
                    contrasts[f'{a}-{b}:{k}']=summarize(vals,weights[:,ids])
            for c in cs:
                for k in metrics:
                    oldc=f'{obj}_a2'
                    ids=[i for i,sid in enumerate(sids) if metric(lookup[(sid,c)],k) is not None and metric(gl[(sid,oldc)],k) is not None]
                    vals=[(metric(lookup[(sids[i],c)],k)-metric(gl[(sids[i],oldc)],k))*(100 if k=='if' else 1) for i in ids]
                    contrasts[f'{c}-global:{k}']=summarize(vals,weights[:,ids])
    summary['three_segment_common_valid']=grouped
    summary['exploratory_paired_contrasts']=contrasts

def publish(root,m,s,rows):
    from lance_mice.local_intervention import SCOPES,OBJECTS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw
    root=Path(root);dest=root/'report';dest.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.bbox':'tight'})
    metrics=[('delta_if_pp','Delta IF (percentage points)'),('object_dinov3_consistency_mean','Delta object DINOv3'),
             ('background_dinov3_consistency','Delta background DINOv3'),('mae','Mean RGB MAE (0-255)')]
    def value(c,k):
        v=s['conditions'][c]
        return v[k]['mean'] if k in ('delta_if_pp','mae') else v['cc'][k]['delta']['mean']
    for family,scopes in [('steps',list(SCOPES)[:3]),('layers',list(SCOPES)[3:])]:
        fig,axes=plt.subplots(2,2,figsize=(13,7))
        for ax,(k,title) in zip(axes.flat,metrics):
            a=np.array([[value(f'{scope}_{obj}_a2',k) for obj in OBJECTS] for scope in scopes],float)
            extent=max(float(np.nanmax(np.abs(a))),1e-8)
            im=ax.imshow(a,cmap='viridis' if k=='mae' else 'RdBu_r',vmin=0 if k=='mae' else -extent,vmax=extent,aspect='auto')
            ax.set_xticks(range(7),list(OBJECTS));ax.set_yticks(range(3),scopes);ax.set_title(title)
            for i in range(3):
                for j in range(7):
                    label='NA' if not np.isfinite(a[i,j]) else f'{a[i,j]:.2f}' if k in ('delta_if_pp','mae') else f'{a[i,j]:.4f}'
                    if k=='delta_if_pp':
                        ci=s['simultaneous_if']['intervals'][f'{scopes[i]}_{list(OBJECTS)[j]}_a2']
                        if ci[0]>0 or ci[1]<0:label+='*'
                    ax.text(j,i,label,ha='center',va='center',fontsize=9)
            fig.colorbar(im,ax=ax,shrink=.75)
        fig.suptitle('Fixed-history turn 3; * IF simultaneous 95% interval excludes zero')
        fig.tight_layout();fig.savefig(dest/f'{family}_matrix.png',dpi=200);fig.savefig(dest/f'{family}_matrix.pdf');plt.close(fig)
    fields=['condition','mae','delta_if_pp','if_ci_low','if_ci_high','simultaneous_low','simultaneous_high','repair','damage','object_cc','background_cc','object_n','background_n']
    with (dest/'condition_summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for c,v in s['conditions'].items():
            ci=v['delta_if_pp']['ci95'];si=s['simultaneous_if']['intervals'][c]
            w.writerow(dict(condition=c,mae=v['mae']['mean'],delta_if_pp=v['delta_if_pp']['mean'],if_ci_low=ci[0],if_ci_high=ci[1],
                simultaneous_low=si[0],simultaneous_high=si[1],repair=v['transitions']['01'],damage=v['transitions']['10'],
                object_cc=v['cc'][CC_KEYS[0]]['delta']['mean'],background_cc=v['cc'][CC_KEYS[1]]['delta']['mean'],
                object_n=v['cc'][CC_KEYS[0]]['paired'],background_n=v['cc'][CC_KEYS[1]]['paired']))
    bykey={r['key']:r for r in m['records']};cases=dest/'cases';cases.mkdir()
    for i,c in enumerate(s['cases']):
        r=bykey[c['key']];images=[]
        for k in ('original','previous','native','target'):
            with Image.open(r[k]['path']) as im:images.append(im.convert('RGB'))
        delta=np.abs(np.asarray(images[2],dtype=np.int16)-np.asarray(images[3],dtype=np.int16)).mean(2)
        images.append(Image.fromarray((plt.get_cmap('inferno')(np.clip(delta/64,0,1))[:,:,:3]*255).astype('uint8')))
        canvas=Image.new('RGB',(2560,600),'white');draw=ImageDraw.Draw(canvas)
        import textwrap
        title=f"{r['key']} | {c['reason']} | {r['annotation']['instruction']}"
        for j,line in enumerate(textwrap.wrap(title,230)[:4]):draw.text((8,5+j*15),line,fill='black')
        for j,(im,label) in enumerate(zip(images,('I0 original','I2 fixed history','Native I3','Local intervention I3','RGB difference 0..64'))):
            draw.text((j*512+8,66),label,fill='black');canvas.paste(im,(j*512,88))
        canvas.save(cases/f'{i:03d}_{r["sid"]}_{r["condition"]}.png')
    lines=['# EdiVal第三轮局部位置干预效果分析','',
        '42条件各572项，共24,024项。固定前两轮历史，复用原生第三轮图像与首次评分。',
        '', '## 去噪步骤与模型层效果','', '![去噪步骤效果](steps_matrix.png)','','![模型层效果](layers_matrix.png)','',
        'IF星号表示42项同时区间不跨0；CC与位置间比较为探索性分析。完整数值见condition_summary.csv及服务器summary/summary.json。','',
        '## 指令完成率与内容一致性','',
        '| 条件 | ΔIF百分点 | 边际95%区间 | 同时95%区间 | 修复 | 破坏 | 对象ΔCC／n | 背景ΔCC／n | MAE |',
        '| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: |']
    def fmt(v):return 'NA' if v is None else f'{v:.5f}'
    for c,v in s['conditions'].items():
        o,b=[v['cc'][k] for k in CC_KEYS[:2]]
        lines.append(f"| {c} | {v['delta_if_pp']['mean']:.3f} | {v['delta_if_pp']['ci95']} | {s['simultaneous_if']['intervals'][c]} | {v['transitions']['01']} | {v['transitions']['10']} | {fmt(o['delta']['mean'])}／{o['paired']} | {fmt(b['delta']['mean'])}／{b['paired']} | {v['mae']['mean']:.3f} |")
    lines+=['','## 整体增强参照','', '| 对象 | 整体ΔIF百分点 | 对象ΔCC | 背景ΔCC |','| --- | ---: | ---: | ---: |']
    for obj in OBJECTS:
        v=s['global_reference']['conditions'][obj+'_a2']
        lines.append(f"| {obj} | {v['delta_if_pp']['mean']:.3f} | {fmt(v['cc'][CC_KEYS[0]]['delta']['mean'])} | {fmt(v['cc'][CC_KEYS[1]]['delta']['mean'])} |")
    lines+=['','## 统计设置与解释边界','',
        '原图RGB哈希分组，5000次共享配对bootstrap，种子20261019；IF同时区间采用42条件最大绝对中心化偏差。区间不包含裁判误差。',
        'CC保留官方门控、空值及双方共同有效分母；三段共同子集、单侧有效、修复／破坏率、编辑类型和生成方式分组见完整数值。',
        '六个局部范围各360个步骤×层位置；整体为1080个位置，差异兼有位置和作用次数。未新增全量FP32对照，变化仍包含计算路径影响。',
        '局部效果不能相加，也不能推断步骤与层的交互。IF、CC、MAE分别衡量当前编辑、一致性和像素变化；结果不构成遗忘机制或跨轮收益证据。',
        '扫描中表现最好的位置仅作后续独立验证候选。', '', '## 证据来源','',f"输入清单SHA256：`{sha(root/'manifest.json')}`。逐项首答、图像和案例留服务器。"]
    (dest/'分析结果.md').write_text('\n'.join(lines)+'\n')

def qualify_main():
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--card-check',action='store_true');p.add_argument('--attempt',default='')
    a=p.parse_args();m=manifest(a.output)
    from .scoring import Judge
    from .benchmark import run_packets,run_flow
    from .compatibility import acceptance_policy
    folder=a.output/'benchmark'/f'card_{a.shard}';folder.mkdir(parents=True,exist_ok=False)
    write(folder/'manifest.json',dict(official_source=m['official_source'],model_root=m['model_root']))
    judge=Judge(m,folder,a.gpu,1);judge.policy=acceptance_policy(a.output)
    try:
        packets=run_packets(judge,m,1,folder/'requests_b1')
        flow=run_flow(judge,m,1,folder/'flow_b1')
        if packets['status']!='passed' or flow['status']!='passed':raise RuntimeError('B1 replay incompatible; production blocked')
        selection=folder/'selection.json'
        write(selection,dict(status='passed',concurrency=1,policy='Reuse accepted B1; replay requests and full IF only',
            packets=bound(folder/'requests_b1/result.json'),flow=bound(folder/'flow_b1/summary.json')))
        write(a.output/'production'/f'card_{a.shard}.json',dict(status='passed',concurrency=1,
            manifest_sha256=sha(a.output/'manifest.json'),acceptance_policy=acceptance_policy(a.output),selection=bound(selection)))
    finally:judge.close()

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import *


def publish(root,m,s,rows,charts_only=False):
    if len(CONDITIONS)>7:
        from .local import publish
        return publish(root,m,s,rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);report=root/'report';report.mkdir(parents=True,exist_ok=charts_only)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.bbox':'tight'})
    colors=plt.get_cmap('tab10').colors
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(report/f'{name}.png',dpi=200);fig.savefig(report/f'{name}.pdf');plt.close(fig)
    groups=[[r['mae'] for r in rows if r['condition']==c] for c in CONDITIONS]
    fig,ax=plt.subplots(figsize=(9,4));ax.boxplot(groups,tick_labels=CONDITIONS,showfliers=True)
    ax.set(ylabel='RGB MAE (0–255)',title='Paired pixel differences against native turn 3');save(fig,'pixel_distribution')
    fig,ax=plt.subplots(figsize=(9,4));bottom=np.zeros(7)
    for label,col in zip(('01','10','11','00'),('#2a9d8f','#e76f51','#457b9d','#adb5bd')):
        values=np.array([s['conditions'][c]['transitions'][label] for c in CONDITIONS])
        ax.bar(CONDITIONS,values,bottom=bottom,label=label,color=col);bottom+=values
    ax.set(ylabel='Sessions',title='Native → intervention IF transitions');ax.legend(ncol=4);save(fig,'if_transitions')
    fig,axes=plt.subplots(2,4,figsize=(14,7),sharey=True)
    for ax,c in zip(axes.flat,CONDITIONS):
        selections=[];labels=[]
        for label in ('01','10','11','00'):
            values=[r['mae'] for r in rows if r['condition']==c and f"{r['baseline_if']}{r['if_score']}"==label]
            if values:selections.append(values);labels.append(f'{label}\n(n={len(values)})')
        ax.boxplot(selections,tick_labels=labels,showfliers=True);ax.set(title=c,ylabel='RGB MAE (0–255)')
    axes.flat[-1].set_visible(False)
    fig.suptitle('Pixel difference by native → intervention IF transition');fig.tight_layout();save(fig,'mae_by_transition')
    fig,ax=plt.subplots(figsize=(8,5))
    xs=[];ys=[];zs=[]
    for c in CONDITIONS:
        v=s['conditions'][c];x=v['mae']['mean'];y=v['delta_if_pp']['mean'];ci=v['delta_if_pp']['ci95']
        xs.append(x);ys.append(y);zs.append(v['cc']['background_dinov3_consistency']['delta']['mean'])
        ax.vlines(x,ci[0],ci[1],color='#555555',linewidth=1)
        ax.annotate(c,(x,y),xytext=(-8,5) if c=='T2_a2' else (5,5),
            ha='right' if c=='T2_a2' else 'left',textcoords='offset points',fontsize=9)
    from matplotlib.colors import TwoSlopeNorm
    extent=max(max(abs(x) for x in zs if x is not None),1e-6)
    points=ax.scatter(xs,ys,c=zs,cmap='coolwarm',norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent),s=65,zorder=3)
    fig.colorbar(points,ax=ax,label='Paired Δ background DINOv3')
    ax.axhline(0,color='gray',lw=1);ax.set(xlabel='Mean RGB MAE (0–255)',ylabel='Δ turn-3 IF (percentage points)',title='Pixel change, IF benefit and content preservation')
    save(fig,'pixel_if_joint')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,k,title in zip(axes,CC_KEYS[:2],('Object DINOv3','Background DINOv3')):
        ds=[s['conditions'][c]['cc'][k]['delta'] for c in CONDITIONS]
        for i,(c,d) in enumerate(zip(CONDITIONS,ds)):
            if d['mean'] is not None:
                ci=d['ci95'];ax.errorbar(i,d['mean'],yerr=[[d['mean']-ci[0]],[ci[1]-d['mean']]],fmt='o',color=colors[i],capsize=3)
        ax.set_xticks(range(7),CONDITIONS,rotation=30);ax.axhline(0,color='gray',lw=1);ax.set(title=title,ylabel='Paired Δ consistency')
    save(fig,'cc_differences')
    if charts_only:return
    # Deterministic case assets stay on the server.
    bykey={r['key']:r for r in m['records']};case_dir=report/'cases';case_dir.mkdir()
    for index,case in enumerate(s['cases']):
        r=bykey[case['key']]
        import textwrap
        images=[]
        for field in ('original','previous','native','target'):
            with Image.open(r[field]['path']) as im:images.append(im.convert('RGB'))
        delta=np.abs(np.asarray(images[2],dtype=np.int16)-np.asarray(images[3],dtype=np.int16)).mean(axis=2)
        images.append(Image.fromarray((plt.get_cmap('inferno')(np.clip(delta/64,0,1))[:,:,:3]*255).astype('uint8')))
        canvas=Image.new('RGB',(2560,600),'white');draw=ImageDraw.Draw(canvas)
        title=f"{r['key']} | {case['reason']} | turn 3: {r['annotation']['instruction']}"
        for j,line in enumerate(textwrap.wrap(title,width=230)):draw.text((8,5+15*j),line,fill='black')
        for j,(im,label) in enumerate(zip(images,('I0 original','I2 fixed previous turn','Native I3 control','Intervention I3','RGB difference; scale 0..64'))):
            draw.text((j*512+8,66),label,fill='black');canvas.paste(im,(j*512,88))
        canvas.save(case_dir/f'{index:03d}_{r["sid"]}_{r["condition"]}.png')
    def number(v,d=3):return 'NA' if v is None else f'{v:.{d}f}'
    def ci(v,d=3):return 'NA' if v['ci95'] is None else f"[{number(v['ci95'][0],d)}, {number(v['ci95'][1],d)}]"
    lines=['# 第三轮 Attention 干预效果分析','',
        f"批次 `{RUN}`；七条件各572项，共4004项。原生对照第三轮 IF 为 {sum(b['if_score'] for b in m['baselines'])}/572。",
        '', '## 分析设置','',
        '固定原生前两轮历史，仅比较第三轮。像素 MAE 为0–255量纲；IF为当轮指令完成率。CC沿用官方原图到第三轮的门控和对象注释。',
        f"按原始输入RGB哈希分组，共{s['bootstrap']['groups']}组，5000次配对分组bootstrap，种子20261019，所有条件共享抽样。区间表示样本构成的不确定性，不包括裁判校准误差。",'',
        '## 像素差异与指令完成率','',
        '| 条件 | MAE均值 | 中位数 | P90 | IF | ΔIF／百分点 | 95%区间 | 修复0→1 | 破坏1→0 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |']
    for c in CONDITIONS:
        v=s['conditions'][c];ma=v['mae'];t=v['transitions']
        lines.append(f"| {c} | {number(ma['mean'])} | {number(ma['median'])} | {number(ma['p90'])} | {number(v['if_intervention']['mean']*100)}% | {number(v['delta_if_pp']['mean'])} | {ci(v['delta_if_pp'])} | {t['01']} | {t['10']} |")
    lines+=['','![像素差异分布](pixel_distribution.png)','','![IF转变](if_transitions.png)','','![像素变化与IF变化](pixel_if_joint.png)','',
        '## 修复与破坏比例','',
        '| 条件 | 原失败修复率 | 95%区间 | 原成功破坏率 | 95%区间 |',
        '| --- | ---: | --- | ---: | --- |']
    for c in CONDITIONS:
        v=s['conditions'][c]
        def percent_interval(x):
            return 'NA' if x['ci95'] is None else f"[{number(x['ci95'][0]*100)}, {number(x['ci95'][1]*100)}]%"
        lines.append(f"| {c} | {number(v['repair_rate']['mean']*100)}% | {percent_interval(v['repair_rate'])} | {number(v['damage_rate']['mean']*100)}% | {percent_interval(v['damage_rate'])} |")
    lines+=['','![IF转变组内像素分布](mae_by_transition.png)','','## 内容一致性与有效覆盖','',
        '| 条件 | 分量 | 共同有效 | 对照单侧有效 | 干预单侧有效 | 双方无效 | 配对ΔCC | 95%区间 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for c in CONDITIONS:
        for k in CC_KEYS:
            v=s['conditions'][c]['cc'][k]
            lines.append(f"| {c} | {k} | {v['paired']} | {v['baseline_only']} | {v['intervention_only']} | {v['neither']} | {number(v['delta']['mean'],5)} | {ci(v['delta'],5)} |")
    lines+=['','![内容一致性差异](cc_differences.png)','',
        '## 七条件共同有效子集','',
        '| 分量 | 共同会话数 | '+' | '.join(CONDITIONS)+' |',
        '| --- | ---: | '+' | '.join(['---:']*7)+' |']
    for k,subset in s['common_valid'].items():
        lines.append(f"| {k} | {subset['n']} | "+' | '.join(number(subset['conditions'][c]['mean'],5) for c in CONDITIONS)+' |')
    lines+=['','数值为相对原生对照的配对差；IF单位为百分点，CC维持官方量纲。完整区间见summary/summary.json。','','## 编辑类型与生成方式分组','']
    for field,label in (('task_type','编辑类型'),('producer','生产机'),('generation_batch','生成batch大小')):
        lines += [f'### {label}','', '| 分组 | '+' | '.join(CONDITIONS)+' |','| --- | '+' | '.join(['---:']*7)+' |']
        categories=sorted({k for c in CONDITIONS for k in s['subgroups'][field][c]},key=str)
        for category in categories:
            cells=[]
            for c in CONDITIONS:
                v=s['subgroups'][field][c].get(category)
                cells.append('NA' if v is None else f"{number(v['delta_if_pp']['mean'])} ({v['delta_if_pp']['n']})")
            lines.append('| '+category+' | '+' | '.join(cells)+' |')
        lines += ['','单元格为ΔIF百分点（有效配对数）；分组为敏感性检查，不构成生成batch或生产机的因果比较。','']
    lines+=['## 条件比较与解释边界','']
    max_change=max(CONDITIONS,key=lambda c:s['conditions'][c]['mae']['mean'])
    best=max(CONDITIONS,key=lambda c:s['conditions'][c]['delta_if_pp']['mean'])
    lines+=[f"平均像素改变量最大的条件为 `{max_change}`，MAE={number(s['conditions'][max_change]['mae']['mean'])}。当轮IF点估计最高的条件为 `{best}`，相对对照变化{number(s['conditions'][best]['delta_if_pp']['mean'])}个百分点。条件排名需要结合区间、修复率、破坏率及CC变化判断。",
        '像素变化衡量逐位置RGB差异，不直接等于语义改变或视觉质量。固定历史第三轮比较不能建立跨轮收益传递；当轮IF和CC均不能直接解释为历史要求保留率。',
        '本批比较同时包含干预实现与计算路径变化，没有单独分离两者。生成方式分组只作描述性敏感性检查，不作为batch的因果效应。',
        '', '## 补充结果与来源','',
        '完整编辑类型、生产机、生成batch分组、七条件共同有效子集、修复率与破坏率及其区间保存在服务器summary/summary.json；逐样本明细为summary/paired_rows.csv。',
        f"输入manifest SHA256：`{sha(root/'manifest.json')}`。工程吞吐测试与正式首答分别保存在benchmark/及work/。案例按预定中位数／最大MAE规则确定，保存在cases/。"]
    (report/'分析结果.md').write_text('\n'.join(lines)+'\n')

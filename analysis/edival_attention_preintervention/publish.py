#!/usr/bin/env python3
"""CPU Noto CJK figures and Chinese fragments; never writes root documents."""
import csv, gzip
from common import *

LABELS={'T1':'指令1','T2':'指令2','T3':'指令3','I0':'原图','I1':'历史生成图1','I2':'历史生成图2'}

def load_table(name):
    p=ROOT/'tables'/name;opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt') as f:return list(csv.DictReader(f))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager,colors
    font=Path('/home/chs/tools/fonts/NotoSansCJKsc-Regular.otf')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                          'font.size':10,'axes.unicode_minus':False,'svg.fonttype':'path'})
    out=read(ROOT/'summaries/outcome.json')['rows'];facts=read(ROOT/'summary_facts.json')
    files=[]
    def save_figure(fig,name):
        for ext in ['png','svg']:
            p=REPORT/f'{name}.{ext}';fig.savefig(p,dpi=190,bbox_inches='tight',pad_inches=.18)
            files.append({'path':p.name,'sha256':sha(p),'bytes':p.stat().st_size})
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),layout='constrained')
    fig.suptitle('图32｜各对象关注量与当轮编辑成败\n成功减失败；误差线为原图组聚类重采样的95%差值区间',fontsize=15)
    for t,ax in enumerate(axes,1):
        rr=[r for r in out if r['turn']==t and r['metric']=='mass' and r['status']=='present']
        for j,r in enumerate(rr):
            x=r['difference_pp'];lo=r['ci95_low_pp'];hi=r['ci95_high_pp']
            # Draw interval directly; percentile CI need not contain point estimate.
            color='#136f63' if lo>0 else '#b85c38' if hi<0 else '#62758c'
            ax.plot([lo,hi],[j,j],color=color,lw=2);ax.scatter([x],[j],color=color,s=40,zorder=3)
        ax.axvline(0,color='#888',lw=.9,ls='--')
        ax.set_yticks(range(len(rr)),[LABELS[r['object']] for r in rr]);ax.invert_yaxis()
        ax.set_title(f'第{t}轮：成功 {facts["success_by_turn"][t-1]} / 失败 {facts["failure_by_turn"][t-1]}')
        ax.set_xlabel('关注量差（百分点）');ax.grid(axis='x',alpha=.2)
    save_figure(fig,'32_success_failure_difference')
    rows=load_table('head_summary.csv.gz')
    for t in [1,2,3]:
        present=[o for o in OBJECTS if any(r['split']=='all' and r['turn']==str(t) and r['object']==o and r['status']=='present' for r in rows)]
        fig,axes=plt.subplots(len(present),5,figsize=(22,3.05*len(present)+1),squeeze=False,layout='constrained')
        fig.suptitle(f'图33{chr(96+t)}｜第{t}轮固定head对象偏好与会话稳定性\n每面板覆盖36层×16头；572会话等权；排名在每会话同层16头内计算',fontsize=16)
        fields=[('mean_mass_percent','实际关注量（%）'),('mean_E','同层相对偏好 E'),
                ('mass_top4_frequency','mass前4频率（%）'),('E_top4_frequency','E前4频率（%）'),('E_gt1_fraction','E>1会话比例（%）')]
        for ri,o in enumerate(present):
            rr=[r for r in rows if r['split']=='all' and r['turn']==str(t) and r['object']==o]
            for ci,(field,label) in enumerate(fields):
                a=np.full((36,16),np.nan)
                for r in rr:a[int(r['layer'])-1,int(r['head'])-1]=float(r[field]) if r[field] else np.nan
                if ci>=2:a*=100
                ax=axes[ri,ci]
                if ci==1:
                    norm=colors.TwoSlopeNorm(vmin=0,vcenter=1,vmax=max(1.01,float(np.nanmax(a))))
                    im=ax.imshow(a,origin='lower',aspect='auto',cmap='RdBu_r',norm=norm)
                else:
                    im=ax.imshow(a,origin='lower',aspect='auto',cmap='YlGnBu',vmin=0,vmax=100 if ci>=2 else float(np.nanmax(a)))
                ax.set_title(f'{LABELS[o]} · {label}',fontsize=10)
                ax.set(xlabel='固定head编号',ylabel='模型层')
                ax.set_xticks([0,3,7,11,15],['1','4','8','12','16']);ax.set_yticks([0,11,23,35],['1','12','24','36'])
                cb=fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
                if ci==1:
                    cb.set_ticks([0,1,float(np.nanmax(a))]);cb.set_ticklabels(['0','1',f'{np.nanmax(a):.1f}'])
        save_figure(fig,f'33{chr(96+t)}_head_preference_stability_turn{t}')
    write(REPORT/'figure_manifest.json',dict(task_id=TASK,plot_source_sha256=sha(__file__),figures=files,
          font_path=str(font),font_sha256=sha(font),head_panels=60,outcome_panels=3,
          input_sha256={'head_summary':sha(ROOT/'tables/head_summary.csv.gz'),'outcome':sha(ROOT/'tables/outcome.csv')},
          scale='mass panels use their own full-range scale; E panels blue below 1/red above 1; frequency scales fixed 0..100; no clipping'))

def fragments():
    facts=read(ROOT/'summary_facts.json');out=read(ROOT/'summaries/outcome.json')['rows']
    candidates=read(ROOT/'metadata/candidates.json')['candidates'];check=read(ROOT/'validation/independent_selfcheck.json')
    report_link=lambda name:str(REPORT/name)
    table_link=lambda name:str(ROOT/'tables'/name)
    def outcome_table(t,metric):
        rr=[r for r in out if r['turn']==t and r['metric']==metric and r['status']=='present']
        lines=['| 对象 | 成功 n | 失败 n | 成功均值 | 失败均值 | 成功−失败 | 95%差值区间 |',
               '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
        for r in rr:
            lines.append(f'| {LABELS[r["object"]]} | {r["n_success"]} | {r["n_failure"]} | {100*r["mean_success"]:.4f} | {100*r["mean_failure"]:.4f} | {r["difference_pp"]:+.4f} | [{r["ci95_low_pp"]:+.4f}, {r["ci95_high_pp"]:+.4f}] |')
        return '\n'.join(lines)
    a=['## 整体注意力与当轮编辑成败','',
       '本节使用EdiVal全部572会话、1716轮的正式统计。每轮先对30步、36层、16头求均值，复用已验收FP64会话标量，再按当轮官方IF=1与IF=0分组；组内会话等权。每条指令T1、T2、T3及原图I0、历史生成图I1、I2分别保留，整图关注量为ViT与VAE空间token之和，排除图像标记；指令只计实际正文token，排除角色、标签和分隔。尚未出现的对象记为`not_yet_present`，不填零，不计入失败或缺失。','',
       f'三轮的成功/失败分母分别为{facts["success_by_turn"][0]}/{facts["failure_by_turn"][0]}、{facts["success_by_turn"][1]}/{facts["failure_by_turn"][1]}、{facts["success_by_turn"][2]}/{facts["failure_by_turn"][2]}；官方IF缺失、无效、待审及身份不匹配共{facts["IF_excluded"]}轮。逐轮配对同时核对manifest、receipt、原始RGB身份及历史链，评分身份与原汇总一致。路径迁移仅使用既有映射，首次生成和评分证据未改写。','',
       '差值区间采用2000次原图RGB组聚类重采样（固定种子20261013，570组对应572会话）。每次抽取570组，保留同组全部会话，使用同一次抽组同时计算成功均值、失败均值及其差值；三轮也使用同一组抽样。位置和轮次不作为独立样本。以下均值为全部注意力的百分比，差及区间为百分点。','',
       '### 第3轮各对象关注量','',outcome_table(3,'mass'),'',
       '第3轮当前指令T3在成功组的总关注量较高，差为+0.1101百分点，95%区间为[+0.0486,+0.1719]；其他5个对象的区间均跨0。T3按实际正文token数归一后，差为+0.0022百分点/token，区间跨0，说明总份额与每token份额给出的分组描述不同。两者均为关联证据。','',
       f'![图32：各对象关注量与当轮编辑成败]({report_link("32_success_failure_difference.png")})','',
       '**图32｜各对象关注量与当轮编辑成败。** 点为成功减失败，线为95%差值区间；各轮只画当时实际存在的对象。','',
       '### 前两轮各对象关注量','', '**第1轮**','',outcome_table(1,'mass'),'','**第2轮**','',outcome_table(2,'mass'),'',
       '### 文本每token关注量','',
       '每会话先用指令关注量除以该指令实际正文token数，再在IF组内对会话等权平均；不以组均值除以组平均长度。下表均值单位为“全部注意力百分比/token”，差及区间单位为“百分点/token”。','']
    for t in [1,2,3]:a.extend([f'**第{t}轮**','',outcome_table(t,'per_token'),''])
    a.extend(['### 编辑类型构成','',
        '保留编辑类型的成功/失败计数帮助解释分组构成，不据此开展回归、位置成败细分或干预筛选。下表每格为成功/失败会话数。','',
        '| 编辑类型 | 第1轮 | 第2轮 | 第3轮 |','| --- | ---: | ---: | ---: |'])
    edits=load_table('edit_type_counts.csv')
    for typ in sorted({r['edit_type'] for r in edits}):
        vals=[next(r for r in edits if r['edit_type']==typ and r['turn']==str(t)) for t in [1,2,3]]
        a.append('| '+typ+' | '+' | '.join(r['success']+'/'+r['failure'] for r in vals)+' |')
    a.extend(['',
       '这些差值描述当前IF分组与关注分配的关联，不是因果效应。IF只表示当轮官方指令遵循，不等于全部历史要求保持；编辑类型、指令长度和样本构成可能影响差异。各对象、各轮区间未经多重比较校正，不能据区间自动筛选干预格子。','',
       f'完整统计、实际token长度与分母见[成败表]({table_link("outcome.csv")})、[逐轮身份配对表]({table_link("pairing.csv.gz")})及[编辑类型计数]({table_link("edit_type_counts.csv")})。'])
    (REPORT/'outcome_fragment.md').write_text('\n'.join(a)+'\n')
    h=['## 固定注意力头的对象偏好与会话稳定性','',
       '本节固定层1—36、head1—16的身份，每轮保留全部576个head。每会话先平均30步；逐会话计算关注量、相对比例、同层参考及排名，再对会话等权平均。读取的是逐会话已验收head数组，不用全量图谱均值替代稳定性证据。head步骤均值原存为FP32，本次提升至FP64运算，实测存储误差与真实原件复算阈值见验收片段。','',
       '### 实际关注量与同层相对偏好','',
       '令m[l,h,o]为当会话、当轮的步骤平均关注量；D[l,h]=Σo m[l,h,o]只合计当轮已经出现的指令和输入图片，排除当前生成图、图像/生成标记及其他上下文。头内对象分配p=m/D；同层参考b[l,o]=Σh m[l,h,o]/Σh D[l,h]；对象偏好E=p/b。E>1表示该固定头相对同层总体分配更偏向这个对象。先逐会话计算E再平均，不能以平均m或平均p的比值替代。','',
       'D、Σh D或b中任一相关分母≤10⁻⁶时，相应比例无效并报告有效n；真实零m在分母有效时可得到E=0。表中同时报告实际mass，平均mass≤10⁻⁶标为低关注量，避免把极小关注量下的相对偏好解释为强实际读取。文本另报m/实际正文token数。跨模态token不视为功能等价；整图以ViT+VAE空间token质量为主，模态分表仅作补充。','',
       '以第3轮指令1为例，按探索mass选出的L4H3在复核组平均关注量为13.872%，平均E为1.391；按探索E选出的L34H6关注量为0.055%，平均E为42.693。相对偏好高可以出现在实际关注量较低的头中，因此两类名单及两个尺度必须同时保留。','',
       '### 同层排名与会话覆盖','',
       '每会话、每轮、每层分别按mass及E在16个head内排名，统计固定头进入前4的频率。并列跨第4名边界时，剩余名额按并列头平分，例如16头同分各得1/4入选权重；真实零分及无效比例不获得入选权重。若正分有效头不足4，仅保留这些头。mass频率以该对象存在且mass有限的会话为分母，E频率和E>1比例以该头E有效的会话为分母；完整表给出入选权重和、分母、有效n、零质量数及低关注量数。','',
       '图33逐对象展示实际关注量、相对偏好和两种排名频率及E>1覆盖。mass各面板使用自身完整范围，E蓝色低于1、红色高于1；频率色标统一0—100%。表格保留所有轮次和头，图中只展示当时出现的对象。','']
    for t in [1,2,3]:
        name=f'33{chr(96+t)}_head_preference_stability_turn{t}.png'
        h.extend([f'![图33{chr(96+t)}：第{t}轮固定head偏好与稳定性]({report_link(name)})',''])
    h.extend(['### 探索候选与跨组稳定性复核','',
       '沿用已验收metadata/design.json的原图组划分：探索285组/287会话，复核285组/285会话，同原图会话不跨组。先仅使用探索组，按每轮、每对象的平均absolute mass及平均E分别在全部576个固定头中各选4个；并列按层、head升序确定，保存冻结名单及SHA后才读取复核组head。三轮共96条候选记录，包含两类名单之间的重合；完整JSON给出具体层/head、选择分数、有效n和数据版本。','',
       '既有全量描述曾被查看，因此此处称“跨组稳定性复核”，不称全新独立确认。以下列出第3轮名单和固定身份在复核组中的范围；范围覆盖各行4个候选，逐头值和前4频率以完整候选表为准。','',
       '| 对象 | 探索选择依据 | 冻结层-head身份 | 复核平均mass范围（%） | 复核平均E范围 | 复核E有效n范围 |',
       '| --- | --- | --- | ---: | ---: | ---: |'])
    for o in OBJECTS:
        for basis in ['absolute_mass','enrichment']:
            cc=sorted([c for c in candidates if c['turn']==3 and c['object']==o and c['selection_basis']==basis],key=lambda c:c['selection_rank'])
            names='、'.join(f'L{c["layer"]}H{c["head"]}' for c in cc)
            mm=[c['confirmation_mean_mass']*100 for c in cc];ee=[c['confirmation_mean_E'] for c in cc];nn=[c['confirmation_E_n_valid'] for c in cc]
            h.append(f'| {LABELS[o]} | {"absolute mass" if basis=="absolute_mass" else "E"} | {names} | {min(mm):.4f}—{max(mm):.4f} | {min(ee):.3f}—{max(ee):.3f} | {min(nn)}—{max(nn)} |')
    h.extend(['',f'冻结名单SHA256：`{facts["frozen_selection_sha256"]}`。低mass候选{facts["low_mass_candidates"]}条；全部出现对象的无效E记录{facts["E_invalid_present_total"]}条。','',
       '这些候选构成可测试的固定head集合，未命名为记忆头，也未筛选干预矩阵。未来可建议同层、同数量随机head作为干预对照，本次未运行干预。','',
       f'完整[head汇总表]({table_link("head_summary.csv.gz")})、[图像模态分表]({table_link("head_image_components.csv.gz")})及[候选表]({table_link("candidates.csv")})保留每轮、每对象全部固定身份；[候选JSON]({ROOT/"metadata/candidates.json"})保留冻结依据与版本。'])
    (REPORT/'head_fragment.md').write_text('\n'.join(h)+'\n')
    v=['## 分析前准备验收范围','',
       '本次任务仅进行CPU离线分析，未进行新推理、评分或模型干预。EdiVal首次生成采用`lance-history-chat-v1`，本次数值只使用正式`target-token-region-stats-v2`；官方当轮IF采用`edival-official-multipass-v1`。首次生成的v1 attention仅作为历史身份链接保留，未参与数值计算。正式评分来自`sixrun_20261007/experiment/scoring/edival_chat`，未使用早期bare评分。','',
       '配对覆盖572会话1716唯一轮键；实际复验2288张原图/输出图的文件SHA与RGB SHA，并核对历史链、生成协议/指纹、首次生成receipt、v2 receipt、attention来源SHA、派生数组SHA和评分manifest/IF stage/result来源SHA。有效IF共1716轮，分母、总和及各轮编辑类型汇总与原汇总一致；完整首次attention与评分保持原样。','',
       f'0号另用独立公式实现对本机原件9轮真实统计复算，记录逐件来源SHA。FP64 scalar阈值10⁻¹²；原件步骤均值与已验收FP32 head阈值{HEAD_STORAGE_ATOL:g}；原件与保存E阈值2×10⁻⁵，p阈值10⁻⁶。图像空间与正文边界、标记排除、ViT+VAE合并及token分母均复核。完整FP64 scalar archive逐项比较6864个对象轮值一致。','',
       f'全量逐会话p/E有效mask、平均顺序和全头表已由另一套本地实现复核；全部{check["all_head_rows_checked"]}行head汇总、96条探索冻结选择和2000次cluster bootstrap差值区间重算通过，区间最大绝对误差{check["independently_recomputed_CI_max_error_pp"]:.3g}百分点。另覆盖低分母、真实零、无效b和并列边界用例。','',
       '审计包提供全部572会话1716轮的逐会话head输入与派生，含原件source SHA、token counts、cluster/split/id/turn、m、p/E及有效mask；另含FP64 scalar、IF、bootstrap抽组、配对表、冻结名单、候选/汇总表、源码/图/报告SHA清单。1号需用其本机293会话879轮原件独立复算并对比，再独立重算全量聚合及区间。','',
       '**当前状态：`awaiting_peer_audit`。** 本地独立实现属于0号自检，不等于1号独立复核通过。源码和产物最终绑定见`artifact_manifest.json`与`concise_receipt.json`；1号审计结果由指挥端追加验收，不改写首次证据。']
    (REPORT/'validation_fragment.md').write_text('\n'.join(v)+'\n')
    (REPORT/'report_fragment.md').write_text('\n\n'.join((REPORT/name).read_text().rstrip() for name in ['outcome_fragment.md','head_fragment.md','validation_fragment.md'])+'\n')
    # Provide a copy of concise numeric facts beside the fragments for the commander.
    write(REPORT/'summary_facts.json',facts)

if __name__=='__main__':
    plot();fragments()
    print('FIGURES/FRAGMENTS WRITTEN',REPORT)

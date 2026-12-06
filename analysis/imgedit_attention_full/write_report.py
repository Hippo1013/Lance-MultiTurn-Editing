"""Build the reviewed Chinese report directly from accepted server statistics."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from run import *
REPORT=PROJECT/'outputs/attention_reports'/TASK
LOCAL=Path('/Users/hippo/Desktop/research_ws/umm/多轮次图像编辑/exp0/注意力的分析和干预结果/ImgEdit')
def read(name):
 with gzip.open(BASE/'tables'/(name+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def j(p):return json.loads(p.read_text())
def one(rows,**kw):
 found=[r for r in rows if all(str(r.get(k))==str(v) for k,v in kw.items())];assert len(found)==1,(kw,len(found));return found[0]
def pct(x,d=2):return '—' if x is None or x=='' else f'{float(x)*100:.{d}f}%'
def num(x,d=3):return '—' if x is None or x=='' else f'{float(x):.{d}f}'
def ci(r):return f'{pct(r["mean"])}（{pct(r["ci_low"])}—{pct(r["ci_high"])}）'
def table(headers,rows):return '\n|'+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in rows)+'\n'
comp=read('composition_summary');conc=read('concentration_summary');within=read('within_type_summary');traj=read('trajectory_summary');paired=read('paired_summary')
f=j(REPORT/'base/report_facts.json');sf=j(REPORT/'base/semantic_facts.json');sc={r['metric']:r for r in j(ROOT/'summaries/scalar_summary.json')};review=j(ROOT/'summaries/candidate_review.json');variants=j(ROOT/'summaries/window_variants.json');facts=j(ROOT/'summaries/phenomena_facts.json');design=j(ROOT/'metadata/design.json');alloc=j(REPORT/'allocation_revision/facts.json')
def c(cat,t='overall',metric='mass'):return one(comp,table='category_turn',category=cat,generation_turn=t,metric=metric)
def q(role,mod,metric,t='overall',variant='main'):return one(conc,grouping='object_role',object_role=role,modality=mod,generation_turn=t,metric=metric,variant=variant)
def w(typ,older,newer,t=3,metric='older_share'):return one(within,object_type=typ,modality='text' if typ=='text' else 'combined',older_index=older,newer_index=newer,generation_turn=t,metric=metric)
def s(key):return sc[key]
def m(key):return pct(s(key)['mean'])
def v(cid,split='all'):return one(variants['rows'],candidate_id=cid,split=split)
parts=[]
def add(text):parts.append(text.strip()+'\n')
def fig(number,name,caption,folder='base'):
 local={'base':'基础分配','extended':'过程与稳健性','figure13_revision':'过程与稳健性','allocation_revision':'分配偏向'}[folder]
 add(f'![图{number}：{caption}]({LOCAL}/图表/{local}/{name}.png)\n\n**图{number}｜{caption}。**')
add('''# ImgEdit Attention 分析结果

本报告分析ImgEdit全部30个会话、88轮首次推理对应的注意力，沿用EdiVal报告的七项分析、对象分配图表和三维交互视图。所有会话均纳入，不按编辑成败筛选。报告重点比较同一统计口径下的现象方向及其适用范围；不同数据集的绝对数值差异不直接解释为能力差异。

## 主要发现

REVIEWED_FINDINGS

## 数据范围与阅读口径

### 会话范围与对象定义

三个任务类别content_memory、content_understand、version_backtrace各10个会话。第1、2轮各30个会话，第3轮28个；其中两个会话只有两轮。原图按解码RGB身份分组，30个会话对应10个原图组。第1→2轮配对有30个会话，涉及第3轮的配对有28个。

每轮包含30个去噪步骤、36层、16个头，共17,280组观测。每组已经平均正在生成图像的2304个查询位置，描述这些位置合起来把注意力分给哪些Key token。它不包含完整Query×Key空间对应，不能据此定位输出图的哪一块读取了输入图的哪一块。
''')
add(table(['符号或名称','统计对象'],[['T1、T2、T3','第1、2、3条原始指令；身份跨轮保持'],['I0、I1、I2','原图、第1轮生成图、第2轮生成图；均为实际历史图片'],['当前指令、历史指令','相对于本轮的角色；角色变化不改变对象身份'],['正在生成的图','当前去噪中的图像表示，不是标准答案'],['ViT、VAE','同一输入图的两路编码；合计图像份额只包含空间token'],['图像起止标记','非空间token，单独统计并归入其他上下文'],['生成标记','当前图像生成所用的两个标记token']]))
add('''输出尺寸为768×768。ViT为24×24个空间token，VAE为48×48个空间token；两路均归并到8×8空间格，每格分别包含9和36个token。整张输入图共有2880个空间token。EdiVal为512×512、1024个目标查询、每个VAE格16个token；因此两者直接可比较的是相同定义下的描述特征，绝对值还受到分辨率和任务构成影响。

### 平均方式与置信区间

先在每轮内部平均有效生成记录，再在会话内部平均实际存在的轮次，最后对会话等权。含多张历史图的角色先在同一会话、同一轮内平均图片。整体结果不是88轮直接等权：两轮和三轮会话拥有同等最终权重。

总份额中尚不存在的历史类别记为结构性0；每token份额和集中度只在对象存在时计算。不存在的第三轮不补0。跨轮变化先在同一会话、同一对象内配对；单轮均值之间的差异不能替代配对差异。

95%区间使用2000次原图组bootstrap，抽样单位为10个原图组；保留组内会话，再按会话权重求均值。步骤、层、头与同一会话的轮次不作为独立样本。EdiVal有570个原图组，ImgEdit只有10组，本报告的区间和分层结果更容易受个别图像组影响。区间不包括换种子、重复生成或注意力保存精度造成的变化。

### 条件比例与过程图谱

总份额的分母是全部注意力；对象内部比例的分母是该对象获得的关注量；新旧比例的分母是被比较的两个对象合计关注量。三种数值不能混用。非线性指标先在每条记录上计算，再进行过程与会话平均；不能从一张总平均图反推单次熵或新旧比例。

过程图横轴30个去噪步骤、纵轴36层，每格先平均16个头，再平均会话。对象为0的记录在总量中保留；条件比例分母为0时不定义。敏感性分析去掉对象或比较对象合计份额不超过0.0001%的记录。保存为0也不证明数学上的注意力严格等于0。

### 探索与复核划分
''')
add(f"10个原图组按固定哈希划为探索与复核各5组，对应{facts['split_sessions']['exploration']}与{facts['split_sessions']['confirmation']}个会话。涉及第3轮的探索／复核会话数分别为13／15。同原图不跨分组。探索部分选择连续3步×4层窗口，定义冻结后才汇总复核部分细粒度图谱。局部选择规则与EdiVal相同，窗口坐标由ImgEdit探索数据独立确定，不套用EdiVal的坐标。基础总体统计使用全量，因此这里是局部规律复核，不是完全未见数据的独立确认。")
add('## 第一步：注意力总体分配\n\n### 各类对象的总份额')
fig(1,'01_attention_allocation','全部对象的分配及指令部分放大图')
labels=[('current_instruction','当前指令'),('history_instructions','历史指令合计'),('original_image','原图'),('history_images','历史生成图合计'),('target_image','正在生成的图'),('context_other','其他上下文'),('generation_markers','生成标记')]
add(table(['关注对象','第1轮','第2轮','第3轮','会话内轮次平均'],[[label]+[pct(c(cat,t)['mean']) for t in [1,2,3,'overall']] for cat,label in labels]))
add(f"七类构成同一完整分配，合计约100%。正在生成的图平均获得{pct(c('target_image')['mean'])}，当前指令获得{pct(c('current_instruction')['mean'])}。这些数值提供观察与干预的预算基线；token数量、表示功能和组内信息内容不同，不能直接按总量排序语义重要性。")
add('### 每个token的平均份额')
fig(2,'02_token_density','每token份额与相对均匀分配的倍数')
add(f"当前指令每个token平均获得{pct(c('current_instruction',metric='per_token_mass')['mean'],4)}，原图空间token平均获得{pct(c('original_image',metric='per_token_mass')['mean'],4)}。每token总量将token数量影响显式拆开；相对均匀倍数则进一步除以当前全部token等分注意力的基准。上下文增长时，这一基准也会改变。")
add(table(['图像角色','编码','第1轮','第2轮','第3轮'],[[label,mod.upper()]+[pct(one(comp,table='category_modality_turn',category=cat,modality=mod,generation_turn=t,metric='mass')['mean']) for t in [1,2,3]] for cat,label in [('original_image','原图'),('history_images','历史图合计')] for mod in ['vit','vae']]))
add('ViT和VAE的空间token数量不同。整图每token份额使用两路总量除以两路总token数，不简单平均两路每token份额。每token大小依然不是语义价值的校准。')
add('## 第二步：历史对象的跨轮分配\n\n### 同一对象的轨迹')
fig(3,'03_object_trajectories','同一条指令和同一张图片的跨轮轨迹')
tr=[]
for typ,mod,indices in [('text','text',[1,2,3]),('image','combined',[0,1,2])]:
 for index in indices:
  cells=[]
  for t in [1,2,3]:
   rr=[r for r in traj if r['object_type']==typ and r['modality']==mod and r['object_index']==str(index) and r['generation_turn']==str(t) and r['metric']=='mass'];cells.append(pct(rr[0]['mean']) if rr else '—')
  tr.append([('T' if typ=='text' else 'I')+str(index)]+cells)
add(table(['对象','第1轮','第2轮','第3轮'],tr))
add('T1从当前指令转为历史指令，I0始终是同一原图；轨迹保留对象身份。下降同时伴随上下文增长、对象角色变化和新要求加入，不能单凭一条下降曲线推断遗忘。')
fig(4,'04_paired_changes','同一会话内的份额变化分布')
add(table(['对象','跨轮比较','配对平均变化（百分点）','下降会话数'],[[r['object'],f"{r['from']}→{r['to']}",f"{r['mean_pp']:.3f}",f"{r['declining']}/{30 if r['to']==2 else 28}"] for r in f['paired_changes']]))
add('### 同一轮的同类对象比较')
fig(5,'10_within_type_preference','同一轮中较旧与较新对象的分配')
add(table(['比较对象','轮次','较旧总量份额及95%区间','每token调整份额'],[[f"{r['older']} / {r['newer']}",r['turn'],f"{r['older_share_percent']:.2f}%（{r['ci_percent'][0]:.2f}%—{r['ci_percent'][1]:.2f}%）",f"{r['older_density_share_percent']:.2f}%"] for typ in ['text','image'] for r in sf[typ]]))
add(f"第3轮T1和T2都属于历史指令，T1占两者合计的{ci(w('text',1,2))}；I1和I2都属于历史生成图，I1占{ci(w('image',1,2))}。50%只是总量均分参考，不是理想注意力目标。内容、长度、当前任务需求尚未受到实验控制。")
add(table(['第3轮比较','记录等权','去除极小份额','实际关注量加权','每token调整'],[[label]+[pct(w(typ,1,2,metric=metric)['mean']) for metric in ['older_share','older_share_sensitivity','pooled_older_share','older_density_share']] for typ,label in [('text','T1 / T2'),('image','I1 / I2')]]))
add('实际关注量加权先在每个会话内按比较对象的合计量加权，然后对会话等权；它不同于把全数据集的注意力直接相加。两种权重一致时，方向更稳健；不一致时，应把结论限制在明确的平均口径。')
add('## 第三步：对象内部的分布集中度\n\n### 集中度指标')
add(table(['指标','含义','方向'],[['归一化熵','相对于当前支持集的均匀程度','越接近1越均匀'],['前10%元素份额','最受关注的一小部分拿到多少','越高越集中'],['覆盖90%所需元素比例','从高到低累加至90%所需元素','越低越集中']]))
add('前10%向上取整。图片64格取前7格，均匀参考为10.94%；短指令的前1个token也可能超过10%。文本是token分布，图片是区域分布，观察分辨率不同。')
fig(6,'05_concentration_overview','集中程度与匹配支持集的均匀参考')
# Metric names follow the accepted pipeline and are checked when the report runs.
roles=[('current_instruction','text','当前指令'),('history_instruction','text','历史指令'),('original_image','vit','原图ViT'),('original_image','vae','原图VAE'),('history_image','vit','历史图ViT'),('history_image','vae','历史图VAE')]
metric_names=['normalized_entropy','top10pct_share','n90_fraction']
add(table(['对象','归一化熵','前10%元素份额','覆盖90%所需元素比例'],[[label]+[num(one(f['concentration'],role=role,modality=mod,metric=metric)['mean']) if 'entropy' in metric else pct(one(f['concentration'],role=role,modality=mod,metric=metric)['mean']) for metric in metric_names] for role,mod,label in roles]))
add('内部集中说明份额分配不均匀，不表示剩余元素可以安全删除。覆盖90%仍需要相当部分元素；同一支持集的过程均值，也不等于每个Query各自分布的集中度。')
add('### 集中程度的跨轮变化')
fig(7,'06_concentration_turns','跨轮集中程度与极小份额敏感性')
add('实线保留正份额记录，虚线剔除总量不超过0.0001%的记录。两条曲线的差异用于衡量条件化对极小量记录的敏感性。第3轮历史图角色先在会话内平均I1与I2；角色平均和单个对象轨迹需分别阅读。')
add(table(['角色与编码','保存值为0的记录比例','零或极小量记录比例'],[[label,pct(f['low_mass_and_zero'][role+'_'+mod]['zero_mass_fraction']),pct(f['low_mass_and_zero'][role+'_'+mod]['low_mass_fraction'])] for role,mod,label in roles]))
add('### 文本与图片区域示例')
example=f['example'];add(f"示例会话为`{example['session_id']}`第3轮。选择规则是在当前指令、原图和历史图的总量，以及T3、I0两路编码的熵这六项指标上最接近总体中间水平，不根据编辑成败选择。")
fig(8,'07_token_example','示例会话三条指令的token分配')
add(table(['指令','原文','最高片段及内部份额'],[[r['instruction'],r['text'].replace('|','\\|'),f"`{r['peak_piece']}`，{r['peak_percent']:.2f}%"] for r in example['instructions']]))
add('每行在本条指令内归一化。字符来自真实分词offset；高份额词片段不自动等于关键语义。过程平均图可能比单条记录平坦，因为峰值位置会随步骤、层和头改变。')
fig(9,'08_region_example','同一示例的ViT与VAE区域分布')
add('各图自身64格合计100%，原图和两张历史生成图的身份分别保留。这里尚未叠加内容区域标注，固定坐标不等于语义对象。')
add('### 全体样本的空间分布')
fig(10,'09_population_regions','全部会话的平均区域分布')
fig(11,'11_spatial_weighting','记录等权与实际关注量加权的空间分布')
add(table(['角色与编码','左上格：记录等权','左上格：关注量加权','左上最高的对象—轮次比例','对象—轮次数'],[[label]+[f"{sf['spatial'][role+'_'+mod][k]:.2f}%" for k in ['conditional_corner_percent','pooled_corner_percent','conditional_corner_max_record_percent']]+[sf['spatial'][role+'_'+mod]['object_turn_records']] for role,mod,label in roles[2:]]))
add('均匀参考是1/64，即1.5625%。记录等权先在每条生成记录内归一化；关注量加权先累计区域实际量，再除以该对象累计量，之后仍按对象、轮次和会话等权。最后两列为嵌套在30个会话内的描述性计数，不作为独立样本。左上格偏向与图像结束标记分开统计。')
add('原图ViT的左上格在全部88个对象—轮次分布中都是最高格；但历史图ViT只有24.42%，低于EdiVal的83.16%。历史图的左上平均份额仍高于均匀参考，却不再是多数图片的最高格。因此“平均左上偏高”与“多数图片左上最高”必须区分，这也是两套结果的一项明显差异。VAE的左上最高比例约9%—10%，仍没有ViT原图那样普遍的左上最高现象。')
add('### 图像标记的独立分配')
fig(12,'12_image_end_markers','图像结束标记的绝对份额与块内份额')
add(table(['角色与编码','结束标记占全部注意力','结束标记占完整图像缓存块'],[[label]+[f"{sf['image_end_markers'][role+'_'+mod][k]:.4f}%" for k in ['mean_raw_mass_percent','mean_block_share_percent']] for role,mod,label in roles[2:]]))
add('起止标记不是空间区域。完整缓存块的分母包含空间token与对应标记；其块内比例不能与占全部注意力的绝对份额混用。标记在模型处理后也可能承载图片信息，高值本身不证明异常或干预收益。')
add('## 第四步：生成过程中的注意力变化\n\n### 各对象的步骤与层分布')
fig('13a','13a_instruction_allocation','各条指令的过程关注量','figure13_revision')
fig('13b','13b_image_allocation','各张图片的过程关注量','figure13_revision')
add('每条指令、每张图片保留固定身份；尚未出现的对象留空。图片按ViT与VAE分别展开；每张图占两行，各自保留编码身份。相同对象的三轮使用一致色标，便于观察绝对变化；不同对象的色标可能不同，须读取数值。每轮完整覆盖30×36个位置，第1、2、3轮的会话数分别为30、30、28。')
add('### 同类对象的新旧偏向')
fig(14,'14_relative_recency','新旧对象在生成过程中的相对分配','extended')
add('热图显示逐位置的较旧份额，50%表示两者相同。下方过程曲线同时给出记录等权和位置内关注量加权。完整过程的均值可能掩盖局部偏向；局部窗口的强偏向也不能代表整个模型过程。')
add('### 集中程度与具体分布变化')
fig(15,'15_process_concentration','指令与图片内部集中度的过程分布','extended')
fig(16,'16_paired_process','同一对象的跨轮总量、熵与分布变化','extended')
add(f"T1第1→3轮的配对总量变化为{float(s('paired__1_3__T1:delta_mass')['mean'])*100:.3f}个百分点，归一化熵变化为{num(s('paired__1_3__T1:delta_entropy')['mean'],4)}，但具体token分布差异达到{m('paired__1_3__T1:TV')}。这说明集中程度接近并不保证关注相同片段。")
add('分布差异使用总变差距离TV，即同一支持集两条归一化分布绝对差之和的一半。0表示相同，1表示完全分离。比较时保持对象、token身份、步骤、层与头一致，最后进行有效记录与会话平均。它衡量分配形状变化，不是编辑错误率。')
add('### 层与去噪步骤的对象分配偏向\n\n#### 模型层的对象分配')
fig(27,'27_allocation_layers','各对象沿模型层的绝对分配','allocation_revision')
add('每层先平均30步与16个头，再平均会话。图中同时保留T1、T2、T3和I0、I1、I2，避免角色合并后无法判断究竟是哪条历史信息的份额变化。层间差异表示处理位置不同，不能直接命名为不同语义功能。')
add('#### 去噪过程的对象分配')
fig(28,'28_allocation_steps','各对象沿去噪步骤的绝对分配','allocation_revision')
fig(29,'29_allocation_stack','完整注意力预算的去噪过程分配','allocation_revision')
# Exact process payload is also used by the standalone interactive view.
html=(REPORT/'allocation_revision/attention-allocation-3d.html').read_text();raw=html.split('<script type="application/json" id="av-data">')[1].split('</script>')[0];av=json.loads(raw)
add('步骤图先平均36层与16个头，再平均会话。堆叠图的所有类别合计100%；单个对象内部比例不能替代这里的绝对预算。整体步骤趋势仍可能与特定层的趋势不同，需结合联合图阅读。')
add('#### 步骤与层的联合偏向')
fig(30,'30_joint_preference','相对于完整过程基线的新旧分配变化','allocation_revision')
fig(31,'31_pair_budget','各组比较对象的合计绝对关注量','allocation_revision')
add('图30先在每个会话内比较该位置与自身完整过程的两对象分配基线，再对会话平均。正负值表示相对于自身基线的变化，不等于绝对较旧或较新份额。图31给出比较对象的合计预算：比例变化很大但预算很小的位置，不宜与预算高的位置直接等同。方向覆盖与实际差距分别保留。')
add('#### 三维交互视图')
add(f"[对象分配三维视图]({LOCAL}/图表/分配偏向/attention-allocation-3d.html)支持轮次、对象、步骤与层的选择。实际份额模式显示各位置绝对份额，变化模式显示相对本轮平均的百分点变化；下方选中位置始终显示绝对份额，全部对象合计约100%。三维遮挡时可隐藏部分对象；精确比较优先使用平面图或选中位置的数值。交互图读取同一份经过守恒检查的22,680个对象—位置值，未重新计算另一套统计。")
add('## 第五步：注意力头差异与查询参与程度\n\n### 不同注意力头的分配')
fig(17,'17_head_preferences','不同层与注意力头的分配差异','extended')
add('横轴为同一层内16个头、纵轴为36层，先平均步骤，再平均会话。绝对份额、同类比例、空间内部比例及标记份额的分母各不相同，不能直接按跨面板颜色判断强弱。')
fig(18,'18_head_contribution','每个位置排名最强的头对对象关注量的贡献','extended')
add(table(['第3轮对象','最强1个头','最强4个头'],[[label,m(f't3__{g}:top1_head_share'),m(f't3__{g}:top4_head_share')] for g,label in [('T1','历史指令T1'),('T3','当前指令T3'),('I0_vit','原图ViT'),('I0_vae','原图VAE')]]))
add('每个会话、步骤和层分别排名，分母是同层16个头分给该对象的总关注量。均匀参考为6.25%与25%。这里允许头身份随位置和会话改变，不能把最强4个头理解为全模型固定的4个头。')
add(table(['对象','全量中描述性选出的固定层／头','在本层排名第一的平均频率'],[[r['group'],f"第{r['fixed_layer']}层／第{r['fixed_head']}头",pct(r['mean_win_rate'])] for r in facts['stable_heads']]))
add('固定头频率说明部分通道的优势反复出现，但这些身份从全量清单中挑选，未独立复核其功能。它们不能直接命名为“记忆头”。服务器还保留头间同支持集分布差异，区分“头的预算不同”与“头关注的具体元素不同”。')
add('### 查询位置的参与程度')
fig(19,'19_query_participation','有效查询参与程度及其与对象总量的关系','extended')
add('有效参与程度R=均值²／（均值²＋总体标准差²），来自分组Query统计。接近1表示Query间关注量较均匀，较低表示关注量集中于部分Query。它不是实际参与Query数量的比例，也不提供这些Query的空间坐标。')
add(table(['第3轮对象','有效参与程度','去除极小量记录'],[[label,m(f't3__{g}:query_R'),m(f't3__{g}:query_R_sensitivity')] for g,label in [('T1','T1'),('T3','T3'),('I0_vit','I0 ViT'),('I0_vae','I0 VAE')]]))
add('总量与参与广度分别描述预算及其在Query间的分散程度。标准差与分位数不能简单相加，当前保存数据不支持精确恢复ViT＋VAE或全部历史对象合并后的Query离散程度。')
add('## 第六步：图片空间分布与热点变化\n\n### 固定位置与结构标记')
fig(20,'20_spatial_weighting','第3轮原图与历史图的两种空间平均','extended')
fig(21,'21_spatial_markers','左上空间格与图像结束标记的过程分布','extended')
add('图20每个面板自身合计100%，同编码共用色标；图21上排是左上格占空间编码的内部份额，下排是标记占全部注意力的绝对份额。两者既不是同一位置，也没有同一分母。')
vr=v('candidate_3');cv=vr['variants'];case3=one(review['cases'],id='candidate_3')
add(f"原图ViT左上格的探索窗口为第3轮步骤{case3['step_start']+1}—{case3['step_stop']}、层{case3['layer_start']+1}—{case3['layer_stop']}。在全量28个第三轮会话中，记录等权左上份额为{pct(cv['raw_record_equal']['mean'])}，去除极小对象份额后为{pct(cv['raw_record_sensitivity']['mean'])}，按实际关注量加权后为{pct(cv['window_amount_weighted']['mean'])}。")
add(f"同一窗口内，左上格占全部注意力{pct(cv['absolute_numerator']['mean'],4)}，其原图ViT编码合计占{pct(cv['absolute_denominator']['mean'],4)}；{pct(vr['low_record_fraction'])}的记录处于零或极小分母范围。较高的组内百分比不能解释成同样比例的全模型预算。")
add('左上内部份额与结束标记绝对份额在会话间的相关系数，ViT为'+num(facts['spatial_marker_correlations'][0]['session_correlation'],3)+'、VAE为'+num(facts['spatial_marker_correlations'][1]['session_correlation'],3)+'。这些只是不同分母指标之间的描述关系，不构成竞争或替代机制的证据。')
add('### 热点的过程稳定性与跨轮变化')
fig(22,'22_spatial_motion','相邻去噪步骤与跨编辑轮次的区域分布变化','extended')
with np.load(ROOT/'summaries/full_atlas.npz') as z:atlas={k:z[f'mean_{i}'] for i,k in enumerate(z['keys'].tolist())}
motion={mod:float(np.nanmean(atlas[f't3__I0_{mod}:step_motion_TV'])) for mod in ['vit','vae']}
overlap={mod:float(np.nanmean(atlas[f't3__I0_{mod}:step_motion_top7'])) for mod in ['vit','vae']}
add(table(['比较范围','ViT区域TV','VAE区域TV'],[['第3轮原图，相邻去噪步骤',pct(motion['vit']),pct(motion['vae'])],['同一原图，第1→3轮',m('paired__1_3__I0_vit:TV'),m('paired__1_3__I0_vae:TV')],['同一生成图I1，第2→3轮',m('paired__2_3__I1_vit:TV'),m('paired__2_3__I1_vae:TV')]]))
add(f"相邻步骤的前7格成员平均保留{pct(overlap['vit'])}（ViT）和{pct(overlap['vae'])}（VAE）。同一轮内较连续、跨编辑轮次变化更多的方向与EdiVal一致；比较跨度本来不同，不能由此推断变化速度或因果效应。")
add(f"第3轮同一原图两路编码的空间TV为{m('t3__I0:vit_vae_TV')}，前7格重合为{m('t3__I0:vit_vae_top7')}。排除左上格后，剩余63格归一化熵为{num(s('t3__I0_vit:entropy_without_left')['mean'])}（ViT）与{num(s('t3__I0_vae:entropy_without_left')['mean'])}（VAE）。这只是离线重新归一化，未删token或修改模型；不能视为移除左上格的干预效果。")
add('### 代表性图片与指令案例')
fig(23,'23_spatial_cases','真实原图上的区域分布案例','extended')
add('典型、较强与反向案例按冻结局部窗口指标选择，展示范围为第3轮完整过程。原图RGB身份、编码器裁剪范围及网格方向均经过核对。图片叠加只帮助理解固定坐标，未有语义区域标注，不能将热点自动命名为编辑目标、人物或背景。没有符合反向规则的会话时不人为补例。')
fig(24,'24_token_changes','同一原始指令的跨轮token分布','extended')
token=j(REPORT/'figure_facts.json')['token_case'];add(f"会话`{token['session_id']}`按T1第1→3轮TV最接近中位数选取。原文为“{token['instruction']}”。每行是同一条实际分词指令，两种颜色对应记录等权与关注量加权。集中程度接近与具体片段份额不变是不同问题。")
add('## 第七步：会话覆盖、稳健性与候选现象\n\n### 局部规律的复核结果')
fig(25,'25_candidate_confirmation','探索冻结窗口在复核部分的结果','extended')
clabel=['历史指令T1 / T2','历史生成图I1 / I2','原图ViT左上格','原图VAE结束标记']
add(table(['候选','第3轮步骤／层','复核均值及95%区间','全量记录等权','全量关注量加权'],[[label,f"{cc['step_start']+1}—{cc['step_stop']}／{cc['layer_start']+1}—{cc['layer_stop']}",ci(v(cc['id'],'confirmation')['variants']['raw_record_equal']),pct(v(cc['id'])['variants']['raw_record_equal']['mean']),pct(v(cc['id'])['variants']['window_amount_weighted']['mean'])] for label,cc in zip(clabel,review['cases'])]))
add('前三个数值为条件份额，第四个为绝对份额。前三个参考分别是50%、50%、1/64；结束标记非负并不构成异常检验。这里不对成千上万个位置逐格宣布显著，也不把探索得到的窗口当作预先指定的全新假设。复核部分只有5个原图组，应结合全量、个体覆盖和替代权重阅读。')
add('### 平均方式与长度条件')
add(table(['候选','去除极小量后的全量结果','每token调整或对应份额','复核截尾均值'],[[label,pct(v(cc['id'])['variants']['raw_record_sensitivity']['mean']),pct(v(cc['id'])['variants']['density_share']['mean']),pct(v(cc['id'],'confirmation')['variants']['raw_record_equal']['trimmed_mean'])] for label,cc in zip(clabel,review['cases'])]))
add('截尾均值在每端去掉floor(0.05×有效会话数)个会话。本次探索／复核部分均少于20个第三轮会话，每端实际截去0个；因此复核截尾结果与原均值相同，不构成额外的稳健性证据。主结果始终保留全部会话。')
add(table(['T1长度组','第三轮会话数','局部T1较旧份额：记录等权','局部T1较旧份额：关注量加权及95%区间'],[[{'short':'短（≤7）','medium':'中（8—10）','long':'长（>10）'}[r['stratum']],r['n'],pct(r['record_equal']),ci(r['amount_weighted_summary'])] for r in v('candidate_1')['strata']]))
add(f"长度分层使用第3轮T1实际token数，固定三分位切点为{variants['length_cutpoints'][0]:g}与{variants['length_cutpoints'][1]:g}，同长度不拆开。长度与任务类型、内容同时变化，分层结果不能确定长度的因果作用。")
add('历史指令局部窗口同样依赖平均方式：记录等权较旧份额为36.59%，关注量加权为50.84%，局部较新偏向并未在两种权重下共同保留。短、中、长指令组的关注量加权区间均跨50%，不能把局部记录等权结论概括为各条件下都稳定。')
add('### 任务类别与共同三轮会话')
ws=read('within_type_sensitivity');cs=read('composition_sensitivity')
add(table(['样本范围','第3轮会话数','第3轮T1 / T2','第3轮T1 / T2关注量加权','第3轮I1 / I2'],[[label,one(ws,stratum=stratum,object_type='text',modality='text',older_index=1,newer_index=2,generation_turn=3,metric='older_share')['n_valid']]+[ci(one(ws,stratum=stratum,object_type=typ,modality=mod,older_index=1,newer_index=2,generation_turn=3,metric=metric)) for typ,mod,metric in [('text','text','older_share'),('text','text','pooled_older_share'),('image','combined','older_share')]] for stratum,label in [('common_three_turn','共同三轮会话'),('content_memory','content_memory'),('content_understand','content_understand'),('version_backtrace','version_backtrace')]]))
add(table(['样本范围','会话内轮次平均：当前指令','会话内轮次平均：正在生成的图'],[[label]+[pct(one(cs,stratum=stratum,table='category_turn',category=cat,generation_turn='overall',metric='mass')['mean']) for cat in ['current_instruction','target_image']] for stratum,label in [('common_three_turn','共同三轮会话'),('content_memory','content_memory'),('content_understand','content_understand'),('version_backtrace','version_backtrace')]]))
add('第三轮T1 / T2的总量分配在任务间方向不同：content_memory较旧份额65.56%，version_backtrace为39.33%；content_understand记录等权为45.83%，关注量加权为57.39%。总体近均分掩盖了任务构成差异。这是任务分层的描述，不证明类别标签或记忆需求造成了该差异。')
add('共同三轮会话检查用于识别两个短会话的构成影响；第三轮本来就只有这28个会话，故该子集的第三轮结果与主结果相同是必然的。三个任务类别各10个会话，不应把小分层的区间解释成精确的任务间差异检验。')
fig(26,'26_session_coverage','过程位置上较旧份额低于50%的会话覆盖','extended')
add('每格先平均同一会话的有效头，再判断较旧份额是否低于50%，最后计算会话比例。覆盖图表示方向，未要求差距超过1个百分点；局部窗口候选清单的明显偏向比例另使用1个百分点门槛，两者不混用。')
add(table(['候选','典型会话','较强会话','反向会话'],[[label]+[('非负绝对量，不定义反向' if cc['id']=='candidate_4' and k=='opposite' else cc['cases'][k] or '未找到符合定义的反向会话') for k in ['typical','strong','opposite']] for label,cc in zip(clabel,review['cases'])]))
add('## EdiVal与ImgEdit的结果比较\n\n### 共同特征与主要差异')
comparison=[['正在生成的图，总份额','53.47%',pct(c('target_image')['mean']),'整体预算相近'],['当前指令，总份额','1.17%',pct(c('current_instruction')['mean']),'绝对份额较小'],['第3轮历史指令T1 / T2','44.07%（42.66%—45.56%）',ci(w('text',1,2)),'ImgEdit的总量偏向不明确'],['第3轮历史指令，关注量加权','43.09%',pct(w('text',1,2,metric='pooled_older_share')['mean']),'ImgEdit均值跨到50%另一侧'],['第3轮历史指令，每token调整','42.83%',pct(w('text',1,2,metric='older_density_share')['mean']),'每token较新偏向保留'],['第3轮历史生成图I1 / I2','21.75%（21.61%—21.88%）',ci(w('image',1,2)),'强度接近，方向一致'],['当前指令前10%token份额','48.75%',pct(q('current_instruction','text','top10pct_share')['mean']),'内部不均匀'],['原图ViT左上格，关注量加权','5.01%',f"{sf['spatial']['original_image_vit']['pooled_corner_percent']:.2f}%",'与均匀参考1.56%比较'],['历史图ViT左上格，关注量加权','9.99%',f"{sf['spatial']['history_image_vit']['pooled_corner_percent']:.2f}%",'空间偏向的强度比较'],['历史图ViT左上最高的对象—轮次比例','83.16%','24.42%','平均偏高不等于多数图片最高'],['第3轮T1最强4头贡献','76.19%',m('t3__T1:top4_head_share'),'读取预算集中于少数头'],['T1第1→3轮token TV','22.37%',m('paired__1_3__T1:TV'),'集中度稳定不等于具体分布不变'],['第3轮原图VAE相邻步骤TV','1.95%',pct(motion['vae']),'轮内较连续'],['原图VAE第1→3轮TV','35.97%',m('paired__1_3__I0_vae:TV'),'跨轮变化更大']]
add(table(['比较指标','EdiVal','ImgEdit','解释'],comparison))
add('**总体判断：多数结构性描述特征大致一致，但历史指令的全局总量新旧偏向、历史图ViT左上最高的普遍程度存在明显差异。** ImgEdit的T1 / T2记录等权结果接近均分且区间跨50%，关注量加权均值为51.82%，同样跨50%；不能声称存在稳定的全局“较新历史指令获得更多总量”。每token调整后较旧份额为43.36%，说明长度口径会改变结论。局部选定窗口的记录等权比例为36.59%，关注量加权仍接近均分（50.84%），也不能据局部等权结果宣布稳健的新指令偏向。')
add('历史生成图的新旧偏向则在不同权重与任务分层下更一致。ViT空间偏向、少数头预算集中、内部不均匀，以及轮内连续而跨轮变化较大的现象，为跨bench可重复的描述模式；仍未证明这些模式导致遗忘或影响编辑质量。')
add('### 比较范围与后续实验方向')
add('两套分析共享模型、对象定义与统计公式，但样本规模、指令内容、任务构成、输出分辨率和VAE空间token数不同；未对这些因素作因果控制，也未实施跨bench差值显著性检验。本文的跨bench比较以方向、量级和稳健性为主。只有10个原图组也不足以把ImgEdit所有局部窗口推广为稳定模型机制。')
add('后续若开展干预，应把T1、T2、T1＋T2及不同图像身份分别作为干预对象，步骤、层和头作为位置维度，并同时记录调整后的真实绝对预算与条件比例。局部描述可帮助定义实验位置，不能预先排除没有明显描述偏向的实验单元。编辑成败、历史要求是否仍有效、旧输出是否正确承载历史，以及Value／表示贡献需要单独实验；本次不新增评分或干预。')
add('## 验证与复现入口\n\n### 观测与统计验证')
add('两机共30会话88轮完成修正语义观测，输出逐像素复现首次结果，输入指令、真实历史链、原图RGB身份、缓存标签与空间裁剪语义均经过核对。0号机14会话42轮，1号机16会话46轮；小规模观测／无观测对照分别覆盖6轮和5轮。首次结果保持原件身份，不按输出质量重采样。')
add('合并后独立复算类别均值、三个原图组bootstrap区间、30／30／28支持数、456条底层跨轮变化记录与过程图谱均值；探索与复核无原图组交叉，候选窗口冻结先于完整图谱汇总。112组原始窗口复核覆盖28个第三轮会话×4候选。公式检查、跨实现集中度复算、源码和输入产物哈希均有服务器回执。')
add('### 服务器产物与本地文件')
add(table(['用途','位置'],[['全量统计根（0号机）',f'`{FULL}`'],['原始修正观测（各生产机）','`outputs/attention_recollection/imgedit_semantic_20261012_v1`'],['1号机已验收快照（0号机）',f'`{FULL}/peer_a800_1`'],['基础表与数组',f'`{BASE}`'],['过程／头／空间／候选统计',f'`{ROOT}`'],['统计复核',f'`{FULL}/validation/science.json`'],['最终报告与图表绑定',f'`{FULL}/validation/final_binding.json`'],['服务器图表与报告',f'`{REPORT}`'],['持久源码','`analysis/imgedit_attention_stage0`、`analysis/imgedit_attention_full`；1号机来源`analysis/imgedit_attention`'],['本地报告',f'`{LOCAL}/分析结果.md`'],['本地图表',f'`{LOCAL}/图表`']]))
add('本地仅保存分析源码、最终报告及PNG／SVG／交互图；原始图片、attention、统计数组、运行日志和验收清单留服务器。报告共32组静态图，编号1—31且图13分为13a／13b，并附一个三维交互视图。图像结束标记不属于空间格，热图不能恢复Query×Key对应，所有结论均保持描述性边界。')
# Main findings use machine values; the wording is reviewed against both weights.
findings=f'''1. **总体结构相近。** 正在生成的图平均获得{pct(c('target_image')['mean'])}，当前指令获得{pct(c('current_instruction')['mean'])}；EdiVal分别为53.47%和1.17%。绝对份额不等于语义重要性。
2. **历史生成图的较新偏向一致。** 第3轮I1在I1＋I2中占{ci(w('image',1,2))}，与EdiVal的21.75%接近；关注量加权后为{pct(w('image',1,2,metric='pooled_older_share')['mean'])}，仍低于50%。
3. **历史指令的全局总量偏向没有同样复现。** T1在T1＋T2中占{ci(w('text',1,2))}，关注量加权后为{pct(w('text',1,2,metric='pooled_older_share')['mean'])}；两种区间都跨50%。每token调整后为{pct(w('text',1,2,metric='older_density_share')['mean'])}，口径差异必须保留。
4. **内部不均匀与少数头集中贡献一致。** 当前指令前10%token平均获得{pct(q('current_instruction','text','top10pct_share')['mean'])}的内部份额；第3轮T1最强4头贡献{m('t3__T1:top4_head_share')}。
5. **ViT左上偏向继续存在。** 原图和历史图按关注量加权的左上格份额分别为{sf['spatial']['original_image_vit']['pooled_corner_percent']:.2f}%与{sf['spatial']['history_image_vit']['pooled_corner_percent']:.2f}%，均匀参考1.56%；VAE对应为{sf['spatial']['original_image_vae']['pooled_corner_percent']:.2f}%与{sf['spatial']['history_image_vae']['pooled_corner_percent']:.2f}%，两路不能合并解释。历史图ViT左上最高比例只有24.42%（EdiVal为83.16%），其普遍程度未复现。
6. **集中程度接近，具体分布仍会改变。** T1第1→3轮熵变化为{num(s('paired__1_3__T1:delta_entropy')['mean'],4)}，token TV为{m('paired__1_3__T1:TV')}。
7. **轮内连续与跨轮变化的方向一致。** 原图VAE相邻步骤TV为{pct(motion['vae'])}，第1→3轮TV为{m('paired__1_3__I0_vae:TV')}；两种跨度不同，不能作因果解释。
8. **局部强度受权重与条件影响。** ViT左上候选窗口从记录等权{pct(cv['raw_record_equal']['mean'])}变为关注量加权{pct(cv['window_amount_weighted']['mean'])}。ImgEdit只有10个原图组，局部复核和任务分层的稳定性弱于EdiVal的大样本分析。'''
text='\n'.join(parts).replace('REVIEWED_FINDINGS',findings)
(REPORT/'ImgEdit_attention分析结果.md').write_text(text)
print('Report written:',len(text),'characters;',text.count('!['),'figures')

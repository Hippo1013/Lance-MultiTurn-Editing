# 优质评测集 α=2 消融实验

## 实验终态

2026-11-01，α=2的213会话、874轮推理及八来源原生评分全部完成。A100负责107会话437轮，A800负责106会话437轮；两端原生验证及有效分母验收均passed，未解决输入、评分任务和续跑项为空。A800_0已完成统一归档、推理身份核对和四组汇总；无干涉、α2、α5、α10合计852会话3496输入轮，各组75项原生指标齐全，定义的同会话配对指标为74项。

完整数值、方向、实际分母、配对差值与修复来源见[α2消融评分报告](quality-alpha2-results-20261101.md)。旧三组推理及评分直接复用，未重新生成、重评或覆盖；其独立历史结果继续见[三组评分结果](quality-scoring-results-20261031.md)。本次固定样本对照不构成统计显著性、普遍收益或纯α因果结论，不合成跨来源总分。

## 冻结协议

范围为已冻结优质评测集的213会话874轮，数据指纹`38c84b10a3abdb77b3569a32076da363cb37b3d7e5f780f64481be81bb14b634`。生成配置、完整交错历史、原始英文指令、官方system、种子和30步768面积档位沿用[既有注意力干预](quality-focus.md)，倍率改为2；正条件分支保持36层16头干预及全层缓存身份核验。各组只回读自己的首次保存PNG，不将其他组输出、GT或未来指令混入历史，不采集新的attention原始数组。

选择器仍为固定revision `236dfdf285828023ca3bcd3f37366c58a3469b13` 的Qwen3.8-Flash-Next-FP8，沿用旧冻结提示词，未混入2026-10-31本地开发版新增的指代选择规则。A800由原r12派生，A100由原r4派生；A100保持既有compatible解析、native sampler和2GiB KV，A800保持原解析及双机服务配置。跨端硬件、后端、解析和修复差异均需随结果报告，不能把全部输出差异单独归因于α。

## 分片与执行身份

`scripts/prepare_quality_alpha2_split.py`以轮数降序和稳定会话ID分配，再交换一对同来源、相差一轮的完整会话，将438/436平衡为437/437。会话不拆分，各端仍按冻结数据顺序执行；两个会话集合互斥，并集为全部213项。分片身份为`40064c92508e96e803476ded175d66cc2922f99d090083eaf1e46e16e8d03539`，GPU按实际UUID、主机及worker绑定。

| 执行端 | 会话／输入轮 | 推理资源 | 本分片原生指标键 |
| --- | --- | --- | --- |
| A100 | 107／437 | GPU0–3选择器TP4/EP4，GPU4为Lance | 74；无Counting样本 |
| A800 | 106／437 | A800_0/1四卡选择器，Lance沿用既有共驻留布局 | 74；无DirectionPerception样本 |

两分片指标键交集73、并集75。零样本I2E类别保持缺席，不补造0分；单端资源释放以其实际分片验收为准，不强套全局75项门槛。全量四组仍须每组75项原生指标。WEAVE原生AVG没有定义会话配对值，因此全量配对为74项；这与单端缺一个I2E类别是两个不同的口径。

## 推理修复与证据边界

本批共有14份推理选择侧记，与评分阶段的3个Omni修复会话分开记录。原始首答、首次PNG、原指令与既有历史保留；后续轮次只使用本组实际PNG。初始规格文件中的`prepared_not_applied`是冻结审阅状态，规格后来按批末发布侧记并用于续推，不能据旧标签判断当前仍有待处理任务。

| 执行端 | 推理侧记 | 保留边界 |
| --- | --- | --- |
| A100 | 2份纯括号格式修复 | 只补闭合括号，字符串／数字token及选择内容保持；原433对输出、435份首答保持，独立修复续推后全107／437验收passed |
| A800 | 12份：4份表示／格式、5份人工补最新图区域、1份保存reasoning候选恢复、1份人工框粗化、1份人工视觉内容恢复 | 人工补充与内容恢复不冒充原VLM自动选择或纯格式修复；每轮绑定实际历史、原答及审阅来源 |

A100专属分支为`quality_focus_alpha2_a100_repair_20261101_v1`。主批次原`completion.json`保持原件，完成状态另写`repair-completion.json`；标准输出`validation.json`与修复控制目录`final-validation.json`共同确认107会话437轮、complete／passed。该分支的复核使用其修复脚本`validate-cpu`，不能再调用要求原completion为true的旧主批次验收入口。

A800的LME0063第9轮由保存reasoning中最后明确候选恢复，不能宣称恢复了原最终JSON。LME0009第10轮按真实I9将3个框粗化为2框，覆盖全部原框但扩大区域并集，新增部分占0–1000归一化源图面积的18.6875%，包含部分乌龟／背景；不能称为精确原并集或实测attention。实际图有三条鱼，原指令中的“两条鱼”保持，不把粗化当作语义纠正。MSE097第3轮首答content为空、reasoning候选矛盾；实际I2只有茶杯、无可见蛋挞，人工内容恢复保留I1提议的参考框，I2整图仅作上下文，不虚构最新图蛋挞位置，也不声称存在唯一可恢复的VLM终答。

## 原生评分与分母

评分保持[八来源原生协议](quality-scoring.md)及固定Qwen revision，旧三组只读取有效分数。两端新评分runtime为各自仓库`runtime/quality_scoring_alpha2_20261031_v1`，从final_r10仅泛化汇总的组名发现，原生指标公式、提示词、采样、调用／投票次数和阈值保持。评分修复通过独立有效marker选择结果，原始回答、错误和原分均保留。

α2的3个Omni修复会话为sample-91、sample-153、sample-63：合计复用6份有效原答，对3份已有完整响应但无终判的答案作True/False约束替代，9个未到达问题先按原无choice协议首次调用。实际修复请求为3次choice、9次无choice，prompt、图片、temperature=0及max_tokens=16保持。替代无终判不构成第二票，不与旧无终判平均或投票；无响应歧义不自动重发。各组动态修复计数、有效版本与结果SHA见评分报告和有效验收中的`scoring_repairs`、`scoring_repair_evidence`。

- MagicBrush仅评会话末轮，26评分行对应62输入轮，前36轮不独立计分。
- MSE首次失败后停止，α2实际评分18轮、原生跳过后缀17轮；聚合分母保持7会话，不用实际轮数替代。
- MICE保持72轮IF／CC／GA_CU分母；原生空元数据CC缺项及默认0.5保持，检测／HTTP失败回退不当作有效评分或原生跳过。
- Omni保真与QA均覆盖73轮、118个冻结问题；每轮全部问题正确才记QA=1。区域加权分项保留原生权重，Omni Overall仅为本项目补全QA版本。
- LME保持两遍SR／CR和逐轮原生报告；WEAVE保留原生域／维度聚合和舍入。配对均值按会话计算，不能一概用两列原生汇总直接相减替代。

## 统一入口与验收

A800项目根为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`；下表A800路径相对此根。A100仍独立使用`/home/chs`，原件保留。统一根简称G，即`outputs/quality_alpha2_20261031_v1/`。

| 内容 | 权威入口 |
| --- | --- |
| 固定分片与准确命令 | G下`split.json`、`scoring-handoff.json`；A100评分目录`stage-plan.json` |
| 统一α2输出 | G下`inference/alpha2/results/`、`inference-index-alpha2.json`及`inference-consolidation-acceptance.json`，213会话874轮逐轮SHA通过 |
| 四组原生分数与配对 | G下`summary-four-groups/native-summary.json`、`paired-comparisons.json`、`alpha2-paired-comparisons.json`；75项原生／74项配对 |
| 四组评分终态 | G下`summary-four-groups/validation.json`与`completion-acceptance-alpha2.json`，852会话3496输入轮、pending／failures为空 |
| 分片指标口径 | G下`shard-native-metric-scope-validation.json`，分别核74个实际键及分母、交73并75 |
| A100迁入证据 | G下`evidence/a100/outputs/`，含本次推理控制、推理输出、专属修复控制、评分四根；`source-manifest-alpha2-a100.json`、`path-map-alpha2-a100.json`与`alpha2-a100-transfer-acceptance.json` |
| A800原推理与评分 | `outputs/quality_focus_alpha2_a800_20261031_v1/`、`outputs/quality_focus_alpha2_a800_results_20261031_v1/`、`outputs/quality_scoring_alpha2_a800_20261031_v1/` |
| 冻结推理runtime | A800 `runtime/quality_focus_alpha2_a800_20261031_v1/`；A100 `/home/chs/umm_image_edit/Lance-MultiTurn-Editing/runtime/quality_focus_alpha2_a100_20261031_v1/`及专属修复runtime |
| 资源与监控终态 | G下`terminal-report.json`为最终交付回执；A100评分目录`terminal/`、A800评分目录`resource-release/`保存资源释放及静止证据 |

A100实际迁入6578个普通文件、2185442151字节及336个链接，普通文件字节／SHA保持，链接按路径映射重定位；原JSON中的绝对路径不改写。仅迁实验数据、结果及必要清单，未迁模型权重或环境。原无干涉、α5、α10报告及产物保持原身份。

`scripts/quality_alpha2_scoring_handoff.py`提供分片评分准备和只读旧组汇总；`quality_alpha2_accept_scores.py`复用来源原生检查，仅适配预计scope，并另审实际分母、请求identity／首答SHA和有效修复流。`validate_quality_alpha2_metric_scope.py`独立核单端实际指标集合；`quality_alpha2_consolidate.py`负责归档和统一推理索引；`export_quality_alpha2_report.py`只在全局native／有效分母及归档验收通过后导出正式报告。已完成任务通过现存回执复核，不重新领取样本或重发裁判请求。

## 资源与阶段监控

本批推理按30分钟、评分按10分钟监控。模型、detector及本任务worker已退出；05:28只读复核确认A100八卡本任务释放，A800四张空闲卡各一个实际推进的burn，原monitor／watch_dog保持。全局终态回执由主agent维护监控停止状态，不以历史PID、端口或旧活动快照表示当前仍有模型服务；查看工具和其他实验不在本次启停范围。

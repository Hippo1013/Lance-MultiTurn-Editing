# exp0 实验状态

状态日期：2026-11-23，Asia/Shanghai。本页是exp0实验状态的唯一维护位置，每项只写规模、主要结论和入口。GPU与主机分工、burn、服务退出、回执路径等资源终态见各运行文档。本页依据各运行文档已记录的验收结果整理，2026-11-23未重新核查服务器；实时进程与资源须现场核查。

## 阶段结论

在Lance上，已测的注意力增强配置均未带来一致的编辑收益：EdiVal第三轮整体与局部干预未见可靠的IF提升；优质评测集上VLM引导的α=5、α=10多数指标低于无干涉，α=2为混合结果。描述分析与工程验收不证明因果机制或编辑收益；各结论只约束已测的对象、强度和位置。

## 实验状态

| 实验 | 规模 | 状态与主要结论 | 入口 |
| --- | --- | --- | --- |
| 六组能力基线 | EdiVal、MICE、ImgEdit的bare／chat两种输入协议，2644会话7928轮 | 推理与四组评分完成；两种协议分数接近（EdiVal IF 55.77%／55.24%）。MICE有16个首次回答组件待人工复核 | [结果与分母](sixrun-results-20261007.md)、[协议](sixrun-20261007.md) |
| 注意力描述分析 | EdiVal chat 572会话1716轮；ImgEdit 30会话88轮 | 七项分析及当轮IF关联、固定head补充完成；属于描述关联 | [实现与验收](attention-analysis.md)、[ImgEdit全量](../analysis/imgedit_attention_full/README.md) |
| 第三轮整体干预 | 7个对象×572会话，α=2，共4004项 | 生成与MAE／IF／CC完成；未见可靠IF提升，增强历史图像时IF下降 | [生成](global-intervention.md)、[效果](intervention-effects.md) |
| 第三轮局部干预 | 去噪步骤／模型层42条件，共24,024项 | 生成与MAE／IF／CC完成；42项同时区间均未支持IF提升，深层增强最新历史图使IF下降；CC与位置比较为探索性 | [协议与终态](local-intervention.md) |
| 优质评测集VLM引导干预 | 8个来源213会话874轮；无干涉、α=2、α=5、α=10四组 | 推理与原生评分完成；α=5、α=10多数指标低于无干涉，α=2为混合结果，不作显著性判断。α=10分两台机器完成且含人工修复，差异不能单独归因于α | [四组评分](quality-alpha2-results-20261101.md)、[三组评分](quality-scoring-results-20261031.md)、[干预协议](quality-focus.md)、[α=2协议](quality-alpha2.md) |
| IMUG双组CFG对照 | 150会话，630张生成图 | 工程验收通过，未做质量评分 | [协议](imug-lance-cfg-ab.md) |
| 自建十样本对照 | 完整历史bare／chat、累计原指令、两类单轮链，共118张 | 生成完成，仅人工查看，未正式评分；另有样本1／2的官方原生与中英文首轮诊断 | [完整历史](custom10-inference.md)、[累计](custom10-cumulative-control.md)、[单轮链](custom10-single-control.md)、[原生首轮](custom10-native-comparison.md)、[中英文](custom10-native-language.md) |
| EdiVal逐轮输入 | 计划572会话1716轮 | 批大小选定B16后暂停在正式运行前，正式推理与评分未启动 | [协议与暂停状态](edival-multipass.md) |
| 优质评测集查看器 | 无干涉、α5、α10三列 | 框为VLM选择的区域，不是实测attention | [查看器](quality-focus-viewer.md) |

## 未决事项

- EdiVal逐轮输入保持`paused_before_formal`，须用户明确恢复。
- MICE六组的16个首次回答组件待人工复核，不自动补票或重采样。
- head干预与组合干预在方案中列为待测，未启动。
- 完整会话逐轮干预、收益传递实验与训练均未授权，不自动启动。

## 数据与版本边界

- 注意力观测当前使用真实缓存身份核验的v2；EdiVal与ImgEdit已修正，其他旧六组的v1 VAE空间统计受[已知缺陷](attention-semantic-validation.md)限制。历史attention原始数组及派生NPZ不再保留，报告、图表和统计仍可查阅。
- 存储位置见[存储布局](storage-layout-20261007.md)，新任务遵守[双机运行](multi-host-execution.md)，历史实现见[源码版本](../versions/README.md)，开发、GitHub、部署与runtime的差异见[源码同步](source-sync.md)。
- VLM选择器的本地开发版提示词（历史指代的文本规则、图像框选规则）未在exp0调用或部署，后来并入exp1的选择规则；exp0冻结实验不受影响。
- 旧MICE第一版、EdiVal bare官方评分与各查看器独立于六组结果，按[文档索引](README.md)查询。新人工补评须另建快照并保留自动首答；新提示词或新干预另建实验身份。

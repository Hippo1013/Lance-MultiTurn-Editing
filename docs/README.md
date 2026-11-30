# 实验文档索引

以下为从 exp0 发布基准继承的实现文档，[阶段快照](exp0-status.md)及其中的路径、端口属于该历史版本。exp1 的当前方案和规则从 UMM 工作区的 exp1 导航进入。完整图像、数值产物、裁判首答与清单留服务器。

exp1 新增：[Lance 预实验运行与验收](exp1-lance-run.md)、[评分管线](exp1-scoring.md)（Lance 与 BAGEL 共用）。

## 注意力研究

| 入口 | 内容 |
| --- | --- |
| [分析实现](attention-analysis.md) | EdiVal七项、成败／固定head补充、ImgEdit全量分析与CPU检查 |
| [观测格式](attention-observation.md) / [语义验收](attention-semantic-validation.md) | token／8×8区域字段、历史格式、v1缺陷与真实缓存验证 |
| [干预实现](attention-intervention.md) | 对象与位置选择、28次小批量验证、alpha=1及FP32对照 |
| [第三轮整体干预](global-intervention.md) | 4004项固定历史运行、首次证据及全批回执 |
| [单模型请求批处理](packed-batch.md) | KV／mask／mRoPE／CFG隔离、B12生产与B32不采纳边界 |

## 推理与资源

| 入口 | 内容 |
| --- | --- |
| [六组实验](sixrun-20261007.md) / [结果](sixrun-results-20261007.md) | bare／chat全量协议、评分分母、16项待审及验收 |
| [EdiVal推理](edival-inference.md) | 572会话CSV前缀、ZIP原图、512冻结运行 |
| [资源清单](experiment-resources.md) / [存储布局](storage-layout-20261007.md) | 固定来源、环境、归档位置和历史路径映射 |
| [源码同步](source-sync.md) / [版本索引](../versions/README.md) | 发布、部署、冻结实现与历史复现 |

## 评分协议

| 入口 | 内容 |
| --- | --- |
| [MICE单票](scoring-qwen-once.md) / [规则](scoring-protocol.md) / [提示词](scoring-prompts.md) | 首答、人工未决、IF／CC／GA与历史双裁判差异 |
| [MICE环境](scoring-environment.md) / [工程验收](scoring-validation.md) | 模型、隔离环境和历史验证范围 |
| [MICE第一版结果](mice-first-edition-results.md) | 旧bare的31项人工补评与固定快照，独立于六组 |
| [失败分析](scoring-prompt-failure-analysis.md) / [提示词候选](scoring-prompt-candidates.md) | 原始故障、已采用的最小约束与未采用候选 |
| [EdiVal环境](edival-scoring-environment.md) / [接口](edival-scoring.md) | 官方组件、multipass映射与双卡评分 |
| [EdiVal旧bare结果](edival-scoring-results.md) / [论文口径](edival-paper-tables.md) | 当轮IF、累计IF、CC／O、VQ及有效分母 |

## 结果查看与历史诊断

| 入口 | 本机转发端口与身份 |
| --- | --- |
| [六组对照](sixrun-review.md) | 8775，bare／chat三bench全量 |
| [MICE人工窗口](mice-pending-human-review.md) | 8772，旧31项，已补评 |
| [MICE抽查](mice-review.md) | 8768，旧bare；8765为更早页面 |
| [ImgEdit人工表](imgedit-human-review.md) | 8769，旧bare；8767为旧表 |
| [EdiVal全量查看](edival-review.md) | 8770，旧512 bare |
| [原生速度试跑](native-speed-probe.md) / [伪文字诊断](text-artifact-diagnosis.md) | 旧封装的历史性能与消融，不能套用为当前能力结论 |

端口是部署入口，服务状态须现场核查。旧EdiVal的[512验收](edival-validation-512-20261005.json)、[768验收](edival-validation-20261005.json)及[页面启动检查](edival-viewer-launch-20261005.json)保留各自历史身份；启动检查不替代全量终态。

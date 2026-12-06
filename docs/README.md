# 实验文档索引

先读[当前状态](exp0-status.md)，再按下列任务查阅。公共工作根目录为`/media/datasets/lihaoran/chs/umm_image_edit`，详见[存储布局](storage-layout-20261007.md)。A800部分历史查看器使用`tools/legacy-exec`在进程内解析该机早期`/home/chs`路径；A100迁移后的目录不提供旧路径兼容，8838和8843查看器使用当前路径配置。图像、数值产物、裁判首答与清单留服务器；历史attention数组及派生NPZ不再保留；本仓库不依赖本地UMM私有报告。

## 注意力研究

| 入口 | 内容 |
| --- | --- |
| [分析实现](attention-analysis.md) | EdiVal七项、成败／固定head补充、ImgEdit全量分析与CPU检查 |
| [观测格式](attention-observation.md) / [语义验收](attention-semantic-validation.md) | token／8×8区域字段、历史格式、v1缺陷与真实缓存验证 |
| [干预实现](attention-intervention.md) | 对象与位置选择、28次小批量验证、alpha=1及FP32对照 |
| [第三轮整体干预](global-intervention.md) | 4004项固定历史运行、首次证据及全批回执 |
| [第三轮局部位置干预](local-intervention.md) | 步骤与模型层42条件、24,024项、B12接受边界与生成／效果终态 |
| [局部编排恢复](local-intervention-controller.md) / [推理加速工程](local-speed-validation.md) | 既有阶段接续及终态禁重跑；工程候选独立于正式效果 |
| [单模型请求批处理](packed-batch.md) | KV／mask／mRoPE／CFG隔离、B12生产与B32不采纳边界 |
| [干预效果分析](intervention-effects.md) | 第三轮配对MAE／IF／CC、裁判1–32并发与首答保护 |

## 推理与资源

| 入口 | 内容 |
| --- | --- |
| [优质评测样本基线](quality-baseline.md) | 八项来源213会话874轮；官方system、完整chat历史、单卡串行及不可变续跑 |
| [三组原生评分管线](quality-scoring.md) | 双端统一Qwen3.8裁判、八来源原生协议、冻结QA库、请求身份复用与授权修复 |
| [三组评分结果](quality-scoring-results-20261031.md) | 639会话完成；八来源原生分数、α5/α10配对差值、实际分母与原生跳过 |
| [VLM 注意力干预](quality-focus.md) | Qwen 区域／原文选择、实际 KV 映射、倍率 5／10、工程控制与小量联调 |
| [α=2消融协议](quality-alpha2.md) / [四组评分报告](quality-alpha2-results-20261101.md) | α2全213会话874轮完成；四组852会话3496输入轮、75项原生／74项配对、修复来源与统一归档验收 |
| [优质评测集关注区域查看器](quality-focus-viewer.md) | α5／α10全量三列纵向展示、逐轮／指定轮次关注、8843转发 |
| [A100 α=10 推理](quality-focus-a100.md) | 独立A100前179会话759轮终态、TP4/EP4选择器、单卡Lance与修复来源 |
| [A100原生评分](quality-scoring-a100.md) / [MICE授权修复](quality-scoring-mice-repair.md) | 双端分工、首答保留、三组全批终态及证据归属 |
| [图像缓存空间标记](cache-trace-validation.md) | VAE输入／缓存位置分离、真实token身份与无干涉输出一致性验证 |
| [六组实验](sixrun-20261007.md) / [结果](sixrun-results-20261007.md) | bare／chat全量协议、评分分母、16项待审及验收 |
| [EdiVal推理](edival-inference.md) | 572会话CSV前缀、ZIP原图、512冻结运行 |
| [EdiVal逐轮输入](edival-multipass.md) | 上一轮图片＋当前指令、v2 attention、两机均选B16；正式推理与评分前暂停 |
| [IMUG双组推理](imug-lance-cfg-ab.md) | A／B协议、固定B36授权、630张独立结果及工程验收 |
| [自建十样本](custom10-inference.md) / [累计指令](custom10-cumulative-control.md) / [连续单轮链](custom10-single-control.md) | 新版指令完整历史及对照，首次输出保留 |
| [官方原生首轮](custom10-native-comparison.md) / [中英文首轮](custom10-native-language.md) | 两个定向样本的伪文字诊断与推断边界 |
| [资源清单](experiment-resources.md) / [存储布局](storage-layout-20261007.md) | 固定来源、环境、归档位置和历史路径映射 |
| [双机运行](multi-host-execution.md) | 主机／GPU绑定、四worker分片、共享写入与服务边界 |
| [四卡模型并行验证](multinode-inference-smoke.md) | 两实例共同承载一个模型副本；NVLink、RoCE、TP2×PP2 与八图请求验证 |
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

全部数据集、自建样本与结果查看工具集中于服务器 `/media/datasets/lihaoran/chs/umm_image_edit/tools/visualization-viewers/`，该目录的 `README.md`、`registry.json` 与 `viewerctl.py` 维护统一启动、端口和冻结来源绑定。本地UMM查看器索引位于 `多轮次图像编辑/可视化查看器/README.md`，不属于本Git仓库；本仓库内的全量关注区域页面说明见[查看器文档](quality-focus-viewer.md)。

| 入口 | 本机转发端口与身份 |
| --- | --- |
| [六组对照](sixrun-review.md) | 8796，bare／chat三bench全量 |
| [MICE人工窗口](mice-pending-human-review.md) | 8772，旧31项，已补评 |
| [MICE抽查](mice-review.md) | 8768，旧bare；8765为更早页面 |
| [ImgEdit人工表](imgedit-human-review.md) | 8769，旧bare；8767为旧表 |
| [EdiVal全量查看](edival-review.md) | 8770，旧512 bare |
| [原生速度试跑](native-speed-probe.md) / [伪文字诊断](text-artifact-diagnosis.md) | 旧封装的历史性能与消融，不能套用为当前能力结论 |

端口是部署入口，服务状态须现场核查。旧EdiVal的[512验收](edival-validation-512-20261005.json)、[768验收](edival-validation-20261005.json)及[页面启动检查](edival-viewer-launch-20261005.json)保留各自历史身份；启动检查不替代全量终态。

[原生协议裁判样本测试](quality-native-judge.md)：八来源各一个完整会话，仅替换judge模型，图片、原生分数与原答通过8838查看。[视觉复核](quality-native-visual-audit.md)逐轮对照其40轮原生分项与首答，由助手看图完成，不是人工金标准。

[上次裁判测试](quality-judge-pilot.md)：用户已将自拟四维结果作废，仅保留A100工程与协议偏离证据。

[裁判评分视觉复核](quality-judge-visual-audit.md)：71轮自拟诊断配置的可见矛盾，不能外推为原生judge下的模型效果。

# EdiVal实验前准备：成败关联与固定head偏好

任务ID：`edival_preintervention_20261013_v1`。CPU离线分析，不导入模型，不运行推理、评分或干预，不修改已有实验原件。

数值根：`outputs/attention_analysis/edival_preintervention_20261013_v1/`；中文片段和PNG/SVG：`outputs/attention_reports/edival_preintervention_20261013_v1/`。

## 输入与身份

只使用`edival_semantic_20261009_v2`验收来源及`edival_extended_20261010_v1`逐会话派生数组，观察协议为`target-token-region-stats-v2`。后者任务名中的v1是分析任务版本，不是attention统计v1。首次生成`lance-history-chat-v1`的v1 attention仅用于receipt身份链接，不参与数值。

官方IF来自`outputs/sixrun_20261007/experiment/scoring/edival_chat`，协议`edival-official-multipass-v1`。以manifest原始record身份计算IF stage的input_identity，并核对stage SHA、结果值、生成receipt、会话指纹、历史链及全部2288张PNG的实际RGB SHA。迁移路径仅通过已存在的`storage_migration/locations.json`映射，不改写原manifest。

## 计算与冻结

`common.py`定义会话内D、p、b、E与同层分数入选权重。`run.py`先建立1716轮唯一配对，读取探索组的head，冻结每轮/每对象的mass和E各4个head，再读取复核组。冻结名单不可按复核改变；恢复聚合时校验旧冻结与先后事件，不重选。

成败均值复用FP64 scalar，先30×36×16平均，再组内会话等权。差值区间使用固定种子20261013及2000次570原图组抽样，同一抽组同时计算两个IF组、所有轮次；重复原图会话共同入选。`bootstrap_draws.npz`保存完整抽组顺序。

head分析先30步平均（已验收FP32 head提升至FP64），逐会话计算非线性比例与排名后会话等权。只以实际出现的T/I对象构造D；图像为ViT+VAE空间token，排除标记。相关分母≤1e-6为无效；真实零质量保留零但无top入选权重。排名跨第4位的并列分数平分剩余名额；选名单的并列按层/head升序。全表包含结构未出现对象及有效分母，不只保留候选。

## 程序和复核

1. `run.py --scratch <mktemp目录>`：配对、冻结、全量数组、成败/全头/候选表。
2. `selfcheck.py`：独立公式真实原件9轮复算、全部31104行head表和bootstrap区间重算、低分母/真实零/并列用例。这只是0号自检。
3. `publish.py`：用既有`edival-attention-figures`环境与Noto CJK生成4对PNG/SVG及中文片段。
4. `finalize.py --scratch <mktemp目录>`：数据字典、最终输入再hash、资源终态、交付清单与持久审计包。执行前先完成图像视觉检查并写入`validation/visual_review.json`。

设置`CUDA_VISIBLE_DEVICES=''`、`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`；所有助手临时内容与matplotlib cache使用系统mktemp目录。无跨机服务或传输。图文只写请求的片段，供指挥端合入本地结果文档。

`audit_bundle.tar.gz`包含全部572会话1716轮；bundle内科学清单绑定源码、数值、图文及来源清单，外部`concise_receipt.json`另绑定bundle自身SHA，避免自引用。原`awaiting_peer_audit`回执和主包内README保留为历史主执行阶段记录。1号最终独立审计已passed、未决为空；当前正式验收入口为输出根`final_acceptance.json`，独立证据位于`peer_acceptance/`，最终哈希绑定见`final_binding.json`。正式head并列规则为fractional第4位分摊，准备阶段stable-index值不混入正式结果；结构缺席b存0的mask使用说明另见`metadata/dictionary_clarification.md`。本README验收入口更新的新SHA由`final_binding.json`单独绑定，计算代码仍保持主manifest SHA，主manifest/bundle、原数值、首次证据及旧pending回执不重写。本地报告后续哈希仅追加为独立交付记录。

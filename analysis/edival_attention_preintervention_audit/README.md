# EdiVal补充分析独立审计

任务：`edival_preintervention_20261013_v1`；证据根：1号机 `outputs/attention_analysis/edival_preintervention_20261013_v1_peer_audit/`。主实现与完整输入见[主分析](../edival_attention_preintervention/README.md)。仅CPU，NumPy、Pillow与标准库；不导入主分析数学实现，不推理、评分或补采。

## 计算与程序

`peer_math.py`、`peer_cases.py`、`peer_prepare.py`在收到主bundle前固定。记录轴为30步×36层×16头；文本为正文token，图像为ViT／VAE空间token，标记不入对象分母。成败先会话内平均再会话等权；head先平均步骤，再逐会话计算实际mass、对象条件份额p、同层参考b、E=p/b。相关分母≤1e-6无效，缺席与真实零分开。570原图组共同抽样2000次，重复原图的会话仍分别加权。

准备阶段Top4用stable-index；正式主分析对第4位并列分摊名额。`peer_bundle_audit.py`独立实现正式规则，并同时报告差异：准备分片两规则的mass／E信用格分别变化6／3857；同规则下FP64与保存FP32没有信用格差异。固定候选在576头中按探索mass／E各选4个，并列按层／head身份升序，冻结后不按复核结果替换。

结构未出现对象的中间b存0占位是主数据字典的特例；结合present及validmask读取，不解释为真实零。p／E及其他缺席量仍为NaN。准备源码 `peer_math.py` SHA256固定为 `7c811a73c9343038ce2ac9dfb49185d66e76c03c2d109e7c203a1afa29d4fb34`，未因后续适配改写。

## 验收覆盖

- 准备阶段物理核对1号879轮原件：source／derived SHA、输出RGB及历史身份；原始group mass／density与head／process／step值独立复算，另有9轮细粒度支持集检查。
- 全量1716轮身份、官方IF来源、31104行head表、96条候选和全部区间复算通过；95个唯一轮次／对象／head身份保留跨选择基准的重复。m最大误差2.98e-8，p为2.57e-8，E为1.895e-5，validmask不变；head／候选表数值一致，CI最大差1.918e-14个百分点。
- 主执行方物理读取2288张原PNG与官方stage／result，独立方核对其正式输入清单和hash链；不冒称独立方再次物理读取全部原件。
- 24份观测JSON的字节SHA差异已逐字段、canonical语义hash和两种序列化重建闭环：仅`ensure_ascii=True/False`不同。两套原SHA与验收链保留，不改历史manifest。

## 最终状态与复现

最终独立验收passed、未决为空；1号最终回执SHA256为 `02ecf23a1f0a03642d81c5c96fcf2261b85a53ca25f1142f97b53dfe96aaf6ce`，主科学清单SHA256为 `8ea87a3458ce5b62251c9ca1295b875516430ea59f03a063cd72c6876790ceb0`。来源补件及最终处理由 `peer_finalize_audit.py`绑定；主根 `final_acceptance.json`、`final_binding.json`关联独立`peer_acceptance/`。旧`numerical_audit_receipt.json`的`awaiting_json_supplement`为已被闭环的阶段状态，原回执保留服务器。

数学用例可在仓库根执行：

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
python -B analysis/edival_attention_preintervention_audit/peer_cases.py
```

真实准备／bundle／最终审计需服务器原始包及来源清单，新运行使用独立输出目录；不得盲目重跑exclusive创建的已完成目录。完整数值、清单、补件和逐项证据留服务器。本次是既有数据的独立数值与来源审计；成败关联和跨组稳定性不等于因果、历史保持或未见数据科学确认。

# 优质评测集三组评分的 A100 部署

## 评分协议与运行范围

本端使用共享入口 `scripts/quality_scoring.py`，全部生成式裁判统一为 Qwen3.8-Flash-Next-FP8，固定 revision `236dfdf285828023ca3bcd3f37366c58a3469b13`。数据源的原生提示词、输入组织、采样和聚合由共享适配器保留；专用视觉指标使用原模型。

A100 为 `JZS-0805--001`、八张 A100 PCIe 40GB，按现场 GPU UUID 绑定 TP8／EP8 服务。2026-10-31 用户明确通知卡已空闲，并授权本端继续部署。此前 α=10 修复任务已完成 179 会话759轮、退出模型并释放设备；原终态证据保持不变。

用户后续明确按组分工：A100优先承担α=5全组，α=10初始承担会话SHA256模2为1的部分；A800优先无干涉组并承担α=10另一半。`admissions.json`定义实际任务归属，可调整尚未开始的完整会话；已开始任务不搬移、不重评。Omni同样双端评分，73条指令QA由A800一次生成冻结，同步后本端只读使用，不独立生成。正式调用前由主聊天汇报，测速回答不进入正式分数。

## 模型部署与并发配置

模型控制器为 `scripts/run_quality_scoring_a100_model.py`，模型记录目录 `/home/chs/umm_image_edit/outputs/quality_scoring_model_20261031_v1`，API为 `http://127.0.0.1:38481`，模型别名 `qwen38`，tmux为 `quality-scoring-model`。

部署复用本机已验证的 `quality-judge-sm80` 环境、Marlin、naive EP、N-gram CPU offload、BF16 KV/indexer、SM80 PLE补丁和native sampler。模型使用非thinking、32K上下文、至少12图、单图1,048,576像素上限；原生请求采样字段不被统一覆盖。初始服务上限24序列、8192 batched tokens、显存预算0.90，默认开启prefix caching及chunked prefill。

原定四档并发8、12、16、24，每档冻结48条请求。用户后续要求优先开始正式评分，因此本端完成B8后中止尚未完成的B12测速，初始正式并发12，稳定后可调24。B8为48/48、127.884秒、22.520请求/分钟、48.567输出token/秒，无失败/OOM；部分测速以 `benchmark-priority-transition.json` 明确标为 `interrupted_by_user_priority`，不据此声称完成四档选优。配置优化只针对实际吞吐瓶颈。

控制器自行管理临时缓存，活动路径记录在模型目录 `temporary-directory.txt`，退出时回收模型进程组并删除缓存。设置 `release-model.json` 只释放本评分服务；不操作其他聊天任务。

## 数据与调度接口

评分目录为 `/home/chs/umm_image_edit/outputs/quality_scoring_20261031_v1`。主机配置由 `scripts/quality_scoring_a100.py configure` 写入 `config.json`；统一入口仍提供prepare、benchmark、run、status、aggregate、validate。

| 组别 | 本端输入 |
| --- | --- |
| 无干涉 | `/home/chs/umm_image_edit/outputs/quality_baseline_20261029_v1` |
| α=5 | `/home/chs/umm_image_edit/outputs/imported_a800_alpha5_20261031_v1` |
| α=10前179会话 | `/home/chs/umm_image_edit/outputs/quality_focus_full_a10_20261030_v1` |
| α=10后34会话 | `/home/chs/umm_image_edit/outputs/imported_a800_alpha10_tail_20261031_v1` |

跨端只传 `turn_*.png`、`turn_*.json` 和必要清单，经SSH内存管道流转，本地不保存生成图。`scripts/quality_scoring_transfer.py inventory/verify` 逐文件核对大小和SHA256，回执为目的目录的 `transfer-receipt.json`。权重和环境不复制。

辅助模型版本清单复用本机既有原生试跑的 `auxiliary-models.json`，原始清单只读。本端GPU优先留给主裁判，固定视觉指标可使用现有CPU环境；共享detector端口38384，由独立native detector入口管理。

下列命令记录本批运行接口；本批已完成，不直接重启或重评。部分脚本仍含迁移前的绝对路径，新任务须先适配并重新验收路径，并使用独立身份及对应授权：

```bash
/home/chs/umm_image_edit/envs/quality-native-metrics/bin/python -B scripts/quality_scoring_a100.py prepare
/home/chs/umm_image_edit/envs/quality-native-metrics/bin/python -B scripts/quality_scoring_a100.py benchmark
/home/chs/umm_image_edit/envs/quality-native-metrics/bin/python -B scripts/quality_scoring_a100.py run --kind vlm --shard 1 --shards 2
/home/chs/umm_image_edit/envs/quality-native-metrics/bin/python -B scripts/quality_scoring_a100.py run --kind metrics --concurrency 2 --shard 1 --shards 2
```

## 验证与当前状态

本端已完成空卡核对、TP8服务加载与代码部署，共享调度四项CPU测试在A100通过。此前45份原生回答离线回放由主聊天完成。三批输入迁移逐文件SHA256验收通过，完整清单为639会话任务／2622轮、0缺失输入。四个I2EBench非风格分支各两轮、各4份原答已贯通，两阶段首答作为正式结果保留。

主聊天完成启动前汇报后，本端启动正式评分。初始12并发向24过渡采用不相交会话集合：旧在途会话自然完成，新r2控制器填补剩余并发；不终止推理worker或模型、不重评已完成回答。实际VLM配置入口为 `active-config.json`，交接证据为 `vlm-overlap-transition.json`，r2源码冻结于 `/home/chs/umm_image_edit/Lance-MultiTurn-Editing/runtime/quality_scoring_a100_20261031_r2`。

固定指标使用CPU2持久worker。MagicBrush字幕固定为revision `6c254560879df7851233ea0fd2ae2a62764d0ef2`、SHA256 `311466b3c94306f238efd83097217bc9f041c04f6bb23881a57c3f559ad62012`，直接读取原生试跑的本地文本；不逐会话联网查询latest。相关网络准备错误保留日志，已以独立metrics r3续跑成功，53个此前完成的指标任务复用。指标配置为 `config-metrics-r3.json`，归属为 `metric-admissions.json`；原始错误标记随成功完成清除，日志保留。

Omni共享QA库73条的身份核对通过，三组使用同一份冻结文本。本端VLM与固定指标按最终分工接入Omni。本批已完成；追溯执行配置时读取 `active-config.json`，不使用已暂停的旧admissions配置恢复已完成任务。

## 全批终态与证据归属

2026-10-31三组原生评分已全部完成。A800_0唯一全局汇总的 `validation.json` 与 `completion-acceptance.json` 均passed：639会话、2622输入轮，缺失输入和未解决任务均为0。分数、原生实际分母及用户授权的Omni10项／MICE3项独立修复见[完整结果](quality-scoring-results-20261031.md)。不得把A100局部计数与已含本端结果的全局计数相加。

A100本端原件保留于 `/home/chs/umm_image_edit/outputs/quality_scoring_20261031_v1/`；完整推理与评分证据已汇入A800项目 `outputs/quality_results_consolidated_20261031_v1/`，其中 `scores/` 指向唯一全局汇总。迁入17507文件和1124个重定位链接验收通过；A100原图、首答、修复版本及冻结runtime保留身份。跨端路径和入口见[评分管线](quality-scoring.md#a800统一汇总入口)。

评分模型、detector及本批控制进程已退出，38481／38384关闭，模型与detector临时目录已清理；A100八卡释放且未启动burn，既有代理保留。全局终态 `terminal-report.json` 记录资源回收与监控删除。11:57的中间运行快照仅保留于 `agent-handoff-snapshot.json`，不再作为当前待办。

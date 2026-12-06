# Lance-MultiTurn-Editing

Lance 多轮图像编辑研究：完整交错历史推理，MICE、ImgEdit Multi-Turn、EdiVal能力测量，注意力观测、描述分析与干预。

## 阅读入口

- [自建十样本推理](docs/custom10-inference.md)：双协议完整历史推理与人工查看。
- [当前阶段](docs/exp0-status.md)：优质评测集α2消融及四组对比、六组基线、注意力分析与第三轮干预状态。
- [α2消融协议](docs/quality-alpha2.md) / [四组评分报告](docs/quality-alpha2-results-20261101.md)：α2全213会话874轮完成，四组75项原生指标与74项同会话配对。
- [三组评分结果](docs/quality-scoring-results-20261031.md)：639会话、2622输入轮，原生分母、配对差值与证据位置。
- [文档索引](docs/README.md)：按推理、评分、注意力与查看器查阅。
- [实验资源](docs/experiment-resources.md)：固定模型、数据及环境准备。
- [双机运行](docs/multi-host-execution.md)：共享文件、主机／GPU绑定、四worker分片与独占输出。
- [源码版本](versions/README.md) / [源码同步](docs/source-sync.md)：开发、发布、部署与冻结身份。

原始指令、失败历史与首次证据保留，不挑样本／种子、不重试择优、不将评测答案输入编辑模型。模型、数据、生成图、attention和评分产物不入Git。

## 输入与推理

第n轮输入 `I0,T1,I1,...,Tn`；历史图像为模型保存后重新读入的真实RGB输出。bare-v2保留官方系统提示，user仅含原指令与交错图像；chat-v1按user／assistant角色交错并保留生成前缀。CFG-negative只移除当前指令正文。协议、配置、数据与种子进入指纹，恢复拒绝历史缺口或身份变化。

30步、shift3.5、text/image CFG4/1、区间`(0.4,1]`、global/min0、BF16、base seed42；MICE／ImgEdit为768面积桶，EdiVal为512×512。none重算历史，images缓存图像编码，prefix另缓存历史KV，会话结束清空。详细协议及六组配置见[六组实验](docs/sixrun-20261007.md)与[EdiVal推理](docs/edival-inference.md)。注意力格式和v1空间语义限制见[观测说明](docs/attention-observation.md)。

## 环境与检查

依赖以 `pyproject.toml` 为准。服务器两机共享项目为 `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`，Lance环境为 `/media/datasets/lihaoran/chs/umm_image_edit/conda/envs/lance`，模型与数据为 `/media/datasets/lihaoran/chs/umm_image_edit/model`、`/media/datasets/lihaoran/chs/umm_image_edit/dataset`。安装入口 `scripts/install_lance.sh`；评分环境独立，固定版本见资源清单。

第三台A100的项目与环境为 `/home/chs/umm_image_edit/Lance-MultiTurn-Editing`、`/home/chs/umm_image_edit/envs`；同机共享模型、公开数据和benchmark分别位于 `/home/zecongt/models`、`/home/zecongt/data`、`/home/zecongt/benchmark`，不与A800共享存储。迁移后的旧路径不设兼容链接，历史运行脚本须适配当前路径并重新验收。α2双端终态见[消融协议](docs/quality-alpha2.md)；既有α10推理与三组评分分别见[A100推理](docs/quality-focus-a100.md)及[A100评分](docs/quality-scoring-a100.md)。历史命令中的 `/home/chs/exp0_attention` 不作为A100项目路径。

在已准备环境的仓库根执行CPU检查：

```bash
python -B -m lance_mice.runner --selection all --profile dp2 --dry-run
python -B -m lance_mice.imgedit --selection all --dry-run
python -B -m lance_mice.edival --selection all --dry-run
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```

全量入口分别为 `scripts/full_mice_job.py`、`scripts/full_imgedit_job.py`、`scripts/run_edival_job.sh`；干预见[运行协议](docs/global-intervention.md)。真实GPU任务须有独立任务身份和新输出目录，不对已完成目录重新生成。推理输出 `run/<split>/<sample>/` 保存session、逐轮PNG／JSON和可选attention；最终验证真实历史、来源、覆盖、数值及冻结源码。CPU或工程通过不替代编辑能力结论。来源与许可见[第三方说明](THIRD_PARTY_NOTICES.md)。

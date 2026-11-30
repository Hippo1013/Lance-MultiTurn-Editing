# Lance-MultiTurn-Editing

本工作树的 `exp1` 分支用于 UMM 的 Lance 多轮编辑与 VLM 注意力干预开发。分支从 exp0 的发布基准派生，以下输入协议、运行命令和实验资料均描述继承的 exp0 实现。exp1 的方案与阶段见本地 UMM 工作区 `多轮次图像编辑/exp1/README.md`，A100 的试跑记录由其工作区入口索引。

## 阅读入口

- [exp1 Lance 预实验运行与验收](docs/exp1-lance-run.md)：本分支新增的 VLM 选择＋注意力增强全量管线（`src/lance_mice/exp1/`、`scripts/exp1_lance.py`）。
- [exp0基准快照](docs/exp0-status.md)：派生分支时继承的阶段记录。
- [文档索引](docs/README.md)：按推理、评分、注意力与查看器查阅。
- [实验资源](docs/experiment-resources.md)：固定模型、数据及环境准备。
- [源码版本](versions/README.md) / [源码同步](docs/source-sync.md)：开发、发布、部署与冻结身份。

原始指令、失败历史与首次证据保留，不挑样本／种子、不重试择优、不将评测答案输入编辑模型。模型、数据、生成图、attention和评分产物不入Git。

## 输入与推理

第n轮输入 `I0,T1,I1,...,Tn`；历史图像为模型保存后重新读入的真实RGB输出。bare-v2保留官方系统提示，user仅含原指令与交错图像；chat-v1按user／assistant角色交错并保留生成前缀。CFG-negative只移除当前指令正文。协议、配置、数据与种子进入指纹，恢复拒绝历史缺口或身份变化。

30步、shift3.5、text/image CFG4/1、区间`(0.4,1]`、global/min0、BF16、base seed42；MICE／ImgEdit为768面积桶，EdiVal为512×512。none重算历史，images缓存图像编码，prefix另缓存历史KV，会话结束清空。详细协议及六组配置见[六组实验](docs/sixrun-20261007.md)与[EdiVal推理](docs/edival-inference.md)。注意力格式和v1空间语义限制见[观测说明](docs/attention-observation.md)。

## 环境与检查

依赖以 `pyproject.toml` 为准。A100 的本工作树为 `/home/chs/umm_image_edit/exp1/Lance-MultiTurn-Editing`，固定权重路径为 `/home/zecongt/models/Lance`。下列命令适用于已准备好依赖的工作树；正式 exp1 运行设置以方案和后续验收为准。

在已准备环境的仓库根执行CPU检查：

```bash
python -B -m lance_mice.runner --selection all --profile dp2 --dry-run
python -B -m lance_mice.imgedit --selection all --dry-run
python -B -m lance_mice.edival --selection all --dry-run
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```

全量入口分别为 `scripts/full_mice_job.py`、`scripts/full_imgedit_job.py`、`scripts/run_edival_job.sh`；干预见[运行协议](docs/global-intervention.md)。真实GPU任务须有独立任务身份和新输出目录，不对已完成目录重新生成。推理输出 `run/<split>/<sample>/` 保存session、逐轮PNG／JSON和可选attention；最终验证真实历史、来源、覆盖、数值及冻结源码。CPU或工程通过不替代编辑能力结论。来源与许可见[第三方说明](THIRD_PARTY_NOTICES.md)。

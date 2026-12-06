# Lance-MultiTurn-Editing

Lance 多轮图像编辑研究：完整交错历史推理，MICE、ImgEdit Multi-Turn、EdiVal能力测量，注意力观测、描述分析与干预。

## 阅读入口

| 用途 | 入口 |
| --- | --- |
| 实验范围、主要结论与未决事项 | [exp0 实验状态](docs/exp0-status.md) |
| 历史输入、生成配置与评测协议 | [六组实验](docs/sixrun-20261007.md) · [EdiVal 推理](docs/edival-inference.md) |
| 注意力观测、分析、干预与验收 | [技术文档索引](docs/README.md) |
| 环境、数据来源与并行执行 | [资源清单](docs/experiment-resources.md) · [双机运行](docs/multi-host-execution.md) |
| 开发版本与冻结运行 | [版本索引](versions/README.md) · [源码同步](docs/source-sync.md) |

## 环境与检查

依赖见 [pyproject.toml](pyproject.toml)，安装入口为 [install_lance.sh](scripts/install_lance.sh)。推理与评分使用独立环境。A100 的部署位置和验收分别见[推理](docs/quality-focus-a100.md)与[评分](docs/quality-scoring-a100.md)。

在已准备环境的仓库根执行CPU检查：

```bash
python -B -m lance_mice.runner --selection all --profile dp2 --dry-run
python -B -m lance_mice.imgedit --selection all --dry-run
python -B -m lance_mice.edival --selection all --dry-run
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```

全量入口分别为 `scripts/full_mice_job.py`、`scripts/full_imgedit_job.py`、`scripts/run_edival_job.sh`；干预见[运行协议](docs/global-intervention.md)。真实GPU任务须有独立任务身份和新输出目录，不对已完成目录重新生成。推理输出 `run/<split>/<sample>/` 保存session、逐轮PNG／JSON和可选attention；最终验证真实历史、来源、覆盖、数值及冻结源码。CPU或工程通过不替代编辑能力结论。来源与许可见[第三方说明](THIRD_PARTY_NOTICES.md)。

# Lance-MultiTurn-Editing

本仓库的 `exp1` 分支实现 Lance 多轮编辑、VLM 引导的注意力干预，以及 Lance 与 BAGEL 共用的评分管线。

| 用途 | 入口 |
| --- | --- |
| 运行预实验、校验会话与恢复 | [Lance 运行与验收](docs/exp1-lance-run.md) |
| 评分与汇总 | [评分管线](docs/exp1-scoring.md) |
| 继承的 exp0 协议与历史版本 | [文档索引](docs/README.md) · [版本清单](versions/README.md) |
| 依赖与来源 | [Python 依赖](pyproject.toml) · [第三方说明](THIRD_PARTY_NOTICES.md) |

UMM 工作区的 `多轮次图像编辑/exp1/README.md` 索引研究方案、样本和结果。单独使用本仓库时，从上表的运行文档进入。CPU 测试在已安装依赖的仓库根目录运行。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```

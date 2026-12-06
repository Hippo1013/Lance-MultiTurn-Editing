# 源码同步与部署边界

GitHub维护代码、配置、测试、页面、分析程序及必要说明。模型、原始数据、生成图、attention、数值产物、评分数据库、运行日志和验收清单保存在服务器；本地UMM的课题、研究报告、最终图表、管理规则与助手日志不整体发布。

## 版本核对

| 状态 | 核对方法 | 含义 |
| --- | --- | --- |
| 本地开发工作树 | `git status --short --untracked-files=all`、`git diff`及未跟踪文件 | 包括HEAD之外的开发内容；HEAD相同不表示开发内容已同步 |
| GitHub发布版本 | `git fetch origin`，比较`HEAD`与`origin/main`及`git ls-remote origin refs/heads/main` | 确认提交已发布，不证明服务器已部署 |
| 服务器开发目录 | 对明确部署文件核对路径与SHA256，另记录Git ref（若有） | 服务器可能单文件部署，Git ref不能代替实际内容 |
| 冻结runtime | 原manifest及首次实验身份、逐文件SHA256 | 保持原字节；开发或发布更新不能覆盖它 |

A800共享目录的`.git`所有者与SSH用户不同；Git若提示`dubious ownership`，可对该次命令使用`git -c safe.directory=/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal -C /media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal status --short --branch`，不必修改全局Git配置。

提交前审阅全部已跟踪修改和新增文件，按目录明确加入代码及必要说明，检查排除目录和敏感内容，再运行CPU检查。提交后从该提交的独立导出检查依赖、文档链接与测试，避免只在带未跟踪文件的开发目录中通过。推送前再次fetch；若main出现新提交，先核对差异，不强推、不覆盖他人修改。

## 克隆与CPU验证

安装所需Python版本与依赖以`pyproject.toml`为准。在独立环境中执行`python -m pip install -e .`，然后在仓库根运行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```

2026-12-06发布时在无torch的Python 3.13中运行：175项通过、3项跳过；需要torch的4个测试模块（`test_intervention`、`test_local_intervention`、`test_packed_batch`、`test_speed_candidate`）及`test_imug`中3项未运行；`test_focus_supervisor`的2项失败，原因是测试夹具里的组缺少`turns`字段，脚本`run_focus_full.py`未改。attention分析的额外数学检查见[分析入口](attention-analysis.md#本地cpu检查)。本地CPU通过不替代CUDA／模型验收或真实数据覆盖。运行实验还需[资源清单](experiment-resources.md)、已验收环境与独立的新任务身份。

## 服务器更新

GitHub推送与服务器部署分别授权、分别验收。部署前明确目标机、目录、文件集合和原状态，核对运行进程；只更新授权的开发目录，核对实际文件哈希。不执行整目录覆盖，不改写`runtime/`、原始输出和首次裁判回答。历史复现使用[版本索引](../versions/README.md)或服务器冻结清单，而不是最新main。

两台A800统一使用共享工作根目录`/media/datasets/lihaoran/chs/umm_image_edit`；更换开发机时先确认同一公共盘挂载与项目路径，再更新SSH入口、主机／GPU身份及本机设施；公共资产不因实例更换重复部署或重跑。共享目录只部署一次，另一机无需再次复制；变更会立即影响两机。部署与任务启动须按[双机运行](multi-host-execution.md)显式划分写入范围，活动源码与环境保持只读。六组历史归档与产物位置见[存储布局](storage-layout-20261007.md)，当前EdiVal v2及分析任务见[分析入口](attention-analysis.md)。历史共享GPFS队列不作为新实验调度目录。

目录整理后，文档中的现存资产位置指向新工作根目录；历史清单、日志、首答和冻结runtime保留原内容。部分历史脚本仍包含原绝对路径，重新使用前须适配并验证；查看器使用单独的当前路径配置。

## A100 独立部署

第三台服务器`a100`的账号主目录为`/home/chs`，研究工作区为`/home/chs/umm_image_edit`，与A800公共盘不共享。项目为`/home/chs/umm_image_edit/Lance-MultiTurn-Editing`，独立环境为`/home/chs/umm_image_edit/envs`；同机共享模型、公开数据和benchmark分别位于`/home/zecongt/models`、`/home/zecongt/data`、`/home/zecongt/benchmark`。迁移后不保留旧路径兼容链接；历史清单、回执与冻结runtime保留原绝对路径，原脚本须在新任务中适配当前路径并重新验收，不能直接作为已验证的重跑入口。后续服务器间迁移只传任务所需数据、结果和必要配置／版本清单；权重按固定版本在目标机重新下载，环境按依赖清单重新安装，不复制权重、Conda／venv目录或环境归档。各机分别验收，不迁移机器私有凭据。A800与A100的PID、代理、端口和GPU身份独立。Qwen3.8裁判的固定版本及正式评分部署见[A100评分](quality-scoring-a100.md)，旧四维试跑仅为工程／协议偏离证据，不能作为原生评分入口。

## 发布与部署快照

GitHub与本地两行核对于2026-12-06，A800、A100两行及下方逐文件对比为2026-11-03快照（Asia/Shanghai）。Git引用和工作树分别核对，后续任务须重新检查。

| 位置 | Git引用 | 文件身份与边界 |
| --- | --- | --- |
| GitHub `main` | 2026-12-06发布了本地开发树的全部代码与文档，提交号以`git ls-remote origin refs/heads/main`为准 | 发布不代表服务器已部署 |
| 本地开发仓库 | 与GitHub `main`一致，无未提交改动 | 下方服务器对比中的“仅本地”文件已随此次发布进入GitHub |
| A800共享开发目录 | 本地`main`为`c01f1e67124d42fd1f5c681d431bb7b1e05a7d73`；更新后的`origin/main`为`fefe652`，落后17个提交 | 本地HEAD只跟踪2个文件，工作树有2个已跟踪修改和334个未跟踪文件；不得直接pull或reset覆盖现有文件 |
| A100独立开发目录 | HEAD为`fefe652`；32个已跟踪修改、88个未跟踪文件 | 按任务部署，不是本地工作树的完整镜像 |
| 冻结runtime | 各任务manifest与终态回执 | 保留原字节，不纳入开发文件对齐 |

对`git ls-files --cached --others --exclude-standard`可见的`scripts/`、`src/`、`tests/`、`configs/`、`web/`、`analysis/`中的`.py/.sh/.json/.js/.html/.css/.toml`普通文件按相对路径及SHA256比较；不含docs、versions、runtime及outputs。本地集合473项，A800集合257项，A100集合289项：

| 与本地比较 | 同路径同内容 | 同路径不同内容 | 仅本地 | 仅服务器 |
| --- | ---: | ---: | ---: | ---: |
| A800共享开发目录 | 229 | 17 | 227 | 11 |
| A100独立开发目录 | 274 | 13 | 186 | 2 |

同名差异并非都只是路径：本地和A100顶层`src/lance_mice/omni_pipeline.py`使用不同的VAE输入／缓存位置记录，`semantic_pipeline.py`对这些位置的处理也不同；本地与A100的`scripts/quality_results_consolidate.py`在α10来源选择和验收条件上不同。A100独有`scripts/migrate_quality_assets.py`与`scripts/test_quality_scoring.py`。这些是开发目录的对比，不能据此推断历史冻结runtime的行为，也不能自动选择一端覆盖。上述数字只说明开发部署范围，不据此判定冻结实验缺失或未完成。当前三组实验以[结果文档](quality-scoring-results-20261031.md)及绑定的运行清单为准。

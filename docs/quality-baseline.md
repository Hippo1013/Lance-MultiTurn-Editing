# 优质评测样本无干涉推理

## 数据与协议

最终集为八项来源的213个会话、874轮，最长10轮。服务器数据为`/media/datasets/lihaoran/chs/umm_image_edit/dataset/优质评测样本/`；指纹`38c84b10a3abdb77b3569a32076da363cb37b3d7e5f780f64481be81bb14b634`。排除mice-cu-328、mice-cu-299、weave-081、weave-084；不改变旧候选池及用户审查记录。

使用官方image_edit/image system（SHA256 `fd17d2bf186ddbfbd985af0db10314fedf49a29ef55103da23309fe51491f75b`）、英文原文和完整user/assistant交错历史。后续图像必须来自本运行保存回读的PNG，不使用官方后续输入或GT。WEAVE四个保留会话显式标记Image编号，当前assistant生成前缀带对应输出编号；原始指令保持不变。

30步、shift3.5、text/image CFG4/1、BF16、768面积档位按原图宽高比分桶、CFG区间(0.4,1]、global/min0、prefix缓存、基础种子42按稳定会话ID和轮次派生。无干预、无attention原始数组、无自动评分。上述生成参数依据官方shell图像编辑示例；交错协议、派生种子及Omni适配不等于官方原生入口数值复现。

## 运行接口

源码入口`scripts/quality_eval.py`：`build-dataset`冻结来源；`dry-run`校验全资产与覆盖；`prepare`创建新清单；`run --resume`校验并复用完整历史；`validate`逐会话核对真实模型输入trace与输出。数据构建读取服务器本地已验证的八项查看器manifest及原标注，正式推理不依赖HTTP服务。

新建worker参数为`--run-id`、`--worker-id`、`--shard-id`、`--num-shards`、`--output`、`--device`；本批只允许单分片，外部绑定单张GPU UUID，内部`cuda:0`。结果在`hosts/a800_0/gpu0/results/<dataset>/<id>/`。输出图和逐轮JSON为后续评分入口，数据集annotation中的参考材料与生成历史分离。

固定runtime：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/quality_baseline_20261029_r1`。预检输出`outputs/quality_preflight_20261029_v1`，正式输出`outputs/quality_baseline_20261029_v1`（均相对服务器项目根）。预检覆盖每个来源最长会话及全部WEAVE会话，选择在生成前冻结；完整通过后才运行正式集。

运行清单保存实际源码SHA256、数据指纹、模型文件大小／mtime、system和生成参数。模型身份检查为现有文件stat机制，不冒充本次重新计算全部权重SHA256。运行期间模型、环境和冻结源码只读。

`scripts/run_quality_baseline.sh PREFLIGHT_OUTPUT FORMAL_OUTPUT`仅在0号机GPU0 burn已停止、GPU空闲后执行；依次预检生成、预检验收、正式生成、正式验收。退出清理mktemp目录；确认GPU无进程后恢复原burn，实际加载由现场核验。独立tmux会话承载运行与日志。

## 验收与状态

6项CPU测试已通过：10轮断点续跑与旧文件身份、WEAVE编号及CFG正文移除、历史图篡改拒绝、孤立输出／缺轮拒绝、指令修改拒绝、普通协议不变。全数据dry-run通过：213会话、874轮、545图像资产和213份原标注。

2026-10-29，独立原生标注核验通过213会话874条指令，回执为正式输出目录`dataset-audit.json`。11会话52轮GPU预检已完整通过，覆盖八项来源、10轮长链和全部四个WEAVE会话；预检回执`outputs/quality_preflight_20261029_v1/validation.json`。预检只核对工程身份，不进行质量择优。

正式组于2026-10-29 02:59:21（Asia/Shanghai）完成213会话、874张首次输出，`validation.json`为passed，进程退出码0。正式worker从00:50:11运行至02:59:21，共7750.64秒（约2小时9分11秒，含模型初始化和逐会话处理）；逐轮推理调用累计7335.60秒（约2小时2分16秒）。未发生续跑、协议变更或效果择优重采样；预检52张独立保存，不计入正式分母。

| 数据集 | 会话 | 正式输出 | 推理调用累计秒数 |
| --- | ---: | ---: | ---: |
| CompBench | 11 | 22 | 151.69 |
| I2EBench | 72 | 153 | 1089.26 |
| LME | 44 | 440 | 4158.15 |
| MagicBrush | 26 | 62 | 438.30 |
| MICE | 24 | 72 | 531.23 |
| MSE | 7 | 35 | 279.48 |
| Omni IIE Bench | 25 | 73 | 552.69 |
| WEAVE | 4 | 17 | 134.80 |
| 合计 | 213 | 874 | 7335.60 |

全量验收核对system、原指令、种子、正负CFG图文顺序、WEAVE编号、输出尺寸及生成历史哈希链；正式运行无干预、无GT历史输入。最大记录显存分配峰值为20.66 GiB。`environment.json`记录实际推理环境，`completion.json`记录覆盖、耗时、验收文件哈希和资源终态；汇总入口为`scripts/summarize_quality_baseline.py`，只读取既有结果，不生成新图。

03:02现场核验无残留推理进程，GPU0原burn恢复且实际训练；GPU0/1各一份burn loop，monitor/watch_dog保留。任务临时目录已移除。每10分钟检查的定时任务在收尾时删除，聊天不归档。

本阶段完成推理脚本、数据冻结及无干涉组生成。后续α5／α10干预和三组原生评分已于2026-10-31完成，见[三组评分结果](quality-scoring-results-20261031.md)；本页的生成验收不代表编辑质量。

## 缓存空间标记边界

本批冻结trace的VAE `spatial_tokens`仍使用原始输入范围，不能直接用于区域注意力统计或干预。该辅助字段不参与本批无干涉生成，因此无需作废或重跑正式结果。开发版本的修正、独立缓存身份检查与输出一致性证据见[图像缓存空间标记验证](cache-trace-validation.md)；不回写本批trace或冻结runtime。

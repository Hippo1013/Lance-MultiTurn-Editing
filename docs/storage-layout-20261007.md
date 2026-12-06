# 实验资产存储布局

## 公共工作目录

两机统一使用 `/media/datasets/lihaoran/chs/umm_image_edit`。源码、环境、工具、模型、数据和实验产物均存放在此公共根目录；后续任务不在开发机 `/home` 存放资产。开发机更换不改变这些公共路径，无需复制模型、数据、环境或冻结产物；主机私有入口和进程服务按[双机运行](multi-host-execution.md)重新核对。本地只维护研究方案、结论、必要源码、最终图表与证据入口，完整实验资产不入Git。

| 内容 | 公共目录下的入口 |
| --- | --- |
| Lance开发目录与实验导航 | `exp0_attention/Lance-infer-on-EdiVal/DIRECTORY.md` |
| 六组全量图像、评分、首答、队列与验收 | `exp0_attention/Lance-infer-on-EdiVal/outputs/sixrun_20261007/experiment/` |
| 各任务图像、评分与实验分片 | `exp0_attention/Lance-infer-on-EdiVal/outputs/`中原批次目录 |
| 冻结runtime | `exp0_attention/Lance-infer-on-EdiVal/runtime/` |
| 来源不同的同名内容 | `variants/a800_1/`；同名异内容保留来源，禁止按时间覆盖 |
| 模型、原始数据与环境 | `model/`、`dataset/`、`conda/envs/` |
| SIGMA／DICE独立项目 | `image-edit-region/` |
| 查看器与人工评审 | `tools/visualization-viewers/`及其`registry.json` |
| 样本质量审查与用户选择 | `exp0_attention/sample_quality_review_20261027/` |
| 代理状态 | `net_proxy/a800_0/`、`net_proxy/a800_1/` |

历史attention原始数组、逐步记录及派生NPZ缓存不再保留；现有报告、图表和汇总统计仍保留。原始JSON中的attention路径属于历史引用，不表示对应数组当前仍存在；重新计算需要独立的新采集任务。

## 历史路径

A800 的历史路径 `/home/chs/<相对路径>` 和迁移前的 `/media/datasets/lihaoran/chs/<相对路径>`，当前对应 `/media/datasets/lihaoran/chs/umm_image_edit/<相对路径>`。历史日志、回执、清单和冻结源码中的路径保留原样；历史命令不能直接视为现用入口，应先核对当前路径；查看器应先查阅 `tools/visualization-viewers/registry.json`。A800 的 `legacy-exec` 只供部分既有历史查看器进程使用，不代表旧路径在系统中可直接访问；A100 的迁移目录不保留旧路径兼容链接。

## 实验身份与并行边界

原始JSON、日志、冻结源码与首次回答保留原字节，历史绝对路径不作批量替换。读取历史产物时使用上述路径映射，部分 A800 历史查看器使用专用运行入口；SHA256、fingerprint、首次裁判回答和来源主机仍表示原实验身份。相同内容只保留一份实体，不同实验分片在原相对目录下互补；同名异内容通过来源目录分别定位，不把两次独立实验结果合成一次实验。

共享路径不表示进程、GPU、回环端口或机器状态共享。两机并行任务必须显式划分worker、日志、锁与输出目录，禁止同时写同一可变文件；GPU重编号、静态分片、跨机互斥及服务写入者见[双机运行](multi-host-execution.md)。EdiVal逐轮输入保持正式阶段前暂停；目录操作不解除任务授权和暂停门槛。

## 公共设施

`/media/damoxing/tangzecong`下既有burn、monitor、watch_dog与其环境继续按设施规则使用。代理的配置、缓存和日志按机器隔离；私有订阅与凭据不进入公开文档或Git。旧证据中的路径只用于追溯，不作为新任务的默认工作目录。

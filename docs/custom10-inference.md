# 自建十样本双协议推理

本文命令保留原实验或历史部署上下文，不是新任务启动入口。当前共享路径、旧路径兼容及双机资源边界见[双机运行](multi-host-execution.md)；已有结果不重跑，查看服务优先使用统一查看器入口。

## 实验协议

本实验对自建历史依赖编辑集的全部10个样本运行bare与chat两种输入构造，每组33轮、合计66张生成图。样本2、9、10各4轮，其余各3轮。编辑效果由用户人工查看，不运行自动评分或attention采集。

模型只接收各样本编辑章节中的原始中文指令及原图／本组真实历史输出。任务类型、历史依赖说明、原图生成提示词仅供查看器展示。每轮首次PNG保存后重新读入，失败编辑也保留进入下一轮；不按效果重采样。

- bare：单个user内按`I0,T1,I1,T2,…,Tn`顺序排列。
- chat：`user(I0,T1),assistant(I1),user(T2),…`，最后保留assistant生成前缀。
- 两组使用[LANCE官方源码](https://github.com/bytedance/Lance/blob/9717d9160ed16fedfdad5ce39ccbc6c9d69695e0/data/common.py)的image_edit/image system全文，保留两处U+2019。SHA256为`fd17d2bf186ddbfbd985af0db10314fedf49a29ef55103da23309fe51491f75b`。专用pipeline替换system字符串，共享依赖及旧runtime不变。
- 768×768、30步、BF16、seed42、shift3.5、text/image CFG4/1、区间`(0.4,1]`、global/min0、prefix缓存。每个样本／轮次的派生种子不含协议名，因此两组配对一致。
- CFG-negative仅移除当前指令正文，保留历史、图像及角色边界。

## 运行入口

0号机项目根目录为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`。数据目录为`/media/datasets/lihaoran/chs/umm_image_edit/dataset/custom-history-10-v1`；独立runtime为项目下`runtime/custom10_20261025_v3`，产物为`outputs/custom10_20261025_v3`。执行环境为`/media/datasets/lihaoran/chs/umm_image_edit/conda/envs/lance/bin/python`。

先在服务器运行`build-dataset`生成独立的`dataset.json`：每条样本包含编号、原图相对路径、完整编辑指令序列与查看器元数据，记录原始22文件哈希及数据集指纹。推理直接加载此结构化文件；Markdown仅用于一次性构建及来源验证，不在推理时重新提取指令。两组分别加载一次模型，按编号1～10连续完成全部会话。

在runtime根目录执行，下列`$output`指向上述产物目录：

以下及本文后续保留的历史命令包含旧路径，仅供追溯；使用前按[存储布局](storage-layout-20261007.md#历史路径)核对并适配，不能直接重启旧批次或冻结 runtime。

```bash
python -B scripts/custom10_eval.py build-dataset --dataset /home/chs/dataset/custom-history-10-v1
python -B scripts/custom10_eval.py prepare --dataset /home/chs/dataset/custom-history-10-v1 --output "$output"
python -B scripts/custom10_eval.py run --output "$output" --protocol both --gpus 0,1
python -B scripts/custom10_eval.py validate --output "$output"
python -B scripts/custom10_eval.py serve --output "$output" --port 8775
```

`prepare`只允许新目录，冻结数据22文件、指令、system、实际runtime源码与模型文件身份。`run --resume`核验并复用已完成轮次，原有完整输出不覆盖；独占worker锁避免同组重复运行。每个样本按实际轮数调用既有`run_session`，支持第4轮。

正式服务器生命周期由`scripts/run_custom10_worker.sh MODE GPU OUTPUT`管理，一次完成本组10个样本和验证。该脚本须在对应burn已停止、GPU已确认空闲后启动。退出时清理独立系统临时目录，核实卡上无计算进程后向原授权pane发送burn恢复命令；实际恢复还须现场验证。技术中断后的接续使用入口的`--resume`，完整结果不覆盖。

## 证据与查看器

`plan.json`保存实验指纹，`{bare,chat}/run.json`保存协议身份，`{bare,chat}/custom10/编号/`保存session、原图副本、逐轮PNG与JSON。JSON记录输入哈希链、输出哈希、原文指令、种子、实际ViT/VAE／文本trace及system身份。`validation.json`只代表工程完整性，不代表编辑成功率。

查看器仅监听服务器回环，默认8775，遇占用顺延；实际端口写`viewer.json`。两组上下对齐，展示全部轮次、中文指令及历史依赖说明，支持放大和任意版本并排比较。通过SSH本地转发访问，生成图保留在服务器。

## 验收标准

- 数据22文件传输哈希一致，10张原图、33条指令、三／四轮分布正确。
- 官方system逐字匹配；两组实际角色边界及图文顺序正确，CFG仅移除当前正文。
- 每组33张768×768输出，每轮输入为原图与本组此前保存的真实PNG；配对种子一致。
- 四轮中断续跑仅生成缺失轮次，历史篡改被拒绝。
- 查看器样本导航、第四轮、两组／历史版本比较、放大和全部图片HTTP访问通过。
- 两个worker退出，空闲卡原burn各一个且实际加载；查看器和SSH转发保留。

## 执行结果

官方入口的样本1／2首轮对照见[原生推理对照](custom10-native-comparison.md)。

样本3／4的明确对象、上一轮图片单轮链对照见[单轮编辑对照](custom10-single-control.md)。

2026-10-25在0号机完成。服务器已将原始文件构建为独立`dataset.json`，SHA256为`81de0cb1dda4122f341271a8d8e0c175caa0f0af6b61e40f34e8d1ec7a4e1d53`。两组分别一次加载模型并按编号连续运行全部10个样本；bare与chat各33张，共66张768×768输出。所有样本使用原始中文指令和本组真实生成历史。

全量`validation.json`通过，33组配对种子一致，10个样本首轮逐像素一致。服务器`http-validation.json`核验76张图片的HTTP内容与原文件哈希、尺寸一致；本地SSH转发亦逐一通过76条图片路由。浏览器已实测样本切换、第四轮、放大与任意历史／双协议版本比较。5项针对性CPU测试通过。两个推理worker正常退出，GPU0/1原burn各恢复一个并确认实际训练；独立worker临时目录已清理。

结果与证据位于上述v3产物目录，查看器地址为`http://127.0.0.1:8775`。这些验收只确认运行与输入来源完整性，编辑效果留待用户主观判断。

## 新版指令推理

2026-10-25按用户最终确认的中文指令重新构建`/home/chs/dataset/custom-history-10-v2/dataset.json`，SHA256为`2ad8204444c39306bb02fe86d4358f76e5b0528c67c9876a202fcd6c14d1d121`。22个来源文件与本地逐文件哈希一致；原图不变，保留用户要求留下的“其他地方保持不变”等表述，仅删除指定的“其他地方保持原样”。

新版冻结runtime为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/custom10_revised_20261025_v1`，产物为同项目下`outputs/custom10_revised_20261025_v1`。13个清单内源码文件与原v3完全相同；官方system、模型文件、运行环境和推理参数保持一致。GPU0运行bare、GPU1运行chat，各自一次加载模型并连续完成10个样本，每组33张、合计66张。全部66个实际种子与旧运行对应轮次一致，33组协议配对种子一致；每组使用自己的已保存输出作为后续历史。

新版`validation.json`与`http-validation.json`均通过：指令与新版数据集逐轮一致，历史链完整，10组首轮输出逐像素相同，76张原图／结果图片的HTTP字节哈希及尺寸正确。旧v3结果的177个受保护文件哈希保持不变，校验清单为新版产物内的`old-results-identity.json`。两个worker正常退出，独立临时目录已清理，GPU0/1各恢复一个原burn并核实实际加载。

新版查看器与SSH转发保留在`http://127.0.0.1:8787`，只展示新版指令的顺序排列与角色交错两组。浏览器已验证样本导航、第四轮展示、图片放大、同轮及任意历史比较，本地转发的76条图片路由全部通过。运行终态记录在新版产物内的`completion.json`；工程验收不评价编辑效果。

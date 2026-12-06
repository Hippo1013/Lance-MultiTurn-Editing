# 原图与累计指令对照

## 输入协议

本组先在样本3、4验证，再扩展到全部10个样本。直接读取新版十样本数据集`custom-history-10-v2`中的原始多轮指令，保留默认人物约定与省略表达；不使用[明确对象单轮链](custom10-single-control.md)补全人物后的指令。每次请求重新读取最初的1254×1254原图`I0`，只输入这一张图像，以及截至当轮的全部指令。一个user消息内先放原图，再按时间顺序放指令，指令间用中文分号`；`连接，非末轮指令的句末句号替换为分号，其他正文不变；不插入中间生成图像、assistant历史、轮次标签或额外解释。

| 轮次 | 实际角色与内容 |
| --- | --- |
| 1 | `system → user(I0,T1) → assistant生成` |
| 2 | `system → user(I0,T1,T2) → assistant生成` |
| 3 | `system → user(I0,T1,T2,T3) → assistant生成` |
| 4（样本2、9、10） | `system → user(I0,T1,T2,T3,T4) → assistant生成` |

每次请求前后清空上下文及图像缓存，前一轮输出只用于展示，不进入后轮推理。模型常驻用于避免重复加载权重。它测试从原图一次实现累计目标的能力；与单轮链相比，同时改变了输入图像和可见指令数量，不能将差异单独归因于历史文字。

官方image_edit system、权重、768×768、30步、BF16、shift3.5、text/image CFG4/1、区间`(0.4,1]`、global/min0及base seed42与前组一致。每轮目标噪声种子与已有对应轮次配对；因为始终输入原图，图像编码RNG始终使用原图ordinal0。CFG negative沿用现有规则：保留旧指令，移除当前指令正文。每轮生成一次，不根据效果重采样，不运行自动评分或attention采集。

## 实现与证据

新增入口`scripts/custom10_cumulative.py`，提供`prepare`、`run`、`validate`、`serve`。CPU段构造器`custom10_cumulative_segments.py`明确规定一张原图和按顺序排列的文本；专用`Custom10CumulativePipeline`复用已有官方system、图像预处理和采样代码。每轮保存完整正负CFG trace、实际输入指令列表、原图路径与哈希、种子、输出哈希及上下文重置标记。独立验证器检查六次输入均为同一对应原图，无生成图像输入，累计文字逐字匹配，官方system及种子正确。

本组不修改前组指令或冻结runtime。0号机新部署与产物位置为：

- `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/custom10_cumulative34_20261025_v2`
- `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_cumulative34_20261025_v2`

服务器`dataset.json`保存独立结构化两样本数据集，`plan.json`冻结来源、实际源码及44个已有参考文件的哈希。查看器同时显示原图累计指令组、明确对象单轮链、原有完整历史bare/chat，各行展示自己的实际指令，新组的第二／三轮显示累计指令全文。查看器只监听服务器回环，由SSH转发访问。

## 历史运行

此前v1错误使用了解耦后明确对象的指令，已被用户指出并由本次v2替代。v1输出保持原样，旧地址8789不作为修正结果。v2使用原始多轮指令并以分号连接，结果与验收记录另行保存。

## 修正运行结果

2026-10-25在0号机GPU0完成v2的6张首次输出。6次实际输入trace逐轮与新版数据集的原始指令核对，保留原本省略的对象表达，轮次间使用中文分号，无斜杠或换行连接。原图、官方system、推理参数和配对种子校验通过；两个样本的首轮结果与原完整历史组逐像素相同。44个已有参考文件及v1的12个逐轮产物哈希不变。

原有5项与协议3项CPU测试通过，26张图片的服务器HTTP字节哈希／尺寸及本地转发路由通过。浏览器实测原指令与分号展示、两样本切换、图片加载、放大与同轮比较。修正结果地址为`http://127.0.0.1:8790`，验收证据为v2产物内的`validation.json`、`http-validation.json`和`completion.json`。worker退出，临时目录清理，GPU0原burn恢复并核实加载；查看器和转发保留。

## 十样本扩展

扩展入口仍为`scripts/custom10_cumulative.py`，新增冻结runtime为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/custom10_cumulative10_20261025_v1`，产物为同项目下`outputs/custom10_cumulative10_20261025_v1`。样本1、2、5～10新生成27张，样本3、4直接引用已通过校验的v2六张输出，保留其原实验身份、指纹和文件路径，不复制或覆盖。合计10个样本、33张累计结果。

独立数据清单保存十样本全部原指令、逐轮累计正文、33个配对种子及原图身份。196个已有参考文件的哈希受到保护。推理按实际轮数运行，包含样本2、9、10的第四轮。查看器统一呈现累计组与原有bare/chat；样本3、4另保留已有明确对象单轮链，其余样本不显示未运行的单轮链。

2026-10-25在0号机GPU0完成全部27张新增输出，复用6张后共33张。33次实际输入的原图、原始指令、分号连接、官方system和配对种子均通过验证；10个首轮输出与完整历史组逐像素相同，196个已有参考文件哈希不变。5项原有与4项累计协议CPU测试通过，覆盖第四轮。

统一查看器与SSH转发地址为`http://127.0.0.1:8791`。115张原图／结果图片的服务器HTTP字节哈希、尺寸与本地转发路由通过；浏览器已验证十样本导航、四轮展示、原指令分号正文、放大和同轮比较。验收证据为扩展产物内的`preflight.json`、`validation.json`、`http-validation.json`、`completion.json`。worker正常退出、临时目录清理，GPU0原burn恢复并核实加载，GPU1原burn保留；验收时查看器与转发继续运行；后续连接状态须现场核查。

2026-10-26按用户要求导出离线查看器，并随后加入样本1／2／7／8的13张[原始指令单轮链](custom10-single-control.md#原始指令单轮链)。本地UMM入口为`可视化查看器/experiments/custom10-offline/index.html`，当前包含118张结果和10张原图，共128张PNG；日常浏览无需服务或端口。原服务器8791服务保留，是否仍有本地转发须现场核查。launchd托管已按用户要求撤销，不保留登录自动启动或自动重连；需要服务器入口时按工作区`docs/服务器设施.md`重新核对并转发。

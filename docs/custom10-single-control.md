# 连续单轮编辑对照

## 实验设置

2026-10-25的明确对象实验使用新版十样本数据集中的样本3、4，各运行一条三轮编辑链，共6张首次输出。每次请求只含上一轮保存后重新读取的RGB图片与当前中文指令，第一轮使用原图。每次请求前后清空模型上下文和图像缓存，不输入更早图像、历史指令或默认人物约定。模型常驻只用于避免重复加载权重。

| 样本 | 第一轮 | 第二轮 | 第三轮 |
| --- | --- | --- | --- |
| 3 | 把左边女士的工装改成深蓝色，款式不变。 | 给左边女士戴上一副黑框眼镜。 | 给左边女士戴上一顶灰色棒球帽。 |
| 4 | 把右边女士的上衣改成白色，款式不变。 | 在右边女士的脖子上系一条浅蓝色丝巾。 | 给右边女士戴上一顶草帽，帽檐不要挡住脸。 |

沿用新版实验的模型、官方image_edit system、768×768、30步、BF16、shift3.5、text/image CFG4/1、区间`(0.4,1]`和global/min0。每轮目标噪声种子与完整历史实验对应轮次一致；输入图像的ViT/VAE编码种子按其真实来源轮次配对。单轮输入的bare/chat角色结构相同，因此只生成一组，不重复生成相同请求。失败编辑照常进入下一轮，不按效果重采样，不运行自动评分或attention采集。

本次同时改变历史可见性与对象表述，用于人工诊断明确对象的连续单轮编辑能力；结果不能单独归因于其中某一个因素，也不能代表总体能力上限。

使用原始多轮指令、每轮重新输入初始原图和分号连接的累计文字的后续对照见[原图与累计指令对照](custom10-cumulative-control.md)。

## 实现与证据

入口为`scripts/custom10_single.py`，提供`prepare`、`run`、`validate`、`serve`。`prepare`在服务器生成独立`dataset.json`和来源／参数／源码清单。专用`Custom10SinglePipeline`沿用官方system和原有图像预处理／采样代码，只限制单张图像、单条指令，配对真实轮次种子并清空请求状态。基础pipeline新增可覆盖的噪声种子方法，默认逻辑保持原样；旧冻结runtime不修改。

每轮JSON记录输入文件路径、唯一输入图像哈希、指令全文、输出哈希、实际正负CFG图文trace、上下文重置标记、来源轮次、官方system和实际种子。验证器检查正负分支均只有一份ViT/VAE输入，正分支只含本轮正文，负分支移除该正文，没有历史文字；后轮输入哈希必须等于本组上一轮PNG。

0号机部署与产物分别位于：

- `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/custom10_single34_20261025_v1`
- `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_single34_20261025_v1`

完整历史参考仍使用`outputs/custom10_revised_20261025_v1`的bare/chat结果，按文件哈希保护，不覆盖原有图片或元数据。新查看器独立运行，只展示样本3、4的单轮链与已有两种完整历史结果，各行显示自己实际使用的指令，支持放大、同轮及任意历史图片比较。查看器仅监听服务器回环，通过SSH端口转发访问。

## 执行结果

2026-10-25在0号机GPU0一次加载模型完成全部6次独立请求，GPU1原burn持续运行。6次实际trace与输出链验证通过，全部目标噪声种子配对一致，32个原参考文件哈希不变；官方system逐字匹配。原有5项CPU测试通过，服务器20张图像的HTTP字节哈希与尺寸通过，本地SSH转发20条图片路由全部通过。浏览器实测样本3／4导航、全部图片加载、放大和同轮比较。

查看地址为`http://127.0.0.1:8788`。`validation.json`、`http-validation.json`与`completion.json`保存验收证据。worker正常退出，独立临时目录已清理，GPU0原burn已恢复并核实实际加载；查看器与转发保留。此次只完成工程校验，编辑效果由用户主观查看。

## 原始指令单轮链

2026-10-26新增样本1、2、7、8的单轮链，轮数分别为3、4、3、3，共13张首次输出。指令逐字复用`custom10_revised_20261025_v1`，不明确化对象，不补写英文约定或人物外貌，也不累计历史文字。第1轮输入原图与第1轮原始指令；第t轮输入本组第t−1轮保存的生成PNG与第t轮原始指令，每次请求清空上下文。失败编辑仍进入下一轮，保留原始首次结果。

模型、官方system、采样设置和配对种子沿用上述实验。独立runtime复制自已验收的`custom10_single34_20261025_v1`，仅扩展脚本的样本／原始指令选择和动态轮数，并取消pipeline对第4轮的限制；旧冻结runtime和产物保持不变。

| 内容 | 0号机路径 |
| --- | --- |
| 冻结源码 | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/custom10_single1278_20261026_v1` |
| 运行产物 | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_single1278_20261026_v1` |

准备命令为`python -B scripts/custom10_single.py prepare --output <新产物目录> --samples 1 2 7 8 --instruction-mode original`，随后使用同runtime的`run_custom10_single_worker.sh`运行。默认不带新参数仍对应样本3、4的明确对象实验；不得把新代码用于冒充旧冻结身份。

本批由0号机GPU0完成13/13张首次生成，`validation.json`与独立回读验收均通过：13次输入trace均只有上一轮保存图与当前原始指令，实际生成链、system和配对种子一致；4个首轮与完整历史bare结果逐像素相同；68个已有参考文件哈希不变。`export-images.json`记录13张源PNG的字节数和SHA256，`completion.json`记录独立验收与资源快照。worker退出码为0，临时目录已清理，GPU0恢复burn，GPU1原burn持续运行。

新结果已加入本地`可视化查看器/experiments/custom10-offline/`离线查看器。样本1、2、7、8显示“单轮链·原始指令”，样本3、4保留“单轮链·明确对象”，两者指令协议分别展示。文件校验覆盖新增13张和原有115张PNG，不构成编辑效果评分。浏览器工具限制读取`file://`，本批未做浏览器内目视验收。

后轮包含历史移除与生成轨迹分叉的共同影响；该小样本对照用于人工查看，不能据此宣称完整历史是否普遍有效。

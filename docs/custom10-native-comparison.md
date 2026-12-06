# 自建样本首轮原生推理对照

## 对照结论

两例的英文翻译与同参数原生结果见[中英文指令对照](custom10-native-language.md)。

2026-10-25直接执行LANCE官方仓库的`inference_lance.py`，分别运行自建样本1、2的第一轮。两次均正常退出，生成768×768图像。人工查看发现：样本1在上方新增醒目的大幅伪英文标题；样本2在上方、下方均新增伪英文文字。官方原生入口已复现这两例的首轮额外文字现象，说明此现象无需本项目的多轮适配代码也会出现。

这不是两条实现逐像素等价的证明，也不覆盖另外8个样本的首轮成败。原生结果与原适配结果像素不同；不能将全部像素差异直接归因为适配错误，也不能据两例认定适配链路所有细节均正确。

## 官方入口与匹配条件

官方源码固定为[bytedance/Lance `4baeee086648996f6ab12e673cbe461b0b149997`](https://github.com/bytedance/Lance/tree/4baeee086648996f6ab12e673cbe461b0b149997)。服务器源码位于`/media/datasets/lihaoran/chs/umm_image_edit/tools/Lance-native/4baeee086648996f6ab12e673cbe461b0b149997`，下载包身份与205个官方文件的SHA256保存在`source-manifest.json`。运行前后逐文件验证一致；没有修改官方模型、数据处理或推理代码。`downloads`仅引用服务器已有权重。

调度入口为`scripts/custom10_native_compare.py`，逐样本通过独立子进程直接执行官方`inference_lance.py`。不经过Omni、项目历史pipeline或已有`native_speed_probe.py`。输入JSON采用官方示例的`text,image`格式，由官方数据集类组织图文模板；每个进程只有一个原图和一条原始中文指令。

| 条件 | 原适配结果与本次原生运行 |
| --- | --- |
| 权重及原图 | 同一服务器已有LANCE权重；原始PNG文件字节一致 |
| 指令与system | 相同原始中文指令、官方image_edit/image system原文；无提示词增强 |
| 输出与精度 | 768×768、BF16 |
| 采样 | 30步、shift3.5、text CFG4、image guidance不增强、区间`(0.4,1]`、global/min0 |
| 样本1目标噪声种子 | `629307948441910504` |
| 样本2目标噪声种子 | `5734194698698652821` |
| 缓存 | 原生启用轮内KV；单轮不存在跨轮缓存复用 |

官方`main`会将`validation_noise_seed`覆盖为`validation_data_seed`，因此本次将后者显式设置为上述实际派生种子；每个进程只含一个样本，避免样本偏移改变种子。`global_seed=42`。

## 数值比较边界

原生入口保留其原有VAE全局随机数流，项目适配器使用按图像派生的独立VAE种子；两者的环境、内核及原生预处理实现也有区别。同一个目标噪声种子不代表全部中间随机张量、编码特征或计算逐元素一致。因此本次用于确认原生路径是否同样出现该现象，不作严格数值等价验收。

原生隔离环境为Python3.11.15、Torch2.8.0+cu128、torchvision0.23.0+cu128、FlashAttention2.8.3、Transformers4.49.0、Diffusers0.29.1；完整实际版本见`runtime.json`。只读复用已有dreamzero的基础包，临时venv另装官方兼容依赖，未改动共享环境或Omni环境。临时环境在验证后清理；再次运行需重新准备兼容环境，并在`prepare`指定`--native-python`。

## 产物与查看器

0号机结果根目录：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_native_20261025_v1`。

- `plan.json`、`input_1.json`、`input_2.json`：输入原文、文件身份、全部官方CLI参数及来源。
- `native_1.log`、`native_2.log`、`process_1.json`、`process_2.json`：官方入口原始日志及退出码。
- `sample_1/000001.png`、`sample_2/000002.png`：官方首次输出，未重采样。
- `comparison.json`、`runtime.json`、`validation.json`：像素差异、实际环境及验收；像素差异不是编辑能力评分。

查看器`http://127.0.0.1:8785`经SSH转发访问，按原图、现有适配首轮、官方原生首轮展示两例，点击图片查看原尺寸。原10样本查看器`http://127.0.0.1:8775`继续保留。实验只使用GPU0，完成后原burn恢复；GPU1既有burn保持运行。

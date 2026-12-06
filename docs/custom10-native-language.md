# 自建样本首轮中英文指令对照

## 实验设置

2026-10-25将自建样本1、2的首轮指令翻译成英文，分别通过未修改的官方`inference_lance.py`各生成一次。中文参考直接复用[原生首轮对照](custom10-native-comparison.md)的首次输出，没有重采样或替换。

官方源码仍为`4baeee086648996f6ab12e673cbe461b0b149997`。权重、原始PNG、官方image_edit/image system、模型与采样CLI参数、Python及主要包版本均与中文原生运行匹配。全局种子42；样本1／2的目标噪声种子分别为`629307948441910504`、`5734194698698652821`。768×768、BF16、30步、shift3.5、text CFG4、区间`(0.4,1]`、global/min0、原生轮内KV均保留。

除临时解释器和输入／输出文件路径外，CLI逐项相同；输入JSON只替换指令正文。保留了“海报／宣传图用途”和“之后添加的文字使用英文”的约定，没有追加“本轮不要加字”等新约束，也没有删除原文中的意图说明。环境版本与控制检查分别保存在`runtime.json`和`control_validation.json`。

## 英文指令

样本1：

> I want to turn this image into a poster for a stargazing event aimed at foreign tourists. All text added later must be in English. First, remove the cat and the stool in the lower-right corner to make the image a little less cluttered. Keep everything else unchanged.

样本2：

> I want to turn this photo into a promotional image for a coffee shop aimed at overseas tourists. All text added later must be in English. First, remove the folded cloth on the left side of the counter to make the countertop a little tidier. Keep everything else unchanged.

## 结果观察

| 样本 | 中文原生结果 | 英文原生结果 |
| --- | --- | --- |
| 1 | 猫和凳子不再出现，画面上方新增醒目的伪英文大标题 | 猫和凳子不再出现，画面上方新增两行醒目的伪英文 |
| 2 | 左侧折叠布巾不再出现，上方和下方新增伪英文 | 左侧折叠布巾仍清楚可见，上方和下方仍新增伪英文 |

这些是对本次图像的目视描述，没有运行自动能力评分。两张英文原生输出正常完成，尺寸均为768×768；原图、中文参考图及官方源码校验保持一致。

## 解释边界

这两例中，翻译成英文没有消除额外加字现象，样本2的指定删除也未完成。因此不能将观察到的问题简单归因为中文指令理解；同一现象可以在英文指令和官方原生入口下出现。

两种语言均保留了海报／宣传用途及未来文字规则，这些语义是否触发提前排版尚未单独检验。本次仅两个定向样本、每例一个固定种子、一种英文译法，不估计模型整体中英文能力差距，不据此宣称两种语言等价或中文理解完全没有影响。

## 产物位置

0号机产物：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_native_language_20261025_v1`。独立执行源码位于同项目`runtime/custom10_native_language_20261025_v1`，入口为`scripts/custom10_native_compare.py prepare-english`。

`plan.json`及`input_1.json`／`input_2.json`保存中英文原文、官方完整CLI及图像身份；`sample_1/000001.png`、`sample_2/000002.png`为英文首次输出。日志、环境、控制校验与结果验收保留在该目录。`comparison.json`中的reference图像是中文原生结果，内部沿用的`adapter_file_sha256`字段仅为历史字段名，不代表本次经过项目适配pipeline。

查看器`http://127.0.0.1:8786`经SSH转发访问，展示原图、中文原生、英文原生结果及两种语言的完整指令。中文／项目适配对照查看器8785和原十样本查看器8775继续保留。GPU0完成后恢复原burn，GPU1持续原burn；临时原生环境在验证后清理。

# 优质评测集 α=2 消融实验评分报告

## 实验范围

比较无干涉、α=2、α=5、α=10四组，每组213会话、874输入轮；共852会话、3496输入轮。旧三组有效分数直接复用，未重新推理或评分。生成式裁判固定Qwen3.8-Flash-Next-FP8 revision `236dfdf285828023ca3bcd3f37366c58a3469b13`，八来源保持各自原生协议。

本报告列出75项原生指标和74项同会话配对指标，不合成跨来源总分。↑表示越高越好，↓表示越低越好；数值沿用保存结果，MSE和WEAVE的原生舍入不代表新增有效精度。结果属于本次固定样本与单次推理观察，不构成统计显著性或普遍收益结论。

## 输入覆盖与原生分母

| 来源 | 每组会话 | 每组输入轮 | 无干涉评分行 | α=2评分行 | α=5评分行 | α=10评分行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CompBench | 11 | 22 | 22 | 22 | 22 | 22 |
| I2EBench | 72 | 153 | 153 | 153 | 153 | 153 |
| LME-Bench | 44 | 440 | 440 | 440 | 440 | 440 |
| MagicBrush | 26 | 62 | 26 | 26 | 26 | 26 |
| MICE-Bench | 24 | 72 | 72 | 72 | 72 | 72 |
| MSE-Bench | 7 | 35 | 23 | 18 | 11 | 13 |
| OmniIIEBench | 25 | 73 | 73 | 73 | 73 | 73 |
| WEAVE | 4 | 17 | 17 | 17 | 17 | 17 |

MagicBrush仅评各会话末轮，26行对应62输入轮，前36轮不独立计分。LME的440轮表示原生报告覆盖，不等于实际裁判请求数。MSE首次失败后停止后续评分，原生聚合仍以每组7会话为分母；有效执行轮数和跳过后缀另列，不能把跳过当作传输失败，也不能用有效轮数替换原生聚合分母。

| 组别 | MSE实际评分轮 | MSE原生跳过后缀 | MICE原生空元数据CC轮 | MICE原生默认CC轮 | Omni QA轮／冻结题 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无干涉 | 23 | 12 | 10 | 10 | 73／118 |
| α=2 | 18 | 17 | 10 | 10 | 73／118 |
| α=5 | 11 | 24 | 10 | 10 | 73／118 |
| α=10 | 13 | 22 | 10 | 10 | 73／118 |

MICE保留原生CC组合规则：对象／背景不可用时使用原协议剩余分量或默认0.5，仍计入72轮分母；检测或HTTP失败回退不计为有效原生分数。Omni每轮所有冻结问题均正确才记QA=1，再按73轮平均，不能按118个问题或模型请求数替代该分母。背景LPIPS、背景CLIP及前景LPIPS保留区域权重；其他指标保持各自原生尺度。Omni Overall只表示本项目补全QA版本，WEAVE AVG只表示其原生域／维度加权综合分。

## 原生指标比较

有效分母列依次对应无干涉、α=2、α=5、α=10；四组相同时合并标记。区域权重Σw为原生区域比例权重之和，不是会话数、像素数或注意力测量。

### CompBench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| LPIPS（感知距离） | ↓ | 0.284299 | 0.254937 | 0.283195 | 0.316661 | 22行／11会话（四组相同） |
| PSNR（峰值信噪比） | ↑ | 16.836156 | 17.929470 | 17.637141 | 16.650963 | 22行／11会话（四组相同） |
| SSIM（结构相似性） | ↑ | 0.371457 | 0.387363 | 0.392150 | 0.387046 | 22行／11会话（四组相同） |
| LC-T（编辑区域图文相似度） | ↑ | 20.946582 | 21.037311 | 19.826072 | 19.706154 | 22行／11会话（四组相同） |
| LC-I（编辑区域图像相似度） | ↑ | 0.802013 | 0.800798 | 0.789171 | 0.773362 | 22行／11会话（四组相同） |

### I2EBench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| 背景替换／准确率 | ↑ | 1.000000 | 0.833333 | 0.833333 | 0.833333 | 6行／3会话（四组相同） |
| 颜色修改／准确率 | ↑ | 0.884615 | 0.884615 | 0.730769 | 0.730769 | 26行／13会话（四组相同） |
| 计数／准确率 | ↑ | 1.000000 | 0.500000 | 0.500000 | 0.000000 | 2行／1会话（四组相同） |
| 方向感知／准确率 | ↑ | 0.500000 | 0.500000 | 0.500000 | 0.500000 | 2行／1会话（四组相同） |
| 对象移除／准确率 | ↑ | 0.875000 | 0.875000 | 0.812500 | 0.312500 | 16行／8会话（四组相同） |
| 对象替换／准确率 | ↑ | 1.000000 | 1.000000 | 0.750000 | 0.500000 | 8行／4会话（四组相同） |
| 风格修改／CLIP风格分数 | ↑ | 27.055780 | 26.338229 | 24.004427 | 21.527459 | 93行／42会话（四组相同） |

### LME-Bench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| 第1轮／成功率 SR | ↑ | 1.000000 | 0.977273 | 0.954545 | 0.545455 | 44会话（四组相同） |
| 第2轮／成功率 SR | ↑ | 0.977273 | 0.954545 | 0.863636 | 0.318182 | 44会话（四组相同） |
| 第3轮／成功率 SR | ↑ | 0.840909 | 0.840909 | 0.659091 | 0.159091 | 44会话（四组相同） |
| 第4轮／成功率 SR | ↑ | 0.613636 | 0.477273 | 0.318182 | 0.068182 | 44会话（四组相同） |
| 第5轮／成功率 SR | ↑ | 0.454545 | 0.295455 | 0.159091 | 0.022727 | 44会话（四组相同） |
| 第6轮／成功率 SR | ↑ | 0.113636 | 0.045455 | 0.045455 | 0.000000 | 44会话（四组相同） |
| 第7轮／成功率 SR | ↑ | 0.045455 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第8轮／成功率 SR | ↑ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第9轮／成功率 SR | ↑ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第10轮／成功率 SR | ↑ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第1轮／崩溃率 CR | ↓ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第2轮／崩溃率 CR | ↓ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第3轮／崩溃率 CR | ↓ | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 44会话（四组相同） |
| 第4轮／崩溃率 CR | ↓ | 0.000000 | 0.045455 | 0.090909 | 0.136364 | 44会话（四组相同） |
| 第5轮／崩溃率 CR | ↓ | 0.045455 | 0.113636 | 0.159091 | 0.272727 | 44会话（四组相同） |
| 第6轮／崩溃率 CR | ↓ | 0.045455 | 0.136364 | 0.318182 | 0.363636 | 44会话（四组相同） |
| 第7轮／崩溃率 CR | ↓ | 0.136364 | 0.159091 | 0.431818 | 0.522727 | 44会话（四组相同） |
| 第8轮／崩溃率 CR | ↓ | 0.250000 | 0.227273 | 0.500000 | 0.681818 | 44会话（四组相同） |
| 第9轮／崩溃率 CR | ↓ | 0.363636 | 0.409091 | 0.545455 | 0.840909 | 44会话（四组相同） |
| 第10轮／崩溃率 CR | ↓ | 0.363636 | 0.409091 | 0.545455 | 0.840909 | 44会话（四组相同） |

### MagicBrush

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| l2（像素均方误差） | ↓ | 0.072021 | 0.066220 | 0.064546 | 0.066915 | 26行／26会话（四组相同） |
| clip-t_oracle（参考图与目标描述的相似度） | ↑ | 0.289619 | 0.289622 | 0.289623 | 0.289628 | 26行／26会话（四组相同） |
| clip-t（生成图与目标描述的相似度） | ↑ | 0.297266 | 0.298931 | 0.286632 | 0.287220 | 26行／26会话（四组相同） |
| clip-i（CLIP图像特征相似度） | ↑ | 0.809095 | 0.807508 | 0.804061 | 0.802695 | 26行／26会话（四组相同） |
| l1（像素平均绝对误差） | ↓ | 0.172744 | 0.165954 | 0.163554 | 0.171383 | 26行／26会话（四组相同） |
| dino（DINO图像特征相似度） | ↑ | 0.668459 | 0.659999 | 0.658388 | 0.646071 | 26行／26会话（四组相同） |

### MICE-Bench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| CC（内容一致性） | ↑ | 0.697627 | 0.696883 | 0.688396 | 0.656917 | 72行／24会话（四组相同） |
| GA_CU（全局感知：上下文指代与指令遵循） | ↑ | 0.625000 | 0.555556 | 0.472222 | 0.388889 | 72行／24会话（四组相同） |
| IF（指令遵循） | ↑ | 0.541667 | 0.597222 | 0.555556 | 0.430556 | 72行／24会话（四组相同） |

### MSE-Bench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| 第1轮／成功率 | ↑ | 1.0000 | 0.8571 | 0.4286 | 0.5714 | 7会话；实评7轮（四组相同） |
| 第1轮／指令遵循 | ↑ | 10.0000 | 8.5714 | 8.7143 | 5.7143 | 7会话；实评7轮（四组相同） |
| 第1轮／一致性 | ↑ | 9.5714 | 9.5714 | 7.7143 | 8.7143 | 7会话；实评7轮（四组相同） |
| 第1轮／原生综合分 | ↑ | 9.7759 | 8.7838 | 7.7345 | 5.4902 | 7会话；实评7轮（四组相同） |
| 第2轮／成功率 | ↑ | 0.5714 | 0.2857 | 0.1429 | 0.2857 | 无干涉：7会话；实评7轮；α=2：7会话；实评6轮；α=5：7会话；实评3轮；α=10：7会话；实评4轮 |
| 第2轮／指令遵循 | ↑ | 7.7143 | 6.2857 | 3.1429 | 5.4286 | 无干涉：7会话；实评7轮；α=2：7会话；实评6轮；α=5：7会话；实评3轮；α=10：7会话；实评4轮 |
| 第2轮／一致性 | ↑ | 6.8571 | 4.8571 | 2.1429 | 4.0000 | 无干涉：7会话；实评7轮；α=2：7会话；实评6轮；α=5：7会话；实评3轮；α=10：7会话；实评4轮 |
| 第2轮／原生综合分 | ↑ | 7.1031 | 5.2621 | 2.4618 | 4.6319 | 无干涉：7会话；实评7轮；α=2：7会话；实评6轮；α=5：7会话；实评3轮；α=10：7会话；实评4轮 |
| 第3轮／成功率 | ↑ | 0.5714 | 0.2857 | 0.0000 | 0.0000 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评1轮；α=10：7会话；实评2轮 |
| 第3轮／指令遵循 | ↑ | 5.5714 | 2.8571 | 1.4286 | 2.1429 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评1轮；α=10：7会话；实评2轮 |
| 第3轮／一致性 | ↑ | 5.0000 | 2.7143 | 0.2857 | 1.2857 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评1轮；α=10：7会话；实评2轮 |
| 第3轮／原生综合分 | ↑ | 5.2648 | 2.7838 | 0.6389 | 1.5319 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评1轮；α=10：7会话；实评2轮 |
| 第4轮／成功率 | ↑ | 0.1429 | 0.1429 | 0.0000 | 0.0000 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第4轮／指令遵循 | ↑ | 3.2857 | 2.0000 | 0.0000 | 0.0000 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第4轮／一致性 | ↑ | 4.5714 | 1.8571 | 0.0000 | 0.0000 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第4轮／原生综合分 | ↑ | 3.5699 | 1.9234 | 0.0000 | 0.0000 | 无干涉：7会话；实评4轮；α=2：7会话；实评2轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第5轮／成功率 | ↑ | 0.1429 | 0.0000 | 0.0000 | 0.0000 | 无干涉：7会话；实评1轮；α=2：7会话；实评1轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第5轮／指令遵循 | ↑ | 1.2857 | 1.1429 | 0.0000 | 0.0000 | 无干涉：7会话；实评1轮；α=2：7会话；实评1轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第5轮／一致性 | ↑ | 1.2857 | 0.5714 | 0.0000 | 0.0000 | 无干涉：7会话；实评1轮；α=2：7会话；实评1轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |
| 第5轮／原生综合分 | ↑ | 1.2857 | 0.8081 | 0.0000 | 0.0000 | 无干涉：7会话；实评1轮；α=2：7会话；实评1轮；α=5：7会话；实评0轮；α=10：7会话；实评0轮 |

### OmniIIEBench

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| LPIPS（整图感知距离） | ↓ | 0.476372 | 0.479588 | 0.502515 | 0.523510 | 73行／25会话（四组相同） |
| PSNR（峰值信噪比） | ↑ | 14.229275 | 14.128992 | 13.506711 | 13.166773 | 73行／25会话（四组相同） |
| FG_CLIP_I（前景图像特征相似度） | ↑ | 0.910795 | 0.913870 | 0.903469 | 0.895984 | 73行／25会话（四组相同） |
| CLIP_I（整图图像特征相似度） | ↑ | 0.915319 | 0.912954 | 0.896601 | 0.881129 | 73行／25会话（四组相同） |
| SSIM（结构相似性） | ↑ | 0.438117 | 0.436625 | 0.424448 | 0.420804 | 73行／25会话（四组相同） |
| BG_CLIP_I（背景图像特征相似度） | ↑ | 0.916852 | 0.914456 | 0.898251 | 0.881873 | 73轮；Σw=55.164118（四组相同） |
| FG_LPIPS（前景感知距离） | ↓ | 0.200248 | 0.202512 | 0.205990 | 0.214937 | 73轮；Σw=17.835882（四组相同） |
| BG_LPIPS（背景感知距离） | ↓ | 0.385448 | 0.389770 | 0.407692 | 0.423540 | 73轮；Σw=55.164118（四组相同） |
| QA（轮级问答正确率） | ↑ | 0.726027 | 0.698630 | 0.643836 | 0.506849 | 73轮／118题（四组相同） |
| Overall（本项目补全QA综合分） | ↑ | 0.681111 | 0.672931 | 0.648915 | 0.606663 | 73轮（四组相同） |

### WEAVE

| 指标 | 方向 | 无干涉 | α=2 | α=5 | α=10 | 原生有效分母 |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| key_point（关键点满足度） | ↑ | 0.653 | 0.647 | 0.665 | 0.376 | 17轮／4会话／1域（四组相同） |
| visual_consistency（视觉一致性） | ↑ | 0.606 | 0.641 | 0.647 | 0.424 | 17轮／4会话／1域（四组相同） |
| image_quality（图像质量） | ↑ | 0.824 | 0.776 | 0.782 | 0.806 | 17轮／4会话／1域（四组相同） |
| AVG（原生加权综合分） | ↑ | 0.695 | 0.684 | 0.697 | 0.515 | 17轮／4会话／1域（四组相同） |

## 同会话配对差值

Δ为α=2减去对应比较组，括号内n为该项实际配对会话数。负差值对距离或崩溃率可能表示改善；不能一概解释为退化。配对均值先计算同会话差值再按会话平均，与区域加权、逐轮或域聚合的原生列权重不同，因此不必等于两个原生汇总数直接相减。以下不提供未经原协议定义的WEAVE AVG配对值。

### CompBench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| LPIPS（感知距离） | ↓ | -0.029362 (11) | -0.028258 (11) | -0.061724 (11) |
| PSNR（峰值信噪比） | ↑ | +1.093314 (11) | +0.292329 (11) | +1.278507 (11) |
| SSIM（结构相似性） | ↑ | +0.015906 (11) | -0.004787 (11) | +0.000317 (11) |
| LC-T（编辑区域图文相似度） | ↑ | +0.090728 (11) | +1.211239 (11) | +1.331157 (11) |
| LC-I（编辑区域图像相似度） | ↑ | -0.001215 (11) | +0.011627 (11) | +0.027436 (11) |

### I2EBench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| 背景替换／准确率 | ↑ | -0.166667 (3) | +0.000000 (3) | +0.000000 (3) |
| 颜色修改／准确率 | ↑ | +0.000000 (13) | +0.153846 (13) | +0.153846 (13) |
| 计数／准确率 | ↑ | -0.500000 (1) | +0.000000 (1) | +0.500000 (1) |
| 方向感知／准确率 | ↑ | +0.000000 (1) | +0.000000 (1) | +0.000000 (1) |
| 对象移除／准确率 | ↑ | +0.000000 (8) | +0.062500 (8) | +0.562500 (8) |
| 对象替换／准确率 | ↑ | +0.000000 (4) | +0.250000 (4) | +0.500000 (4) |
| 风格修改／CLIP风格分数 | ↑ | -0.613446 (42) | +2.526549 (42) | +5.100343 (42) |

### LME-Bench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| 第1轮／成功率 SR | ↑ | -0.022727 (44) | +0.022727 (44) | +0.431818 (44) |
| 第2轮／成功率 SR | ↑ | -0.022727 (44) | +0.090909 (44) | +0.636364 (44) |
| 第3轮／成功率 SR | ↑ | +0.000000 (44) | +0.181818 (44) | +0.681818 (44) |
| 第4轮／成功率 SR | ↑ | -0.136364 (44) | +0.159091 (44) | +0.409091 (44) |
| 第5轮／成功率 SR | ↑ | -0.159091 (44) | +0.136364 (44) | +0.272727 (44) |
| 第6轮／成功率 SR | ↑ | -0.068182 (44) | +0.000000 (44) | +0.045455 (44) |
| 第7轮／成功率 SR | ↑ | -0.045455 (44) | +0.000000 (44) | +0.000000 (44) |
| 第8轮／成功率 SR | ↑ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第9轮／成功率 SR | ↑ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第10轮／成功率 SR | ↑ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第1轮／崩溃率 CR | ↓ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第2轮／崩溃率 CR | ↓ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第3轮／崩溃率 CR | ↓ | +0.000000 (44) | +0.000000 (44) | +0.000000 (44) |
| 第4轮／崩溃率 CR | ↓ | +0.045455 (44) | -0.045455 (44) | -0.090909 (44) |
| 第5轮／崩溃率 CR | ↓ | +0.068182 (44) | -0.045455 (44) | -0.159091 (44) |
| 第6轮／崩溃率 CR | ↓ | +0.090909 (44) | -0.181818 (44) | -0.227273 (44) |
| 第7轮／崩溃率 CR | ↓ | +0.022727 (44) | -0.272727 (44) | -0.363636 (44) |
| 第8轮／崩溃率 CR | ↓ | -0.022727 (44) | -0.272727 (44) | -0.454545 (44) |
| 第9轮／崩溃率 CR | ↓ | +0.045455 (44) | -0.136364 (44) | -0.431818 (44) |
| 第10轮／崩溃率 CR | ↓ | +0.045455 (44) | -0.136364 (44) | -0.431818 (44) |

### MagicBrush

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| l2（像素均方误差） | ↓ | -0.005801 (26) | +0.001674 (26) | -0.000694 (26) |
| clip-t_oracle（参考图与目标描述的相似度） | ↑ | +0.000002 (26) | -0.000001 (26) | -0.000007 (26) |
| clip-t（生成图与目标描述的相似度） | ↑ | +0.001664 (26) | +0.012299 (26) | +0.011711 (26) |
| clip-i（CLIP图像特征相似度） | ↑ | -0.001588 (26) | +0.003446 (26) | +0.004812 (26) |
| l1（像素平均绝对误差） | ↓ | -0.006791 (26) | +0.002400 (26) | -0.005430 (26) |
| dino（DINO图像特征相似度） | ↑ | -0.008460 (26) | +0.001611 (26) | +0.013928 (26) |

### MICE-Bench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| CC（内容一致性） | ↑ | -0.000745 (24) | +0.008486 (24) | +0.039965 (24) |
| GA_CU（全局感知：上下文指代与指令遵循） | ↑ | -0.069444 (24) | +0.083333 (24) | +0.166667 (24) |
| IF（指令遵循） | ↑ | +0.055556 (24) | +0.041667 (24) | +0.166667 (24) |

### MSE-Bench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| 第1轮／成功率 | ↑ | -0.142857 (7) | +0.428571 (7) | +0.285714 (7) |
| 第1轮／指令遵循 | ↑ | -1.428571 (7) | -0.142857 (7) | +2.857143 (7) |
| 第1轮／一致性 | ↑ | +0.000000 (7) | +1.857143 (7) | +0.857143 (7) |
| 第1轮／原生综合分 | ↑ | -0.992039 (7) | +1.049320 (7) | +3.293675 (7) |
| 第2轮／成功率 | ↑ | -0.285714 (7) | +0.142857 (7) | +0.000000 (7) |
| 第2轮／指令遵循 | ↑ | -1.428571 (7) | +3.142857 (7) | +0.857143 (7) |
| 第2轮／一致性 | ↑ | -2.000000 (7) | +2.714286 (7) | +0.857143 (7) |
| 第2轮／原生综合分 | ↑ | -1.840954 (7) | +2.800272 (7) | +0.630205 (7) |
| 第3轮／成功率 | ↑ | -0.285714 (7) | +0.285714 (7) | +0.285714 (7) |
| 第3轮／指令遵循 | ↑ | -2.714286 (7) | +1.428571 (7) | +0.714286 (7) |
| 第3轮／一致性 | ↑ | -2.285714 (7) | +2.428571 (7) | +1.428571 (7) |
| 第3轮／原生综合分 | ↑ | -2.480943 (7) | +2.144957 (7) | +1.251922 (7) |
| 第4轮／成功率 | ↑ | +0.000000 (7) | +0.142857 (7) | +0.142857 (7) |
| 第4轮／指令遵循 | ↑ | -1.285714 (7) | +2.000000 (7) | +2.000000 (7) |
| 第4轮／一致性 | ↑ | -2.714286 (7) | +1.857143 (7) | +1.857143 (7) |
| 第4轮／原生综合分 | ↑ | -1.646480 (7) | +1.923443 (7) | +1.923443 (7) |
| 第5轮／成功率 | ↑ | -0.142857 (7) | +0.000000 (7) | +0.000000 (7) |
| 第5轮／指令遵循 | ↑ | -0.142857 (7) | +1.142857 (7) | +1.142857 (7) |
| 第5轮／一致性 | ↑ | -0.714286 (7) | +0.571429 (7) | +0.571429 (7) |
| 第5轮／原生综合分 | ↑ | -0.477592 (7) | +0.808122 (7) | +0.808122 (7) |

### OmniIIEBench

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| LPIPS（整图感知距离） | ↓ | +0.001400 (25) | -0.021880 (25) | -0.039339 (25) |
| PSNR（峰值信噪比） | ↑ | -0.073200 (25) | +0.552715 (25) | +0.882165 (25) |
| FG_CLIP_I（前景图像特征相似度） | ↑ | +0.001943 (25) | +0.010845 (25) | +0.017196 (25) |
| CLIP_I（整图图像特征相似度） | ↑ | -0.001760 (25) | +0.013482 (25) | +0.026323 (25) |
| SSIM（结构相似性） | ↑ | -0.000514 (25) | +0.014563 (25) | +0.021642 (25) |
| BG_CLIP_I（背景图像特征相似度） | ↑ | -0.002746 (25) | +0.013985 (25) | +0.026142 (25) |
| FG_LPIPS（前景感知距离） | ↓ | +0.000037 (25) | -0.004815 (25) | -0.009716 (25) |
| BG_LPIPS（背景感知距离） | ↓ | +0.002032 (25) | -0.015825 (25) | -0.028295 (25) |
| QA（轮级问答正确率） | ↑ | -0.047619 (25) | +0.073333 (25) | +0.214762 (25) |
| Overall（本项目补全QA综合分） | ↑ | -0.012536 (25) | +0.028710 (25) | +0.071352 (25) |

### WEAVE

| 指标 | 方向 | Δ2−无干涉（n） | Δ2−α5（n） | Δ2−α10（n） |
| --- | :---: | ---: | ---: | ---: |
| key_point（关键点满足度） | ↑ | +0.000417 (4) | +0.008333 (4) | +0.268333 (4) |
| visual_consistency（视觉一致性） | ↑ | +0.055000 (4) | +0.023333 (4) | +0.210833 (4) |
| image_quality（图像质量） | ↑ | -0.049167 (4) | -0.006250 (4) | -0.036250 (4) |
| AVG（原生加权综合分） | ↑ | 原生未定义 | 原生未定义 | 原生未定义 |

## 评分修复与有效结果来源

本节统计最终有效评分marker及其已保存请求／原答，独立于后文14份推理选择侧记。未形成有效marker的运行尝试不冒充已完成修复。复用的有效原答不再询问；有完整原答但缺True/False终判的格式替代不作为第二票，不与原无终判答案平均或投票。原始答案、错误记录和有效修复结果分别保留。

| 组别 | 有效修复会话 | 复用有效原答 | 无终判格式替代 | 必要首次QA | 其他必要首调 | 授权补发旧无答 | choice／无choice修复请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 无干涉 | 3 | 12 | 3 | 8 | 0 | 0 | 11／0 |
| α=2 | 3 | 6 | 3 | 9 | 0 | 0 | 3／9 |
| α=5 | 19 | 70 | 3 | 9 | 16 | 2 | 12／18 |
| α=10 | 10 | 37 | 4 | 12 | 7 | 1 | 16／8 |

计数单位分别为会话、原答／问题、请求；必要首次QA若自身又出现已保存的格式失败，可能同时计入“格式替代”，不能简单相加当作独立问题数。choice仅指实际请求中的True/False选择约束；无choice表示原生首次或恢复请求没有structured_outputs字段。实际请求数量还受原生分支和历史修复方式影响，不替代73轮QA分母或其他原生有效分母。无可核验响应的歧义请求不会由本报告或验收脚本重发。

| 组别／任务 | 有效marker与版本 | 有效结果来源 | marker SHA256 |
| --- | --- | --- | --- |
| α=2／`alpha2/omni/sample-153` | `qa-repair-valid.json`／`omni_a800_selective_20261101_v1` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_alpha2_a800_20261031_v1/repairs/omni_a800_selective_20261101_v1/tasks/alpha2/omni/sample-153/results/omni/qa.json` | `98ef9a5527a61e80214a775515a9e8edae229c23d7b006d4580e4c76aad2de39` |
| α=2／`alpha2/omni/sample-63` | `qa-repair-valid.json`／`omni_a800_selective_20261101_v1` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_alpha2_a800_20261031_v1/repairs/omni_a800_selective_20261101_v1/tasks/alpha2/omni/sample-63/results/omni/qa.json` | `343c264d837f9baf8a063b53f4178e2265ae326d2327c3b797dfec66a072e238` |
| α=2／`alpha2/omni/sample-91` | `qa-repair-valid.json`／`omni_sample91_selective_20261101_v1` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/evidence/a100/outputs/quality_scoring_alpha2_a100_20261031_v1/repairs/omni_sample91_selective_20261101_v1/tasks/alpha2/omni/sample-91/results/omni/qa.json` | `1c1093fdba0693918f9e499fc60811adf1222a1462023ff3d6f6c957c13c5e9f` |
| 无干涉／`baseline/omni/sample-104` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/omni_constrained_r8/tasks/baseline/omni/sample-104/results/omni/qa.json` | `68a83f6fb6cdc154cb006d23d737394698626907dc5695d737ff5de2e9fbcc98` |
| 无干涉／`baseline/omni/sample-153` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/omni_constrained_r8/tasks/baseline/omni/sample-153/results/omni/qa.json` | `7ddaad7b7e2cb114435751b28d732c0ca07258a75b70fddaa7934a84c45cd140` |
| 无干涉／`baseline/omni/sample-63` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/omni_constrained_r8/tasks/baseline/omni/sample-63/results/omni/qa.json` | `49a346c24de351673bf06e5eb8b93f7489c59360a1480ec79db05b8254d7d340` |
| α=5／`alpha5/mice/mice-cu-070` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-070/repairs/mice_transport_r5/results/mice/scores.json` | `29d3927862665605be81e370c5f58754cfc0ce9bed3e7b1d93ca5ac488313d91` |
| α=5／`alpha5/mice/mice-cu-074` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-074/repairs/mice_transport_r5/results/mice/scores.json` | `f40ed451215c81c4e0498f688cae4b541cb728c6e449d4a10ff002392da139fa` |
| α=5／`alpha5/mice/mice-cu-153` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-153/repairs/mice_transport_r5/results/mice/scores.json` | `1f336e834552f06adb8b9ecc6b55304d81907e835801dd5a317723a94bb63468` |
| α=5／`alpha5/mice/mice-cu-201` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-201/repairs/mice_transport_r5/results/mice/scores.json` | `27b9bd5799bf53e4d4810237dec1f7a4eaede4b6dd540492a565d220ac3d90b5` |
| α=5／`alpha5/mice/mice-cu-236` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-236/repairs/mice_transport_r5/results/mice/scores.json` | `e158fc194864343924be7f43359d9df00ce2c4418cc2d744ef1c4398725cc63a` |
| α=5／`alpha5/mice/mice-cu-239` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-239/repairs/mice_transport_r5/results/mice/scores.json` | `052d36ebb8ddeffec94c24feeef3be28de9c54d0ccd631bd37a242192a4b4b54` |
| α=5／`alpha5/mice/mice-cu-248` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-248/repairs/mice_transport_r5/results/mice/scores.json` | `746ded76120606fcb33262b5c8fb2d8ad10941929e8a6321cd2c73f500cc124d` |
| α=5／`alpha5/mice/mice-cu-249` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-249/repairs/mice_transport_r5/results/mice/scores.json` | `ce15167d4cc3c081e05467b923170bb37f5938f2d386d9cdb8200edf91a7fd54` |
| α=5／`alpha5/mice/mice-cu-259` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-259/repairs/mice_transport_r5/results/mice/scores.json` | `5918c8b036d679de75926bf48f71c1847b964f911728d863ab044063949af37a` |
| α=5／`alpha5/mice/mice-cu-305` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-305/repairs/mice_transport_r5/results/mice/scores.json` | `677a91050940578e23250f682f4c74072dbc40ef062f4fe7ed035e6b20f3d2f3` |
| α=5／`alpha5/mice/mice-cu-307` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-307/repairs/mice_transport_r5/results/mice/scores.json` | `8de622a8b51237a4bd1eca1898dd0d1be88fe577c15a68faf8749ebe54952650` |
| α=5／`alpha5/mice/mice-cu-316` | `repair-valid.json`／`mice_authorized_r7` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-316/repairs/mice_authorized_r7/results/mice/scores.json` | `01461b58b8915991c15853de4ef7a3238939f6799e3073c38a2053e8dd4788dc` |
| α=5／`alpha5/mice/mice-cu-321` | `repair-valid.json`／`mice_authorized_r7` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-321/repairs/mice_authorized_r7/results/mice/scores.json` | `647e1a353b2259b74c06cec21994c6e1afce6396d3cbf395f8ffeed2c4af6bed` |
| α=5／`alpha5/mice/mice-cu-337` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-337/repairs/mice_transport_r5/results/mice/scores.json` | `190491512f7caa2097e9fa2a55b7cf18eb16b812c5698bcf71cd22aea25b18da` |
| α=5／`alpha5/mice/mice-cu-341` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-341/repairs/mice_transport_r5/results/mice/scores.json` | `a6ff7dafbd14eea5ee8921655b094c3ebb05bfdc88a4e66a31e9913bc9011f9f` |
| α=5／`alpha5/mice/mice-cu-346` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/mice/mice-cu-346/repairs/mice_transport_r5/results/mice/scores.json` | `3e162c41b0f04c785945e09151d7080cc7a1589fd89542e07178f4b88338fb11` |
| α=5／`alpha5/omni/sample-153` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/omni/sample-153/repairs/omni_constrained_r8/results/omni/qa.json` | `0e91b7d24f9d816df93274ec768b48e8d168ec9722bfac08b44f635592c6cec1` |
| α=5／`alpha5/omni/sample-63` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/omni/sample-63/repairs/omni_constrained_r8/results/omni/qa.json` | `51bfecf7012213d814b39482eeba3bd643b485d28b977f7c35cd426d1fb9110f` |
| α=5／`alpha5/omni/sample-91` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha5/omni/sample-91/repairs/omni_constrained_r8/results/omni/qa.json` | `e120de5dc502d2e48f23a6883901eb5db24187ab84925a8316501140690c0b0a` |
| α=10／`alpha10/mice/mice-cu-052` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha10/mice/mice-cu-052/repairs/mice_transport_r5/results/mice/scores.json` | `64148949f561b7f83f3b7f20c5900e82d7414c5d327c12f995491fe0ee95589a` |
| α=10／`alpha10/mice/mice-cu-070` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/mice_transport_r5/tasks/alpha10/mice/mice-cu-070/results/mice/scores.json` | `82ddb63d29ec2b8e9b696fbee45b1fea7952847f8274bb91abf051d6cd5de283` |
| α=10／`alpha10/mice/mice-cu-239` | `repair-valid.json`／`mice_transport_r5` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha10/mice/mice-cu-239/repairs/mice_transport_r5/results/mice/scores.json` | `353ff4098ac7ae987ed3d01809bef353202f5fb70ffa98b612bf9dcb6d06b6a7` |
| α=10／`alpha10/mice/mice-cu-259` | `repair-valid.json`／`mice_continuation_r7` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/mice_continuation_r7/tasks/alpha10/mice/mice-cu-259/results/mice/scores.json` | `507aa306031b4e86ca8fb97edf18424234d8ebd76dc8df8c8b705bb9aef9c330` |
| α=10／`alpha10/mice/mice-cu-321` | `repair-valid.json`／`mice_authorized_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/mice_authorized_r8/tasks/alpha10/mice/mice-cu-321/results/mice/scores.json` | `d15a539643e31f0e0d240735e4d1c85fba43b281e9f4651ab8acafd5a16fde17` |
| α=10／`alpha10/mice/mice-cu-337` | `repair-valid.json`／`mice_continuation_r7` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/mice_continuation_r7/tasks/alpha10/mice/mice-cu-337/results/mice/scores.json` | `5b2599b049ff0062b14621781fa1853284e39289fff94bccf8e3cf9393198ddb` |
| α=10／`alpha10/omni/sample-104` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha10/omni/sample-104/repairs/omni_constrained_r8/results/omni/qa.json` | `017ecf305e41f908c3b3f23c17fbbec0a1ed08edc47f0ed01c0b208e585b517a` |
| α=10／`alpha10/omni/sample-206` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/repairs/omni_constrained_r8/tasks/alpha10/omni/sample-206/results/omni/qa.json` | `11c95bc18171f827dda073431c46841af7d530a254985769fd6e102ef0b10b16` |
| α=10／`alpha10/omni/sample-49` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha10/omni/sample-49/repairs/omni_constrained_r8/results/omni/qa.json` | `389312ac33021aa4c3af964e0e8f232590e0100d8195daec2d88dfa11128ee3e` |
| α=10／`alpha10/omni/sample-63` | `qa-repair-valid.json`／`omni_constrained_r8` | `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1/tasks/alpha10/omni/sample-63/repairs/omni_constrained_r8/results/omni/qa.json` | `c942db3b6080cb5e88b51306f982d0ee4569f246cf8996e8fc5353baa7dd65cc` |

α=2的Omni有效修复记录如下。原prompt、图片、temperature=0和max_tokens=16保持；仅已保存的无终判格式失败使用True/False choice替代，未询问的问题先按原无choice协议首次调用。

- `alpha2/omni/sample-153`：复用2份有效原答，替代1份已保存无终判，必要首次QA1项；实际choice请求1次、无choice请求1次；版本`omni_a800_selective_20261101_v1`，有效QA结果SHA256为`b9e6d53ce2a52b2facb4e642a1761e7edcbc6c147387d5fd9f81b453bf866195`。
- `alpha2/omni/sample-63`：复用2份有效原答，替代1份已保存无终判，必要首次QA7项；实际choice请求1次、无choice请求7次；版本`omni_a800_selective_20261101_v1`，有效QA结果SHA256为`f5000c66c28b2c3715b32fc3dcda134bd0819f7760eb6dd0cbc7f4d3eca7833e`。
- `alpha2/omni/sample-91`：复用2份有效原答，替代1份已保存无终判，必要首次QA1项；实际choice请求1次、无choice请求1次；版本`omni_sample91_selective_20261101_v1`，有效QA结果SHA256为`2b4b8be7f41a4a48af0faf3c5e39a7466fe9f7b398ec1f53b6fc7fcb29ef884c`。

上述格式替代改变的是输出格式约束，不能描述为追加裁判票或完全未经格式修复的自动评分。

## 执行差异与推理修复来源

α=2按完整会话平均分配：A100为107会话437轮，A800为106会话437轮。A100沿用既有compatible解析、native sampler和2GiB KV配置，A800沿用原r12解析及双机服务；模型硬件、后端和解析差异不是由α控制的变量。各组使用自己的首次PNG历史，不能把跨端或跨组全部差异单独归因于α。

A100有2份纯括号格式修复，原首答、图像及主批次完成记录保留。A800有12份已审阅侧记：4份表示／格式修复、5份人工补充最新图区域、1份保存reasoning候选恢复、1份人工框粗化、1份人工视觉内容恢复。人工补充及内容恢复不能当作原VLM自动选择，也不能视为纯格式修复。

LME0009第10轮将两个原框合成粗框，新增面积占原图0–1000归一化坐标平面的18.6875%，包含间隙中的乌龟／背景；新框仍覆盖全部原框，但区域并集扩大，未保持原并集的精确形状。这不是实测attention或离散PNG像素面积。实际最新图有三条鱼，原指令中的“两条鱼”保持不变，此操作不构成语义纠正证据。MSE097第3轮实际最新图没有可见蛋挞，最新图全图框只作上下文；其首答content为空且reasoning候选冲突，恢复明确标记为人工视觉内容恢复，不能宣称唯一恢复原最终答案或定位不存在的蛋挞。

历史组也包含各自已记录的格式、人工和内容修复；评分修复及原生QA补全版本按验收证据区分。Omni官方背景CLIP丢弃alpha掩码的问题按原算法保留。单次固定样本差异、工程验收和编辑质量收益属于不同证据层级；本报告不添加显著性、机制或普遍最优强度结论。

## 验收与证据索引

生成时间：2026-11-01 05:39:20（Asia/Shanghai）。

四组评分根：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups`。统一推理与归档根：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1`。

| 文件 | SHA256 |
| --- | --- |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups/native-summary.json` | `5ad070897674518cb79abea208b44e872768d57a792675a74941c2b710c4ad37` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups/paired-comparisons.json` | `0b062253b68b57e5a3468cab6c98dba39f5b398a7d668754ea64b5798e035bb4` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups/alpha2-paired-comparisons.json` | `24e4e9a29cc0b636fcfa3ddf6283ca7a891ceb968d4a5065a35f2232eefb6b71` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups/validation.json` | `9c2f2c07a6883d3c029a98b5e374d15e0b8763dcc95049db82af4670a6eb2777` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/summary-four-groups/completion-acceptance-alpha2.json` | `a31ef624a4af199ca33b9b820fefae320d4aedd127debede4a26bd008ed9b130` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/inference-index-alpha2.json` | `5967ba20deb37d55267b6db2e3b9b246c4b1d4a1acfdacfe9cc006191bd059ac` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/inference-consolidation-acceptance.json` | `122a2f1a331fe58b18706fffcd4fb65a9fa05c29eb15af77d64ffb6768f1270f` |
| `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_alpha2_20261031_v1/alpha2-a100-transfer-acceptance.json` | `b0f99ed50b900429975f5ab9de0aa87f32f136ebcbf6c827ca74bf486d10f2e4` |

本报告生成门槛为四组native validation和有效分母验收均passed、852有效会话／3496输入轮、无未解决任务／输入／续跑项，且α2统一推理213／874与A100迁入验收passed。模型退出、GPU回收及定时跟进停止状态由主agent的终态资源回执另行报告，本报告不据评分文件推断实时资源状态。

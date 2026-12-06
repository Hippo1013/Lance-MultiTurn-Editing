# ImgEdit零号机观测分片

## 分片范围与结果

2026-10-13，0号机恢复为`aibox-r61097f954fe-7d74d99d65-l874f`后直接执行。原始14会话42轮保持首次图片、指令、历史链和指纹，使用独立修正runtime观测；42轮输出全部逐像素复现。

`pilot_20261013`覆盖content_memory与version_backtrace各1个三轮会话，6轮观测及6轮无观测对照全部通过；36层原生缓存身份及FP32参考验证通过，最大绝对误差0.0001736879349。两个正式GPU分片各7会话21轮。1008项集中度跨实现复算通过，最大差9.71e-14。supervisor负责临时目录清理及对应GPU burn恢复。

## 路径与复现入口

项目根`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`。修正观测根`outputs/attention_recollection/imgedit_semantic_20261012_v1`，分片派生根`outputs/attention_analysis/imgedit_semantic_20261012_v1`；分片completion仅代表本机，不覆盖全部ImgEdit。

源码复制自已验收的`analysis/imgedit_attention/`适配器，仅更新本机实例身份、pilot选择与supervisor入口。768图像空间token布局、统计公式及2000次聚类bootstrap规则保持一致。`accept_recollection.py --host a800_0`和`derive.py --host a800_0 --workers 2`为本机入口。已有观测与派生不可覆盖或按输出质量重采样。

全量30会话88轮、图表、报告和最终验证见[全量分析](../imgedit_attention_full/README.md)。此目录不再承担全量结论维护。

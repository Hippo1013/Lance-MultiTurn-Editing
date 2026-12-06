# ImgEdit全量Attention分析

## 数据与统计口径

本目录衔接两机已验收的ImgEdit分片，复用EdiVal七项分析及图27—31／三维交互视图。全量30会话88轮，10个原图RGB组；第1／2／3轮支持数30／30／28。三类任务各10会话，两个短会话不补第三轮零值。输出768×768，2304个目标Query；ViT／VAE的8×8格分别包含9／36个空间token。

会话等权，整体先在会话内平均实际轮次；2000次原图组bootstrap。基础表种子20261008，扩展统计种子20261010。任务ID哈希把原图组固定为探索／复核各5组、各15会话（第三轮13／15会话）。探索选择连续3步×4层窗口，在完整图谱汇总前冻结。确认不是完全未见数据的独立实验。非线性比例先在记录内计算；图30另使用头平均量的比例，清楚区分分母与权重。

## 产物与执行顺序

项目根为0号机`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`。

- 全量根：`outputs/attention_analysis/imgedit_full_20261013_v1`；`base/`保存基础数组和19张表，`extended/`保存过程／头／空间／配对数组、图谱、候选窗口与稳健性。
- 两机原始修正观测：各机`outputs/attention_recollection/imgedit_semantic_20261012_v1`；0号机14会话42轮，1号机16会话46轮。1号机验收快照仅在服务器间传输，保存于全量根`peer_a800_1/`。
- 图表与报告：`outputs/attention_reports/imgedit_full_20261013_v1`。32组PNG／SVG、一个独立HTML和中文报告。基础图在`base/`，对象图13a／13b在`figure13_revision/`，补充图在`allocation_revision/`。
- 统计验证：全量根`validation/science.json`；最终版本绑定：`validation/final_binding.json`及`completion.json`。失败记录保留为历史证据，当前状态以最终completion为准。

执行顺序：接受0号机观测 → 分片derive → `merge_base.py` → `aggregate.py` → `review_windows.py` → `finish_review.py` → `validate_science.py` → 五个绘图入口 → `write_report.py` → `finalize.py`。`merge_base.py`和数组保存拒绝覆盖已有统计目录；不可盲目重跑全流程。

统计Python使用`/media/datasets/lihaoran/chs/umm_image_edit/conda/envs/lance/bin/python`；绘图使用已有`edival-attention-figures`环境，字体`/media/datasets/lihaoran/chs/umm_image_edit/tools/fonts/NotoSansCJKsc-Regular.otf`。首次绘图因lance环境没有Matplotlib中止；切换既有绘图环境后从plot_base恢复，未重跑推理或改动统计值。`execute_full.py`支持`IMGEDIT_START_STAGE`精确接续，日志留在全量根`dispatch/`。

## 实现来源与验证

`core.py`、`aggregate.py`、`review_windows.py`、`finish_review.py`及扩展图改自`analysis/edival_attention_extended/`；基础绘图改自`scripts/plot_edival_attention_semantic.py`及语义图脚本。分片实现与其上游源码哈希分别保存在`imgedit_attention/`和`imgedit_attention_stage0/upstream_code.json`。本次变更包括768布局、实际轮次支持、重复原图组、任务类型与共同三轮敏感性、独立HTML包装；未改首次结果及其冻结runtime原件。

两机共2088项跨实现集中度标量通过，最大差小于1e-13；全量独立检查80项类别均值、3组bootstrap区间、456条跨轮底表记录、30／30／28过程图谱支持、原始来源哈希与分组无泄漏。原始窗口复算112组。最终脚本校验64张静态文件和HTML、对象图谱值、100%守恒及32张正文图路径。静态图逐张视觉检查；浏览器核验轮次、色彩口径、位置滑条、隐藏对象及合计100%，控制台无错误。

## 结果边界

多数总体、历史图、集中度、头贡献与轮内／跨轮描述相近。主要差异是历史指令T1／T2全局等权49.15%（95%区间45.03%—53.41%），关注量加权51.82%，不能复现EdiVal全局较新历史指令总量偏向；任务分层方向不同。历史图ViT左上最高的对象—轮次比例24.42%，低于EdiVal83.16%，虽然其平均左上份额仍高于均匀参考。10个原图组、任务与分辨率差异限制外推；没有新增编辑评分、成败关联或干预。

正式中文报告由本地UMM的`exp0/docs/实验结果/注意力的分析和干预结果/ImgEdit/分析结果.md`维护，原始与派生数据、日志、清单均留服务器。用户研究课题与工作日志未修改。

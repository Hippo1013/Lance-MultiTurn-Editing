# 原生协议裁判样本测试

## 测试要求

2026-10-30用户明确：上次自拟四维评分测试作废。本次使用已有Lance无干涉输出，每个来源一个完整会话，共八会话40轮；只将需要平替的VLM裁判后端换成Qwen3.8-Flash-Next FP8，其余沿用各来源原生实现。结果和原始回答通过页面展示，供用户主观检查自己的裁判表现，不再扩展评分规则或重跑编辑。

运行目录为A100 `/home/chs/umm_image_edit/outputs/quality_native_pilot_20261030_v1`。`manifest.json`保存八会话、原始标注、已有输出及参考资产哈希，首次请求前冻结；`manifest-identity.json`保存清单摘要。名单来自上次冻结名单各来源的第一个会话，未按评分结果挑选。

| 来源 | 会话 | 已有编辑轮次 |
| --- | --- | ---: |
| CompBench | comp-add-251bf059_00028_t1_png | 2 |
| I2EBench | i2e-StyleAlteration-0003_jpg | 5 |
| LME-Bench | lme-0002 | 10 |
| MagicBrush | magic-132847 | 3 |
| MICE-Bench | mice-cu-000 | 3 |
| MSE-Bench | mse-001 | 5 |
| OmniIIEBench | sample-112 | 7 |
| WEAVE | weave-023 | 5 |

## 原生评测入口

官方源码在A100 `/home/chs/umm_image_edit/upstream/native-evaluator-sources` 固定Git提交；清单同时绑定所用Python源码摘要。适配器直接导入原模块，或执行未改写的原函数／类AST以避开原CLI的全量数据下载、固定机器路径等副作用；函数身份另存`function-identities`。

| 来源 | 固定官方提交 | 原生实现 |
| --- | --- | --- |
| CompBench | ca0ec0dea6ce2ced7d42e26afdedd712034e6b56 | `eval_all.py`的CompBenchEvaluator，保留原CLIP-L/14、SqueezeNet LPIPS、原图／GT／掩码和caption |
| I2EBench | 55f9a4dbff1b0782bedbd898ac686a529fbb8c8c | multi-round分支StyleAlteration使用`metrics_utils/clip_utils.py`，原CLIP-B/32 logit |
| LME-Bench | 89f1e42083baa0df3c30fda6a9aa1623301751f3 | `benchmark/evaluate.py`与`mtopsd/judge.py`，两遍评测、原提示词、停止／质量切换、SR与CR |
| MagicBrush | d2d7f84d71ff23154e3f16f0c8f19392782bd201 | `evaluation/image_eval.py`多轮末轮口径：L1、L2、CLIP-I、DINO、CLIP-T；原local_descriptions；不将递归输出冒充独立单轮输入分支 |
| MICE-Bench | 26b55829246e1a67fc3c8d522324fee3d49cd954 | 原reward_server、GroundingDINO服务和edival_client；保留IF／CC／CU型GA、原JPEG／PNG编码、元数据与一票默认值；IF按README部署温度0.6，GA/CU原生默认0.6 |
| MSE-Bench | 97cd2c5701e694dabcfea320c0cf59893d427fab | `evaluation/compute_score.py`与utils：原提示词、源图JPEG导出、前缀输入、首次失败停止、阈值及解析 |
| OmniIIEBench | d957aea591d98b7840db6d12a788d624e8b35bc4 | `evaluation/evaluate.py`与metrics_utils：原768预处理、VGG LPIPS、CLIP-B/32、区域权重聚合 |
| WEAVE | dfc17dd997f754f4860e195a412d414d074eb9ae | `eval/main.py`、prompts、vlm_tools、summarize：原KP／VC／IQ独立请求、指定参考图、max_tokens1400及原聚合 |

## 模型与部署

Qwen3.8 FP8使用既有固定revision `236dfdf285828023ca3bcd3f37366c58a3469b13`及经校验权重。八卡TP8／EP8部署继续使用已验证的SM80环境，模型端设为非thinking模式以承接原非推理型judge调用；原请求显式参数保持原样，未显式参数继续不在请求中增加。原始请求与原始模型响应均留服务器。

八卡服务由`run_quality_native_model.py`管理，启动前检查主机、GPU UUID、独占进程、权重回执及既有SM80兼容身份。遇其他训练任务只等待空卡，不停止其他任务。`gpu-telemetry.jsonl`每五秒记录各卡利用率、显存及功率。

非VLM模型在A100重新下载，环境在A100新建；不从A800传输权重或环境。固定辅助模型身份在`auxiliary-models.json`。图像指标与MICE检测／一致性服务使用CPU，原算法与模型保持不变；CPU环境关闭不兼容的可选Hub-kernels插件，使用标准Torch实现，不改基础裁判环境。

## 查看与记录

本地入口为 [原生评分查看页](http://127.0.0.1:8838/)。SSH回环转发使用`ssh -N -L 127.0.0.1:8838:127.0.0.1:8838 a100`。页面展示原图、生成历史、可用GT、原生结果、逐次原答和实际请求图像顺序；上次四维结果明确作废，旧原始证据保留且不混入新结果。查看器由A100的`chs`账号在tmux `quality-native-viewer-8838`运行；显示用路径清单位于`/home/chs/umm_image_edit/viewer-state/quality-native-pilot-20261030/manifest.json`，指向迁移后的`/home/chs/umm_image_edit/dataset/优质评测样本`。原始实验清单未改，历史绝对路径不提供兼容链接。

`requests/<序号>/request.json.gz`保留完整原生请求，`response.json`先于返回评测器保存；`receipt.json`绑定请求、响应、时间及来源。原生解析／传输重试均有逐次记录，不覆盖旧回答，不追加原协议之外的投票。`results/<来源>`保存对应原生格式及供页面读取的分项结果。评分与资源终态以实际回执和现场核验为准，不能仅凭队列退出或页面状态判定完成。

## 完成情况

2026-10-30 13:15（Asia/Shanghai）完成验收：八会话的原生评测全部完成，覆盖40轮已有编辑输出；MagicBrush按原生多轮末轮口径评估，其余来源按各自原生入口保存结果。VLM实际返回45份回答：MSE 5、WEAVE 15、LME 20、MICE 5。45个响应ID唯一，Responses 25份状态completed、Chat Completions 20份finish_reason为stop，均无thinking输出和截断。

仅替换模型的请求核对通过：离线重新执行官方提示词构造、图像编码、解析与决策，用已保存回答回放全部45个请求，逐项对照原生请求和最终结果；审计器没有发送模型请求。固定图像指标及其原生汇总单独保存。`validation.json`为passed；最终回执`final-acceptance.json`还核对了86个实际图像HTTP内容摘要、八个页面分项、实际请求图片与原答展开、原生源图JPEG导出以及进程／缓存清理。

本地vLLM的Responses校验要求显式填写原接口默认值`input_image.detail=auto`；仅在传输适配层补齐，原请求另存，图片字节、顺序、提示词及采样字段保持相同。首次接口校验被拒的24次请求没有产生模型回答，保留启动失败记录；之后45份实际回答没有重新采样或补票。部署兼容问题、原生解析结果与裁判判断分别保留。

本次有效VLM调用的首末请求时间跨度755.26秒，约12分35秒；逐次请求耗时合计738.31秒。八卡显存峰值为36.950–36.997GiB／卡；评分期间每五秒采样，0–6号卡平均GPU利用率97.22%–99.31%，7号卡21.11%，各卡峰值均100%。完整记录和统计为`gpu-telemetry.jsonl`、`gpu-statistics.json`，页面“八卡资源记录”可查看。

验收时模型服务、八个GPU worker、MICE检测／一致性服务、评分队列及模型传输服务均已退出，八卡均0MiB且无计算进程；模型和检测临时缓存已移除。保留私人日本02代理、8838只读查看服务和本地转发。页面完成后停止自动刷新，仍可手动刷新、切换样本、逐轮看图和展开原答。源码与必要结论在本地维护，权重、数据、回答及运行证据留A100；上次四维结果保持作废。

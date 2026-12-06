# 优质评测集三组原生评分

## 评分协议

本批比较无干涉、α=5和α=10，各213会话874轮。全部生成式裁判统一替换为固定revision `236dfdf285828023ca3bcd3f37366c58a3469b13` 的Qwen3.8-Flash-Next-FP8。原生提示词、图片编码与顺序、采样、解析、阈值及调用次数保持；专用视觉模型保留。八来源固定源码提交见`scripts/quality_scoring.py::SOURCES`，每个会话清单另绑定实际Python源码摘要。

I2EBench的42会话93轮风格分项使用原CLIP，其余30会话60轮执行原`qwenvl_run`与`qwen_run`两阶段。MagicBrush使用递归多轮末轮口径。MSE保留严格大于6的阈值、首次失败停止和原生分母；LME保留两遍SR/CR评测；MICE使用原IF/CC/CU型GA，生成式裁判替换，检测与DINO不替换。WEAVE保留KP/VC/IQ独立请求与原聚合。

Omni的73条指令按官方`QA_generation.py`生成一次QA，冻结后同步两端，三组共享同一QA库。生成参数沿用官方temperature0.3、max_tokens512及原生重试；不读取各组输出生成问题。缺失的图像裁判采用用户批准的补全提示词：

```text
Given the image, determine whether the provided answer is semantically correct for the question.
Question: {question}
Answer: {correct_answer}
Return only True or False.
```

补全调用temperature0、max_tokens16、非thinking，逐QA保存原答；全部True记1，否则记0，解析失败记待处理。Overall沿用公开公式，明确标识本项目QA补全版本。官方背景CLIP丢弃alpha掩码的问题保留说明，本次不改算法。

## 运行接口

入口为`scripts/quality_scoring.py`，子命令`prepare`、`benchmark`、`run --resume`、`status`、`aggregate`和`validate`。全部使用`--config CONFIG`。配置包含run/data/sources、各组输出根列表、endpoint、auxiliary_models、metric_models、worker_python、metrics_python、grounding_url与benchmark_bank。生成图只通过清单引用或服务器间必要副本读取，不重新生成。

A800实验根为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_scoring_20261031_v1`；A100对应`/home/chs/umm_image_edit/outputs/quality_scoring_20261031_v1`。两端存储独立，A800_0为汇总唯一写入者。用户最终确定按组优先分工：A800评无干涉组，A100评α=5组，α=10按SHA256(session_id)%2各半。所有来源包括Omni均可双端运行；运行期间可把尚未开始的完整会话调给较快一端。已开始会话留在原端，不重评已完成结果。

```bash
python -B scripts/quality_scoring.py prepare --config CONFIG
python -B scripts/quality_scoring.py benchmark --config CONFIG
python -B scripts/quality_scoring.py run --config CONFIG --kind vlm --concurrency N --shard 0 --shards 2 --resume
python -B scripts/quality_scoring.py run --config CONFIG --kind metrics --concurrency 1 --shard 0 --shards 2 --resume
python -B scripts/quality_scoring.py status --config CONFIG
python -B scripts/quality_scoring.py aggregate --config CONFIG
python -B scripts/quality_scoring.py validate --config CONFIG
```

活动任务归属以配置中的admissions文件为准，该配置优先于shard参数。正式启动前核对迁移回执及完整清单，不把传输中快照当作完整输入。模型端A800使用四卡TP4/EP4，38472；A100八卡TP8/EP8，38481。双端alias为qwen38，非thinking、32K、最多12图、max_num_seqs24。用户进一步要求优先正式推进，不再等待完整四档测试；A100 B8的48请求全部成功，用时127.884秒、22.520请求/分钟、48.567输出token/秒。B12随后中止测速客户端并转正式任务，模型保持。A800测速首档受到客户端交接留下的歧义记录影响，不能把该轮选择的4解释为OOM容量上限；原证据保留，不用于断言最优档。正式初始12并发，随后旧在途会话继续、新controller领取不相交会话填补另12位置，旧controller自然结束后统一cap24。仅基础设施配置发生变化时更新独立运行回执，不改原生采样字段。

MagicBrush caption固定为官方revision `6c254560879df7851233ea0fd2ae2a62764d0ef2`，SHA256 `311466b3c94306f238efd83097217bc9f041c04f6bb23881a57c3f559ad62012`，通过配置magicbrush_metadata与环境QUALITY_MAGICBRUSH_METADATA只读使用，避免逐会话联网。

固定指标使用持久worker与CLIP/DINO权重复用；可通过metric_gpu_uuid选择单卡GPU，进程显存上限8GiB；不配置时CPU。MICE受限于检测及一致性计算，独立会话并发上限2。主VLM与固定指标队列可同时运行。

## 证据与恢复

`tasks/<组>/<来源>/<会话>/manifest.json`绑定输入图片、原始标注及源码摘要；`requests/<阶段>/<序号>`保留原生请求、传输适配后的请求、原答及回执。Responses仅在传输层补齐接口默认detail=auto；I2E本地图像路径转换为相同文件字节的data URL。原始请求另存。

恢复按请求内容身份复用已存回答，可承接原生缓存跳过已完成阶段的行为；重复原生请求按未消费记录顺序回放。歧义请求只阻塞其自身任务，SDK后续重试不会绕过它继续发模型请求。未收到回答的失败、原生解析重试、最终失败分别保留。各任务失败不会结束独立会话队列；不添加内容过滤或低分熔断。

`native-summary.json`保存来源各自的原生聚合，`paired-comparisons.json`保存同会话相对基线差值和配对分母。不同量纲不合成全局总分。`validation.json`同时核对输入缺失、任务完成和错误，不以队列退出作为评分完成。

## 实施状态

2026-10-31：全量评分和授权尾部修复已完成，639/639有效会话、2622输入轮、0输入缺失、0未解决任务；`validation.json`和`completion-acceptance.json`均passed。Omni73条QA生成一次后同步，冻结身份通过。五项针对请求身份复用、局部歧义与Omni未解决问题约束的测试通过；原八会话45请求离线回放已执行。三组完整来源分数与配对差值见[评分结果](quality-scoring-results-20261031.md)。定时任务已按用户要求删除，不重建。

活动配置由各run/active-config.json定位。VLM通常config-vlm-r2.json，固定指标config-metrics-r3.json；固定指标使用独立metric-admissions.json，使VLM交接时CPU/GPU指标持续运行。交接期间两个controller的admission-state-vlm.json可能是最后写入者的快照，须结合transition、实际worker和响应增长判断，不能据此误判总并发。

A100交接的当前权威状态为`vlm-overlap-transition.json`，最新人工交接快照为`agent-handoff-snapshot.json`；早期`concurrency-transition-r2.json`只解释已替换的等待式交接。11:57快照A100 VLM55、固定指标115、487份原答、0error/0OOM，r2 cap23加旧1会话，最终自动转24；A800随后快照VLM44、固定指标158、0error，已统一24并发。这些为运行中进度，不是最终评分结论。

## Omni输出格式修复

2026-10-31首轮发现10个Omni会话因输出说明文字、16 token上限截断而没有True/False终判；finish_reason=length、reasoning_tokens=0，属于未遵循输出格式而非thinking。用户随后明确授权“那你直接对这些问题做一下修复就好了”。独立`repairs/omni_constrained_r8`仅对未解决的问题添加`structured_outputs={"choice":["True","False"]}`；原提示词、图片、temperature0、max_tokens16保留，已有有效原答按请求身份复用。共复用31份有效原答、替换10份无终判截断回答、完成29个此前尚未到达问题的必要首次调用。三组各73轮QA全部齐备，原始回答与冻结73条QA库SHA保持。`qa-repair-valid.json`绑定有效QA文件相对路径和SHA；汇总读取修复结果，不覆盖旧答，不把截断当0。该版本明确标为本项目补全QA，且仅未解决问题使用约束输出。

## 评分尾部调度

12:15–12:21监控确认CompBench、I2EBench、LME、MagicBrush、MSE、WEAVE的三组评分全部完成，固定指标队列312项完成。剩余正常工作集中MICE；检查到CPU一致性预处理与每端2会话限制成为尾部瓶颈，新增独立r4调度，把未开始MICE会话从旧admissions撤销并确认无start标记后领取，旧请求自然继续，A800合计4个MICE会话、A100合计6个。调度入口mice-tail-transition.json、config-mice-tail-r4.json及mice-tail-admissions.json；旧r2 controller退出不代表r4结束。未改原生评分输入、提示词、参数或投票。

Omni同类输出截断待处理项现共10个：A8004个、A1006个；此前请求的协议调整尚未得到用户回复，继续保留原答，不自行补评。

新增quality_scoring_result_transfer.py仅在服务器间流式传递已完成文本结果和完成标记，不含图片/base64请求；A100原逐次原答留A100。首批1107份文本文件已按SHA导入A800并成功运行部分汇总，native-summary.json与paired-comparisons.json为运行中版本。合并后A800完成计数包含导入结果，不能再与A100计数直接相加。Omni的完整图像保真指标覆盖全部73轮，QA使用实际有效分母；QA未齐时不输出完整Overall，避免因QA缺失删掉有效的固定指标。

## MICE检测传输恢复

12:25监控发现CPU检测服务串行锁排队超过原30秒HTTP上限，原生调用吞掉传输异常后返回空检测，导致数值分数不能当作有效评分。审计定位A100十八项、A800一项；已新增infrastructure-invalid.json排除这些原分，旧分数/首答不覆盖，后续MICE领取降为1以避免继续拥塞，在途未中断。

独立r5/r6恢复使用已保存的真实检测成功响应规范JSON摘要索引、原VLM回答按原请求身份回放，缺失的原生必要分支才首次调用；网络检测仅将等待延长至300秒。新增传输失败守卫防止空检测回退被计为分数，并改为非daemon响应记录线程、关闭时等待原答落盘。恢复结果写独立目录，repair-valid.json绑定有效分数相对路径与SHA，原记录保留。A100两项(alpha5/mice-cu-316、cu321)原请求仅有发送证据而无原答，状态不明，未重发，需用户另行确认补评。运行入口mice-detector-timeout-audit.json及repairs/mice_transport_r5/repair-progress.json，细节见quality-scoring-mice-repair.md。

## 全量评分终态

12:45的626/639部分结果保留为历史检查；其13项均已获用户授权并完成修复。MICE检测超时19项中先前17项已按原证据恢复；A800另3个未完整尾部任务中的2项已按原答续推。最后`alpha5/mice-cu-316`、`alpha5/mice-cu-321`和`alpha10/mice-cu-321`在独立授权版本实际复用8份有效原答、重发3份无可核验响应的请求、完成4次未执行分支的必要首次调用，全部旧发送记录/原答/原分SHA保持。A100 cu321最后GA为正常stop、887输出token且有明确answer_final=no，并非截断触发默认0。独立session与非daemon响应记录线程已修复退出隔离；此前具体丢失信号缺乏直接证据，不能把推测写成已确认根因。新增续推`mice_continuation_r7`及旧r5检测索引身份保持。

授权补评使用`quality_scoring_mice_authorized_repair.py`；A100为`mice_authorized_r7`、A800为`mice_authorized_r8`。全局汇总只由A800_0写入，导入A100的1200份必要文本文件并核对SHA；不能将A800与A100计数再相加。全量aggregate/validate与只读`quality_scoring_accept.py`通过，MICE三组均72评分行、Omni三组均73 QA轮。MagicBrush按原生末轮口径每组26评分行；MSE原生实际评测23/11/13轮、跳过后缀12/24/22轮，不将这些正常停止记作任务失败。输入每组874轮不等于每个来源都独立逐轮计分。最终结果索引读取有效修复文件，历史数值保留。

## 定时监控取消

用户明确要求取消定时任务，本聊天的“优质评测集双端评分监控”（automation）已删除。取消时有效626/639、模型待命；后续用户另行授权修复，已执行至639/639。未重建监控，原始数据与逐次证据仍留各自服务器。评分服务退出与A800 burn恢复按既有任务结束授权执行，资源回执见全局run的`resource-release/`。

## 资源回收与冻结入口

验收通过后，A100本批模型和CPU检测服务退出，8卡均0 MiB、无CUDA进程；38481/38384关闭，模型与检测临时目录自动清理，代理原PID保持，A100不启动burn。A800本批跨实例模型与检测服务退出，四卡先核对无计算进程及0 MiB，再在原`0:0.0`、`1:0.0`各恢复一个burn；0号使用原脚本、1号使用既有独立运行目录脚本，四卡两次现场采样各推进31/32/31/31个训练步，均100%利用率；monitor/watch_dog保持原pane/PID。评分临时目录已清理，评分产物与原始证据留服务器。

两端最终源码快照为各自项目下`runtime/quality_scoring_final_20261031_r10/scripts/`，`frozen-final-configuration.json`记录源码SHA、原运行配置和模型revision，历史runtime不覆盖。`run --resume`和status均识别已验SHA的有效修复回执，不会重新领取已修复任务。可恢复管线、冻结配置、原始裁判证据及吞吐记录均保留；当前模型端点已按任务完成释放，需要复跑时按文档重新启动，不把旧健康回执当作现状。源码与必要说明未推GitHub。

## A800统一汇总入口

用户另行要求将推理与评分结果统一汇入A800工作目录。统一根为`outputs/quality_results_consolidated_20261031_v1/`，绝对路径前缀为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/`。

| 相对路径 | 内容 |
| --- | --- |
| `inference/baseline/results/` | 无干涉213会话、874轮 |
| `inference/alpha5/results/` | α5的213会话、874轮及干涉VLM原答 |
| `inference/alpha10/results/` | A100前179会话与A800后34会话的统一入口，共213会话874轮 |
| `scores/` | 原A800唯一全局评分根，含八来源原生分数、配对差值及终态验收 |
| `evidence/a100/outputs/` | A100完整α10推理、推理修复、评分请求/原答/修复及模型运行记录副本 |
| `evidence/a800/` | 原A800推理、评分和修复目录的本机入口 |
| `source-manifest-a100.json`、`path-map.json` | 迁入文件SHA、原symlink目标及副本路径映射 |
| `inference-index.json`、`consolidation-acceptance.json` | 三组逐会话逐轮身份索引及汇总验收 |

入口复用A800原文件的本机symlink，不重复复制既有图像；A100证据迁入独立目录，普通文件字节保持，副本symlink按路径映射重定位并校验目标身份。原JSON中的历史绝对路径不改写，配合path-map追溯。原端文件保留，不传模型权重和环境，不重新推理或评分。迁移入口为`scripts/quality_results_consolidate.py`；最终验收检查迁入文件SHA和三组2622张生成图与冻结评分清单一致。

统一汇总终态：`consolidation-acceptance.json`为passed；三组各213会话874张生成图及874份元数据，α5/α10各874份干涉VLM原答。α10来源为A100的179会话和A800的34会话。A100迁入17507个普通文件共5623419055字节，1124个链接均成功重定位并验SHA，无遗漏或身份差异；五个全局评分输出SHA与评分完成验收保持。服务器直传临时目录和临时SSH agent均已清理，原服务器文件保留。

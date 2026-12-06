# exp1 评分管线：协议、运行与验收

研究方案与评分口径见 UMM 工作区 `多轮次图像编辑/exp1/docs/实验方案.md`。本页维护评分管线的协议实现、运行接口和验收标准。一套管线同时为 Lance 与 BAGEL 的结果打分，只读取两边推理运行目录中的生成图。

## 范围

- **会话**：`first-half-100.json` 的 100 个会话、346 轮。MSE 25 个、125 轮；MICE 25 个（CM 12、CU 13）、75 轮；OCCUR 25 个、76 轮；Omni 25 个、70 轮。
- **组**：Lance 的 `L-base`、`L-vit-a1.2/1.5/2`、`L-both-a1.2/1.5/2`，BAGEL 的同名 `B-*` 七组。`prepare` 只为推理 `validation.json` 已通过的组建立任务；BAGEL 跑完后重跑 `prepare` 即可补入，已建任务不变。仅 VAE 组在各自推理目录验收后用 `add-group` 追加，再 `prepare`；这次配置变更记入 `frozen.json` 的 `config_history` 和 `config-changes.jsonl`。
- **机器**：A100。裁判走百炼 API；MICE 检测与一致性、Omni 与 OCCUR 的图像指标占一张卡（`metric_gpu_uuid`）。

## 协议

### 共同规则

- **原生代码**：各来源固定 commit 的官方评测代码直接执行。只换请求去向和本机路径，提示词、图片编码与顺序、采样字段、解析、阈值、调用次数和聚合不改。

  | 来源 | 官方仓库与 commit | 执行的官方代码 |
  | --- | --- | --- |
  | MSE | ByteDance-Seed/VINCIE `97cd2c5` | `evaluation/compute_score.py` 的 `process_batch`、`evaluate_with_gpt` 与汇总逻辑 |
  | MICE | yuxiaooye/Edit-R2 `26b5582` | `rewards/reward_server` 的 IF／CC 服务、`groundingdino_server.py`、`flow_grpo/edival_client.py` |
  | Omni | Young-2000/OmniIIEBench `d957aea` | `dataset_construction/QA_generation.py`、`evaluation/evaluate.py` 与 `metrics_utils.py` |
  | OCCUR | anonymous745961852-cloud/implicit-preservation-editing `e3d0eaf` | `evaluation/run_detection.py`、`run_segmentation.py`、`run_eval_vc.py` 与 `occur_eval/` |

- **裁判**：百炼北京区 OpenAI 兼容接口，正式判分模型为 `qwen3.8-flash`，从 `config.json` 的 `judge.model` 读取。密钥文件为 `/home/chs/.config/dashscope/scoring_exp1_api_key`（0600）。传输层做三处适配，逐请求记入 `receipt.json` 的 `adaptations`：
  - 显式发送 `enable_thinking=false`。2026-12-01 的 27B 试跑中，不传时产生思考 token，传 false 时为 0。
  - 按配置发送模型 ID。Omni 出题从 `omni_qa_generation_model` 读取，默认使用 `qwen3.8-27b`。旧配置中的题库生成沿用其 `judge.model`。
  - 单张图超过 1,048,576 像素时按 LANCZOS 等比缩到上限内，规则与 exp0 裁判服务端及 exp1 选择器相同；未超限的图字节不变。
- **原生请求接口**：MSE 原生使用 Responses 接口，百炼支持，照原样发送；其余来源使用 Chat Completions。
- **未得到回答的请求**：429、5xx、超时、断线时等待后重发，次数和每次结果都留档。这类请求没有首答，重发不算追加裁判或第二票。401／402／403 或欠费、密钥错误时写 `control/FATAL_API`，整个运行停止发起新请求。内容审核拒绝记为 `provider_refused`，单独列出，不记分。
- **原生代码吞掉异常**：MICE、MSE、Omni 的官方代码在调用失败时会返回 "no"、0 或 `None`。每个阶段持有一份请求台账，任一调用失败即锁住台账，阶段结束时报错，不写入分数，因此传输失败不会被当成裁判判断。
- **首答**：原生协议自身的重问（MSE 解析失败最多 20 次、Omni QA 生成解析失败最多 5 次）照原样执行。不按结果重采样，不追加投票。
- **续跑**：同一阶段重跑时，按请求内容身份和顺序复用已存回答，原生代码因而得到与首次相同的输入。只有未得到回答的请求才重发。

### MSE-Bench

- 源图按官方脚本另存为 `{index}.jpg`，再缩放到第 1 轮生成图的尺寸后编码。生成图按原文件字节编码。
- 逐轮依次评估：前缀指令加图像，`prompt_following` 和 `consistency` 都严格大于 6 才算成功，首次失败即停止。
- 汇总按官方 `main`：每轮成功率、`prompt_following`、`consistency`、`overall=√(pf·c)` 的分母都是会话数，未评估的轮计 0。另报平均连续成功轮数，即五轮成功率之和。
- 官方会话结果出现 `error` 时（20 次解析均失败），按官方汇总会中止。本管线把该会话列入 `unresolved`，不计入分数。
- 已评估的轮次若首答缺 `prompt_following` 或 `consistency`（判定照常采用），缺的字段记缺失并列入 `unresolved`，该轮的这一项均值、`overall` 均值记为缺失，不按 0 计。成功率与连续成功轮数不受影响。2026-12-01 前半段评分中出现 1 处，即按此汇总。

### MICE-Bench

- **字段**：原生字段取自 `MICE-Bench/{cm,cu}/test_metadata.jsonl` 的对应行，与选择清单逐项核对。
- **IF**：当前轮对比上一轮图，按官方 README 的部署温度 0.6，一票。CM 型按官方 GA 模式先用 `_strip_ga_prefix` 去掉全局规则前缀。官方 IF 只读 `formatted_instruction` 和 `task_type`，去前缀不影响分数。
- **CC**：每轮都与原图 I0 比较，检测与 DINOv3 不替换，与 exp0 适配器一致。
- **GA**：给到第 t 轮为止的图像与指令，第 t 轮的 GA 为 1 表示前 t 轮全部成功。温度 0.6，一票，`max_tokens` 1024。
  - CU 型使用 `edival_cu_score_client`。
  - CM 型使用 `edival_ga_score_client`（全局约束提示词）。这一型 exp0 未接，本次按官方实现补齐。
  - 回答截断后官方解析得 0，照原生处理，截断次数在台账中统计。
- **检测服务**：GroundingDINO 服务运行在评分卡上。本环境没有编译可选的 CUDA 算子，可变形注意力改用 GroundingDINO 自带的 PyTorch 参考实现；exp0 在 CPU 上也走这一路径。BERT 路径改为本机。检测请求单次等待 600 秒，失败重试 5 次，仍失败则报错，不当作空检测。

### Omni IIE Bench

- **QA 库**：按官方 `QA_generation.py` 的 `call_llm_api`（V4 提示词，temperature 0.3，max_tokens 512）由 qwen3.8-27b 生成一次，冻结在 `qa-bank/bank.json`，各组共用。正式运行生成 200 条清单中全部 Omni 轮，即 50 会话、141 轮；exp0 的 QA 库不混用。
- **逐题判定**：官方未发布答题裁判，沿用 exp0 经用户批准的补全提示词。每题输入生成图和题目，temperature 0，max_tokens 16。
  - 回答开头去掉空白、引号和星号后为 `true`／`false` 即采用，其余记未决，不记 0。
  - 一轮的题目全部为 True 记 1；任一为 False 记 0；其余情况记未决。
- **保真指标**：官方 `process_sample`，768 预处理、VGG LPIPS、CLIP-B/32。参考图与掩码为官方 `multi_turn.json` 对应 level 的编辑图和目标掩码。
- **Overall**：官方公式。背景与前景指标按区域占比加权；QA 为本项目补全版本。

### OCCUR-Bench

- **主分（视觉一致性）**：完全执行官方代码。
  - 对每轮生成图，用 YOLO-World v2-L（conf 0.001，阈值 0.2，带回退提示）检测本轮的遮挡物和新物体，再用 SAM ViT-H 生成掩码。
  - 恢复区为历史遮挡区减去末轮遮挡物和末轮新物体；保持区为全部遮挡与新物体之外的区域。
  - 两个区域上的 PSNR、LPIPS(alex) 和 CLIP-B/32 归一化后平均，参考图为 `ground_truth.turnN.restoration_source_id` 指定的历史图。
  - 历史遮挡物一个都没检测到时，恢复分为 0（官方规则）。
- **两种保持分都报告**：
  - `S_VC` 与论文一致，保持区与参考图比较；
  - `S_VC_v2` 是代码中的 `Total_Score_v2`，保持区与上一轮生成图比较。
  - 以哪个为主，跑完后确定。
- **指令遵循（IF）**：官方只发布了汇总脚本，没有裁判调用。
  - 提示词逐字取自论文附录图 11，0–3 分；论文没有给出 JSON 键名，按官方 `run_eval_if.py` 读取的键名补一行 `final_compliance`／`final_reason`。
  - 每轮输入上一轮图、本轮生成图和本轮指令，temperature 0。
  - 报告每轮分数和末轮分数。解析不出 0–3 整数的记未决。
  - 官方汇总脚本只取第 1、2 轮并与主分相乘，与论文说明不符，不采用。

## 资产

| 资产 | 位置 | 身份 |
| --- | --- | --- |
| 官方代码 | `/home/chs/umm_image_edit/upstream/native-evaluator-sources/{mse,mice,omni,occur,clip,groundingdino}` | `prepare` 核对 commit、工作树干净，记录全部 `.py` 的 SHA-256 |
| exp0 辅助模型 | `/home/zecongt/models/native-evaluation/` | CLIP-B/32、DINOv3-L、BERT、GroundingDINO、OpenAI CLIP、VGG16，沿用 exp0 校验值 |
| OCCUR 模型 | `/home/zecongt/models/occur-evaluation/` | `yolov8l-worldv2.pt`（ultralytics/assets v8.3.0，94,224,632 字节，SHA-256 `276b618c…`）；`sam_vit_h_4b8939.pth`（`a7bf3b02…`）；`torch/hub/checkpoints/alexnet-owt-7be5be79.pth`（`7be5be79…`）。2026-12-01 经美国01下载 |
| 环境 | `envs/quality-native-metrics` 加 `envs/exp1-scoring-addons` | 附加目录以 `pip --target --no-deps` 安装 `ultralytics==8.4.55`（OCCUR 仓库发布前的最后一版）、`segment-anything==1.0`、`polars==2.2.0`、`polars-runtime-32==2.2.0`、`ultralytics-thop==2.2.5`，不改原环境 |
| CUDA | `tools/cuda-compat/compat`、`envs/quality-judge/lib` | 与 Lance worker 相同的前向兼容库，驱动 550 上运行 cu130 Torch |

YOLO-World 的文本编码器使用本机已校验的 OpenAI CLIP ViT-B/32，`YOLO_OFFLINE=true`，不联网。

## 代码与入口

| 内容 | 位置 |
| --- | --- |
| 命令行 | `scripts/exp1_scoring.py` |
| 运行、调度、校验 | `src/lance_mice/exp1_scoring/runner.py` |
| 裁判传输与台账 | `src/lance_mice/exp1_scoring/judge.py` |
| 数据与原生字段 | `src/lance_mice/exp1_scoring/data.py` |
| 各来源阶段 | `src/lance_mice/exp1_scoring/sources.py` |
| worker 与检测服务 | `src/lance_mice/exp1_scoring/worker.py`、`services.py` |
| 汇总与配对比较 | `src/lance_mice/exp1_scoring/summary.py` |
| CPU 测试 | `tests/test_exp1_scoring.py` |

以下命令均在 A100 上执行。两个 exp1 仓库并列部署时，BAGEL 仓库的 `scripts/exp1_scoring.py` 提供相同的命令行入口，调用本仓库的实现。

```bash
cd /home/chs/umm_image_edit/exp1/Lance-MultiTurn-Editing
PY=/home/chs/umm_image_edit/envs/quality-native-metrics/bin/python
RUN=/home/chs/umm_image_edit/outputs/exp1_scoring_first_half100_v1
GPU=<空闲卡 UUID>

$PY -B scripts/exp1_scoring.py init --run $RUN --gpu-uuid $GPU   # 只做一次；配置在 prepare 时冻结
$PY -B scripts/exp1_scoring.py prepare --run $RUN                # 为推理已验收的组建任务；可重复执行
$PY -B scripts/exp1_scoring.py add-group --run $RUN --name L-vae-a1.2 --model lance --inference-run <仅VAE推理目录>   # 追加组
$PY -B scripts/exp1_scoring.py qa-bank --run $RUN                # Omni QA 库，生成一次后冻结
$PY -B scripts/exp1_scoring.py run --run $RUN --judge-workers 8 --mice-workers 2 --metric-workers 1
$PY -B scripts/exp1_scoring.py status --run $RUN
$PY -B scripts/exp1_scoring.py validate --run $RUN [--partial]
$PY -B scripts/exp1_scoring.py summarize --run $RUN
```

- **init 选项**：`--groups` 只评部分组，`--sessions` 只评部分会话（试跑用），`--min-interval` 设定全运行的请求发起最小间隔。`--allow-unvalidated-inference` 仅供试跑，可在推理验收前评已落盘会话。
- **run 选项**：
  - 可用 `--datasets`、`--groups`、`--stages` 只跑一部分。
  - `--retry-failed` 重试非传输类错误；传输类错误自动重排，每阶段最多两次。
  - 运行目录下 `control/STOP` 文件让调度器不再派发新阶段，已在跑的阶段做完为止。
- **并发**：裁判阶段每个阶段一个进程。MICE 阶段在评分卡上加载 DINOv3，默认 2 个并发。GPU 指标由常驻 worker 一次加载模型后连续处理。百炼密钥与 BAGEL 选择器共用账号，正式运行先看 429 计数再调并发。
- **API 失败处理**：
  - 出现 `control/FATAL_API` 时，查明欠费或密钥问题、修好后删除该文件，再 `run` 续跑。
  - 内容审核拒绝和原生未决项列在 `summary.json` 的 `unresolved` 中，交用户决定，不手工补答。

## 输出

| 路径（相对 `$RUN`） | 内容 |
| --- | --- |
| `config.json`、`frozen.json` | 配置；首次 `prepare` 时冻结的配置哈希、会话清单哈希、官方代码与模型身份 |
| `sessions.json` | 100 会话的原生字段、源图与参考资产（含哈希） |
| `tasks.json`、`tasks/<组>/<来源>/<id>/manifest.json` | 任务登记；输入图路径、SHA-256 和推理记录中的像素哈希 |
| `tasks/.../<阶段>/result.json`、`done.json` | 原生结果；完成回执（结果哈希、台账汇总、耗时） |
| `tasks/.../<阶段>/requests/NNNNN/` | 每个裁判请求：原生请求、实际发送请求、`attempts.json`、`response.json`、`receipt.json`；图片以 `blob:` 引用 |
| `tasks/.../<阶段>/native/` | 官方脚本的工作目录：MSE 原生缓存，OCCUR 检测 JSON、掩码与检测可视化 |
| `blobs/` | 请求中图片的内容寻址存储 |
| `qa-bank/` | Omni QA 库与每条生成请求 |
| `services/detector/` | 检测服务部署回执与日志 |
| `summary.json`、`session-vectors.json` | 各来源原生汇总、组内配对差与按会话重抽样 95% 区间、历史依赖子集、选择统计、未决清单 |
| `validation.json` | 验收结果 |

## 验收标准

1. `validate` 输出 `status=passed`：所有组均已建任务，每个阶段都有 `done.json`；结果、响应、输入图与清单哈希均未变；已完成阶段的台账没有失败记录。
2. `summary.json` 的 `unresolved` 为空，或逐项列出交用户决定。
3. **交接内容**：各组各来源完成数、总耗时、API 请求数及非回答尝试（429、5xx、超时）次数、截断次数、`unresolved` 清单。
4. 分数结论不属于本管线验收范围，见实验方案的报告口径。

## 试跑记录

2026-12-01 在 A100 GPU7 上使用 `qwen3.8-27b` 试跑，开发副本与全部试跑目录在 `/home/chs/umm_image_edit/tmp/exp1_scoring_build/`，保留供审阅，结果不作为实验数据。

- **离线测试**：`tests/test_exp1_scoring.py` 16 项通过，覆盖以下内容：
  - 429／5xx 重发，以及 `enable_thinking`、模型 ID 和密钥头的发送；
  - 续跑时相同请求按顺序复用；
  - 401 停止整个运行，内容审核按拒绝处理；
  - 重试耗尽后续跑重发未答请求；
  - 大图缩放与图片外置存储；
  - `requests` 与 OpenAI SDK 两条路由，handler 内部请求不重入；
  - 判定解析、MSE／Omni 汇总与配对重抽样。
- **`trial_v2`**（L-base、L-both-a2；MSE、MICE CM/CU、OCCUR、Omni 共 7 会话）：七类阶段全部完成，`validate` 通过。
- **重放检验**：把 7 个已完成阶段的结果移走后重跑，结果逐字段一致。
  - 裁判阶段全部复用已存回答，新发请求为 0。
  - OCCUR 与 Omni 的 GPU 指标重算一致。
- **故障注入**（`trial_fault`）：用无效密钥运行，结果如下：
  - 首个请求收到 401 后写 `FATAL_API`，`run` 以退出码 3 结束；
  - MSE 只发出 1 个请求，原生的 20×3 次重问被台账拦下，阶段记 `transport_failure`，没有写分数；
  - 其余阶段未派发。
- **中途强杀**（`trial_crash`）：在评分过程中用 SIGKILL 结束调度器和全部 worker。续跑时已答请求被复用，其余请求补发，`validate` 通过。
- **BAGEL 输出**（`trial_bagel`）：B-base、B-both-a2 各 2 个 MSE 会话正常评分，BAGEL 的输出尺寸与 Lance 不同。
- **全量 L-base**（`trial_lbase_full`）：100 会话、150 个阶段全部完成，`validate` 通过，`unresolved` 为空。
  - 设置为 8 个裁判 worker、3 个 MICE worker、1 个 GPU worker，用时 248 秒。
  - 共 401 个裁判请求，429、超时、断线均为 0。MICE 的 GA 有 2 次输出截断，官方解析记为 0。
  - QA 库 70 轮共 70 次调用，没有触发原生重问；串行生成用时 85 秒。
  - 每组约 67 万输入 token、2.7 万输出 token，运行目录约 370 MB。
- **正式规模估算**：
  - 14 组约 940 万输入 token、40 万输出 token，按 exp1 资源粗估所用单价（输入 ¥3、输出 ¥12／百万 token）约 ¥33，以百炼实际价格为准；
  - 评分本身约 1 小时，另加 QA 库 141 轮约 3 分钟；
  - 存储约 5 GB。
- **部署问题与修正**：
  - `quality-native-metrics` 继承 `quality-judge` 的 cu130 Torch，需要与 Lance worker 相同的 CUDA 前向兼容库路径，已写入配置；
  - 底层环境可见的 Hub-kernels 插件在 worker 启动时屏蔽；
  - MICE 检测代理的内部请求曾被重新路由，已改为直连；
  - 调度线程异常现在写 `control/scheduler-error.json`，`run` 以退出码 4 结束。

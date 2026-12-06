# exp1 Lance 预实验：运行与验收

研究方案与选择规则见 UMM 工作区 `多轮次图像编辑/exp1/`。本页维护 Lance 推理管线的接口、运行方式和验收标准。

## 范围

- **数据**：正式预实验使用 A100 的 `first-half-100.json`，四个来源各 25 个会话，共 346 轮。父清单 `selected-max5turns-omni50.json` 为 200 会话、694 轮。
- **首批 7 组**：`L-base`、`L-vit-a1.2/1.5/2`、`L-both-a1.2/1.5/2`，共 2,422 张图。基线组继承已有结果，A100 GPU1–6 各续跑一个增强组，GPU7 留给 BAGEL。下文命令与验收数字均指首批。
- **仅 VAE 三组**：`L-vae-a1.2/1.5/2` 用同一入口在独立运行目录 `exp1_lance_vae_first_half100_v1` 运行，共 1,038 轮。
- **评分**：见[评分文档](exp1-scoring.md)。各批运行目录与验收时间见 UMM 工作区的前半段 100 条结果。

## 协议

- **生成**：与 exp0 优质评测集的 chat-v1 完全相同，包括：
  - Lance 官方 image_edit system（SHA-256 `fd17d2bf…`）；
  - 完整历史按 user/assistant 交错，每张图同时作为 ViT 和 VAE token；
  - 文本 CFG 的参考分支只去掉当前指令；
  - 30 步、shift 3.5、text CFG 4，区间 (0.4,1]，image CFG 1；
  - 768 面积分桶、BF16；
  - 噪声种子按会话和轮次派生，同一会话在各组相同。
- **历史 prefill 每轮重算**（`cache_mode=none`）：worker 会交错处理多个会话。exp0 已核对重算与 prefix 缓存等价。
- **历史图**：每组都用本组首次生成、存盘后回读的 PNG。
- **I0**：VLM 和 Lance 用的是同一份解码结果，已按 EXIF 方向转正。
- **VLM 选择器**（`src/lance_mice/exp1/selector.py`，提示词为同目录 `focus_prompt.txt`，SHA-256 `4af1283…`）：
  - Qwen3.8-27B，新增调用走阿里百炼北京区 OpenAI 兼容接口，模型 ID 为 `qwen3.8-27b`；
  - `max_tokens` 和 `thinking_budget` 都设为 16384；
  - 其余采样参数、标签格式和种子按选择规则。
  - 同一输入继续沿用共享 store 中已采用的首个有效答，保留原供应商。新请求按 attempt 记录供应商、端点和模型 ID。继续发送原始种子，百炼实际如何处理超出文档范围的种子尚未验证。
- **有效性保证**（按选择规则）：
  - 429、5xx、断线时等待后重发；
  - 截断时重新请求；
  - 无效回答先尝试只补末尾括号，仍无效就纠错重问；纠错 3 次后发新请求，新请求最多 3 次，之后暂停该单元。
  - 全部尝试都留档。按输入身份复用回答，同一会话的首轮回答跨组共用。store 与模型无关，BAGEL 以后可以直接复用。
- **注意力增强**：沿用 exp0 的定义，作用于正条件分支、当前生成图的全部空间 query、全部层/head/步，对选中 key 的 logit 加 ln α，再在全部 key 上 softmax。
  - 选中的 key：所选历史指令的整句 token，加上框经实际 ViT/VAE 变换映射到的 patch。仅 ViT 组只取 ViT，ViT＋VAE 组两者都取。
  - **实现**：exp0 用 FP32 分块重算，单个层-步约 0.08 秒。这里改为一次 BF16 cuDNN SDPA 加 key bias，约 0.0025 秒，误差与原生 BF16 注意力相同。
  - **每轮核验**：在第 1 步第 1 层和第 30 步第 36 层，对 64 个 query 做三项检查：与 FP32 参考对照原生输出；与 FP32 参考对照增强后输出；用同一 kernel 测选中 key 的注意力质量，与 FP32 期望值对照。
  - **有效 α**：bias 以 BF16 存储，实际 α 为 1.2004、1.5012、1.9965，逐轮记在 `alpha_effective`。
- **无选择轮**：选中 key 为空时，该轮完全按基线计算，已核对图像哈希与基线一致。记作 `intervention.status=no_keys`，属于正常结果。

## 代码与入口

| 内容 | 位置 |
| --- | --- |
| 选择器（与 BAGEL 仓库保持逐字节一致） | `src/lance_mice/exp1/selector.py`、`focus_prompt.txt` |
| 数据与组别 | `src/lance_mice/exp1/data.py` |
| key 映射 | `src/lance_mice/exp1/mapping.py` |
| 管线与增强 | `src/lance_mice/exp1/pipeline.py`、`protocol.py` |
| 计划、worker、状态、验收 | `src/lance_mice/exp1/runner.py`；命令行 `scripts/exp1_lance.py` |
| 单卡启动与崩溃重启 | `scripts/exp1_lance_worker.sh` |
| CPU 测试 | `tests/test_exp1.py`、`tests/test_exp1_selector_loop.py` |

以下命令均在 A100 上执行：

```bash
cd /home/chs/umm_image_edit/exp1/Lance-MultiTurn-Editing
PY=/home/chs/umm_image_edit/envs/quality-judge/bin/python
OLD=/home/chs/umm_image_edit/outputs/exp1_lance_20261130_v1
RUN=/home/chs/umm_image_edit/outputs/exp1_lance_20261130_first_half100_v1
SUBSET=/home/chs/umm_image_edit/outputs/benchmark_selection_20261129/first-half-100.json

# 历史切换入口。现有 RUN 已准备好，续跑直接使用 launch。
$PY -B scripts/exp1_lance.py prepare --output "$RUN" --subset "$SUBSET" \
  --subset-sha256 df1069e4d22864e1dae4f2bc5f3f6c69e4f42a2c18c4533437d7d8907fb6d8e5 --reuse-from "$OLD"
$PY -B scripts/exp1_lance.py launch --output "$RUN" --workers 1 2 3 4 5 6 --accept-source-change \
  --vlm-concurrency 4 --vlm-request-interval 5
$PY -B scripts/exp1_lance.py status --output $RUN [--by-source]
$PY -B scripts/exp1_lance.py validate --output $RUN [--partial]
```

- **运行目录**：`$RUN` 已由 `prepare` 建好，`plan.json` 绑定组别、会话、分片、GPU UUID、源码哈希、模型和选择器配置。
  - 只有改组别、会话或机器时才需要重新 `prepare`，而且必须换一个新目录。
  - `--subset` 校验子集哈希、父清单身份、会话 ID 与轮次。配合 `--reuse-from` 时，原样复制范围内已落盘的连续轮次及其历史证据，保留原 `plan_fingerprint`。新计划记录父目录、父指纹和逐会话继承轮数。续跑与验收按对应轮次核对父或子计划身份。
  - 分片按轮数做确定性均衡。7 组各 346 轮。GPU0 对应 `L-base`，其结果已继承。GPU1–3 跑 `L-both-a1.2/1.5/2`，GPU4–6 跑 `L-vit-a1.2/1.5/2`。
- **API 密钥**：百炼北京区密钥位于 A100 的 `/home/chs/.config/dashscope/api_key`，属主 `chs`，权限 0600。worker 启动时读取。密钥内容不写日志。
- **供应商切换**：停止本次运行的 worker 后，在现有运行目录执行 `configure-vlm --output "$RUN" --vlm-provider dashscope --accept-source-change`，再用 `launch --accept-source-change` 续跑。生效配置与切换历史保存在 `vlm-provider.json` 和 `vlm-provider-changes.jsonl`，原计划指纹沿用。新 `prepare` 默认百炼。
- **`launch` 选项**：
  - `--workers 0 3`：只启动指定 worker；
  - `--max-active`：每个 worker 同时打开的单元数，默认 24；
  - `--vlm-concurrency`：每个 worker 的并发请求数，默认 16；
  - `--vlm-request-interval`：同一运行目录内两次 API 请求发起的最小间隔（秒），默认 0。启用时给该运行的所有增强 worker 和 prefetch 设同一个值；
  - `--retry-paused`、`--retry-failed`：见下文“运行中处理”。
  - 同一 worker 有文件锁，不会重复运行。
- **CPU 测试**：`PYTHONPATH=src $PY -B -m unittest tests.test_exp1 tests.test_exp1_selector_loop`。

## 输出

| 路径（相对 `$RUN`） | 内容 |
| --- | --- |
| `results/<组>/<来源>/<id>/turn_N.png/json` | 生成图和逐轮记录，记录包含：输入图哈希链、种子、VLM 采用的回答及其 store 位置、增强证据（key 数、映射、有效 α、核验数值）、正负分支实际输入 trace、耗时 |
| `results/.../session.json` | 会话规格 |
| `workers/w<k>/status.json` | 进度、待选/可生成单元、最近一小时轮数、API 计数、暂停/失败单元 |
| `workers/w<k>/alerts.jsonl` | 暂停、失败、跳过单元的告警 |
| `workers/w<k>/worker.log`、`restarts.jsonl` | 日志和崩溃重启记录 |
| `validation.json` / `validation-partial.json` | 验收结果；附各组、各来源的选择统计：需要历史、global、无选择、复用、重试或修复 |
| `/home/chs/umm_image_edit/outputs/exp1_vlm_focus_store/` | 共享 VLM store：每个输入一个目录，含全部 `attempt-*/{request,response,check}.json` 和 `result.json`；请求中的图片以 `sha256:` 引用，PNG 存在 `images/` |

## 运行中处理

- **worker 崩溃**（含 CUDA 错误）：shell 等 30 秒后自动重启，最多 8 次。续跑时核对已存历史链，已完成的轮次不会重算。
- **单元暂停**（告警 `vlm_paused`，或 `selector_error` 等 store/IO 异常）：
  - 其他单元照常运行。
  - 先在 store 目录里看各 attempt 的 `check.json`，查明原因。
  - 若是机械原因（API 故障、限流），等该 worker 结束后用 `launch --workers k --retry-paused` 再试；已有尝试保留，编号接着往下排。
- **生成失败**：会写 `failed-turn-N.json` 并重启 worker，之后跳过该单元。查明原因后用 `--retry-failed` 重试。
- **API 401/402/403 或密钥文件不可用**：worker 停止发起排队中的请求，保留已发请求的归档，并以退出码 3 退出。修好密钥或账户后重新 `launch`。
- **API 吞吐**：
  - 遇到大量 429 时，可以先停掉 tmux 会话，再用较小的 `--vlm-concurrency` 重新 `launch`。
  - TPM 限流下，较短的请求耗时仍可能造成大量重试。可停止增强 worker、保留基线 worker，再用 `--vlm-request-interval` 限制增强 worker 合计每分钟发起的请求数。续跑暂停或失败的单元时也传入相同间隔。
  - 进度从断点接上；停掉时正在进行的轮次会重新生成，只算这一次。
- **运行时报错**：执行者可以自行修复工程问题，例如崩溃、调度、读写、API 异常处理、状态显示。
  - 不得改变实验协议，包括生成设置、提示词与选择规则、增强定义、种子和历史构造。修复若必然涉及这些，或会改变已生成轮次的结果，就停下向用户汇报。
  - 修复提交到 exp1 分支：在本机推送 GitHub，再用 git bundle 同步 A100。之后用 `--accept-source-change` 重启受影响的 worker。改动会记入 `source-changes.jsonl`，交接时要说明。
- **禁止**：不按生成效果重采样；不手改或挑选 VLM 回答。

## 验收标准

1. **覆盖与一致性**：`validate` 输出 `status=passed`，即 100 样本的 2,422 轮全部到齐，每轮都通过以下核对：
   - 历史哈希链、种子；
   - system 和全文顺序（正分支含当前指令，CFG 参考分支不含）；
   - 组别配置；
   - 干预组的 VLM 回答身份与 store 一致；
   - 增强证据为 `passed` 或 `no_keys`，`passed` 时覆盖 30×36 个位置并带核验记录。
2. **少数单元暂停或失败时**：按上节处理后各重试一次。仍不成功的列出单元、原因和 store 路径，交给用户决定，不手工补答，也不用无干预结果代替。
3. **交接内容**：
   - 各组完成数；
   - 暂停和失败清单；
   - 总耗时和 GPU 时长；
   - API 请求数，以及 429、断线、截断、纠错、新请求的次数，取自 `status` 和 store；
   - `validation.json` 中按来源的需要历史、global 和无选择比例。
4. **不要求**：图像质量、增强效果、选择是否合理都不在本次验收范围内，留给后续评分和人工查看。

## 冒烟记录

2026-11-30 在 A100 GPU7 上用手写选择做工程冒烟，未调用 API，结果不作为实验数据：

- **耗时**：基线第 1–5 轮每轮 7.5–12.6 秒；增强轮第 1 轮约 9 秒，第 5 轮（五张历史图、约 1.5 万个 key）约 16 秒。
- **显存**：峰值 17.8 GiB。
- **确定性**：两次运行的全部图像哈希一致；空选择与基线逐像素一致。
- **核验**：均通过，例如 α=2 时选中 key 的注意力质量从 0.0046 升至 0.0090。
- **请求一致性**：第 1 轮请求字节与 11-30 硅基流动 8 样本复测的请求 SHA-256 一致，抽查 4 个样本。
- **整条运行链**：prepare → launch → worker → status → validate 用基线小样本跑通。

同日用真实硅基流动 API 做端到端冒烟，同样在 GPU7、使用独立临时 store，结果不作为实验数据：

- **范围**：`mice/mice-cm-127` 和 `occur/0433_s5_t3` 各 3 轮，`L-vit-a1.2` 与 `L-both-a2` 两组。
- **验收**：`validate` 为 `passed`，12/12 轮。
- **API 调用**：共 11 次请求，2 次跨组复用首轮回答；单次回答耗时 20–114 秒。
  - 1 个首答不是单纯 JSON，经 1 次纠错重问后有效；
  - 第 2–3 轮的多图请求均为首答有效；
  - 有一轮判为需要历史，选中原图 I0 和最新图 I2。
- **生成**：每轮 9–12.5 秒；增强证据全部通过。

原 200 样本运行 `exp1_lance_20261130_v1` 按 GPU0–6 prepare。切换到正式子集后，原目录保留全部已生成的结果、日志和原计划。后续进度及验收以本页运行入口的子集目录为准。

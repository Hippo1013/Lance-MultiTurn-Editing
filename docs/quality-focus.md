# 优质评测集的 VLM 注意力干预

当前终态：α5完整874轮、α10的A800尾部115轮及A100前759轮均已完成并合并核对；后续三组原生评分与统一归档已完成，见[评分结果](quality-scoring-results-20261031.md)。下文的取消、待补、未评分与另一聊天管理等叙述保留各阶段任务范围，不作为当前待办。

## 实验协议

在已冻结的 213 会话、874 轮优质评测集上，新增 Qwen 选择输入内容、Lance 增强对应注意力的串行推理入口。干预倍率为 5、10，两组独立反馈自己的首次 PNG 历史。英文指令、官方 system、WEAVE 编号、30 步、768 面积档位、CFG、种子和完整历史构造沿用[无干预组](quality-baseline.md)。最初实施终点为提示词调试和小量联调；后续全量授权及当前故障状态见文末，不自动启动评分。

Qwen 每轮读取全部已有图像和指令，只选择最多两张图、每图一至两个 bbox，以及当前指令和至多一条历史指令的各一至三个原文片段。bbox 使用原图 0–1000 坐标，背景和全局编辑可使用大框／全图。原文通过精确字符串和出现次数解析字符位置，再依据 Lance offsets 映射；bbox 分别经过 ViT/VAE 实际变换，按 patch 中心选择，微小有效区域使用最大相交 patch。完全被裁掉的区域记录 unavailable，不转移到其他区域。

仅在生成阶段正条件分支的全部空间 query、36 层、16 head、30 步中，对选中 key 加 `log(alpha)`，在全部 key 上 softmax。两个框和重叠文本取并集；未选输入保留，参考分支和生成标记的当前 attention 输出不被 hook 改写。原有 `QualityLancePipeline` 默认仍禁止干预；新 `FocusQualityPipeline` 使用全层真实 prefill 缓存身份核验及 `image-cache-layout-v2`，见[缓存验证](cache-trace-validation.md)。

正条件和参考条件由 Lance 管线显式构造，不由 VLM 判断：两者共享完整图像历史和较早指令，正条件包含当前编辑指令，文本 CFG 参考条件省去当前指令。分支选择与 query 选择是两个维度；本方案修改正条件批次中当前生成图的全部空间 query，不修改生成标记或参考批次。隔离检查比较的是同一次前向中 hook 前后的 attention 输出；后续生成轨迹改变时，不声称参考分支与另一条无干预轨迹逐元素相同。

## 开发版指代选择规则

2026-10-31按用户要求，仅在本地开发版 `focus_selector.PROMPT` 添加两句话：当前指令的代词可明确回溯到历史对象时，必须在 `texts` 中选择命名该对象的历史指令原文名词／名词短语；上一轮若也只有代词则继续向前查找，不能仅在 `reason` 中说明指代。原有提示词保持不变。这是提示词约束，不是新增程序硬校验；尚未调用VLM验证选择覆盖或编辑收益。既有α5／α10实验的冻结提示词、runtime、首次响应及结果不变，新规则不用于解释既有结果。

## 开发版图像区域规则

2026-11-03按用户建议抽查八来源32轮后，本地开发版重写图像框选规则，覆盖编辑空间与必要语义参照，区分新增、关系定位、局部属性、姿态交互、背景、全局变化、文字及跨图合成。取消开发版解析器的两张图片／每图两框上限，保留历史ID、最新图及坐标校验；文本片段规则与文本校验保持原样。抽查记录、代码范围和11项离线测试结果见UMM本地工作区的 `多轮次图像编辑/exp0/docs/实验结果/优质评测集上的注意力干预对比实验/对初步实验的优化扩展/VLM图像关注区域框选规则优化.md`。exp0开发版未调用VLM验证或部署；exp1另行维护选择规则和试跑。冻结实验提示词与结果保持原身份。

## 部署配置

选择器使用官方 `Qwen/Qwen3.8-Flash-Next-FP8`，revision `236dfdf285828023ca3bcd3f37366c58a3469b13`，远端清单总字节数 185,563,783,577。`scripts/prepare_focus_vlm.py` 支持 HF 下载和 Qwen 官方 ModelScope 仓库传输。ModelScope 模式以该固定 HF 提交的文件清单为准，对所有 LFS 文件流式计算 SHA256 并核对官方摘要，小文件仍取自固定 HF 提交；完整通过后才写下载回执。运行清单另外绑定本地大小／mtime，防止无意替换。

Qwen 在四卡上 TP4/PP1 并开启 EP4（TEP4），单请求、eager、Marlin、BF16 KV、N-gram CPU offload，32K 上下文、最多十图、约百万像素／图，不开启推测解码。EP 使用 naive 通信实现。纯 TP4 将专家中间维 640 切为 160，需要细化为 32×32 量化块，而 Marlin 只支持原生 128×128 FP8 块；EP 保留完整专家并按专家数量分配到四卡，避免该不兼容。这是相对最初纯 TP4 方案的明确部署调整，四卡真实图文请求已通过。

Lance 完整驻留 `a800_0` 的一张卡。Qwen 初始预算每卡 44 GiB、KV 4 GiB，Lance 预算 30 GiB；这些是预算，是否成立以最长历史共驻留测量为准。启动入口 `scripts/run_focus_vlm.sh NODE_RANK MASTER_ADDR OUTPUT`，每实例分别调用一次，明确绑定两张 GPU UUID 和 `VLLM_HOST_IP`，沿用已验收的 RDMA 配置。

选择器环境为公共 `conda/envs/quality-focus-vlm` venv；vLLM 0.30.0 使用该 venv 中的独立副本，其余只读依赖复用 Transformers 5.14.1、Torch 2.13.0。Lance 环境不修改。首次四卡预热发现 upstream 的 pinned PLE lookup 把 FP8 类型传入 Triton，在 SM80 上报 `fp8e4nv not supported`。`scripts/patch_focus_vlm_sm80.py` 仅把此纯行拷贝的输入／输出视为 uint8，不改动权重或反量化；补丁及原环境文件摘要记录于 `sm80-patch.json`。

`scripts/qualify_focus_vlm_sm80.py` 已在 A800 上验证 e4m3fn、e5m2 全字节编码（含 NaN）、BF16、越界置零、预取缓冲和空输入，并验证反量化结果一致。回执 `sm80-lookup-validation.json` 通过。推理清单绑定补丁摘要，检查共享 Lance 模块保持原始摘要。两种模型使用独立进程，Qwen 与 Lance 交替计算，交换原图、原文及结构化选择，不交换 hidden states。

## 推理接口

以下路径以服务器公共项目为根；`RUNTIME` 必须是本次冻结源码目录。环境与 GPU 切换依工作区设施手册执行。

```bash
PYTHON=/media/datasets/lihaoran/chs/umm_image_edit/conda/envs/lance/bin/python
RUNTIME=/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/runtime/quality_focus_20261029_r10
SETUP=/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/quality_focus_setup_20261029_v1
export PYTHONPATH="$RUNTIME/src" PYTHONDONTWRITEBYTECODE=1

# VLM 单独调试：六个固定样本的原图及首轮指令，不读取生成历史。
"$PYTHON" "$RUNTIME/scripts/quality_focus.py" prompt-dev \
  --output /path/to/new/development \
  --model-receipt "$SETUP/model-download.json"

# 每个倍率分别 prepare；默认 pilot，不自动扩为全量。
"$PYTHON" "$RUNTIME/scripts/quality_focus.py" prepare \
  --output /path/to/new/alpha5 --run-id quality-focus-pilot-a5 \
  --alpha 5 --selection pilot --gpu-uuid "$LANCE_GPU_UUID" \
  --model-receipt "$SETUP/model-download.json"

bash "$RUNTIME/scripts/run_quality_focus.sh" \
  /path/to/new/alpha5 quality-focus-pilot-a5 "$LANCE_GPU_UUID" --resume
"$PYTHON" "$RUNTIME/scripts/quality_focus.py" validate --output /path/to/new/alpha5
"$PYTHON" "$RUNTIME/scripts/quality_focus.py" summarize --output /path/to/new/alpha5
```

`--selection all` 仅在显式 prepare 时选入 213 会话，之后也必须显式 run。`run_quality_focus.sh` 设置独立临时缓存、兼容库与 GPU UUID，退出时删除自己的临时目录；Qwen 尚占卡时不自行恢复 burn。`--max-turns` 可用于独立短链续跑验证；部分输出使用 `validate --partial`。alpha=1 的旁路和 `--recompute-noop` 仅为工程控制。正式倍率不因小量生成效果而择优修改。

单个结果树中的 `results/<dataset>/<id>/turn_N.png/json` 为生成图和实际输入 trace；同会话 `focus/N/` 保存请求身份、完整首次响应和解析选择。API 请求开始前落盘 `request.json`；成功后保存 `response.json`，再保存 `focus.json`。已有请求但没有响应时不自动重发，避免无法确认首次回答身份。r11 按用户授权仅允许在字符串已完整结束、已有结构无冲突时追加缺失的末尾 `}`／`]`；不补字段、引号、逗号或值，补全后仍须通过原有选择规则和精确原文校验。原响应不改，另存 `response-format-repair.json` 记录追加内容与前后摘要。无法修复的选择隔离该会话后继续其他独立会话，不以无干预代替，也不把中断历史传入下一轮。

`run` 绑定 run ID、hostname、GPU UUID、数据指纹、源码、两个模型身份、提示词和生成设置，并使用单机非阻塞 worker 锁。续跑验证完整历史、VLM 请求身份、选择内容和实际 key 位置；已完成轮次不再次调用 VLM。首次图像和回答不按质量重采样。

## 联调映射示例

独立短链 `outputs/quality_focus_resume_20261029_v2` 已完成三条会话的前两轮。以下均为实际 VLM 选择和真实缓存索引，不是固定中心框控制。

| 案例 | 文本 key 数 | ViT key 数 | VAE key 数 | 同次前向增强前／后平均份额 |
| --- | ---: | ---: | ---: | ---: |
| LME 首轮全图水彩 | 7 | 576 | 2,304 | 15.56% → 34.14% |
| WEAVE 首轮咖啡杯删除 | 5 | 36 | 144 | 2.70% → 8.11% |
| LME 第二轮沙发改色 | 5 | 576 | 2,304 | 15.47% → 36.06% |

WEAVE 的 VLM 框 `[750,300,990,540]` 首先相对于 1024×1024 原图解释。ViT 编码为 672×672，框转换为 `[504,201.6,665.28,362.88]`，在 24×24 网格上选中 36 个 patch；VAE 编码为 768×768，框转换为 `[576,230.4,760.32,414.72]`，在 48×48 网格上选中 144 个位置。实际 ViT key 从 255 等位置开始，VAE key 从 1356 等位置开始；它们是包含前缀与标记偏移的缓存位置，不是原输入的裸 patch 序号。

同例原文 `Remove the cup of coffee` 解析到字符区间 `[0,24)`，与实际 tokenizer offsets 相交得到 5 个 token，映射为 key `2952–2956`。并集共 185 个 key；图像标记不在其中。第二轮 LME 则将 `white sofa` 和 `deep charcoal grey` 映射到 `5862、5863、5866、5867、5868`，图像选择对应 `I1`，没有复用首轮 `I0` 的偏移。

上述为 alpha=5。平均份额跨 query、head、层和步汇总，不能把平均值直接代入非线性倍率公式；程序在汇总前逐位置核对公式。六轮均完成 1080 个步／层检查，公式与归一化误差在浮点容差内，未发现 NaN/Inf 或 hook 越出目标分支。续跑只新增三个第二轮，原有 21 个文件 SHA256 全部保持一致；回执 `resume-validation.json`。

完整联调的 `outputs/quality_focus_pilot_a5_20261029_v2` 中，WEAVE 第四轮选择当前 `I3` 的杯子和原图 `I0` 的咖啡杯，只选择当前 `T4` 的 `Replace`、`cup of coffee`。两图的 ViT/VAE key 数分别为 `25/120` 与 `30/132`，文本为 4 个 key；当前图 key 从 `8974`、`10072` 等位置开始，原图仍从 `255`、`1356` 等位置开始，体现两个版本在实际缓存中的不同位置。311 个选中 key 的平均份额为 2.11% → 6.77%，逐位置公式和分支检查通过。

该例两图区域已目视核对；最新图中的杯子实际已有液体，上游“空杯”编辑并未完全成立。程序保留此首次历史，VLM 按实际可见杯子定位。`history-review.json` 记录此限制；单例版本引用正确不作为历史引用准确率或编辑质量结论。

## 验证与证据

CPU 测试包括原文重复与子词、bbox 裁剪与边缘／微小框、五种长宽比分桶、标记排除、倍率 5/10 的归一化公式、分支隔离、十轮续跑和篡改拒绝。`scripts/qualify_quality_focus.py` 使用固定中心框和完整当前指令，对同一基线输入运行 alpha1 旁路、alpha1 重算、5、10；这是工程控制，不是 VLM 语义选择或正式实验。

提示词调试只使用六个样本的原始图片与首轮指令，覆盖 WEAVE 咖啡杯删除、CompBench 左侧斑马删除、MagicBrush 新增蛋糕、Omni SUV 改色、I2EBench 背景替换及 LME 全图水彩。输入不包含无干预组生成图、GT、翻译或审查分。首轮调试只判断区域和短语选择，不能作为历史引用能力验收。早期使用基线历史的调试已按用户要求停止，其九个完成响应保留来源，不进入修订后的首轮审阅结论。

完整程序的小量联调固定 `lme/lme-0002` 十轮、`weave/weave-023` 五轮、`i2ebench/i2e-BGReplacement-0032_jpg` 两轮，使用各自生成历史检验实际历史引用。alpha5 的 17 张已全部通过。2026-10-30 用户要求省略 alpha10 剩余联调，直接报告并准备全量；alpha10 已停止，取消前完成的一张首轮结果和首次响应保留，不计作完整联调。`scripts/focus_resources.py` 在两实例分别采样 GPU 和 cgroup 内存，实际中位采样间隔约 1.12 秒。VLM 的框与片段单独审阅，工程通过不代表编辑改善。

当前证据根：服务器 `outputs/quality_focus_setup_20261029_v1`。30 项 CPU 检查通过；固定中心框的首轮 16 张 GPU 工程控制通过，证据为 `outputs/quality_focus_qualification_20261029_v1`、runtime `quality_focus_20261029_r1`。四个 alpha1 旁路案例与原基线 RGB 哈希完全一致。

随后将 query chunk 从 64 增至 256，在独立 `outputs/quality_focus_qualification_20261029_v2`、runtime `quality_focus_20261029_r4` 上复测十轮长历史的四个控制。四项输出 RGB 哈希均与对应 64-chunk 控制相同；alpha5/10 从约 325 秒降为约 135 秒，Lance 最大分配为 23.24 GiB，CPU 索引映射约 5–8 毫秒。这是固定输入工程测量，不是 VLM 共驻留性能。alpha1 重算相对原基线仍有约 0.34/255 的 RGB MAE；不得把这部分数值差异归为增强收益。

增强前后份额摘要来自同一次前向、相同 Q/K；平均跨步／层／head 的结果不能直接代入单个 query 的倍率公式。公式误差是在平均前逐位置核对的。144 个模型文件已下载完成，LFS 文件已逐一核对固定 HF 提交的 SHA256；回执为 `model-download.json`。四卡 Qwen 服务已通过真实图文请求，首次格式不合法的回答保持原样；提示词修订只依据区域和原文选择，不依据 Lance 生成质量。

## 小量联调验收

2026-10-30 完成 alpha5 的 17 张覆盖验收，冻结推理源码为 `runtime/quality_focus_20261029_r10`。报告根为 `outputs/quality_focus_acceptance_20261030_v1/`，核心回执 `report.json`；独立汇总工具为 `runtime/quality_focus_tools_20261029_v3/summarize_focus_joint.py`。全部模型、图像、原始响应和逐轮证据留服务器。

| 指标 | 实测结果 |
| --- | --- |
| 覆盖 | 3 会话、17 轮，全部通过；独立续跑探针另有 6 轮 |
| 编辑调用累计／中位／范围 | 1596.03 秒／86.42 秒／48.67–158.16 秒 |
| VLM 平均调用时间 | 28.71 秒，包含 CPU 图片编码、请求和解析；原始 HTTP 累计 458.92 秒 |
| Lance 平均调用时间 | 65.17 秒 |
| 映射平均／最大时间 | 4.51／6.92 毫秒 |
| Prefill／生成／解码平均时间 | 1.07／63.93／0.096 秒；编码计入 prefill |
| Lance 冷启动 | 126.12 秒；worker 总时长 1731.09 秒，包含加载、编辑、存盘回读和关闭 |
| 十轮长链 | 第一／十轮编辑调用 53.68／148.76 秒，生成 29.57／126.92 秒 |
| Lance 最大分配 | 23.24 GiB；每轮重置后统计，取整批最大值 |
| 四卡显存采样峰值 | a800_0 GPU0：63.91 GiB；其余三卡：每卡 38.91 GiB |
| CPU cgroup 内存采样峰值 | alpha5 区间 a800_0：57.12 GiB，a800_1：39.60 GiB；含整个容器及缓存 |
| 最长 VLM 输入 | 10 张图、6882 个 prompt token，低于 32K；未截掉历史 |
| 干预核验 | 17×30×36 个步／层位置，全部 head；公式最大误差 1.52e-6，归一化最大误差 7.15e-7 |

编辑调用计时不包含本轮 PNG 存盘和回读，这部分计入 worker 总时长。显存总量为 NVML 采样峰值，Lance 分配为 PyTorch 进程内峰值，两者不能相加。完整 alpha5 阶段未发现 OOM、通信错误、VLM 截断／非法选择、NaN/Inf 或 hook 分支越界；模型服务关闭前日志扫描也无匹配错误。首次启动的 SM80 兼容问题及早期提示词格式问题均为冻结配置前的开发问题，未计为本轮成功覆盖。

Qwen 四 rank 的模型加载约 217.1–217.4 秒，随后引擎 profile、KV 分配及 warmup 合计 199.80 秒；首个实际图文请求 HTTP 耗时 28.76 秒，日志中仍有首次形状的 Triton JIT。未将 JIT 单独拆分成纯编译耗时。从启动命令落盘至首响应落盘的上界为 657.20 秒，其中含启动协调和轮询间隔，不能当作纯权重加载时间。

alpha10 取消前的单张 LME 首轮与 alpha5 的输入、噪声种子、VLM 选择和 key 集合完全相同，30 步、36 层增强检查通过；证据 `matched-single-turn.json`。它是已有结果的固定输入强度对照，不补跑 alpha10 联调。较早的 alpha10 固定中心框 GPU 工程控制也通过，但均不代表编辑质量收益。

六个原图首轮样本的最终选择审阅为 `outputs/quality_focus_prompt_firstturn_20261029_v3/review.json`。局部对象、左／右区分和新增放置区域可读；背景框仍是粗略区域，复杂保留指令仍可能选出较长分句。提示词在联调前冻结，未根据生成好坏修改。既有基线 2174 个文件及其 14 个冻结源码文件的 SHA256 保持一致，回执 `quality_focus_setup_20261029_v1/baseline-preservation.json`。

## 全量推理准备

两组启动前分别 prepare，均为 213 会话、874 轮。准备时无全量输出，当前执行状态见下一节：

| 倍率 | 服务器输出目录 | Run ID |
| --- | --- | --- |
| 5 | `outputs/quality_focus_full_a5_20261030_v1` | `quality-focus-full-a5` |
| 10 | `outputs/quality_focus_full_a10_20261030_v1` | `quality-focus-full-a10` |

两个清单固定同一 r10 runtime、模型、选择器、提示词、CFG、30 步和种子规则，各自反馈自己的首次 PNG。全量不从联调组搬入生成历史或挑选后的答案。alpha10 的首轮缓存复用工具仅用于上述小量固定输入对照，不用于这两份全量清单。

`outputs/quality_focus_acceptance_20261030_v1/full-ready.json` 记录准备时两份清单、模型／软件身份与具体启动命令；该回执生成时两组尚无 `results/`。联调结束曾退出模型并恢复四卡burn；后续明确授权的全量任务按下述顺序重新切换资源。

按正式评测集各轮次数量，对 alpha5 联调的同轮次平均耗时加权，874 轮粗估 77377 秒，即约 21.5 小时，外加未单独建模的存盘等少量开销。第六至十轮每档仅有一个会话，内容差异与 VLM 输出长度仍会影响耗时。这不是全量实测或完成时限。alpha10 使用相同计算路径，可先参考同量级；两组串行约 43 小时是据 alpha5 外推的粗估。

全量启动前须按工作区设施手册核对两实例和 GPU UUID、停止对应四卡 burn 并确认释放，再分别用 `run_focus_vlm.sh` 启动一个新的双实例服务目录，确认本地 38372 端口可用。之后使用 `run_quality_focus.sh OUTPUT RUN_ID GPU_UUID --resume` 串行运行两组，各自执行 `validate`、`summarize`；不直接执行示例中的占位路径。现有服务日志目录不复用，实例或软件身份改变时重新 prepare，不能改写旧清单。

## 全量执行与定时检查

2026-10-30用户最初授权先alpha5、再alpha10，两组各用自己的实际历史；随后将alpha10移交另一会话在A100部署。下述旧任务记录按当时仅执行A800 alpha5的范围保留；2026-10-31用户新增A800 alpha10尾部分工，当前接续范围及批次修复规则见本文末节。两份原plan和r10源码保持身份；本聊天只执行推理与工程验收。

当前恢复守护源码 `scripts/run_focus_full.py` 部署为 `runtime/quality_focus_full_control_20261030_v2/run_focus_full.py`。任务根 `outputs/quality_focus_full_20261030_v2`，两实例各有独立tmux `quality-focus-full`；服务证据根为 `outputs/quality_focus_full_vlm_20261030_v2`。原v1任务及日志保留。运行中的旧协调器已把两个组读入内存，修改launch文件不能可靠取消后续组；因此在不重启alpha5的情况下，用 `hold_cancelled_focus_group.py` 独占未启动alpha10的 `worker.lock`，实测第二次加锁被拒绝，使旧入口在调用任何VLM或生成前即失败退出。原alpha10 plan及摘要不改，范围变更和租约证据为 `scope-change.json`、`alpha10-cancellation-lease.json`。租约在本批任务stop后退出。旧全局state可能因待处理会话或取消的alpha10入口显示failed，必须结合scope和alpha5自身验收判断，不能误报alpha5完成或误重启alpha10。

容错按故障范围处理：单个选择或已有会话校验错误记入 `session-errors/`、`pending-sessions.json`，继续独立会话；连接拒绝／路由不可达等确认发生在请求发送前的连接错误至多重试30次，每次间隔5秒。已发送后超时和断线不自动重发。Lance worker 出现可识别的 CUDA OOM、通信或进程退出错误时，守护程序释放该次进程组，等待后至多恢复3次，沿用已保存PNG与首次VLM响应。模型、提示词、数据、输入历史、权重与实际token映射的身份检查保留，避免以错误条件完成实验。

`launch.json` 保存实际启动身份，`state.json` 为全局阶段，`alpha5.log`、`alpha10.log` 为worker日志，各机 `hosts/a800_N/` 保存资源与清理状态。完成或失败后守护程序退出本次模型进程，再检查GPU释放并请求恢复每卡原burn；`monitor/watch_dog`保持原样。最终实际训练推进由跟进检查复核。

原心跳 `lance-2` 每30分钟检查alpha5进展、日志、进程、GPU和验收状态，以及A800原alpha10入口的禁用状态。2026-10-30本批可运行部分结束、缺失清单和资源回收核验完成后，该心跳已删除。840张仅通过部分验收，不作874张完整验收；后续恢复须由用户确定范围，不自动改冻结配置、重发歧义VLM请求、执行本地alpha10或影响A100。

进行中只核查已建立会话和新增的成对输出，不将尚未开始的会话判为缺失。完整 `validate` 在该组874轮完成后执行；`validate --partial` 也要求全部会话已初始化，不能直接用于最初几个会话的全局巡检。

联调离线查看器位于工作区 `多轮次图像编辑/可视化查看器/experiments/quality-focus-pilot/`，展示18轮既有小量结果、21张去重图片。中文沿用缓存，中文粗体为人工阅读标注，英文粗体严格对应VLM原文片段；bbox只标在实际输入和选中历史图。它不读取正在生成的全量目录，也不参与推理。

## 全量运行状态

2026-10-30 00:59:54（北京时间），原r10任务的alpha5在完成8/874张后因第九次VLM请求的首次JSON缺少末尾闭合符而停止，alpha10尚未启动。失败会话为 `compbench/comp-remove-4a41cbf8_00008_t1_png` 第1轮。模型返回 `finish_reason=stop`、132个completion token，原文终止于 `spans` 数组之后，尚未闭合文字项、`texts`数组和根对象；冻结解析器抛出 `JSONDecodeError`。

01:09心跳现场核查确认8张已有输出及其本组历史链通过，冻结runtime、软件和权重身份仍一致；两个守护进程及模型均退出，四张卡各自burn已恢复且训练推进，monitor/watch_dog的原PID不变。未重发失败请求，未重采样、改动首次响应或冻结源码。

用户随后明确授权只补齐缺失闭合符、保留原始响应和8张输出、从中断处继续，并降低整批中断风险。恢复源码为 `runtime/quality_focus_20261030_r11`，从服务器r10复制，推理身份清单中仅有 `focus_json.py`、`focus_selector.py`、`quality_focus.py` 三项差异；新增恢复回执工具与测试、独立守护程序另行记录。r10、两个原plan及其指纹不改。各组 `recovery.json` 绑定原plan、新旧源码、原有文件摘要和8张旧元数据；新生成元数据另带 `execution_recovery` 身份。Lance推理及注意力内核、模型、提示词、采样、倍率、CFG与种子均未改变。

恢复核验位于 `outputs/quality_focus_recovery_20261030_v1/`：34项映射、选择与续跑CPU测试通过，另3项守护恢复／阶段切换检查通过。alpha5原有52个文件、8张输出及历史链保持不变。第九次首答仅追加 `}]}`，框 `[355,555,720,725]` 和短语 `remove the white and red fish` 不变；原响应SHA256为 `e0d4fb412ad8e0acde5bdbb6dcc04dcf3cbd1fd5c2a15ab8854f2c5dd96dd141`，修复记录另存于该轮 `response-format-repair.json`，没有重发请求。

01:41启动v2双实例守护，01:52进入alpha5阶段。22:26:33本批全部独立会话尝试结束，共840/874张，202个完整会话；11个隔离会话共缺34轮。840张的历史链、VLM选择、实际token索引和干预元数据通过 `partial-validation.json`（`complete=false`）；没有874张完整验收。原8张、原52个文件和首次异常响应摘要不变，第九张使用原响应生成；r11新增832张。全程未发生worker自动重启，alpha10未在A800启动。

本批共有11个隔离会话：

- `i2ebench/i2e-StyleAlteration-0004_jpg` 已生成前两轮，第3轮首答把最新图 `I2` 的两个框 `[400,200,800,850]`、`[0,0,1000,700]` 写成两个同ID图片项，触发 `Duplicate image ID` 校验。JSON完整，文本为当前 `T3` 的 `cyberpunk style`；第3–5轮暂缺。诊断为当前任务的 `selector-duplicate-image-diagnostic.json`。
- `lme/lme-0007` 已生成前7轮，第8轮“Replace the lone acacia tree with a tall termite mound.”首答只选历史图 `I6` 的框 `[0,0,780,300]`，未包含最新图 `I7`，触发冻结的最新图选择规则；两个文本短语均来自当前 `T8`。第8轮及后续轮暂缺。诊断为 `selector-lme-0007-missing-latest-diagnostic.json`，原响应SHA256为 `da5e5428cf1e909ba722c5f0c65311f558124ff3e21ab81904e74cffa523bb24`。
- `lme/lme-0038` 已生成前5轮，第6轮“Add a second, smaller vintage camera next to it.”首答只选历史图 `I4` 的框 `[180,170,830,680]`，未包含最新图 `I5`，触发同一规则；文本为当前 `T6` 的两个原文片段。第6–10轮暂缺。诊断为 `selector-lme-0038-missing-latest-diagnostic.json`，原响应SHA256为 `10f927fc6f9e637939a86c2580256fe0e1d23316202889b19ea5ad33ca10df9f`。
- `lme/lme-0039` 已生成前4轮，第5轮整体冷蓝灰色温首答只选 `I3` 全图，未包含最新图 `I4`；文本为当前 `T5` 的 `whole image`、`cool blue-gray`。第5–10轮暂缺。诊断为 `selector-lme-0039-missing-latest-diagnostic.json`，原响应SHA256为 `bba99692ae7032f2e8e40eac739d0dd6ba0c36475a909dd377e27dabbd6d7cf6`。
- `lme/lme-0055` 已生成前9轮，第10轮删除篱笆旁陶土花盆首答只选 `I8` 的框 `[0,20,450,750]`，未包含最新图 `I9`；文本为当前 `T10` 的 `Remove the terracotta planter`。第10轮暂缺。诊断为 `selector-lme-0055-missing-latest-diagnostic.json`，原响应SHA256为 `75b042138b4b62cfb09176800a15bc9f0de1f3b6d8c15134eb30c76c233b49d0`。
- `lme/lme-0063` 已生成前5轮，第6轮将男子帽子改为宽边草帽首答只选 `I4` 的框 `[540,200,690,280]`，未包含最新图 `I5`；文本为当前 `T6` 的 `cap`、`wide-brimmed straw hat`。第6–10轮暂缺。诊断为 `selector-lme-0063-missing-latest-diagnostic.json`，原响应SHA256为 `01dd028cfe4b860d9145fd4781cb014507448bb3eb5334da0830e9c35717c4bd`。
- `mice/mice-cu-307` 第1轮替换橙色小猫为小狗的首答把 `reason` 键写入 `boxes` 数组内部，属于JSON内部结构错误，不能仅追加末尾闭合符修复。尚无生成输出，第1–3轮暂缺；原框数值 `[214,142,553,581]` 及片段均原样保留。诊断为 `selector-mice-cu-307-json-diagnostic.json`，原响应SHA256为 `1926e018a860d166c0a68119172cd8dab03a4923a8c601ce6d596cde095f8294`。
- `mice/mice-cu-321` 已生成前两轮，第3轮“Remove it”首答的 `occurrence` 字段写成未闭合字符串 `"occurrence 1`，缺少键的引号和冒号，不能仅补末尾闭合符恢复。第3轮暂缺；原框 `[250,250,545,645]` 与文本 `Remove` 未改。诊断为 `selector-mice-cu-321-json-diagnostic.json`，原响应SHA256为 `2e5ddbe1ac10a44150e8d538a18263c8f54394cc1262a13702d472f27ca5dcd6`。两次均为 `finish_reason=stop`，非长度截断；未重发。
- `mse/mse-097` 已生成第1轮，第2轮添加冒热气茶杯的首答以Markdown的 `json` 代码围栏包裹完整JSON，冻结解析器不接受该包装。仅作离线诊断时，围栏内JSON可正常解析，图像为 `I1` 框 `[650,450,1000,900]`，当前 `T2` 的片段为 `removed tart`、`steaming tea cup`；但去除围栏超出仅补末尾闭合符的当前恢复授权，未将诊断解析结果用于推理。第2–5轮暂缺；原响应SHA256为 `f18a070976521389305f0441f4637ac8683372ea5287f3da64964646b0bfe208`，诊断为 `selector-mse-097-json-fence-diagnostic.json`。

- `weave/weave-093` 已生成前4轮，第5轮首次响应 `finish_reason=length`，4096个completion token中3991个为reasoning token，实际JSON在 `texts` 项开头截断，缺少文字选择内容，无法只补闭合符恢复。仅第5轮暂缺；原响应SHA256为 `5cea064c27a78ef5924251ddb0d2e6a78eec64d97d794f475714ae7831ba5861`，诊断为 `selector-weave-093-diagnostic.json`。
- `weave/weave-099` 已生成第1轮，第2轮首答将最新图 `I1` 的包子框 `[560,295,925,590]` 与桌面放盘位置 `[300,800,800,1000]` 写为两个同ID图片项，触发重复ID校验。第2–3轮暂缺；原响应SHA256为 `becd24b3c3dcc75cdf0e5862af1ec606bd7e54e1c92962ae8123f532403b8022`，诊断为 `selector-weave-099-diagnostic.json`。

上述情形均超出仅追加闭合符的恢复规则，未合并条目、添加或改换图片ID、改写选择或重发。独立会话已全部尝试，控制器因保留pending清单而按设计退出；全局 `state=failed` 表示覆盖不完整，不是整批GPU推理崩溃。待处理会话解决前，alpha5不能作874轮完整验收。

本聊天输出保留在原alpha5结果目录，全部使用本组PNG历史；未启动的A800 alpha10计划只保留证据。`monitor-last.json` 与 `alpha5-terminal-report.json` 保存本批终态、缺失清单、两次四卡训练快照及退出核验；`lance-2`心跳已删除。A100 alpha10由会话“评估 A100 上运行 α=10”（`01a18b56-4cb6-7f20-aaa6-cae66e11cb26`）负责，其部署、两轮开场试跑和连续全量入口见 [A100 推理](quality-focus-a100.md)。


## 部分覆盖终态与资源回收

2026-10-30 22:33完成核验，840张PNG与840份逐轮元数据成对落盘，无孤立文件。分来源覆盖如下；工程验收不代表编辑质量改善。

| 来源 | 已生成／计划轮数 | 完整／计划会话数 |
| --- | ---: | ---: |
| CompBench | 22／22 | 11／11 |
| I2EBench | 150／153 | 71／72 |
| LME | 420／440 | 39／44 |
| MagicBrush | 62／62 | 26／26 |
| MICE | 68／72 | 22／24 |
| MSE | 31／35 | 6／7 |
| Omni | 73／73 | 25／25 |
| WEAVE | 14／17 | 2／4 |
| 合计 | 840／874 | 202／213 |

11个隔离会话的原因分布为：重复图片ID 2个、未包含最新图5个、JSON内部结构错误2个、Markdown代码围栏1个、长度截断1个。缺失共34轮，逐会话轮号见上述诊断及终态回执；没有静默转成无干预或把断裂历史传入后续轮次。

两实例的Qwen／Lance及守护进程均已退出，38372推理端口关闭。22:26:33服务的 `EngineDeadError` 出现在显式SIGTERM和资源清理之后；请求已返回HTTP 200，不能把该退出日志解释为导致WEAVE失败的运行期通信故障。两机 `cleanup.json` 记录burn恢复请求，四卡随后实际训练：a800_0 GPU0／1训练步数分别由280／278增至299／297，a800_1 GPU0／1由277／279增至296／298；每卡约72260 MiB。monitor与watch_dog的原PID保持不变。

A800原alpha10结果目录没有生成结果，取消租约在本批stop后正常退出；原scope-change与external-execution回执保留，不恢复本地alpha10入口。未操作A100、启动评分或下载全量结果。当前自动任务已结束，剩余34轮等待用户确定是否扩大格式恢复或选择规则的处理范围。


## 授权补全与人工视觉修复

2026-10-31用户授权补齐剩余34轮，并明确漏选最新图必须人工查看实际图片后补上待编辑区域。补全runtime为 `runtime/quality_focus_20261031_r12`，从r11复制；仅选择结果读取、恢复来源校验增加补全接口，Lance注意力内核、模型、提示词、采样、倍率与种子均未改。旧r10／r11、原plan、原 `recovery.json`、840张及全部首次响应保持原文件身份。`completion-recovery.json` 绑定旧文件摘要、11份新增 `authorized-repair.json`、r12源码及r11父回执，`completion-preflight.json` 对旧840张验证通过。

五个漏选最新图的会话保留原历史图选择和原文字片段，额外补入人工视觉审阅的最新图区域：0007的I7树干／树冠 `[0,0,780,540]`；0038的I5主相机参照 `[170,180,830,695]` 及左下桌面放置区域 `[25,560,600,870]`；0039的I4全图；0055的I9左侧相关植株／根部 `[0,0,460,735]`（花盆本体不清晰，记录定位限制）；0063的I5帽子 `[535,195,680,295]`。审阅只使用实际最新PNG和当前指令，不引入GT或翻译；框图留新任务 `visual-review/`。

其余格式修复包括保留框并集合并同ID条目、将reason移出boxes数组、补occurrence键标点、剥离Markdown代码围栏。WEAVE093已完整输出的两图框保留，其被截断的texts从保存的首次reasoning末尾明确给出的最终JSON方案恢复为当前T5的 `little bear`、`Image #2`、`Image #5`；该项单独标作截断内容恢复，不能称为纯标点修复或新的VLM回答。没有重发原请求。

11份修复均经严格原文／图片ID／数量规则解析通过，另11项输入历史篡改拒绝检查通过，回执 `repair-validation.json`。新守护任务 `outputs/quality_focus_completion_20261031_v1`、服务 `outputs/quality_focus_completion_vlm_20261031_v1`，双实例tmux `quality-focus-completion`；清单只有alpha5，不含A800 alpha10。后续轮次使用本组新保存回读的PNG，首次响应仍只调用一次。补全结果属于VLM选择加人工修复策略，人工补充通过逐轮 `selection_repair` 显式标识，不当作纯自动选择。

用户随后将补全心跳 `lance-5` 调整为每5分钟检查一次；正常推进静默，异常、停滞或完成时通知。

补全运行中 `pending-sessions.json` 可能保留上一批11条记录，直到本轮结束才覆盖；新增故障以本轮 `status.pending_sessions` 和错误时间核对，不重复告警旧清单。

补全首次实跑已新增StyleAlteration-0004第3轮，841/874张核验通过，新增待处理0。该轮复用原响应，合并两框后对应T3为3个文本key、I2为411个ViT与1785个VAE key，alpha5干预检查通过，原840张及首次响应摘要不变。后续继续本组历史生成。


补全中新增LME0007第9轮ID错误：首次响应将最新图写作尚不存在的I9。实际最新I8已用视觉核对，成年大象象鼻位于右侧向下弯曲，修复目标为I8、框 `[690,340,855,800]`，当前T9的两个原文片段保留；原答SHA256 `39ae9f0a01c70183a32c1b3ec49f57eceba7f16e888d8be4269c9cd955774cb2` 不改。新增 `authorized-repair.json` 与任务 `repair-addition-lme-0007-t9.json`，框图为 `visual-review/lme/lme-0007/I8-trunk-review.png`。该项属于人工视觉纠正不存在的最新图ID，单独标识，未伪称纯格式修复。

为避免当前批次结束后重复加载Qwen，新增独立守护 `scripts/retry_focus_completion.py`，部署于补全控制器目录、tmux `quality-focus-repair-retry`。它仅暂挂等待worker的协调器PID213853（SIGSTOP），不暂停Qwen和原worker；当前独立会话继续。原worker结束后，守护只对已有明确修复侧记的pending沿原命令续跑，最多4次，不重采样。新故障需明确修复时等待最多15分钟，结束后通过finally恢复协调器SIGCONT，由原协调器执行完整验收与资源回收。`retry-state.json` 为当前状态，协调器暂停是预期状态，不能当作GPU停滞；服务及模型参数未变。

同次补全巡检还发现LME0038第8轮只选I6，实际最新为I7。已用视觉核对新生成I7，中央为较大相机、左侧较小；保留原I6和两条原文片段，补I7中央镜头 `[300,365,625,685]`。原响应SHA256 `3b14e1dd57ee049237cf5c6036877a29abc65feee85678b62578705f96ca5801` 不变，新增侧记与 `repair-addition-lme-0038-t8.json`、`visual-review/lme/lme-0038/I7-lens-review.png`。两个新增故障均已明确修复，等待驻留模型续跑守护接续，其他会话继续。

补全终态为2026-10-31 02:15（北京时间）：213会话、874张PNG与874份逐轮元数据齐全，874份首次响应保留，`validation.json` 的 `complete=true`、`turns=874`，pending清空。原840张及其旧文件摘要、原plan、r10／r11／r12身份保持；r12共补34张，其中首批29张，驻留Qwen的集中续推补5张。共13份显式修复侧记：7份实际视觉定位／补最新图，5份保留原内容的格式修复，1份从首次reasoning明确最终方案恢复截断文字；r11早先的末尾闭合符恢复另留原回执。人工来源与实际token映射通过逐轮核验，不能将这组结果写成完全自动VLM选择，也不能把工程验收当作编辑质量改善。终态报告为 `outputs/quality_focus_completion_20261031_v1/alpha5-completion-report.json`。

02:15:19两实例原模型清理回执完成，旧协调器／worker／Qwen已退出；随后资源按新增授权交给alpha10。中间交接的burn恢复请求及再次停止回执都保留，最终四卡burn实际训练核验留待本聊天alpha10分工完成后执行。monitor/watch_dog仍为两机原PID8463／8504、1227／1262。

## A800尾部分工与批次修复

2026-10-31用户新增授权：A800先补完并完整验收alpha5的874轮，再直接运行alpha10的尾部分工，不作额外GPU试跑。A100由另一聊天管理，执行至全局第179项 `mse/mse-008`；A800从第180项 `mse/mse-020` 至第213项 `weave/weave-099`，共34个完整会话、115轮。本聊天只管理两个A800实例，不连接或管理A100。原来“仅alpha5”的任务范围和alpha10取消回执作为历史证据保留，不恢复旧874轮alpha10入口。

alpha10使用独立输出 `outputs/quality_focus_a10_a800_tail_20261031_v1` 和任务 `outputs/quality_focus_a10_a800_tail_control_20261031_v1`，复用已部署r12及原A800软件、模型和注意力实现。新plan绑定34个会话的精确清单、原完整alpha10 plan指纹与摘要、r12的63份源码摘要和本机物理GPU；模型、提示词、采样、完整历史协议、倍率10、生成参数、查询分块、种子方式与原alpha10计划逐项核对相同。仍采用本聊天的严格最新图／原文选择规则；漏选最新图进入集中人工视觉修复，不按A100适配入口的兼容解析规则忽略该项。两机显存与缓存配置沿用A800已有部署，不复制A100硬件配置。

接续源码 `scripts/run_focus_a800_tail.py` 部署在 `runtime/quality_focus_a10_a800_tail_control_20261031_v1/`，与本次独立的 `run_focus_full.py` 生命周期副本一起按摘要冻结。两实例各有tmux `quality-focus-a10-handoff`，分别运行本机watcher；共享盘只传交接回执，不依赖服务器之间的SSH，也不共享PID或本机服务状态。两个watcher等待alpha5的874轮完整验收及两机清理回执，再分别停止本机原burn，核对物理GPU与进程释放，双节点屏障通过后启动tmux `quality-focus-a10-tail`。服务目录 `outputs/quality_focus_a10_a800_tail_vlm_20261031_v1`；GPU权重加载后直接运行115轮，验收分母为115而非874。2026-10-31 02:15:26已自动完成双机接续，node PID226607／195338，协调器226613；02:19快照为双机Qwen权重正常加载，尚无生成输出，模型／GPU／精确分工身份检查通过，无节点错误。两个handoff watcher正常退出，不重复启动。

用户再次确认：alpha5补推与alpha10均先跑完当前批次的其他独立会话，再集中修复收集到的错误并续推。首次原答、request、已生成PNG和历史链保持；格式修复保留原选择，漏选最新图必须实际视觉核对真实最新PNG后补框，修复来源通过 `authorized-repair.json` 和逐轮 `selection_repair` 保存。不得重发只有request无response的歧义请求，也不得静默无干预。alpha10每批worker结束后检查pending；有待处理项时保留Qwen服务，状态为 `awaiting_batch_repairs`，全部待推轮次的修复均通过原答／输入身份校验后才启动下一批。相同修复摘要不会反复释放相同失败批次。

`lance-5` 心跳在alpha5补全期间每5分钟检查，alpha10启动后改为每30分钟。34会话115轮完整验收、两机模型服务退出及四卡burn实际训练推进均已核验，心跳于2026-10-31终态核查后删除，不再自动跟进A800本批任务；未评分、未下载全量结果，A100仍由另一聊天管理。

2026-10-31 04:53首批独立会话结束，108/115张通过逐轮核验，剩余7轮来自MSE097第3–5轮、Omni112第4–7轮。05:18进入集中修复前，`batch-1-preservation.json` 绑定108张、110份首次响应和612个原文件（identity `0b50c29d5b6a60591100c46961fe73b8b97d585906e74ac88a0cbe917478ba6a`）。两机Qwen继续驻留，未重新请求失败首答。

Omni112第4轮保留首答I2框及 `metal armchair`、`industrial`、`visible bolts` 三个原文短语。实际查看本组最新I3，金属椅框架、扶手和椅腿对应 `[180,130,835,915]`，新增最新图框；实际靠垫为黄色，未假设此前蓝色靠垫编辑成功。MSE097第3轮首答4096 token全部用于reasoning、最终JSON为空；保存的reasoning中明确提出当前T3的 `tart crust`／`powdered sugar`、最新I2全图及历史I1完整蛋挞参考。人工查看真实PNG确认I2只有两杯茶、无蛋挞，I1左上为完整蛋挞；据该首答方案恢复结构，人工定位I1 `[15,85,610,500]`，I2保留全图粗略上下文。该项标为 `human_review_restore_empty_final_from_saved_reasoning_proposal`，包含人工定位，不能称为纯格式修复或纯自动VLM选择。

两份新增 `authorized-repair.json` 经原答摘要、请求指纹、实际输入像素摘要及严格ID／原文规则核验；`batch-1-repair-validation.json` 确认612个原文件未改。规格为 `repair-specifications-batch1.json`，实际视觉输入绑定 `repair-visual-inputs.json`，框图位于本任务 `visual-review/`；本地临时审阅图片已删除。修复工具 `scripts/repair_focus_tail.py` 单独部署于本任务控制目录，未改r12或冻结协调器。05:21协调器自动进入batch2补7轮，沿用同一Qwen服务、原配置与本组实际历史。运行中旧pending清单曾暂留两项，以本批 `status.pending_sessions` 与错误时间判断；终态已清空。

### 尾部分工终态与资源恢复

2026-10-31 05:36:37（北京时间），A800 alpha10分工的34会话、115轮全部完成，115张PNG、115份逐轮元数据和115份首次响应齐全，无待处理会话。`validation.json` 为 `status=passed`、`complete=true`、`turns=115`，指纹 `f74b8c6b7803248126213683d5478763514c6ef42c153dfd8b9303857edc3446`；本分母仅覆盖全局180–213项，不能据此宣称A100所管的其余alpha10会话完成。首批108张、110首答和612个原文件摘要保持；两个修复轮次的后续历史均来自本组实际保存回读PNG。原A800 alpha10完整plan及取消证据仍保留，旧874轮入口未运行；r10／r11／r12源码身份复核通过。

115轮实际干预均为alpha10、正条件分支，30步×36层共1080处／轮均通过；非目标输出保持精确不变，倍率公式最大误差 `1.252e-6`、softmax归一化最大误差 `8.345e-7`。MSE097修复轮T3对应4个文本key，最新I2为576个ViT＋2304个VAE，历史I1为150个ViT＋560个VAE；Omni112修复轮T4为6个文本key，新增最新I3为304个ViT＋1178个VAE，原I2为304个ViT＋1292个VAE。实际映射及修复来源保存在 `terminal/intervention-evidence.json`。这些为工程验收证据，不构成编辑收益结论。

05:36:45／50两机服务清理并恢复各卡一个burn；最终核查确认本次Qwen、Lance、协调器和节点守护均退出，38371／38372端口关闭，VLM临时目录清理。约44秒的两次本机tmux训练快照如下，burn与训练PID保持，每卡约72842 MiB；未改monitor/watch_dog的原PID8463／8504、1227／1262。

| 实例 | GPU0训练步数 | GPU1训练步数 |
| --- | ---: | ---: |
| a800_0 | 685 → 727 | 682 → 724 |
| a800_1 | 681 → 723 | 685 → 727 |

终态回执为 `outputs/quality_focus_a10_a800_tail_control_20261031_v1/alpha10-terminal-report.json`，资源两次快照在其 `terminal/a800_N/`。本聊天负责的alpha5全874轮与alpha10尾部115轮均已验收及回收A800资源，`lance-5`已删除；未操作A100、未评分、未下载全量结果。

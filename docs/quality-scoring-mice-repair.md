# MICE 检测传输故障的原生评分修复

## 故障范围与证据边界

2026-10-31 12:25 的检查发现，CPU GroundingDINO 排队超过原生 HTTP 等待时间，原函数捕获传输异常后返回空检测，导致部分任务产生表面完成的数值结果。A100 审计列18项，A800列1项。这属于基础设施故障，不能当作真实无对象检测或编辑质量结论。

原评分、首答和完成回执保留。原task新增 `infrastructure-invalid.json`；没有有效修复回执时排除原数值。修复只恢复原生检测和评分流程，原提示词、图像、模型、阈值及聚合保持身份，已有同body裁判原答不追加采样。

## 检测回放索引

`scripts/quality_scoring_mice_repair.py index/prepare` 扫描 `detector/*/grounding-requests/*/{request,response}.json`，只收录 `success=true` 且 `detections` 为字典的实际响应。

键为 `SHA256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())`，值为实际成功响应的绝对路径。纯字典保存在 `repairs/mice_transport_r5/detector-replay-index.json`；请求／响应SHA、全部候选和冲突检查另存 `detector-replay-index-identity.json`。重复body采用最早保存的实际成功响应。A100首轮328份成功响应对应215个唯一body，无不同响应冲突。

原生worker从 `config.detector_replay_index` 回放检测；未命中只延长原检测HTTP等待到300秒。r6的传输错误标记阻止原函数吞异常后的空检测继续数值化。Ledger代理退出时等待在途响应落盘，避免请求handler随进程退出丢失首答。

## 独立修复目录与首答复用

每项修复位于 `repairs/mice_transport_r5/tasks/<task>`，沿用该目录版本名。manifest和身份文件原样复制，图片仍指向原文件。原 `requests/vlm/<编号>` 目录以symlink仅读引用；新增必要原生调用写入修复目录的新编号。

修复前检查同task原／修复actor，存在则等待退出。源分数、manifest、身份文件及所有原模型响应的SHA绑定于 `original-identity.json`，完成后再核对。Ledger的 `replay-events.jsonl` 记录实际消费的原答路径和SHA；修复回执分别报告可用链接、实际复用原答和新原生调用数。

仅在worker完成且身份核对通过后，原task新增 `repair-valid.json`，其中 `scores_relative` 固定为 `repairs/mice_transport_r5/results/mice/scores.json`，`scores_sha256` 绑定新分数。原task的 `repairs/mice_transport_r5` 指向本机repairtask，原分数与首答不覆盖。

跨机器汇总时应解引用复制真实scores到同相对路径并核对SHA；不能原样迁移指向另一机器绝对路径的symlink。

## 执行入口与待处理事项

A100原运行目录为 `/home/chs/umm_image_edit/outputs/quality_scoring_20261031_v1`，修复最多并行2会话。已在途r5 worker保留，后续采用冻结r6；只替换CPU等待helper，不向推理worker或模型发送信号。

```bash
python quality_scoring_mice_repair.py prepare --config ORIGINAL_CONFIG
python quality_scoring_mice_repair.py run --config ORIGINAL_CONFIG \
  --entry FROZEN_R6_RUNTIME/scripts/quality_scoring.py --concurrency 2
python quality_scoring_mice_repair.py status --config ORIGINAL_CONFIG
```

`alpha5/mice/mice-cu-316` 原请求00003、`alpha5/mice/mice-cu-321` 原请求00004仅有请求及开始回执，无响应、明确未发送或传输终态证据，也未找到可恢复的响应临时文件。两项保持 `pending_ambiguous_original_request`，不重发。其余16项按原证据修复，终态及新调用数以 `repair-progress.json`、`repair-summary.json` 和逐项 `repair-receipt.json` 为准。

不重载模型。原始标记、索引与修复证据留服务器；本地只维护源码和本说明。

## 授权前的A100恢复终态

2026-10-31，A100的16项可恢复任务均已完成，2项原请求歧义继续挂起。实际消费70份原VLM首答；补齐13个此前缺失分支的必要首次调用：`mice-cu-307` 1次、`mice-cu-337` 4次、`mice-cu-341` 3次、`mice-cu-346` 5次。没有对已有同body原答重新采样。

16项原始scores、manifest及原VLM响应SHA均保持不变。r6消费者 `get_repair_score` 的独立只读验收接受全部16项，正确拒绝2项待处理任务；验收未发模型请求。证据为修复根目录 `consumer-acceptance.json`，逐项依据为原task的 `repair-valid.json` 和repairtask的 `repair-receipt.json`。

修复队列已自然结束。A800的1项由主聊天独立处理；不能仅凭本端完成状态宣称全部19项均已恢复。本次索引最小测试使用系统 `mktemp -d` 目录，验证后已清理。

## 缺失原请求的授权补评

2026-10-31用户进一步明确授权“那你直接对这些问题做一下修复就好了”。A100剩余 `alpha5/mice/mice-cu-316` 与 `alpha5/mice/mice-cu-321` 因而进入独立 `mice_authorized_r7` 补评版本；前述2项挂起状态保留为授权前的历史证据。

入口为 `scripts/quality_scoring_mice_authorized_repair.py`，支持任一主机的原运行配置、冻结r6以上worker入口和明确task清单；A800同类单项可使用同一脚本。它依赖同目录的 `quality_scoring_mice_repair.py`。模型沿用已健康的常驻服务，不重载模型或重建监控。

已有有效原答继续以symlink进入新ledger并按body身份复用。只有已获授权、没有响应的旧请求目录从新ledger的匹配范围排除，原请求、开始回执和全部旧文件仍留原处。新发送与旧未知请求identity相同的调用单独记为 `authorized_resends`；其他此前尚未执行到的原生分支记为 `new_necessary_first_calls`。这些补评不能伪称没有发生重发。

manifest、原分数、原有效响应及所有旧请求文件均进行SHA前后核对。补评仍使用既有检测回放索引、300秒检测等待、传输错误守卫及非daemon响应落盘机制；worker以独立process session启动。发布新 `repair-valid.json` 时记录授权、授权重发数、新首问数和实际原答复用。原有效成功项不纳入本次task清单。

```bash
python quality_scoring_mice_authorized_repair.py \
  --config ORIGINAL_ACTIVE_CONFIG \
  --entry FROZEN_R6_RUNTIME/scripts/quality_scoring.py \
  --tasks alpha5/mice/mice-cu-316 alpha5/mice/mice-cu-321 \
  --concurrency 2
```

结果导出准备文件为 `repairs/mice_authorized_r7/validated-text-results.json`，包含逐项原生分数、来源回执和汇总计数；执行与验收终态为同目录 `authorized-repair-summary.json`。所有逐次发送及回答留服务器，本地不保存生成图片。

## 授权补评终态

三项已获授权的补评全部完成，原有请求、有效原答和原分数的SHA保持不变。已有匹配有效原答复用，未重新采样；状态不明且缺响应的旧请求按授权重发，其他原来未执行到的原生分支补发首次调用。

| 执行端与任务 | 有效原答复用 | 授权重发 | 必要首次调用 |
| --- | ---: | ---: | ---: |
| A100：α=5／cu316、cu321 | 5 | 2 | 3 |
| A800：α=10／cu321 | 3 | 1 | 1 |
| 合计 | 8 | 3 | 4 |

A100的cu321最后请求00005正常结束，`finish_reason=stop`、输出887 tokens，含明确的 `<answer_final>no</answer_final>`。本次新增GA回答均有原生答案标签，其0分不是缺标签触发的默认值；cu316请求00004属于IF，正常返回2 tokens的直接回答，不适用GA的XML标签规则。只读解析核对为r7目录 `native-output-parse-audit.json`，未发送模型请求。

全局有效性与结果验收由主聊天完成；A100的授权补评结果和原证据身份另作本机复核。本轮不重建监控。资源退出等待全局639项验收通过后按主聊天指令执行，终态记录在A100评分根目录 `resource-release/final.json`。

A100独立 `effective-acceptance.json` 已通过：2项有效修复、6条原生逐轮记录，原分数／原答／全部旧请求文件SHA均保持。主聊天确认全局639项验收通过后，本端已释放模型与CPU检测服务；8张GPU均0 MiB、无CUDA进程，38481及38384端口关闭。模型与检测的两个临时目录均由原控制器正常清理，私人代理PID保持，不启动burn，也未重建监控。

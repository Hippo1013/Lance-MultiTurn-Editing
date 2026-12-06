# EdiVal 逐轮输入评测

## 实验设置

独立协议 `lance-edival-multipass-v1`：第 t 轮仅输入本组实际上一轮图片和当前原始指令；每轮重建上下文，不复用跨轮 KV。保留 Lance 原生 image-edit 系统提示。原图与目标为512×512，30步、shift 3.5、text/image CFG 4/1、区间(0.4,1]、global/min=0、base seed 42。生成噪声使用真实 t，图像编码使用源图序号 t−1；batch、GPU和调度不参与种子。

## 实现与验收

`scripts/edival_multipass.py` 提供 prepare/baseline/benchmark/select/confirm/formal/validate；独立管线 `src/lance_mice/edival_multipass_pipeline.py` 复用请求隔离的 packed 去噪及真实 Q/K 审计。v2 observer按正向分支及真实key长度切片，去除padding，逐请求记录30×36×16统计。局部图片索引0映射到实际 I(t−1)，局部指令1映射到实际 T(t)。任何身份错误、非有限值、概率或观测完整性失败均不提交正式产物。

固定16个工程会话包括0、1、14、27和最小12个其他数字ID。单请求三轮产生48个冻结输入，B4/8/12/16/24各预热并对同样48请求计时两次；计时含attention、校验及首次写盘，像素比较分析耗时排除。以96请求合计耗时选最快档，记录像素差但不设置严格像素误差淘汰阈值。候选同形状attention开关必须逐像素一致。两机分别测试，另一GPU确认后进入正式阶段。

正式按数字ID四分片，每卡143会话，跨会话批处理，同会话三轮顺序提交。已有首次PNG和事务不覆盖；断点仅复用哈希验证通过的已提交轮次，完整事务可恢复提交，未完成事务须明确审计。

## 评分与证据

`scripts/edival_multipass_scoring.py` 验证单图输入链后适配固定官方 `96d34b0` 评分worker，不修改官方判分。报告当轮IF、累计IF、九类任务率、CC对象/背景及有效分母、RAHF、HPS与论文O。历史完整输入两组作为描述对照，batch数值差异单独披露。

本批当前共享输出根为 `/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/edival_multipass_20261025_v3/`；有效推理runtime为同项目 `runtime/edival_multipass_20261025_r3/`。`plan.json` 固定数据与源码，`engineering/` 保存首次基准及选择，`formal/shard{0,1,2,3}/` 保存逻辑分片，分片与主机绑定以原plan为准，`scoring/` 保存评分原件。图片、attention、裁判证据及清单留服务器。

2026-10-25：新增10项协议、输入链、恢复与暂停测试通过；两机各6项官方评分路由检查全部通过。工程r1/r2因系统提示的弯引号与旧实验直引号不一致而未采纳，首次证据保留；r3的16会话首轮全部复现旧基线，两机48个基准输出逐像素一致。两机B4/8/12/16/24各96请求的完整比较、每机GPU1的B16 48请求确认及独立回读均通过；按合计耗时两机均选B16，B8/B12/B16吞吐接近。用户要求正式全量开始前暂停，当前两机均为paused_before_formal，四卡burn终态已核查；正式推理与评分未启动。

## 阶段暂停约定

用户于2026-10-25补充要求：完成两机五档多请求工程比较及第二GPU确认后，在正式全量开始前暂停。`pause_before_formal.json`为持久停止门槛；工程专用控制器在该门槛返回并恢复空闲卡burn，不启动正式推理或评分。原自动全流程控制器退出时tmux连带中断B4第二次计时；两机各72个已完成计时请求的原始输出与耗时保留，未写出PNG的repeat1/006事务另存为中断证据。工程专用控制器重新预热并接续剩余24请求，不重跑已完成首次基准；B4吞吐按成功批次调用耗时合计，中断、重载和恢复预热单列。

# 单模型请求批处理

## 方案依据

本方案实现一份模型权重承载多个请求的真实张量批处理。此前 `single_gpu_2way_20261019` 与 `single_gpu_4way_20261019` 是多模型副本并发，其吞吐结果不能用于判断单模型 batch。

2026-10-19 查阅以下官方源码与社区讨论，并与生产环境安装的 vLLM-Omni `b742f86136d28423903a1213adde2a62a11067a2` 对照：

- [vLLM-Omni 执行模式](https://github.com/vllm-project/vllm-omni/blob/main/docs/user_guide/diffusion/execution_modes.md)：batch 需要管线声明支持；参数大于一并不自动提供正确批处理。
- [BAGEL 管线](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/bagel/pipeline_bagel.py)：请求独立准备，再打包去噪输入；限定兼容 query 长度与 CFG 设置。
- [BAGEL 模型](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/models/bagel/bagel_transformer.py)：按真实 cache 长度分支，原生左补齐并传 bool mask，CFG 分请求归一化。
- [ByteDance BAGEL 源码](https://github.com/ByteDance-Seed/Bagel/blob/main/modeling/bagel/bagel.py)：分别管理 KV 长度、query 索引、cache 索引和位置编码。
- [社区 packed-attention 讨论](https://github.com/vllm-project/vllm-omni/issues/1483)：变长请求打包的收益来自跨请求计算，不能将 CFG 分支或多个副本混作请求 batch。
- [社区 batch 兼容约束讨论](https://github.com/vllm-project/vllm-omni/issues/3846)：CFG 兼容与调度需分别验证，讨论提案不等于当前环境已实现。

## 请求隔离与位置映射

实验保留原始单请求 prefill、图像采样 seed、历史 trace 和正负 CFG 分支。prefill 逐请求执行，只有去噪阶段共享一次模型 forward。只接纳相同 512×512 桶、30步和相同 CFG 设置；不同历史长度合法。每份缓存先按原始请求长度合并，CFG 顺序固定为所有 positive 后接所有 negative。

packed query 索引加累计 query 长度；三轴 mRoPE 按 token 轴拼接，各请求的数值不加 cache padding 或其他请求长度。KV 已经完成 RoPE，补齐仅改变 attention 输入的物理存储。原生 `left_pad_stack` mask 为 `[branch, key]`，True 表示真实 key；逐层验证它恰好是补齐 False、真实后缀 True。真实 Q、K 与原生 RoPE 输出及缓存逐项精确核对，覆盖正负分支和全部36层30步。

干预对象以原始逻辑 cache 坐标定义，物理 key 为逻辑 key 加该分支左补齐长度。FP32 干预计算按 batch×head 打包，补齐 logits 在原概率和干预后概率两次 softmax 前均设为负无穷，禁止将补齐计入对象。marker 和 negative 输出逐次精确不变。CFG 使用原生 `_combine_cfg_per_request`，每请求独立1024个VAE token的 global norm，避免 batch 中其他请求改变引导强度。

## 工程基准与采纳门槛

基准使用两份不同长度历史的四个既有 pilot 配置，batch2 两组均混合历史，顺序固定；单个进程只加载一次权重，先测单请求，再测batch2。单请求必须复现既有RGB。每个模式包含同样输入、seed、30步、全层全头干预和全部检查；计时包括请求传输、逐请求prefill、批处理denoise、decode及首次PNG/回执写盘，模型加载单列。真实forward记录必须显示每步两个positive及对应CFG分支，不能用两个串行forward冒充batch。

所有图像先保存，再进行最终审计。独立重开PNG并验证hash，核对每请求1080个位置、17280个头位置、数值误差≤5e-6及全部cache身份；比较RGB、像素误差、吞吐和显存。batch2吞吐提高后才测试batch4。正式队列在基准期间只读；只有工程与原始输出一致性均符合门槛，才考虑生产切换。无收益或不满足一致性门槛恢复原始单请求。原始源码、首次图像与正式队列均不覆盖。

## 用户接受范围与生产约束

初次真实batch1/2/4基准的工程与独立读盘检查通过，batch2/4存在逐像素差异。用户已明确接受该次测量的RGB数值误差，接受决定通过 `scheduler/batch_pixel_error_user_acceptance_20261019.json` 绑定首次基准验收；原始验收中的 `all_rgb_exact=false` 保留。该决定仅放宽像素等价门槛，不放宽固定seed、输入历史、请求对齐、cache身份、mask隔离、CFG独立归一化及干预公式误差检查。数值差异的具体来源不在未诊断时断言为某个kernel。

进一步测试使用12个不同的pilot条件：batch4处理全部12项，batch8只处理匹配的前8项完整批次，batch12处理同样12项完整批次。batch8的吞吐与batch4前两个批次相比，batch12与batch4全部三个批次相比。不同样本数量和尾批不混算。原始输入、seed和全部检查保持一致。

生产版本还验证原生attention的跨请求隔离：仅在临时副本中将一个请求的真实K/V置为极端值，其他请求所有分支的原生attention输出必须精确不变；实际推理张量始终不改。每批首步执行padding污染与跨请求污染检查，所有步骤/层继续执行真实Q/K与干预范围检查。

正式调度通过单个SQLite事务原子领取最多12项，仍一项一回执、一项一提交。每卡只有一个模型worker，禁止同时启用多模型worker。尾批由12/8/4/2/1组合拆分，不加入dummy、重复或补造请求。每批先保存PNG和原始批次回执，正式目录通过硬链接保存同一PNG，正式回执绑定原始批次文件的SHA、请求索引、输入/seed清单、形状与用户接受决定。1号机先同步原始批次回执，再逐项同步PNG/正式回执并commit；任何中途错误保留已落盘文件，禁止自动重采样。

生产选择、基准及最终状态以[全批运行与回执](global-intervention.md)为准。基准完成、生产首批通过和4004项最终验收是不同阶段，不互相替代。

## 单卡batch32对照协议

用户进一步授权保留三张卡生产，仅0号GPU0测试真实batch32。协调器通过 `scheduler/paused_owners/a800_0_gpu0_slot0.json` 阻止该owner后续领取，当前批次仍完成、验证和提交；其他owner继续运行。该控制不使用全局暂停，不中断模型推理，不重新派发running项。旧监督器确认选中worker及其进程组退出后恢复该卡burn，正式测试前按原规程停止这一个burn。

工程r8仅扩展packed管线的32请求允许列表，沿用全部数值、缓存、位置、CFG及隔离检查；正式队列仍只允许最多12项，生产worker保持冻结r7。用户随后明确要求复用过去的32个结果，不重跑B12。原先B12对照在模型加载期间停止，未发生推理也没有PNG；工程r9改为只推理一个完整B32。

固定32个请求取自同一张卡过去三个完整B12生产批次的前32项，覆盖8个会话和全部七条件，历史缓存长度不同；读取既有PNG、回执、batch receipt及耗时。历史B12计时按原始整批耗时均摊至各请求，32项参考包含第三批8/12的等效耗时，明确区别于新测的32项独立计时。主要比较传输、prefill、denoise、decode和首次写盘口径；另外列出不含外层传输的原始管线耗时。历史参考并非同期重跑的配对基准，不据此声称精确可泛化的百分比收益。

32项仍逐请求验收输入与seed、36层30步真实cache及Q/K、原生补齐mask、三轴RoPE、独立CFG归一化、negative／marker精确保护、1080层步及17280头位置和公式误差。原生padding与跨请求K/V污染探针保留。OOM或任何对齐检查失败均停止候选，不减少检查、不用多个模型或拆成较小批冒充32。基准输出位于 `benchmarks/single_model_batch32_historical_20261019`，不写正式任务与原件；完成后仅恢复选中卡的r7 batch12生产，通过控制版监督器 `--gpus 0 --worker-runtime <r7>` 避免重复启动同机GPU1。

该次B32已完成实现内的32项工程检查，但仅对历史B12参考提高约2%，峰值显存明显增加，且存在MAE17.50的像素离群值。生产决定为不采纳，选中卡已恢复冻结r7 B12；工程passed不代表像素差异来源已查明或满足生产采纳门槛。候选工程回执与全批回执独立，证据位置见[全批运行协议](global-intervention.md)。


## 全批生产验收

2026-10-19本批4004项生成与分机／全量工程验收、原件保留及同步核验全部通过，四卡模型退出、burn实际加载，本批服务与凭据清理完成。后期冻结r7真实批处理共296批（295个B12及1个B2尾批）、3542项，另448项为早期单请求生产，14项pilot复用。批处理段各卡177.97—179.36张／小时，口径为原始批次调用墙钟，不包含模型加载、队列读盘核验及受控暂停。完整覆盖／耗时／存储及4004项最终回执见[全批运行与回执](global-intervention.md)，后续MAE／IF／CC已于2026-10-20完成，见[效果验收](intervention-effects.md#本批最终验收)。

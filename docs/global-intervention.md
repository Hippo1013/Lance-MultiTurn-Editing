# EdiVal第三轮整体干预运行协议

批次 `edival_global_t3_a2_v1`，完整研究方案见本地 `整体干预/实验方案.md`。七对象、alpha=2、第三轮、572会话4004项；14份已验收pilot通过输入、配置、数值模块及首次产物身份核对后复用。仅生成第三轮，不运行裁判。原生基线引用完整验收归档 `outputs/sixrun_20261007/experiment/inference/edival_chat/run/edival`，旧开发分机目录不具备完整覆盖。

## 运行入口

四台worker为两机各GPU0/1，每卡独立常驻模型。使用 `/home/chs/conda/envs/lance/bin/python`，设置 `PYTHONPATH=<runtime>/src`、`LANCE_AUDIT_ALL_LAYERS=1`。当前生产运行源码根为两机 `runtime/edival_global_t3_a2_v1_r3`，结果根为两机 `outputs/interventions/edival_global_t3_a2_v1`。所有生成、队列、环境与源码实际位于本机 `/home/chs`，公共盘只读模型和原始数据资源。

1. `run_global_intervention.py prepare --root <结果根>` 在0号机建立清单、逐文件SHA256、完整历史链验证、pilot复用与SQLite队列；拒绝已有根目录。
2. `supervise_global_intervention.py serve --root <结果根> --token-file <token>` 在0号机提供认证后的任务、输入镜像及事件接口。协调器绑定本次确认的机间地址，端口18879；token使用600权限，不进Git或runtime包。队列只存0号机本地盘，通过事务分配唯一所有者。
3. 输入、同哈希runtime和环境准备完成后，1号机 `run_global_intervention.py mirror ... --url <0号机URL>` 直接读取0号机输入，不经本地设备传送。镜像结果逐文件及RGB历史链核对。
4. 按AGENT停止所用卡burn并确认释放后，各机 `supervise_global_intervention.py supervise --host <host> ...` 并行启动两卡。每个worker一次领取一项，优先同会话；进程常驻。每次调用使用同seed和固定历史，`end_session=True` 沿用已验收清缓存路径；不通过缓存复用验收前不开优化。未启动新alpha=1或原生对照。
5. worker首先本机验证PNG/完整回执；1号机首次文件直接上传0号机同名分片，保留生产机及SHA256。协调器再次读盘验证后才提交done。传输重试只发送同一份落盘结果；不重新生成。任一技术失败保留现场，running/failed不自动超时重领。
6. `validate_global_intervention.py --root <结果根> --host <host>` 分机读取，随后0号机不传host进行4004项全量验收。验证清单、源码、原历史链、seed、对象token、36层真实Query/Key身份、1080调用/17280头位置、数值误差、PNG解码、首次来源、数据库回执、唯一覆盖。

## 故障处理

不要直接重启worker来覆盖现场；running任务必须先确认原进程、请求目录和已有PNG/JSON。已完整保存的结果可重新验证后提交，不能重新调用模型；缺失回执的首次PNG也须保留并明确处理。修复源码使用新冻结版本，记录与原runtime的关系，不修改正在运行的版本。worker不会自动接管running或failed任务。

supervisor在worker进程组退出且对应GPU无计算进程时恢复本机burn；无法证明GPU空闲时记录error并交由监控处理。最终验收须另核对模型进程退出、四卡各一burn实际加载、monitor/watch_dog保持原状，写 `final_receipt.json`。仅supervisor写“started”不代表burn终态验收。

## 定时监测

用户已取消事件驱动要求，仅使用当前聊天的heartbeat `edival` 每5分钟检查一次。正常推进静默，完成、新错误或明确停滞时处理并汇报。事件watcher及其连接已停，不自动恢复。桌面需要在线，服务器推理与本机supervisor独立运行。

当前运行源码为两机 `runtime/edival_global_t3_a2_v1_r3`，每卡1个独立worker，四卡并行；日志为`hosts/<host>/attempts/r3c1b/logs/gpu{0,1}_slot0.log`，进度为`hosts/<host>/progress/gpu{0,1}_slot0.json`。协调器为0号`global-t3-coordinator-r3`。r3修订绑定`runtime_revisions/edival_global_t3_a2_v1_r3.json`，两机SHA一致；原r2也保留。历史r2与原r1均保留，plan不改；r2源码修订绑定 `runtime_revisions/edival_global_t3_a2_v1_r2.json`。r1首批四项因活元数据tuple/list比较误拦截，首次图像未落盘；失败记录和请求在各机 `hosts/<host>/attempts/initial`，r2以相同配置seed技术重试，并在回执绑定 `scheduler/recovery_20261019_r2.json`。r2先保存图像与回执再验收，6项调度/活元数据回归双机通过，干预数值核心不改。r2历史日志保留在 `hosts/<host>/attempts/r2/logs/gpu{0,1}.log`。

详细回执和原始文件只留服务器；本地报告仅记录版本、覆盖、吞吐、验收与证据位置。完成后暂停heartbeat，停止本批传输/协调服务，清理临时凭据，保留正式源码及研究证据。


## 并发基准与配置选择

2026-10-19用户要求实测单卡4路。通过`scheduler/paused.json`停止领取，当前任务提交后安全退出；暂停时114项done、3890项pending、无running。基准`scripts/benchmark_intervention_concurrency.py`在0号GPU0对同样4个pilot样本测串行与4个隔离模型worker，模型加载后屏障计时，工程结果不入正式队列。

单路137.68秒、104.59张/小时、17114MiB峰值；四路149.99秒、96.01张/小时、67972MiB峰值。8份工程输出均逐像素复现并通过全位置/身份/数值检查，四路无OOM；四路吞吐降低8.21%，因此生产继续`--workers-per-gpu 1`。证据在0号`benchmarks/single_gpu_4way_20261019/validation.json`及`acceptance.json`，恢复决策在`scheduler/resume_r3c1.json`，原暂停记录移至`scheduler/control_history/`。

r3支持每GPU最多4个`slot`所有者，16个owner并发唯一领取及其余6项回归双机通过。即使采用单路也以`/slot0`标识。supervisor仅该物理GPU所有slot都退出并确认空闲后恢复burn，不能单个slot退出就恢复整卡burn。当前只启用slot0。原数值核心未改，原清单和全部已提交结果不改。


## 双路基准与单路恢复

用户再次授权比较同卡双路。正式队列安全暂停于238项，没有悬挂任务；同样4样本同期单路137.81秒、104.49张/小时、17114MiB，双路150.28秒、95.82张/小时、34222MiB。双路两个worker各连续2项，8份工程结果全部逐像素一致并通过完整检查，无OOM；吞吐降低8.30%，按用户要求恢复原r3每卡单路，当前attempt为`r3c1b`。不重复并发试验。

双路工程源码r4只修改任务划分和并发参数，两个新测试双机通过，数值核心未改；r4不用于当前生产。证据根为0号`benchmarks/single_gpu_2way_20261019/`，`acceptance.json`还核对正式队列/所有权/回执摘要保持。决策绑定`scheduler/resume_r3c1b.json`，当前日志和进度见本页当前运行入口。

单模型多请求batch的实现、官方/社区依据、变长KV/mRoPE/mask及逐请求CFG约束见[请求批处理](packed-batch.md)。先前单卡双路/四路基准为多个模型副本；用户现明确要求真实batch，并已接受经测量的RGB数值误差。该接受不放宽请求身份、数值公式与隔离检查，正式原始结果不重采样或覆盖。

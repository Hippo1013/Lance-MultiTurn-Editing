# EdiVal第三轮整体干预运行协议

批次 `edival_global_t3_a2_v1`，研究方案由本地UMM的 `exp0/docs/实验结果/注意力的分析和干预结果/EdiVal/第三轮整体/`维护。七对象、alpha=2、第三轮、572会话4004项；14份已验收pilot通过输入、配置、数值模块及首次产物身份核对后复用。本生成入口仅生成第三轮；独立的[效果分析](intervention-effects.md)已另行完成MAE／IF／CC。原生基线引用完整验收归档 `outputs/sixrun_20261007/experiment/inference/edival_chat/run/edival`，旧开发分机目录不具备完整覆盖。

## 运行入口

本批生产使用两机各GPU0/1、每卡一个worker与一份常驻模型。2026-10-19已完成4004项生成、分机与全量工程验收（七条件各572项），所有模型进程及本批服务已退出。最终回执为结果根 `final_receipt.json`，scope为 `all_4004`；MAE／IF／CC于2026-10-20另行完成，证据见[效果验收](intervention-effects.md#本批最终验收)。使用 `/home/chs/conda/envs/lance/bin/python`，设置 `PYTHONPATH=<runtime>/src`、`LANCE_AUDIT_ALL_LAYERS=1`。生产数值源码根为两机 `runtime/edival_global_t3_a2_v1_r7`（冻结保留），控制协调器为r8，结果根为两机 `outputs/interventions/edival_global_t3_a2_v1`。以下为已完成批次执行时的历史架构；当前实体位于公共根目录，原JSON与冻结runtime不改写。这些控制器不作为当前共享盘上的通用启动器，新任务遵守[双机运行](multi-host-execution.md)。

1. `run_global_intervention.py prepare --root <结果根>` 在0号机建立清单、逐文件SHA256、完整历史链验证、pilot复用与SQLite队列；拒绝已有根目录。
2. `supervise_global_intervention.py serve --root <结果根> --token-file <token>` 在0号机提供认证后的任务、输入镜像及事件接口。协调器绑定本次确认的机间地址，端口18879；token使用600权限，不进Git或runtime包。本批执行时队列由0号机单独管理，通过事务分配唯一所有者；该历史设计不授权两机现在直接并发写公共盘上的SQLite文件。
3. 输入、同哈希runtime和环境准备完成后，1号机 `run_global_intervention.py mirror ... --url <0号机URL>` 直接读取0号机输入，不经本地设备传送。镜像结果逐文件及RGB历史链核对。
4. 按AGENT停止所用卡burn并确认释放后，各机 `supervise_global_intervention.py supervise --host <host> ...` 并行启动两卡。最终生产通过单事务领取最多12项真实请求，优先同会话；每卡一个常驻进程，尾批按12/8/4/2/1拆分，无dummy。每请求保留独立cache、seed、mRoPE及CFG，详见[请求批处理](packed-batch.md)。每次调用使用同seed和固定历史，`end_session=True` 沿用已验收清缓存路径；不通过缓存复用验收前不开优化。未启动新alpha=1或原生对照。
5. worker首先本机验证PNG/完整回执；1号机首次文件直接上传0号机同名分片，保留生产机及SHA256。协调器再次读盘验证后才提交done。传输重试只发送同一份落盘结果；不重新生成。任一技术失败保留现场，running/failed不自动超时重领。
6. `validate_global_intervention.py --root <结果根> --host <host>` 分机读取，随后0号机不传host进行4004项全量验收。验证清单、源码、原历史链、seed、对象token、36层真实Query/Key身份、1080调用/17280头位置、数值误差、PNG解码、首次来源、数据库回执、唯一覆盖。

## 故障处理

不要直接重启worker来覆盖现场；running任务必须先确认原进程、请求目录和已有PNG/JSON。已完整保存的结果可重新验证后提交，不能重新调用模型；缺失回执的首次PNG也须保留并明确处理。修复源码使用新冻结版本，记录与原runtime的关系，不修改正在运行的版本。worker不会自动接管running或failed任务。

supervisor在worker进程组退出且对应GPU无计算进程时恢复本机burn；无法证明GPU空闲时记录error并交由监控处理。最终验收须另核对模型进程退出、四卡各一burn实际加载、monitor/watch_dog保持原状，写 `final_receipt.json`。仅supervisor写“started”不代表burn终态验收。

## 版本与控制记录

后期数值为冻结r7；0号协调器r8，0号GPU0最终attempt为`r7b12b`，其余为`r7b12`。0号分机退出证据必须合并两个attempt，不以旧GPU0退出条目代替最终终态。r8／r9只涉及控制及B32工程，数值版本不随控制切换。

r1四项因tuple／list元数据比较误拦截，PNG尚未落盘；原失败在`hosts/<host>/attempts/initial/`，相同配置seed的技术重试绑定`scheduler/recovery_20261019_r2.json`。r2先保存首次图像与回执再验收，数值核心不变；`runtime_revisions/`保留所有修订及r8来源文字更正，旧plan／manifest不重写。

生产选择由匹配工程基准确定：多模型副本双路／四路吞吐分别下降8.30%／8.21%，不采用；单模型B12为最终生产配置。B32仅相对历史B12等效参考增2.015%，显存约增90%且有MAE17.50未解释离群，决定`not_adopted`。协议与像素接受边界见[请求批处理](packed-batch.md)。证据在结果根`benchmarks/single_gpu_{2way,4way}_20261019/`、`single_model_batch_20261019/`、`single_model_batch_large_20261019/`、`single_model_batch32_historical_20261019/`；各根保留首次PNG、validation及acceptance，基准不计正式4004项。

## 保留核验与监测

`scripts/audit_global_intervention_preservation.py`读取通过的分机验收，验证首次batch PNG与正式硬链接、首次JSON、技术重试、失败档案、冻结修订及上游hash；0号另核对654项旧done原行（包含此前462项）。输出为`hosts/<host>/validation/preservation.json`。去噪时间每批只计一次，加载每模型PID只计一次；单请求未计量的写盘时间不补造。

本批执行时heartbeat `edival`每5分钟检查，正常静默，完成／新错误／明确停滞时处理。最终已暂停；事件watcher及长轮询已停，不自动恢复。本机连接中断不等于服务器推理中断，恢复后先核对原进程与落盘结果。

## 最终回执

4004项最终验收及资源清理通过；原件保留核验与全量记录对应分机摘要完全一致，旧654行（含此前462行）未变。最大公式误差1.3411e-6，归一化误差8.3447e-7。`validation/final_acceptance.json`绑定覆盖／来源／同步，`hosts/<host>/validation/resource_final.json`绑定四卡各一实际加载burn，`cleanup.json`绑定服务及凭据终态。1号`hosts/a800_1/validation/final_binding.json`与0号根`final_receipt.json`互相通过摘要和哈希建立分机／全批关系；全批回执SHA256为`556b6ef72a10b0f33687038729772f3b23d88699297923556f943972d963a35d`。B32子任务回执仍独立保留，不能代替该回执。

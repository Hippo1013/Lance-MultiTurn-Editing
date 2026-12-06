# 双机共享工作区运行规程

两台服务器的工作根目录均为 `/media/datasets/lihaoran/chs/umm_image_edit`，它们看到同一份文件。SSH、进程、GPU、tmux、PID和回环端口属于各自服务器。部署到共享目录一次即可；在另一台服务器启动进程需要另一次SSH。本文是独立样本推理新任务的默认执行规则，历史实验协议及冻结脚本保持各自身份。资源使用范围以本次任务授权为准；默认规则不自动启动任务或扩大用卡范围。

## 资源身份

每个worker必须绑定 `(host_alias, hostname, physical_gpu_uuid, worker_id)`。`a800_0:GPU0` 与 `a800_1:GPU0` 是两张卡；仅写 `GPU0` 不能定位资源。SSH入口可能随实例变化，启动前在目标机执行：

```bash
hostname
findmnt -T /media/datasets/lihaoran/chs/umm_image_edit -o TARGET,SOURCE,FSTYPE
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
tmux list-panes -a -F '#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command}'
```

将hostname和GPU UUID同本次明确的资源表核对；实例重建后重新确认，不能仅按SSH别名推断身份。更换开发机不迁移公共盘上的资产；重新核对本机私有状态入口、CLI、代理、查看服务及转发，不能沿用旧GPU UUID、PID或tmux快照。本地UMM的服务器设施手册维护连接与burn操作；服务器入口规则位于公共根目录 `AGENTS.md`。

## 任务与写入范围

一个实验使用唯一 `run_id`，共享脚本只部署一份；通过目标机SSH分别启动，每张获准使用的卡默认运行一个独立常驻worker和一个独立tmux会话。worker共享模型、数据和冻结源码，分开写状态与产物。两机四卡时默认映射如下：

| SSH目标 | 物理GPU索引 | worker_id | shard_id |
| --- | --- | --- | --- |
| `a800_0` | 0 | `a800_0-gpu0` | 0 |
| `a800_0` | 1 | `a800_0-gpu1` | 1 |
| `a800_1` | 0 | `a800_1-gpu0` | 2 |
| `a800_1` | 1 | `a800_1-gpu1` | 3 |

默认结果树：

```text
outputs/<run_id>/
  plan.json                         # 启动前一次创建：协议、源码哈希、环境、数据、任务清单
  hosts/a800_0/gpu0/                 # 该worker独占日志、状态、PID、事务和结果
  hosts/a800_0/gpu1/
  hosts/a800_1/gpu0/
  hosts/a800_1/gpu1/
  summary/                          # 唯一汇总进程在分片验收后写入
```

不同worker不得写同一个 `status.json`、`server.log`、PID文件、SQLite库或固定 `0.png`。图像用稳定会话／请求ID定位；批内序号只能在该批worker独占目录中使用。完成分片不重编号、不重新生成，聚合时按稳定任务键检查重复、遗漏、来源和哈希，不以文件数相加替代覆盖验收。各分片完成并通过验收后，由唯一汇总进程生成总表；worker不得并发改写总表。

默认采用确定性静态分片：将固定会话清单排序后，以序号模4分给四个worker。同一会话的多轮保持在一个worker顺序执行；种子由原实验协议和稳定样本身份决定，不由机器、GPU或领取顺序决定。两卡只需对应调整 `num_shards=2`，分片表在运行前固定。

需要负载均衡时再采用唯一协调服务分配任务；worker经接口领取和提交。不要让两机直接并发写同一SQLite调度库，不沿用旧任务的数据库、锁或端口。此项目历史GPFS上的 `flock` 曾未提供跨机互斥，不将它当作跨机锁；目录lease必须先通过本次双机原子性验证，记录owner的host、PID及任务身份。不能在另一台机上仅凭同名PID不存在或超时便回收锁。

## GPU绑定与进程启动

在目标服务器的进程环境里设置 `CUDA_VISIBLE_DEVICES`，不会把计算发送到另一台服务器。新建的独立worker默认先由本次核对的物理索引查询UUID，再将这一张卡暴露给worker；应用内部统一使用 `cuda:0`。例如在1号机选择其物理GPU1：

```bash
# 在已核对的a800_1 shell内；只展示绑定方式，不启动实验。
gpu_uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
# 后续Python进程只见一张卡，应用参数使用cuda:0。
```

只暴露物理GPU1后，应用中的 `cuda:1` 通常越界。NVIDIA的[可见设备与重编号说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)定义了UUID选择及枚举顺序；PyTorch的[CUDA环境变量](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)沿用该设置。已有脚本可能自行设置可见设备或采用原物理GPU索引，启动前检查接口，不能在外层再次遮罩后仍向内部传物理编号。

新建的通用worker脚本须显式接收 `--run-id`、`--worker-id`、`--shard-id`、`--num-shards`、`--output`、`--device`。这些是新脚本的默认接口要求，现有历史脚本不保证提供这些参数。每个worker以独立tmux会话在目标机启动，同一份共享脚本无需复制两遍。`tmux`会话名也应带run_id和worker_id；同名会话在两机上是两个独立进程。

四卡独立推理可启动四个分片worker，无需先引入多机分布式通信。DDP／torchrun用于确实需要协同训练或模型并行的新任务，另行验证网络、rank和rendezvous；不能把两个SSH进程视作自动组成一个分布式作业。

## 环境、服务与资源退出

- 共享conda前缀、源码和模型在任务运行期间只读；包安装、源码更新、下载和索引构建指定唯一写入者。需要不同依赖时创建不同名字的环境，不在另一机任务运行时改共享环境。
- 临时编译缓存和助手临时文件使用各机 `mktemp -d`，退出清理；需要保留的日志、模型缓存、下载状态和结果位于公共盘，并按任务或机器隔离。不把资产重新写回 `/home`。
- 代理使用 `net_proxy/a800_0/` 或 `net_proxy/a800_1/`，Codex会话和私有状态位于 `machine-state/<host>/`。不混用认证、会话ID、代理日志和PID。
- 查看器默认仅在0号机运行。公共工具目录不代表服务自动在两机运行；收藏和人工评分库只有明确的服务写入者。本地转发明确SSH目标，不能在1号机重复启动写同一库的服务。不同主机可用相同回环端口，但本地转发端口不能冲突；机间访问不能使用对方的 `127.0.0.1`。
- GPU任务启动前按设施规程停目标卡burn，确认其进程退出；任务加载也算占用。完成、失败或取消后，先确认本worker及子进程退出，再用该机专属脚本恢复空闲卡burn。不要以显存低或PID数字相同作为唯一依据，不动monitor／watch_dog。

## 历史入口与执行门槛

冻结runtime、原始JSON及首次回答不做批量路径替换。旧 `/home/chs` 命令若确需审计，使用公共 `tools/legacy-exec` 包住完整命令；包含 `cd` 的shell片段也必须整体置于其内。`--origin a800_1`选择历史来源视图，与当前执行服务器无关，不会远程调度到1号机。

旧worker脚本可能硬编码home、单机输出、自动恢复burn路径或GPU参数；它们是历史协议的一部分，不能直接当作双机通用启动器。新任务先明确接口、核对源码并创建新的冻结版本。不得直接重启已完成实验，EdiVal逐轮输入的 `paused_before_formal` 门槛继续有效；现有attention数组与派生缓存不再保留，不自动补采。

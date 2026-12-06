# 双实例四卡模型并行验证

## 验证范围

2026-10-29，使用现有两个开发实例、每实例两张 A800-SXM4-80GB，共同承载一个模型副本。任务由本地通过 SSH 直接执行。现有模型中，Gemma-4-31B-it 的权重约 58.25 GiB，Qwen3.6-27B 约 51.75 GiB；本次选用前者的原版权重，不下载新模型。

两个实例的 DMI product UUID 哈希和内核 boot ID 哈希一致，支持它们位于同一物理宿主机的判断。因此本任务验证的是跨隔离实例的模型并行，不能表述为两台独立物理服务器的验收。每个实例只暴露其获准使用的两张 GPU，四张 GPU UUID 均不同。

31B 模型也能在单卡显存中容纳。本次用于验证通信、模型切分和请求链路，不证明四卡容量对该模型必不可少，也不能据此证明 Qwen3-VL-235B 的六卡 BF16 部署可行。

## 运行配置

- 模型：`/media/datasets/lihaoran/chs/umm_image_edit/model/gemma-4-31B-it`，BF16。
- 环境：`/media/datasets/lihaoran/chs/umm_image_edit/conda/envs/lance`；vLLM 0.30.0、PyTorch 2.13.0+cu130、NCCL 2.29.7。既有环境保持原状。
- 单模型副本：`TP=2 × PP=2`、`DP=1`、`nnodes=2`，使用 vLLM 原生 multiprocessing。
- 每实例两卡采用张量并行，利用 NVLink；两个实例分担两个流水线阶段，使用 NCCL 的 IB 后端经 RoCE v2 / GPUDirect RDMA 传输。
- TCP `eth0` 仅承担 rendezvous / bootstrap 等控制通信；`NCCL_NET=IB`、`NCCL_IB_HCA=^mlx5_0`、`NCCL_IB_ADDR_RANGE=25.190.0.0/16`，`IBV_DRIVERS=mlx5`。
- 初始推理设置：8,192 上下文、单并发、最多 8 张图片、禁用视频、每卡 4 GiB KV cache、eager 模式。缓存分配不是最低显存测量，eager 模式下的耗时也不是性能调优结果。

两实例网卡报告 100 Gb/s、Ethernet link layer 和 RoCE v2 GID。最初缺少 `libibverbs` 等用户态库，NCCL 回退到 Socket。为本次运行从现有 Ubuntu 软件源下载小型系统库，在本次冻结 runtime 中独立解包，通过进程级 `LD_LIBRARY_PATH` 使用，未安装到系统或修改共享 conda 环境。

第一次 vLLM 启动因 OpenCV 缺少 `libxcb`、GL、glib 等系统库而失败，在权重加载前退出。补充的兼容库也仅在独立 runtime 中使用；失败日志保留在主输出目录，后续尝试使用 `inference-r2/`，不覆盖首次证据。

## 通信结果

同一修订探针、4 个 rank、3 次预热后计时 20 次；每个 rank 都校验 all-reduce 结果和跨实例 send/recv 数据。两种通信配置均通过。数据是本次环境的短时测量，不代表跨物理机网络或模型整体加速比。

| 操作 | TCP Socket | RoCE / GPUDirect RDMA |
| --- | ---: | ---: |
| 64 MiB all-reduce，四 rank 延迟中位数 | 28.52 ms | 4.68 ms |
| 16 MiB 跨实例发送，两发送 rank 吞吐均值 | 2.46 GB/s | 12.02 GB/s |

NCCL 日志确认机内 P2P/CUMEM 和跨实例 NET/IB，且 GDR 已启用。据此选用 RoCE 作为本次模型运行的数据通信通道。没有比较所有 TP/PP 组合，不声称本配置是模型吞吐最优点。

## 推理验收

`inference-r2/` 的服务启动和两项请求均通过。四个 worker 的日志分别确认 rank 0–3、TP2×PP2、DP1；每个 worker 的模型加载占用均为 16.59 GiB，支持模型被分片承载，而不是每卡各加载一份完整 58.25 GiB 权重。

| 请求 | 结果 | 输入 / 输出 tokens | 单次耗时 |
| --- | --- | ---: | ---: |
| 文字计算 `19 × 23` | 返回 `437`，通过 | 27 / 4 | 0.214 s |
| 8 张 512×512 图片的主色顺序 | 返回 `red,green,blue,yellow,red,green,blue,yellow`，通过 | 2107 / 16 | 2.327 s |

八张受控输入带有不同位置的小黑色标记，文件 SHA-256 全部不同，避免将四种重复颜色作为相同图片命中编码缓存；响应日志的多模态缓存命中率为 0%。这是简单视觉内容的工程验证，不是复杂多图理解能力评测。图片数与尺寸接近目标请求规模，但 Gemma 的视觉 token 处理方式不能直接用作 Qwen3-VL 的实测值。

以上耗时各来自一次请求，八图请求包含首次特定形状的 Triton JIT，不能作为稳定延迟或吞吐基准。没有并发压力测试，没有做单卡与四卡速度比较。完整验收见输出根的 `inference-verification.json`；其中核对四 rank、模型分片、IB/GDR 日志、八张不同输入和两个正确响应。

## 脚本与证据

- [通信探针](../scripts/multinode_nccl_probe.py)：通过 torchrun 启动四个 rank，验证集合通信和两个流水线边界。
- [双机启动脚本](../scripts/run_multinode_vllm.sh)：每个实例分别调用，参数为 `NODE_RANK MASTER_ADDR RUN_ROOT`，拒绝覆盖已有服务日志。
- [请求验证脚本](../scripts/multinode_smoke_client.py)：文字算术和八张 512×512 受控色彩图像；保留首次响应并自动检查内容。
- 服务器输出根：`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal/outputs/multinode_gemma31b_20261029_v1/`。
- 冻结 runtime：同项目 `runtime/multinode_gemma31b_20261029_v1/`；通信与启动脚本位于 `r2/`，实际请求脚本位于 `client-r3/`，RDMA 库位于 `rdma-libs/`，OpenCV 兼容库位于 `compat-libs/`。
- `plan.json` 保存模型、环境、并行设置和脚本 SHA-256；`runtime-packages.sha256` 保存依赖包校验值；`hosts/*/hardware.json` 保存主机证据；`communication-summary.json` 保存通信汇总。
- `probe_auto/` 是初始探针，仅用于连通性证据；正式通信比较使用相同 r2 探针对应的 `probe_socket_r2/`、`probe_rdma/`。
- `inference-r2/requests/` 保存八张输入图片、两个原始响应及汇总；`inference-r2/hosts/` 保存服务命令、NCCL 日志和两端 GPU 运行快照。原始证据留服务器。

再次运行前重新核查实例、GPU UUID、IP、可用显存和端口，并创建新的输出目录。设置当前实例的 `CUDA_VISIBLE_DEVICES` 和 `VLLM_HOST_IP`；依赖搜索路径依次包含 `compat-libs/usr/lib/x86_64-linux-gnu`、`rdma-libs/usr/lib/x86_64-linux-gnu` 及其 `libibverbs` 子目录。按照上方通信环境变量启动两端，API 仅绑定 0 号实例的回环地址。冻结脚本中的默认端口为 rendezvous 38271、API 38272。

## 跨实例 GPU 直接通信复测

2026-10-29 后续复测使用独立输出 `outputs/cuda_ipc_direct_20261029_v1/` 和同名冻结 runtime，不修改原推理证据。源码为 [CUDA IPC 探针](../scripts/cuda_ipc_visibility_probe.py)。四张卡各启动一个进程，通过 `cudaMalloc` 分配两块 1 MiB 显存，将各自填充不同字节值的源缓冲区导出为 CUDA IPC 句柄，再交换句柄。成功映射后，执行设备到设备复制、回读主机并校验全部字节。所有导出进程在其他 rank 完成访问前保持存活。

| 检查 | 结果 |
| --- | --- |
| 清除 `CUDA_VISIBLE_DEVICES` 后的 CUDA 设备数 | 两实例均为 2，无法仅通过该变量变成四卡可见 |
| 实例内双向 peer capability | 两实例均支持 |
| 实例内 CUDA IPC 映射与 1 MiB 数据校验 | 四个有向组合全部通过 |
| 跨实例 CUDA IPC 映射 | 八个有向组合全部返回 `cudaErrorInvalidValue`（1），未进入数据复制 |
| GPU 设备文件 | 0 号仅有 nvidia2/3；1 号仅有 nvidia4/5，均含公共控制设备 |
| IPC 与 PID 命名空间 | 两实例不同 |
| 常用容器管理 socket | 两实例均未暴露 Docker / containerd 的常用 socket |

这些结果说明：当前资源分配下，已测试的常规 CUDA IPC 映射路径不能建立跨实例 GPU 直接访问。实例内成功对照降低了句柄序列化、显存生命周期或探针接口普遍出错的可能性；失败原因未进一步定位到驱动内部的某一权限检查。不能据此判断四卡物理上没有 NVLink，也没有穷举所有 CUDA 共享机制。原先通过 RDMA 的四卡模型并行结果仍成立。

单实例四卡路径需要平台将这四张授权 GPU 暴露给同一个开发实例，并检查四卡间完整拓扑和 P2P 能力；也可由平台配置具备所需设备可见性与共享条件的容器。当前 SSH 实例内未发现可用的容器重建入口，本次未修改设备授权、宿主机驱动或命名空间。NCCL 维护者关于跨容器 P2P 的说明也强调参与 GPU 的设备可见性，见 [NVIDIA/nccl #1781](https://github.com/NVIDIA/nccl/issues/1781)；CUDA IPC 的工作方式见 [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html)。

四卡即使位于同一实例，也仍需交换中间张量；可改变的是并行划分与通信通道。本轮未再次启动模型或做 TP4 推理，因为所测试的直接访问条件未通过。

原始句柄、结果及日志留在服务器该输出目录，`ipc/result-*.json` 保存 12 个有向组合的逐项结果，`hosts/*/before-burn.json` 保存复测退出与无可见性遮罩时的枚举结果。最终资源恢复情况见该目录 `acceptance.json`。

复测后四卡原 burn 均恢复，每卡一个 loop 和一个训练主进程；两次采样显示 0 号步数增长至 63/64，1 号增长至 59/60，最后采样四卡均为 37,544 MiB、100% GPU 利用率。探针进程全部退出，monitor/watch_dog 的 pane PID 与复测前一致。本轮未创建助手临时目录或下载依赖。

## 资源恢复与最终验收

2026-10-29 12:28（Asia/Shanghai）最终验收通过，见输出根 `acceptance.json`。两端服务均退出，恢复 burn 前已确认四卡没有 GPU 计算进程；API 端口关闭，各启动器临时目录及本次辅助临时目录均已清理。本次独立 runtime 的依赖库保留，当前 burn 通过进程级 `LD_LIBRARY_PATH` 引用它们，不能当作临时缓存删除。

两端均在原有 tmux `0:0.0`、`1:0.0` 恢复对应原脚本，每张卡各一个 burn loop 和一个训练主进程；数据加载子进程不计为重复训练。原负载参数保持为 batch 8、cutoff 4096、image pixels 1572864、LoRA rank 128、每轮 2000 步，monitor/watch_dog 的 pane PID 保持不变。连续两次 pane 快照显示四卡训练步数由 90 增至 100–101；最终采样每卡 72,248 MiB（约 70.55 GiB）、100% GPU 利用率。显存随 burn 批次变化，快照不代表固定占用。

`inference-r2/hosts/*/before-burn.json` 记录恢复前清理状态，`burn-restoration-second.json` 与 `resource-final.json` 记录恢复后的进程、GPU 和步数。0 号共享 `current.log` 尾部出现与当前训练不一致的进度，故恢复验收采用对应 tmux pane 的当前输出、进程父子关系及 GPU 状态，不使用该日志尾部；没有改写原 burn 配置。

后续资源操作遵循工作区设施手册。每次测试结束先确认本任务推理子进程全部退出，再恢复每张空闲卡各一个 burn，并核实实际训练。既有正式实验没有启动。

# 图像缓存空间标记验证

## 问题与修正

基础管线`LanceHistoryPipeline._prefill_image()`曾把VAE的原始输入位置`[start+1,end-1)`标为KV缓存的空间范围。安装版`PackedAttentionMoT._forward_gen()`先将文本标记的K/V拼接到旧缓存，再追加VAE空间K/V；因此VAE缓存中的空间范围应为`[start+2,end)`，两个标记位置为`start,start+1`。旧范围长度正确，但包含结束标记、漏掉最后一个空间token，不能靠数量或概率守恒检出。

开发源码采用`image-cache-layout-v2`，分别记录：

| 字段 | ViT | VAE |
| --- | --- | --- |
| `spatial_tokens`（实际缓存坐标） | `[start+1,end-1)` | `[start+2,end)` |
| `marker_key_positions` | `start,end-1` | `start,start+1` |
| `input_spatial_tokens`（输入顺序坐标） | `[start+1,end-1)` | `[start+1,end-1)` |
| `input_marker_positions` | `start,end-1` | `start,end-1` |
| `cache_order` | `input-order` | `text-markers-then-spatial` |

输入位置字段按本图像块起点平移，用于表达重排前的序列位置，并不是实际KV索引。ViT仍保持原范围。`SemanticLancePipeline`不再用修正后的缓存范围覆盖输入范围。基础管线设置`cache_identity_verified=False`：声明布局不等于完成真实张量身份核验，后续区域观测／干预仍需实际身份验收。

## 历史结果边界

优质评测无干涉组没有用`spatial_tokens`控制生成运算。只移除辅助`trace.append`记录后，修正版本与该批冻结版本的整个基础管线AST相等；本次没有改变模型前向、采样参数、RNG或缓存构建。旧结果中的辅助字段仍有原限制，不回写修正，不作为新区域映射依据；原213会话874张首次输出和`quality_baseline_20261029_r1`保持不变。

其他已冻结实验继续依各自记录解释，不能据此自动宣告历史空间统计正确。已有v2语义观测与旧v1限制见[语义验收](attention-semantic-validation.md)。

## 验证入口

- `tests/test_cache_trace.py`逐token核对输入和缓存坐标、标记排除、旧范围负例及十轮累计偏移，并回归派生类的输入范围。
- `scripts/validate_quality_cache_trace.py prepare`遍历正式结果的实际网格布局，执行当前安装版原生方法的CPU身份探针。两个BF16精确字节组成唯一token身份，避免大整数转BF16导致身份碰撞；同时核对K/V和既有前缀。探针不加载模型、不使用GPU，不能代替真实模型验收。
- `src/lance_mice/cache_trace_validation.py`仅供独立验证：只读核对全部层post-RoPE K与实际追加缓存／既有前缀，验证VAE真实gather与trace范围；不导出attention、不施加干预，不沿用旧512px目标Query限制。
- `scripts/validate_quality_cache_trace.py run`按预先冻结的案例与种子，使用正式首次历史图像推理，逐像素RGB哈希对照正式输出；每条链连续执行以覆盖prefix复用。失败即停止，不能重采样择优。
- `scripts/run_cache_trace_validation.sh`显式校验主机、GPU0 UUID与空闲状态；临时缓存用系统`mktemp`目录，结束清理并恢复对应burn。

## 验证版本与证据

服务器项目根为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`。独立验证源码为`runtime/quality_cache_trace_20261029_r1`，证据为`outputs/quality_cache_trace_20261029_v1`。这不是新的正式无干涉组，也不是已完成的注意力干预版本。

`plan.json`绑定验证源码、原冻结文件及全部正式结果文件SHA256，并按覆盖条件预先选定20次输出；`cpu.json`记录安装源码身份与五种实际网格组合各十轮的CPU检查。`case_*.json`保存实际推理与缓存核验记录，`validation.json`为最终验收，`lifecycle-exit.json`为退出和清理记录。真实推理验收状态以回执为准。

## 验收结果

2026-10-29真实模型验收通过，20/20次输出与原始首次结果的RGB哈希完全一致；GPU运行与最终不可变文件检查共256.00秒。覆盖768×768、896×672、672×896、1024×576、576×1024五个实际输出分桶，完整`lme/lme-0002`十轮及`weave/weave-023`五轮；连续链包含prefix缓存复用。每次调用均核验全部36层的真实prefill缓存身份。8项CPU回归测试（新增2项、原协议6项）通过，当前安装原生方法的五种实际网格组合各十轮身份探针通过。

正式结果文件与原冻结runtime全部逐文件SHA256核对未变；验证未追加正式样本、未保存新的正式输出、未执行评分或干预。此次图像一致性结论适用于上述20次固定案例，不宣称对874张重新运行了逐像素验证。它与生成代码AST不变及全量原件哈希检查共同支持这是辅助标记修正。

修正部署在本地开发源码及上述独立服务器验证runtime。服务器项目顶层`src`仍是另一份较旧开发版本，本次没有用本地整文件覆盖它；后续实验应显式绑定已验证源码，不能默认顶层目录与本地一致。原有冻结版本继续用于历史复现。

独立验证进程正常退出（退出码0），`/tmp/umm-cache-trace.1hSIfr`已清理。现场核查GPU0原burn已恢复并进入实际训练，GPU0/1各一份burn loop；GPU1、monitor、watch_dog未被本任务停止或修改。

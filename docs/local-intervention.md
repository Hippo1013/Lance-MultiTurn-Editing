# EdiVal第三轮局部位置干预协议

批次`edival_local_t3_a2_v1`，固定572个会话的原生前两轮历史，只生成第三轮。七对象T1、T2、T1＋T2、T3、I0、I1、I2，各α＝2；步骤1–10／11–20／21–30分别覆盖全部层，层1–12／13–24／25–36分别覆盖全部步骤，均使用全部16个head。共42条件、24,024项。不以整体干预效果筛除对象。

## 数值接口与位置选择

条件配置为`{objects, alpha, steps?, layers?}`，坐标从1开始；ID为`S01_10_T1_a2`、`L01_12_T1_a2`等。仅正向CFG当前图像Query对目标Key加log(2)，全Key归一化并参与Value计算。文本取正文，图像取ViT＋VAE空间token，排除标记；T1＋T2取并集。范围外直接返回本次原生attention结果。每项访问1080个步骤×层位置，选中360个位置、5760个步骤×层×head位置。公式和归一化误差≤5e-6。

`PackedIntervention`只允许同一位置范围混批，保持每请求的历史、seed、mRoPE、mask、KV及CFG归一化隔离；允许不同对象。等长KV是合法生产输入，padding隔离测试另外使用不等长输入。范围外本次调用未改写不表示后续轨迹与原生一致。

## 固定批次与首次证据

`run_local_intervention.py prepare`绑定旧生成与效果验收、572条历史链、既有首份评分和源码快照，按九类第三轮编辑类型各取最小数字ID，冻结378项正式首批。每个阶段按位置范围独立分组，批次成员与顺序写入plan，尾批12/8/4/2/1；B1回退在正式建单前确定。

LocalQueue按完整批次原子领取，状态不设超时自动重领，恢复不能重新拼批。首份PNG和完整batch receipt先落盘，再发布每项回执、验证和commit。跨机只传输本批允许文件并核SHA。首批全部计入全量，工程重复生成单独归档，不替换正式首次输出。

工程资格检查覆盖全部六范围、七对象、B1/B12比较和请求隔离。初始资格判定保守使用历史B12已测最大MAE 1.083，六范围实测最大2.231525后曾选择B1。2026-10-20用户明确表示“没事，batch=12那个mae可以接受”，据此接受本次六范围实测B12差异并采用B12；身份、mask、RoPE、CFG与公式要求不变，不外推至B32。B1准备在0领取、0正式生成时排空，原记录保留。打开`production_gate.json`前独立验收378项首批、资源与磁盘预算。

## 评分与统计

生成全量验收后，`analyze_local_intervention_effects.py`执行prepare、pixels、benchmark、score、aggregate、validate。复用原生第三轮图像与首次IF／CC，不新增全量α＝1。每卡只复核B1请求级与完整IF兼容性，不重复1–32曲线；正式首批首答进入全量。保留技术失败／未决，不追加第二票。

IF评价第三轮当前指令；CC沿用官方原图到第三轮门控，对象／背景DINOv3为主，L1辅助，空值不补0。按原图RGB哈希分组，共享5000次配对bootstrap、种子20261019。42项ΔIF使用最大绝对中心化bootstrap偏差的95%同时区间；其他比较为探索性。提供同对象三段共同有效子集、位置间及局部对整体的配对比较、修复／破坏率和分组。

报告输出步骤、模型层各一组3×7矩阵，分别展示ΔIF、对象／背景ΔCC和MAE；标注IF同时区间，附整体增强参照与固定规则案例。局部与整体作用次数不同，未分离计算路径影响；不能相加局部效果或推断步骤×层交互、遗忘及跨轮收益。

## 路径与完成标准

服务器代码根为`/media/datasets/lihaoran/chs/umm_image_edit/exp0_attention/Lance-infer-on-EdiVal`，独立runtime位于其`runtime/`，生成位于`outputs/interventions/edival_local_t3_a2_v1_b12/`，评分位于`outputs/intervention_effects/edival_local_t3_a2_v1_effects_v1/`，工程证据位于`outputs/intervention_engineering/edival_local_t3_a2_v1/`。原始实验记录中的旧路径保留在回执中；来源差异按[存储布局](storage-layout-20261007.md)定位。原始产物不入Git。

完成要求42×572唯一键、完整身份与首次来源、MAE／IF完整、CC明确有效或官方不适用、独立统计与案例像素绑定通过。终态须确认真实模型退出、四卡空闲时各一burn实际加载、既有监控不变、临时目录和传输凭据清理。启动和部分验收不构成全批完成。

## 既有批次终态

`edival_local_t3_a2_v1`的正式B12批次已于2026-10-21完成。生成根的`validation/validation.json`、`final_receipt.json`与效果根的`validation.json`、`summary/summary.json`、`final_receipt.json`分别提供生成工程和编辑效果验收；0号效果根另有`independent_final_review_20261021.json`。终态包含42条件各572项、MAE／IF完整、CC有效／官方不适用分母，以及资源与临时服务清理。完整逐项数据保留服务器。

该批次不可再次运行prepare、generation或恢复入口。持久编排源码保留用于审计；已退出控制器的系统临时目录已经清理，不能照历史PID恢复。新实验须采用新的批次、输出根和冻结清单。

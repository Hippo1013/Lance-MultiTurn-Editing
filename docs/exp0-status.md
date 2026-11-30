# exp0 发布基准快照

快照日期：2026-10-19，Asia/Shanghai。此页随 exp1 分支从 exp0 发布基准继承；表格、后续设想、资源与存储描述均以该日期为界。更新后的实验状态见 UMM 主工作区的 exp0 实验状态页。

| 阶段 | 状态与入口 |
| --- | --- |
| 六组能力基线 | 双协议2644会话7928轮推理及四组评分完成；[结果与分母](sixrun-results-20261007.md)、[协议](sixrun-20261007.md) |
| 注意力描述分析 | EdiVal572会话1716轮七项分析及成败／固定head补充完成；[实现与验收](attention-analysis.md) |
| ImgEdit同口径分析 | 30会话88轮、10原图组，修正观测及七项分析完成；[全量说明](../analysis/imgedit_attention_full/README.md) |
| 第三轮整体干预 | 七对象α=2、各572项，共4004项生成及全批工程验收passed；[运行与回执](global-intervention.md)。未评分 |

下一步是独立登记干预输出评分，再设计完整会话逐轮干预与收益传递实验；训练尚未开展。MICE六组仍有16个首次回答组件待人工复核，不自动追加裁判、第二票或重采样。注意力描述、当轮IF关联及固定head稳定性不能证明因果机制、历史保持或编辑收益。

当前观测采用真实缓存身份核验的v2；EdiVal与ImgEdit已修正，其他旧六组v1 VAE空间统计仍受[已知缺陷](attention-semantic-validation.md)限制。

## 归档与历史身份

[存储布局](storage-layout-20261007.md)维护完整归档和按生产机保留的attention；[源码版本](../versions/README.md)维护四组64项历史实现，六组90项冻结源码另由归档plan与audit绑定。开发、GitHub、部署、runtime分别核对，不能覆盖原件或使用启动命令重建完成结果。

旧MICE第一版、EdiVal bare官方评分与各查看器独立于六组结果，按[文档索引](README.md)查询。新人工补评须独立快照，保留自动首答；新提示词或干预另建实验身份。

该次干预验收确认模型和监督器退出、四卡各一burn实际加载、协调器／传输服务及临时凭据清理，heartbeat `edival` 已暂停。

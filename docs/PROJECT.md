# Stable Search-Agent RL 研究说明

更新于 2026-12-24（Asia/Shanghai）。这里维护当前研究动机和认可的研究路线。执行与验收见 [项目计划](../PROJECT_PLAN.md)，历史参考见 [研究日志](RESEARCH_LOG.md)，实测见 [实验记录](../EXPERIMENTS.md)。

## 研究问题

项目以 Search-R1 和 GRPO 为基础，聚焦 HotpotQA 多跳搜索问答。核心问题是 **如何建立可靠、低成本的搜索价值评价机制，并利用它选择性恢复多跳问答中被稀疏结果奖励掩盖的训练信号？** 研究假设及验证方法见 [实验台账](../EXPERIMENTS.md#研究假设)。

研究状态采用 **Hypothesis**（待验证假设）、**Proposed**（已提出的方案）、**Implemented**（已有实现，注明测试范围）、**Validated**（在明确的真实数据或正式实验范围内验证）和 **Deprecated**（已退出当前路线）。目前真实诊断与训练结论均待验证。

## 相关工作与本项目定位

- Search-R1 在语言模型生成中交替调用检索与推理，提供训练和检索基线。GRPO 用同题采样组的相对回报估计优势，二值 EM 恒定时组内归一化结果奖励项为零。[Search-R1](https://arxiv.org/abs/2503.09516)、[DeepSeekMath](https://arxiv.org/abs/2402.03300)
- RAGEN-2 用组内回报样本方差作为筛选依据。保留已实现的累计样本方差筛选，作为训练对照与离线诊断工具。[RAGEN-2 §3.3](https://arxiv.org/html/2604.06268v1#S3.SS3)、[L04 实现与版本差异](l04_snr_filtering.md)
- IG-Search 初版用真实检索与随机反事实检索下的标准答案对数概率差评价搜索步骤，只使用问答对。该预印本已于 2026-12-21 撤回，方法构思作为历史参考，报告的性能数字不纳入本项目证据。[IG-Search v1 方法](https://arxiv.org/html/2604.15148v1#S2.SS2)、[arXiv 撤回记录](https://arxiv.org/abs/2604.15148)
- E5 提供可复用的语义嵌入。HotpotQA 自带的支持事实用于独立参考及额外过程监督基线。研究贡献候选是低成本评价的可信度及其对选择性恢复训练信号的作用。[E5 论文](https://arxiv.org/abs/2212.03533)、[HotpotQA 论文](https://aclanthology.org/D18-1259/)

## 当前技术路线

1. **Implemented，已通过 CPU 验收。** 保留 L03 分组、L04 SNR Filtering、Gold Evidence Mapping、文档 Recall、逐轮证据增量、Gold 可恢复组识别和实际派发搜索的 Query Token Mask。保留原来可配置的独立实现作为参考和消融基础。[审计与验收索引](../PROJECT_PLAN.md#已完成工作与验收范围)
2. **Proposed，D01 真实诊断。** 冻结 HotpotQA 问题、采样模型及检索配置，验证映射覆盖并归档可复分析的真实轨迹。统计 EM 分布、全错组的 Gold Recall 差异、可恢复率及混合组内关联。[采样与统计协议](diagnostic_experiment.md)
3. **Implemented，D02.1 离线评分器在原工作区通过 CPU 测试，待单独同步。** 真实先导将用同一批轨迹离线验证 **E5 Answer-Aware Relevance**。复用冻结的 E5；以原始问题和标准答案构造查询向量，给实际返回文档做文档级余弦评分。

   ```python
   query_text = f"query: Question: {question} Answer: {gold_answer}"
   score = cosine_similarity(E5(query_text), E5(f"passage: {document}"))
   ```

   每轮保留各文档分数和最大有效分数。已有 Encoder 会按模式加 `query:` 或 `passage:`，复用时只加一次。Gold Evidence 用于独立对照。E5 输入只来自问答对和本轨迹的返回文档。标准答案只进入离线评价、EM 核验或获准的训练奖励计算。Rollout Policy、实际 Search Query 和检索服务请求沿用原始数据流。[D02 评分与验收协议](diagnostic_experiment.md#d02-离线评价协议)
4. **Proposed，待诊断和用户确认。** 候选 Evidence Advantage 仅恢复全错组内具有可信搜索质量差异的训练信号，把辅助优势分配到实际 Search Query Token。门控、归一化、权重、逐轮增量和与 SNR 组合的策略由诊断后确定。第一阶段仅离线计算分数。

实验矩阵、冻结配置、真实结果和后续决策统一维护在 [实验台账](../EXPERIMENTS.md)。

## 局限与待确认事项

- E5 余弦度量语义相关性。事实支持、桥接作用、实际被模型读取以及对最终回答的因果效用都需要独立证据。答案字面重合、标题近似、检索长度以及 max 聚合都可能影响排名。评分出现非零方差只能说明分数有差异。
- Gold 支持事实通过标题映射到开放域语料 ID。语料版本、同名、多分块或截断会限制参考质量。先报告覆盖、缺失和歧义，可信映射的真实零 Recall 单独统计。混合组的 Evidence–EM 关联只描述相关性，全错组内使用证据差异与排序。
- 待确认的数据与运行条件包括可用模型快照、E5 与建库参数、HotpotQA 分割、开放域语料与索引、GPU 配额及正式诊断规模。待确认的算法决策包括评价器能否进入训练、证据门控和优势公式、与 SNR 的组合方式，以及最终训练对照与预算。
- 暂缓 LLDS、复杂动态筛选、Contrastive E5、Hybrid Evaluator、多种 IG 变体及其他扩展。旧 E1/E2 的默认实验顺序及预设权重已退出当前路线。[变更原因与备选](RESEARCH_LOG.md)

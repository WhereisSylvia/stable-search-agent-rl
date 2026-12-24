# L05 Evidence-aware Advantage 设计

L05.1 交付独立的 CPU 证据奖励。E1、E2 及训练接入属于 L05.2～L05.5 的候选设计。任务分解与实验优先级见 [项目计划](../PROJECT_PLAN.md)。

## 候选算法与适用范围

在原始 rollout 上按 `(data_source, uid)` 建组。两个候选的辅助项都仅应用于满足以下条件的问题组。

1. 所有轨迹最终答案均答错，以答案正确性（EM）判定。
2. 问题的证据标注有效，所有轨迹使用同一份有效的标准文档集合。
3. 最终轨迹级 Evidence Reward 在组内的方差严格大于零。单成员组无法提供组内证据差异。

先识别候选组，再与 L04 的 SNR 选择结果联合处理。可恢复组保留方式、各组配额及空批处理在 L05.5 验收。L05.3 负责将真实检索轮与可参与更新的 Query Token 对齐。相关训练边界见 [架构审计](architecture.md) 和 [L04 筛选接口](l04_snr_filtering.md)。

| 候选 | 搜索信用分配 |
| --- | --- |
| E1 | SNR + 轨迹级 Evidence Advantage。令轨迹最终证据奖励为 `e_i`，同组均值和样本标准差为 `μ_q`、`σ_q`。采用 `A_i^E = (e_i − μ_q) / (σ_q + ε)`，同一轨迹的有效搜索 Token 共享 `A_i^E`。 |
| E2 | SNR + 逐轮增量证据权重。每次 Query 使用其非负增量 `w_i,t = r_i,t ≥ 0`。先对该 Query 中有效 Token 的加权策略损失求平均，再在批次的有效搜索动作上求平均。具有有效 Token 的零增量动作仍计入动作均值的分母。 |

对 E2，令 `J(i,t)` 为某动作对应的有效 Query Token 集合，`A` 为合格组中执行了真实检索且 `J(i,t)` 非空的搜索动作集合，`ℓ(i,t,j,w)` 为 Token 的辅助策略损失。

```text
L_search = (1 / |A|) × Σ_(i,t)∈A [ (1 / |J(i,t)|) × Σ_j∈J(i,t) ℓ(i,t,j,w_i,t) ]
L_total  = L_GRPO + λ × L_search
```

初值 `λ = 0.1`。策略损失细节与 E1 的聚合口径在 L05.4 固定。空动作集合的辅助项为零。L05.4 验证搜索 Mask 外的辅助直接梯度为零，L05.5 验证 `λ=0` 时的 SNR 基线等价，包括实际选组。

## 待验证的研究假设与实验对照

- **待验证**。全错组中存在足够多的有效、可恢复样本，最终证据召回差异能提供有用的搜索学习信号。
- **待验证**。等训练预算下，E1 能改善证据检索或答案正确性，E2 的逐轮信用分配能进一步改善证据利用。
- **待验证**。检索完整证据与答对存在可量化的关系。使用 EM given Full Evidence 和检索干预分析，避免由召回率单独推断因果效果。

正式路线为 **A → B → E1 → E2**，其中 A 为 Vanilla GRPO，B 为 SNR Filtering。在启动 E1 前分析零方差组、可恢复组及映射覆盖。保留 C（Non-zero Filtering）、D（Random Filtering）、F（Shuffled Evidence Advantage）、检索干预、跨数据集验证、不同 Group Size、重复随机种子与跨模型验证。

- **等训练预算对照**。匹配优化器步数及实际主策略更新 Token 数，报告匹配误差，并同时披露采样、实际保留量、辅助 Token 和 GPU 耗时。
- **均匀信用分配对照**。在 E2 使用的相同组、轨迹、有效动作和 Query Token 上，将每条轨迹在这些动作中的增量权重总和均匀分给该轨迹的有效动作。使用相同的归约和 `λ`，检验信用分配位置的影响。

后续改进均为待验证方案。持续出现低收益额外搜索时评估搜索次数惩罚，重复检索占零收益搜索较多时评估重复检索惩罚，跨轮信用归因显示明显的时序问题时评估折扣累计奖励。当前候选使用无惩罚的召回增量。

## L05.1 奖励定义与实现

设标准支持文档集合为 `gold_docs`，第 `t` 次实际搜索返回的去重文档集合为 `D_t`，真实搜索次数为 `K≤T`。有效标注轨迹的初始状态为 `C₀=∅`、`Recall₀=0`。

```text
C_t          = C_(t-1) ∪ D_t
Recall_t     = |C_t ∩ gold_docs| / |gold_docs|
StepReward_t = Recall_t − Recall_(t-1)
FinalReward  = Recall_K
```

搜索达到最大轮数时，`K=T` 且 `FinalReward=Recall_T`。尾部 padding 延续累计 Recall，因此存储宽度 `T>0` 时最后一列也等于最终召回率。重复命中的证据仅累计一次。各轮增量之和等于最终召回率，浮点断言使用数值容差。

### 函数签名与行对齐

```python
compute_evidence_rewards(gold_docs, retrieved_docs, *, max_search_rounds: int) -> EvidenceRewards
```

- `gold_docs[i]` 是轨迹行 `i` 的规范化文档 ID 集合。缺失标注传 `None`，空集合也视为标注无效。轨迹所属问题的标准文档在各轨迹行中复用。
- `retrieved_docs[i][t]` 是行 `i` 第 `t` 次实际搜索返回的文档集合，按时间排列。实际搜索返回空结果时传空集合。无搜索轨迹传空序列。
- `max_search_rounds` 为输出宽度 `T`。两个外层输入和每条轨迹的搜索历史接受有序序列或一维 NumPy 数组。文档集合可用集合或列表等集合类型表示，ID 支持非空白字符串及非布尔整数，按原标识精确匹配。
- 输入输出沿用 L03 的扁平轨迹维 `N`，固定组大小时 `N=B×G`。指标返回行与输入行一一对应。需要重排时，用 `select_trajectories` 同步重排行级 UID、来源、轨迹索引与文档字段。按组统计时用 `group_by_uid` 恢复行索引。见 [L03 数据约定](l03_group_utils.md)。

| 输出字段 | CPU Tensor 形状和 dtype | 含义 |
| --- | --- | --- |
| `cumulative_recall` | `[N,T]` float64 | 每列搜索执行后的累计 Recall，padding 列延续上一列 |
| `step_rewards` | `[N,T]` float64 | 相邻累计 Recall 之差，padding 为零 |
| `final_rewards` | `[N]` float64 | 轨迹最终 Recall |
| `evidence_valid` | `[N]` bool | 标记存在非空标准文档集合的行 |
| `search_valid` | `[N,T]` bool | 标记实际搜索动作，含空检索结果，与标注有效性独立 |

缺失和空标注的数值字段填零，由 `evidence_valid=False` 明确标识。标注有效但无搜索、空检索或无关检索可以得到真实零分。`T=0` 时允许全批无搜索，保留 `[N,0]` 轮次字段和零最终奖励。空批次返回对应空形状。行数不一致、超出轮次上限、传入缺失的单轮结果或非法 ID 时抛出异常。实现位于 [奖励模块](../stable_search/evidence_reward.py)。

### 手算演示

```python
from stable_search.evidence_reward import compute_evidence_rewards

rewards = compute_evidence_rewards(
    [{"a", "b"}], [[{"a", "noise"}, {"a"}, {"b"}]], max_search_rounds=3
)
print(rewards.cumulative_recall.tolist(), rewards.step_rewards.tolist())
print(rewards.final_rewards.tolist())
```

三轮累计 Recall 为 `[0.5, 0.5, 1.0]`，第二轮重复 `a`。逐轮奖励为 `[0.5, 0.0, 0.5]`，最终奖励为 `1.0`。三轮实际执行且标注有效。测试复用 L03 的 CPU `B=4, G=4` 数据，设置 `T=3`。用例与实测记录见 [单元测试](../tests/stable_search/test_evidence_reward.py) 和 [实验日志](../EXPERIMENTS.md)。

### 算法局限

当前按实际返回的文档 ID 计分，粒度为整篇文档。分数受检索与标注覆盖限制，尚未度量支持句、排序、上下文截断后模型实际可见的证据、证据利用或答案正确性。HotpotQA `supporting_facts` 标题到检索文档 ID 的映射及覆盖率留给 L07 验证。评分只接受已经规范化的 ID 精确匹配。来源间 UID 按复合键隔离，同源唯一性和同组标签一致性由调用方保证，L05.2 再验证组级条件。

## 评价指标

以下指标在 L06 实施。问题组指标基于筛选前的原始组，公开分母或样本数。零分母报告未定义。证据质量指标只统计有效标注的轨迹，并保留有效标注内真实零召回。实际搜索分母包含返回空结果的搜索，排除 padding。

| 指标 | 统计定义 |
| --- | --- |
| Recoverable Ratio | 可恢复问题组数 / 全部问题组数 |
| Conditional Recoverable Ratio | 可恢复问题组数 / 标注有效的全错问题组数 |
| Evidence Mapping Coverage | 能可靠映射到语料 ID 的标准支持文档条目数 / 待映射的标准支持文档条目数，按问题对标准文档去重 |
| Evidence Recall | 有效标注轨迹的最终召回率均值，含无搜索轨迹 |
| Full Evidence Hit Rate | 最终找到全部支持文档的轨迹数 / 有效标注轨迹数 |
| Zero-Gain Search Ratio | 增量奖励为零的实际搜索次数 / 有效标注轨迹的实际搜索次数 |
| Evidence Gain per Search | 有效标注轨迹的增量奖励总和 / 这些轨迹的实际搜索次数 |
| 不同搜索轮次的累计 Recall | 对同一批有效标注轨迹逐列求累计 Recall 均值，已结束轨迹沿用最后 Recall，无搜索轨迹贡献零 |
| EM given Full Evidence | 完整命中证据且答对的轨迹数 / 有效标注且完整命中证据的轨迹数 |
| 辅助梯度比例 | 相同 Actor 参数上、裁剪前 `‖λ∇L_search‖₂ / ‖∇L_GRPO‖₂`，在同一批和相同累积边界测量 |
| 实际更新预算 | 记录采样轨迹数、保留问题组及轨迹数、实际主/辅助更新 Token 数、优化器步数和 GPU 耗时 |

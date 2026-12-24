# L05 Evidence-aware Advantage 设计

L05.1 和 L05.2 交付独立的 CPU 证据奖励、可恢复组识别与轨迹级 Evidence Advantage。L05.3 交付 Query Token 掩码和搜索轮次映射，并提供默认关闭的生成入口。下文前两节存档旧 E1/E2 候选、权重初值及原实验排序。当前路线先进行 D01/D02 真实诊断，再由用户确认评价器、公式和对照组。旧默认训练路线已标记 Deprecated。[研究说明](PROJECT.md)、[项目计划](../PROJECT_PLAN.md)

## 候选算法与适用范围（历史方案）

在原始 rollout 上按 `(data_source, uid)` 建组。两个候选的辅助项都仅应用于满足以下条件的问题组。

1. 所有轨迹最终答案均答错，以答案正确性（EM）判定。
2. 问题的证据标注有效，所有轨迹使用同一份有效的标准文档集合。
3. 最终轨迹级 Evidence Reward 的组内样本方差严格大于阈值，默认 `1e-8`。
4. 组内轨迹数等于预期 Group Size，且至少有两条轨迹。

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

## 待验证的研究假设与实验对照（历史方案）

- **待验证**。全错组中存在足够多的有效、可恢复样本，最终证据召回差异能提供有用的搜索学习信号。
- **待验证**。等训练预算下，E1 能改善证据检索或答案正确性，E2 的逐轮信用分配能进一步改善证据利用。
- **待验证**。检索完整证据与答对存在可量化的关系。使用 EM given Full Evidence 和检索干预分析，避免由召回率单独推断因果效果。

原计划采用 **A → B → E1 → E2**，其中 A 为 Vanilla GRPO，B 为 SNR Filtering，并在启动 E1 前分析零方差组、可恢复组及映射覆盖。原计划还列出 C（Non-zero Filtering）、D（Random Filtering）、F（Shuffled Evidence Advantage）、检索干预、跨数据集验证、不同 Group Size、重复随机种子与跨模型验证。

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

当前按实际返回的文档 ID 计分，粒度为整篇文档。分数受检索与标注覆盖限制，尚未度量支持句、排序、上下文截断后模型实际可见的证据、证据利用或答案正确性。HotpotQA `supporting_facts` 标题到检索文档 ID 的映射及覆盖率留给 L07 验证。评分只接受已经规范化的 ID 精确匹配。来源间 UID 按复合键隔离，同源 UID 唯一性由调用方保证，组内标签一致性由 L05.2 检查。

## L05.2 可恢复组与轨迹级 Evidence Advantage

对含 `m≥2` 条轨迹的问题组 `q`，分别计算答案奖励和最终证据奖励的样本方差。记 `x_i` 为任一类奖励、`μ_x(q)` 为其组内均值。

```text
s²_x(q) = Σ_i∈q (x_i − μ_x(q))² / (m − 1)
A_e(i)  = (R_e(i) − μ_e(q)) / (sqrt(s²_e(q)) + eps)  若 q 可恢复
A_e(i)  = 0                                        其他情况
```

`variance_threshold` 默认为 `1e-8`，严格比较 `s²_e > variance_threshold`，仅决定组是否可恢复。`eps` 默认为 `1e-6`，仅加在样本标准差之后。允许阈值为零，epsilon 必须为正，两者均须有限。答案全错用二值 EM 全为零判定，答案的零方差按精确零统计。

### 接口与输出

```python
compute_evidence_advantage(
    uids, data_sources, answer_rewards, evidence_rewards, gold_docs, *,
    expected_group_size: int, variance_threshold: float = 1e-8, eps: float = 1e-6,
) -> EvidenceCredit
```

- `uids`、`data_sources` 和 `gold_docs` 为长度 `N` 的行级字段。`answer_rewards` 为 CPU Tensor `[N]`，每条轨迹一个数值型 EM（精确的 0 或 1）。使用 L03 模拟数据时，由调用方沿 Token 维求和得到 EM。
- `evidence_rewards` 为同一批输入计算的 L05.1 `EvidenceRewards`。检查分数的形状、有限性与 `[0,1]` 值域，以及掩码的形状与布尔类型。标注必须每行都标为有效，且精确比较去重后的非空 `gold_docs` 集合。输入的 ID 顺序与重复项不影响集合比较。
- 组级结果按 L03 的首次出现顺序排列，以 `groups.keys` 中的 `(data_source, uid)` 标识。轨迹级结果通过 `groups.rows` 写回原输入行，允许同组轨迹交错。`B` 为本批观察到的组数。

| `EvidenceCredit` 字段 | 形状及类型 | 含义 |
| --- | --- | --- |
| `groups` | `TrajectoryGroups` | 复合 UID、每组原始行号和轨迹总数 |
| `recoverable_group_mask` | `[B]` bool | 可恢复问题组 |
| `recoverable_trajectory_mask` | `[N]` bool | 所属问题组可恢复的轨迹 |
| `answer_reward_variance` | `[B]` float64 | 二值答案奖励样本方差 |
| `evidence_reward_variance` | `[B]` float64 | 最终证据奖励样本方差 |
| `evidence_advantage` | `[N]` float64 | 按组标准化的轨迹级优势 |
| `evidence_rewards` | 原 `EvidenceRewards` | 保留原始逐轮增量 `[N,T]` 和搜索轮次掩码供 E2 使用 |
| `metrics` | Python 字典 | 四项组比例及其计数 |

新增 Tensor 在 CPU 上计算，统计与 Advantage 不建立梯度。E2 沿用 L05.1 的逐轮原始增量。同编号搜索轮次在不同轨迹中可能对应不同 Query，逐轮增量不做跨轨迹标准化。见 [实现](../stable_search/credit_assignment.py)。

### 边界处理和局限

完整性由观察到的组大小与显式的正整数 `expected_group_size` 比较。缺员或超额组仍输出样本方差，掩码为假，优势为零。单成员沿用 L03 的方差填零约定，`G=1` 时也不参与辅助训练。空批的组级和轨迹级新 Tensor 都为 `[0]`，四个比例均为 `None`。缺失、空或组内不一致的证据标注阻止整个问题组进入辅助项。其证据方差仍以传入的最终分数计算，可能含来自 L05.1 的无效标注零占位，只作诊断。

输入分数中的 NaN、Inf、越界值及非二值 EM 会报错。该接口依赖调用方传入同一批、同一顺序的证据奖励与标注。组大小检查无法识别同源 UID 碰撞、重复轨迹或等长字段错位。文档召回差异衡量检索结果，模型对证据的使用及训练效果仍待验证。

手算示例取完整全错组，最终证据奖励为 `[0, 0.5, 0.5, 1]`，均值为 `0.5`、样本方差为 `1/6`。默认设置下该组可恢复，优势为 `[-a, 0, 0, a]`，其中 `a=0.5/(sqrt(1/6)+1e-6)≈1.224742`，组内均值为零。见 [CPU 单测](../tests/stable_search/test_credit_assignment.py) 和 [实验记录](../EXPERIMENTS.md#l052-evidence-advantage-验收)。

## L05.3 Search Action Mask 与轮次映射

### 实际生成与拼接

1. 单轮 Worker 产出带 padding 的原始 `responses`。生成管理器移除为 GPU 整除复制的行，将活跃输出解码并跳过特殊 Token。现有后处理优先截到首个 `</search>`，无该标签才截到首个 `</answer>`，随后重新分词，并将活跃轨迹回填到原始批次行。
2. `postprocess_predictions` 对后处理文本选择首个完整的 search 或 answer 动作。启用跟踪时，`execute_predictions` 返回实际派发的 search 的原始匹配对象。这里复用同一次解析的字符跨度，以及响应重新分词时返回的 `offset_mapping`，因此可直接定位实际进入拼接的 Token。
3. 主循环的搜索按轨迹分别从 0 编号。最终补生成使用 `do_search=False`，旧逻辑仍可能给出 `is_search=1`。该补生成的 Token 一律无搜索轮次。计数使用的是当轮真实派发前的搜索次数。
4. `_update_right_side` 将历史 Response、当前生成和 observation 拼接。真实 Token、`info_mask` 影子及搜索轮次 ID 共用真实 Token 的稳定 padding 排序，再取前缀以限制宽度。当前搜索的结束标签有任意部分被裁掉时，整次 Query 都不赋权。用于下一次生成的 rolling context 有单独的左截断路径。
5. `_compose_final_output` 把两个字段放进 `DataProto.batch`，对齐 `responses` 的 `[N,R]` 坐标。后续重排时须和轨迹、证据奖励同步处理，例如使用 `DataProto.reorder`，或对独立 Tensor 和非 Tensor 字段使用 L03 的 `select_trajectories`。旧 `meta_info.valid_search_stats` 是统计字段，依旧包含补生成的旧动作标志。

Token 拼接和 action 派发入口见 [生成管理器](../search_r1/llm_agent/generation.py)，单轮输出和批次重排见 [架构审计](architecture.md)。

### 接口及边界

```python
from stable_search.action_mask import map_step_rewards_to_query_tokens

output = manager.run_llm_loop(gen_batch, initial_input_ids, track_search_actions=True)
steps = output.batch["search_step_ids"]
query_mask = output.batch["query_token_mask"]
token_rewards = map_step_rewards_to_query_tokens(steps, evidence_rewards)
```

| 字段 | 形状与类型 | 定义 |
| --- | --- | --- |
| `query_token_mask` | `[N,R]` bool | 完整保留且真实派发的搜索 Query Token 为真，是 Response 段 `info_mask` 的子集 |
| `search_step_ids` | `[N,R]` int64 | 真值位置为该轨迹的零基搜索轮次，其余位置为 `-1` |
| `token_rewards` | `[N,R]`，沿用 L05.1 奖励 dtype | 真值位置查 `step_rewards[i, search_step_ids[i,j]]`，其他位置填零 |

`align_executed_searches` 接收本轮已回填的 `[N,R_turn]` Token、同次分词的 `[N,R_turn,2]` 字符区间及真实派发动作。一个 Token 的字符区间须完全位于标签内部，并与发送给检索器的去首尾空白 Query 相交。标签、跨标签边界的 Token、特殊 ID、padding、Think、Information、Answer 以及未派发动作均排除。仅有空白的 Query 不标记。异常嵌入其他角色或结构标签的 Query 即使被旧解析器派发，也没有可标记 Token。

已经派发的搜索保留其真实轮次，即使 Query 为空、搜索结果为空、存在嵌套标签或最终 Response 被截断。两次真实检索中若首次没有可标记 Token，后一次仍映射到轮次 1。用于 L05.1 的文档序列须保留首次检索这一项，检索结果为空时传空集合。只有 Answer 或无实际检索时，所有 ID 为 `-1`、掩码全假。奖励映射检查行数、轮次边界和 `search_valid`，并保留合法的零奖励搜索，供 L05.4 按有效动作计算归约。

跟踪依赖支持字符 offset 的 fast tokenizer，默认生成调用保留原输出字段和分词方式。未带来源信息的最终 Response 无法可靠恢复此映射。L05.3 只做掩码和查表，L05.4 的辅助损失、训练接入及 L07 的真实文档 ID 映射仍待后续阶段。CPU 测试使用内存 tokenizer 和模拟 Worker、检索响应，真实 tokenizer 及实际模型的覆盖率仍待实测。见 [独立模块](../stable_search/action_mask.py) 与 [测试](../tests/stable_search/test_search_action_mask.py)。

## 评价指标

前四项问题组指标已在 L05.2 提供。其余指标在 L06 实施。问题组指标基于筛选前的原始组，公开分母或样本数。零分母报告未定义。证据质量指标只统计有效标注的轨迹，并保留有效标注内真实零召回。实际搜索分母包含返回空结果的搜索，排除 padding。

| 指标 | 统计定义 |
| --- | --- |
| Zero-Variance Ratio | 答案样本方差为零的问题组数 / 全部观察到的问题组数 |
| All-Wrong Ratio | 答案奖励全部为零的问题组数 / 全部观察到的问题组数 |
| Recoverable Ratio | 可恢复问题组数 / 全部观察到的问题组数 |
| Conditional Recoverable Ratio | 可恢复问题组数 / 完整、至少两条轨迹且标注有效一致的全错问题组数，不以证据方差限定分母 |
| Evidence Mapping Coverage | 能可靠映射到语料 ID 的标准支持文档条目数 / 待映射的标准支持文档条目数，按问题对标准文档去重 |
| Evidence Recall | 有效标注轨迹的最终召回率均值，含无搜索轨迹 |
| Full Evidence Hit Rate | 最终找到全部支持文档的轨迹数 / 有效标注轨迹数 |
| Zero-Gain Search Ratio | 增量奖励为零的实际搜索次数 / 有效标注轨迹的实际搜索次数 |
| Evidence Gain per Search | 有效标注轨迹的增量奖励总和 / 这些轨迹的实际搜索次数 |
| 不同搜索轮次的累计 Recall | 对同一批有效标注轨迹逐列求累计 Recall 均值，已结束轨迹沿用最后 Recall，无搜索轨迹贡献零 |
| EM given Full Evidence | 完整命中证据且答对的轨迹数 / 有效标注且完整命中证据的轨迹数 |
| 辅助梯度比例 | 相同 Actor 参数上、裁剪前 `‖λ∇L_search‖₂ / ‖∇L_GRPO‖₂`，在同一批和相同累积边界测量 |
| 实际更新预算 | 记录采样轨迹数、保留问题组及轨迹数、实际主/辅助更新 Token 数、优化器步数和 GPU 耗时 |

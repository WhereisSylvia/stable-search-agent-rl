# L02：Search-R1 源码架构审计

审计日期：2026-12-23（Asia/Shanghai）。源码基线：`bb0c40234ce09c7e49cf9421d74f077475ea623b`，分支 `stable-search`。

本文为 L02 源码快照，保留当时的训练调用链及第 7–10 节的候选插入点。此后 L04 与 L05.1–L05.3 已交付并通过离线验收，最新接入和本地改动查阅 [工程状态](PROGRESS.md#当前状态)。当前研究路线及接入条件见 [研究说明](../../docs/research/RESEARCH_REPORT.md) 与 [项目计划](../PROJECT_PLAN.md)。

本次依据 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 的 L02，用户已明确授权开始源码审计，覆盖 AGENTS.md 中此前“仅 L01”的阶段限制。只新增审计文档、更新进度与检查记录；没有修改训练代码、实现 L03–L05、安装依赖、下载资源或运行训练。下文将源码事实、静态推断和待确认方案分开；验收通过仅代表文档审计完成。

## 1. 审计范围与入口

| 文件 | 核对位置与职责 |
| --- | --- |
| [train_grpo.sh](../../train_grpo.sh) | 根目录启动脚本，实际执行 `python3 -m verl.trainer.main_ppo` |
| [main_ppo.py](../../verl/trainer/main_ppo.py) | `main:105`、`main_task:114`：Hydra、Ray、Tokenizer、Worker、RewardManager、Trainer；`RewardManager.__call__:41` |
| [ppo_trainer.yaml](../../verl/trainer/config/ppo_trainer.yaml) | 默认配置；脚本通过 Hydra 覆盖 |
| [ray_trainer.py](../../verl/trainer/ppo/ray_trainer.py) | `init_workers:550`、`fit:654`、`compute_advantage:123`、`_balance_batch:637`、`_create_loss_mask:854` |
| [generation.py](../../search_r1/llm_agent/generation.py) | `run_llm_loop:220`、检索交互、Token 拼接、`_compose_final_output:321` |
| [retrieval_server.py](../../search_r1/search/retrieval_server.py) | `DenseRetriever`、`load_docs:34`、`retrieve_endpoint:327` |
| [core_algos.py](../../verl/trainer/ppo/core_algos.py) | `compute_grpo_outcome_advantage:111`、`compute_policy_loss:163` |
| [protocol.py](../../verl/protocol.py) | `DataProto` 的 Tensor/非 Tensor 数据对齐、repeat、reorder、chunk |
| [dp_actor.py](../../verl/workers/actor/dp_actor.py) | `_forward_micro_batch:58`、`compute_log_prob:153`、`update_policy:203` |
| [fsdp_workers.py](../../verl/workers/fsdp_workers.py) | Worker RPC、分片、旧/参考策略 log probability、Actor 更新 |
| [vllm_rollout.py](../../verl/workers/rollout/vllm_rollout/vllm_rollout.py) | 单轮采样、`n` 扩展、response padding |
| [rl_dataset.py](../../verl/utils/dataset/rl_dataset.py) | `RLHFDataset.__getitem__:120`，索引来源 |
| [qa_em.py](../../verl/utils/reward_score/qa_em.py) | 答案提取、归一化 EM |
| [tensor_helper.py](../../search_r1/llm_agent/tensor_helper.py) | padding 重排、attention/position mask、活跃轨迹回填 |

计划中的 `train_ppo.py` 在当前工作树不存在；实际对应入口是 `verl/trainer/main_ppo.py`，不新增同名替代文件。另有 `main_ppo_format.py` 与版本脚本，本次不把其格式奖励混入根脚本基线。

根脚本实际为 Qwen2.5-3B（非 Instruct）、B=512、`n_agent=5`、`n=1`（继承默认）、`max_turns=2`、top-k=3、GRPO、state_masking=true、use_kl_loss=true；这些与计划中的正式实验参数不同，均未修改。脚本设置 `DATA_DIR`，实际 parquet 路径却引用 `TRAIN_DATA_DIR`/`TEST_DATA_DIR`，依赖外部环境；本次没有启动脚本验证路径。

## 2. 训练调用链与执行顺序

```mermaid
flowchart TD
    A[train_grpo.sh] --> B[main_ppo.main / Ray main_task]
    B --> C[RayPPOTrainer.init_workers / fit]
    C --> D[DataLoader → DataProto → repeat n_agent]
    D --> E[LLMGenerationManager.run_llm_loop]
    E --> F[ActorRollout Worker → vLLM 单轮生成]
    F --> G[解析 search / answer]
    G --> H[POST /retrieve → 检索文档]
    H --> E
    E --> I[完整轨迹拼接及 info_mask]
    I --> J[完整轨迹 old_log_probs 重算]
    J --> K[uid=index / union / balance]
    K --> L[参考策略 log probability]
    L --> M[Reward → token_level_rewards]
    M --> N[按 UID 计算 GRPO Advantage]
    N --> O[loss_mask → Actor update_policy]
    O --> P[验证 / 保存 / 指标]
```

这是 `do_search=true`、GRPO 的主路径：

1. `main_task` 创建 ActorRollout、RefPolicy 角色映射；GRPO 在 `init_workers` 中不创建 Critic。默认 reward_model.enable=false，不使用学习式 Reward Model。
2. `fit` 可先验证，再从 dataloader 得到 B 个问题，`repeat(n_agent, interleave=True)`；随后 pop 出 input_ids、attention_mask、position_ids 作为 gen_batch。问题答案、数据源、index 等留在原 batch。
3. `run_llm_loop` 只为 active 轨迹采样，GPU 不整除时复制首行补齐并裁掉输出；完成轨迹回填空值，保持原轨迹行号。每轮模型输出解码、截断到 search/answer 结束标签、重新 tokenize。
4. 搜索返回的信息参与下一轮输入；rolling context 左截断到 max_prompt_length，训练用 right_side 独立累积并从右侧截断到该长度。不是完整保留任意长历史。
5. 主循环最多 max_turns 次交互，之后对仍 active 的轨迹再生成一次，`do_search=False`，不再真实检索。因此 max_turns=2 不等于总共仅两次生成，最多三次；最后一次仍可能输出 search，但没有新信息加入。
6. 合成最终 prompts+responses、attention_mask、info_mask。Worker 对完整拼接轨迹重新算 old_log_probs；单轮 Worker 也可能已经重算，但 trainer 使用最终整条轨迹的结果。
7. 搜索分支令 uid=index.copy()，再 repeat(n)，union 最终输出；`_balance_batch` 按长度重排，随后记录 global_token_num。此处现有 `.long()` 转换跳过 old_log_probs，未来新增浮点字段不可提前放到该转换前而未处理 dtype。
8. 计算 ref_log_prob；GAE 分支才计算 values。之后可选 RM，再 RewardManager，得到 token_level_scores。
9. use_kl_loss=true 时直接令 token_level_rewards=token_level_scores；否则 `apply_kl_penalty` 在奖励中减 KL，并优先采用 info_mask。
10. driver 端按 UID 计算 Advantage/returns；GRPO 不更新 Critic。满足 critic_warmup 后，创建 loss_mask，再 Worker.update_actor → Actor.update_policy → backward/optimizer.step。随后验证、保存、指标和日志。

**结论：实际为 Rollout → 完整轨迹 Old Log Prob → Balance → Reference Log Prob → Reward → Advantage → Loss Mask → Actor Update。不能假设 Reward 在 Old Log Prob 之前。** 筛选放在 Reward 之后可减少 Actor 更新量，但按现有顺序不能回收此前生成和 log probability 的开销。

## 3. UID、分组与 DataProto 对齐

### 搜索模式

`RLHFDataset` 从 extra_info.index 读取问题索引；缺失时默认为 0。训练先 interleave 重复 n_agent 次，所以 n=1 且 index 在 batch 内唯一时，N=B×G，G=n_agent。例如两个问题扩展为 `[q0,q0,q0,q1,q1,q1]`，同组 UID 相同。

搜索分支没有新建 UUID；uid 在生成后复制 index。跨数据源局部 index 重复、缺省为 0 或重复问题行可能导致不同问题误合组。[qa_search_train_merge.py](../../scripts/data_process/qa_search_train_merge.py) 对各数据源分别 `map(with_indices=True)` 再 concatenate，没有全局重编号，存在实际可达的碰撞路径；不能把“等 UID”无条件视作“等问题”。是否当前 parquet 包含碰撞未实测。

### 非搜索模式与 n 的差异

非搜索分支在 n_agent 重复后为每一行创建 UUID，再 repeat(n) 对齐 vLLM 多输出；因此该分支 GRPO 组大小由 n 控制，n_agent 副本属于不同 UUID。n=1 时为单成员组，而非 n_agent 个成员的一组。

搜索循环依赖 active_mask 的行数和 `_example_level_pad` 的 assert。vLLM n>1 会把每个 active 输入扩成多行，但 generation manager 没有同步扩展 active 状态；故当前搜索路径应保持 n=1，不能将 N=B×n_agent×n 当作已支持的通用形状。根脚本满足此约束。

### 顺序与同步规则

`_balance_batch` 会打乱相邻关系。GRPO 使用 UID 字典聚合，不依赖连续排列；后续工具必须使用 UID→行索引映射，不能直接 reshape 为 `[B,G,...]`。

DataProto.batch 是 TensorDict（第一维 N），non_tensor_batch 是 dtype=object 的 NumPy 数组（第一维 N）；meta_info 是普通字典，不自动表示每行信息。

- repeat 同步 Tensor 与 non_tensor 字段，但 meta_info 原样传递。
- reorder 同步前两者，不重排 meta_info；chunk 拆前两者，并传递 meta_info；concat 采用首项 meta_info。
- `__getitem__` 返回 DataProtoItem，不可把普通索引操作自动当作完整筛选工具。
- `select(batch_keys=...)` 选择字段，不能替代行筛选；`union` 要求维度和重名字段一致。

未来选择整组后必须统一筛选所有 Tensor 与非 Tensor 字段，保留原 UID；重新 balance 并重建 global_token_num。generation 当前把 turns_stats、valid_search_stats、active_mask 等逐轨迹列表放进 meta_info，balance 已不会自动更新这些列表的对应关系；后续若使用，必须显式迁移或同步，不能据此直接计算逐轨迹证据指标。

### L03 独立分组工具

[分组模块](../../stable_search/group_utils.py) 用 `(data_source, uid)` 区分同号问题。组序号取决于当前输入行序，重排后使用复合键重新对齐。固定组大小由调用方检查；组选择先展开整组的轨迹索引，再同步选择 Tensor 和非 Tensor 字段。奖励统计接受轨迹标量或按 Token 求和的奖励，`correction=0` 为总体方差，`correction=1` 为样本方差。调用方负责上游 padding 口径以及 DataProto 的额外元数据和批大小约束。[CPU 验收](../../tests/stable_search/test_group_utils.py)

旧任务报告可用 `git show 78d963a:docs/l03_group_utils.md` 查阅。

## 4. Reward 与 Advantage

RewardManager 建立与 responses 同形的 float32 零张量。每条轨迹从 attention_mask 计算有效 prompt/response 长度，解码有效 prompt+response，按 data_source 选择 QA EM；在 `valid_response_length-1` 的位置写入标量分数。检索 observation 也在 response 内，Reward 不是逐搜索动作评分；终点不保证一定是模型 answer token（例如截断或未完成轨迹）。若 valid_response_length=0，源码没有专门保护，本次未运行该边界。

qa_em.extract_solution 实际要求整个解码串中至少两处 `<answer>...</answer>` 匹配，取最后一个；这依赖 prompt 里的标签示例。仅有一个完整 answer 会返回 None，得分 0。`compute_score_em` 归一化大小写、标点、冠词和空白，命中任一 ground_truth.target 得 1，否则默认 0。未使用额外搜索成本、证据召回奖励或格式版本入口的奖励。若 rm_scores 存在，RewardManager 会直接返回它，不额外合成 EM。

对组 q，`core_algos.compute_grpo_outcome_advantage`：

- 轨迹标量 s_i 为 token_level_rewards 求和；源码还乘 `(reward != 0)`，对有限值等价于求和，不是有效 token mask。
- 多成员组按 UID 计算均值 μ_q、`torch.std` 默认样本标准差 σ_q（分母 G−1），`a_i=(s_i−μ_q)/(σ_q+1e−6)`。
- 单成员组特例 μ=0、σ=1，故不强制 a_i=0；不能假定“所有零方差组原实现 Advantage 必定为零”而忽略单成员情形。
- a_i 广播到 response 长度并乘 attention_mask 的 response 段，returns 与 advantages 返回同一结果；GRPO 无 value function。

多成员组同奖时 a_i=0；全部答错是其中一类，全部答对也是其中一类。零主策略 Advantage 不意味着整个更新梯度为零：entropy 和独立 KL loss 仍可能产生梯度。若改成奖励内 KL，答案 EM 的零方差与训练 token_level_rewards 求和的零方差也不再等价；后续必须明确过滤统计使用哪种奖励，不能混称。

## 5. 关键 Tensor 形状

以下为搜索 n=1、索引唯一的静态形状约定；不是实测 batch。B=问题数，G=n_agent，N=B×G；P0=数据集固定 prompt 宽度，P=最终 prompts 宽度，R=拼接 response 宽度，S=P+R，A_t=第 t 轮活跃数，V=词表大小。

| 阶段/字段 | 形状及类型 | 说明 |
| --- | --- | --- |
| dataloader input_ids / attention_mask / position_ids | `[B,P0]`，整数 | 左 padding |
| repeat 后 gen_batch | `[N,P0]` | n_agent 扩展；标签同步 |
| initial_input_ids / 最终 prompts | `[N,P]`，整数 | P≤max_start_length；首轮 rollings 起始仍为 gen_batch，不等同仅 initial_input_ids |
| 单轮 active input | `[A_t,P_t]` | rolling context；GPU 补齐时暂扩第一维 |
| 单轮 responses | `[A_t,r_t]` | vLLM 单轮最大 max_response_length；后处理重 tokenize 后宽度可变化 |
| 回填后 responses / observation | `[N,r_t]` / `[N,o_t]` | inactive 轨迹 padding，o_t≤max_obs_length |
| 最终 responses / responses_with_info_mask | `[N,R]`，整数 | 含模型输出和 observation，右 padding，R≤max_prompt_length |
| input_ids / attention_mask / position_ids / info_mask | `[N,S]`，整数 | prompt+response |
| uid / index / reward_model / data_source | 第一维 `[N]`，object 数组 | 嵌套标签可为对象字典 |
| old_log_probs / ref_log_prob | `[N,R]`，浮点 | 给定完整上下文的响应 Token log probability |
| token_level_scores / token_level_rewards | `[N,R]`，float32 或运算结果浮点 | 默认稀疏末位置分数 |
| sequence score / group-normalized scalar | `[N]` | 按 UID 聚合 |
| advantages / returns / loss_mask | `[N,R]` | Advantage 浮点，mask 为 0/1 |
| Actor 当前 log_prob / entropy | `[m,R]` | m 是本地 micro batch |
| 普通前向 logits | `[m,S,V]` → `[m,R,V]` | 切 `-R-1:-1`，对齐下一 Token 预测 |
| remove-padding 输入 / logits | `[1,T]` / `[T,V]` | T=有效 token 总数；序列并行另有分片，回填后返回 `[m,R]` |
| pg_loss / entropy_loss / kl_loss | 标量 | 按选中 Token 全局 masked mean，非先逐轨迹平均 |

R 是整条含检索文本的轨迹宽度，不能误认作单轮 max_response_length=500。根脚本 P≤2048、R≤4096，S≤6144 是拼接宽度上界；rolling input 与输出轨迹分别截断，可能造成部分轨迹训练上下文与生成时窗口不完全相同，属于需后续真实轨迹检查的静态风险。

## 6. 检索 Loss Mask 与 Actor Loss

`generation._info_masked_concatenate_with_padding` 维护两份 response：真实 Token 和把 observation 替换为 pad_id 的影子 Token。两份使用真实 Token 的同一排序索引一起移除中间 padding，保持位置对齐；后续 `_compose_final_output` 对影子调用 `create_attention_mask`，形成 info_mask。

- attention_mask：prompt、模型生成、检索正文/标签、无效动作提示均作为有效上下文，只有 padding 为 0。
- info_mask：模型生成 Token 为 1，所有 observation 和 padding 为 0；prompt 段也有 mask，但 Actor 只取末 R 列。
- state_masking=true 时 `_create_loss_mask` 复制末 R 列到 loss_mask，Actor 用它替换 response_mask。**这是“所有模型生成 Token”的训练 Mask，不是仅搜索动作 Mask。** state_tokens/total 实际计的是 loss_mask 中的 1，不能按名字理解为检索 Token 数。

Advantage 目前按 attention_mask 广播，所以 observation 处可能有非零 Advantage；真正阻止其直接损失的是 Actor 的 loss_mask。attention_mask 不应改成 info_mask，否则模型无法正常看到检索文本。Mask 排除直接损失不表示这些上下文 Token 对后续生成的计算没有影响。

Actor 使用 ratio=exp(log_prob−old_log_prob)，计算 PPO clipped surrogate 的负损失，再减 entropy_coeff×masked_entropy，加 kl_loss_coef×masked_KL（use_kl_loss=true）。三项共用当前 response_mask，因此检索位置均无直接项。最终除 gradient_accumulation、backward、梯度裁剪、optimizer.step。

FSDP Worker 将 ppo_mini/micro_batch_size 除以数据并行规模，再乘 rollout.n；不会自动乘 n_agent。过滤后的样本数须适配 Worker 切分和本地梯度累积，不能只满足“有完整组”。当前 dp_actor.update_policy 中未见按 ppo_epochs 重复的循环；配置默认 1，不能仅修改该参数就宣称执行多轮更新。`masked_mean` 无空 mask 分母保护（见 [torch_functional.py](../../verl/utils/torch_functional.py)），辅助损失不能直接对空搜索 Mask 求均值。

## 7. SNR Filtering 候选插入点（待 L04 实现）

**候选位置：ray_trainer.fit 的 reward/adv 区块，完成答案及证据统计之后、compute_advantage 之前。** 此时完整轨迹、UID、旧策略概率、参考概率均已对齐，能够整组选择；筛选后需重新 balance、刷新 global_token_num 等元数据，然后计算保留组 Advantage 和更新。现有前一次 balance 不能替代筛选后的兼容性处理。

L04 四策略的模块接口可位于计划的 stable_search/rollout_filter.py；本次仅定位，不创建实现：none 保留原路径；snr 使用核对后的累计奖励方差策略；nonzero 去零方差组；random 做可复现的等量组采样。rho=0.8 是计划初值，**本次未查阅 RAGEN-2 原文，未确认 SNR 的排序方向、累计量分母、阈值边界和论文具体公式**，不能把任意 variance 排序标为已复现。

完整组筛选必须在 driver 聚合所有 UID 行，不能在各 rank 各自统计后独立删行；负载均衡之后同组可分散至不同 rank。全零方差、空保留集、并列值、NaN/Inf、单成员、随机种子、分布式整除及尾部不足 mini/micro batch 均需在后续验收中明确策略；本次不代定补样或跳步方案。

## 8. Evidence Advantage 候选插入点（待 L05 实现）

| 数据/运算 | 候选修改边界 | 原因与要求 |
| --- | --- | --- |
| 支持文档标签 | 数据准备、RLHFDataset 非 Tensor 字段 | 当前合并预处理只写 golden_answers 到 ground_truth.target，未保留支持文档标注；不能从答案正确与否伪造证据标签 |
| 检索命中记录 | generation._batch_search / batch_search / execute_predictions | 在 `_passages2string` 丢失结构化字段前，按原轨迹行号、轮次保留文档身份、排名及查询 |
| 服务身份来源 | retrieval_server.load_docs / retrieve_endpoint | 返回 corpus 原始 document 与 score；FAISS 行号未额外附加为统一 document_id，是否 corpus 自带 ID 需核对实际语料 |
| Evidence Reward | reward/adv 区块，新增 evidence_reward.py | 对可靠支持文档集合计算计划中的召回信号，去重和 ID 映射口径待确认；保留为独立浮点字段 |
| 可恢复组与标准化 | compute_advantage 周围，新增 credit_assignment.py | 在所有原始组上识别“全部答错且证据质量有差异”，证据 Advantage 独立按 UID 标准化，不覆盖主 advantages |
| Search Action Mask | generation 后处理/拼接，新增 action_mask.py | 与真实训练 Token、padding 排序、截断同步生成 `[N,R]`；不能把 observation 内 search 字样当动作 |
| 辅助策略损失 | dp_actor.update_policy 及其 select_keys | 显式传入证据 Advantage/Mask，复用当前 log_prob 与 old_log_probs，构建计划中的 λ×L_search；本次不决定未给出的损失细节 |

现有服务响应为 `result[query][rank] = {document: corpus_row, score: ...}`（return_scores=true），generation 只取 document.contents，转成 `Doc k(Title: ...) ...`，未把文档 ID、分数、逐轮检索列表写入最终 DataProto。Doc k 是单次检索中的排名，不是稳定 ID；标题也不能未经验证直接等同 HotpotQA 支持文档身份。

需区分“检索命中”与“模型实际可见证据”：observation 按 max_obs_length 截断，rolling context 和最终训练 response 还会截断；给已被裁掉的文档计证据分可能产生错配。L05/L07 前需明确按原始 top-k、可见文本还是完整支持集合评分。

Search Action Mask 应为主 loss_mask 的子集，只对模型生成且属于搜索动作的 Token 为 1，思考、最终答案、observation、padding 为 0。是否包括 `<search>`/`</search>` 标签、截断标签如何处理、一个输出多个标签时对齐哪次实际执行动作均待确认。当前后处理采用字符串截断再 tokenize，不能未经映射直接复用 vLLM 原始 Token 索引。

未来辅助损失的验收需区分“非搜索位置的辅助直接梯度为零”和“共享模型参数完全不受影响”；前者是计划要求。λ=0、空 Mask、标签缺失、零证据方差与截断边界均需要后续独立测试。本次只审计，不声称梯度验收通过。

## 9. 两机制组合：先识别可恢复组，再过滤

依据计划提出的组合约束，候选数据顺序为：

`完整 rollout → 答案 Reward + 证据统计 → 原始 UID 组的答案方差/证据差异/可恢复标志 → 组合选择 → 同步筛选/再平衡 → 主与证据 Advantage → 主 Mask/搜索 Mask → 两项损失`。

不能先运行 nonzero/SNR 删掉所有答案零方差组，再尝试计算 Evidence Advantage：这些组中正包含研究目标。候选逻辑是分别得到 SNR 保留 UID 集合 S、可恢复 UID 集合 E，再按用户确认的组合规则构建最终集合；例如 S∪E 可避免可恢复组提前丢失，但会增加保留量，**这是待确认方案，不是已冻结算法**。固定预算、集合配额、随机等量对照及有效 token 归一化都应在后续设计时明确，不能悄悄通过删 E 达成 batch 整除。

none 且 λ=0 应保持原基线；SNR+λ=0 应退化为对应 SNR 基线；缺少可靠证据标签的组不能被假定为有可恢复信号。全对零方差组与全错零方差组必须分别统计。按计划同时记录采样轨迹数、保留组/轨迹数、主/辅助更新 Token 数、GPU 耗时，避免把降低更新量误报成总采样效率提升。

## 10. 待确认事项与后续验收边界

1. RAGEN-2 具体原文/版本及 SNR 累计方差公式；L04 核对，不阻塞 L02 源码定位。
2. 多数据源 UID 唯一性方案；当前 parquet 是否碰撞未知。后续修改需单独授权，不能在本次修原代码。
3. 真实 corpus 文档 ID 与 HotpotQA 支持标注映射、可见证据口径；缺可靠标注前不得报告证据奖励已可用。
4. 搜索 Mask 标签边界、辅助损失细节与组合预算规则；本次未冻结算法设计。
5. 过滤后的全空/分布式整除/mini batch 尾部处理，以及逐轨迹 meta_info 迁移。
6. 根脚本模型、路径、组大小、搜索轮数与正式计划不同；进入实际运行前按计划核对，不代表现在需要启动训练。

## 11. L02 文档验收标准

- [x] 计划列出的源码均已追踪，缺失的 train_ppo.py 明确对应到真实入口。
- [x] UID 来源、搜索/非搜索组差异、n_agent/n 约束、重排和数据同步已明确。
- [x] Rollout、Old Log Prob、Reward、Advantage、Actor Update 顺序具有源码定位。
- [x] 关键 Tensor 形状、mask 对齐、样本标准差和单成员特例已列出。
- [x] 检索上下文与直接损失 Mask 区别、Search Mask 缺口已明确。
- [x] SNR/Evidence 插入点与“先识别可恢复组”组合约束已明确；未核对公式和待确认方案显式标记。
- [x] 源码/个人文件保留、Markdown 格式/链接/差异及进度一致性检查通过，实际命令与结果见 [历史工程验收](PROGRESS.md#历史工程验收)。

本次完成静态源码与文档验收；没有模型、检索服务、分布式运行或算法效果的实测证据。下一任务按计划为 L03（模拟 Rollout 与分组工具），本次不实施。

# Stable Search-Agent RL GPU 训练前审计

**NOT READY。** 训练入口当前只支持 Baseline。Filtering、Gold credit 与反事实 IG 有独立的 CPU 或离线实现，IGPO 训练路径缺失。真实 HotpotQA × Wiki-18、实际 Policy/Tokenizer、检索服务及 GPU 更新尚未验收。下面的 Baseline 单步命令用于后续获准的独立冒烟。

## 1. 版本与工作区

审计日期 2026-12-25（Asia/Shanghai）。起始工作区 `git status --short --branch` 仅显示 `stable-search...origin/stable-search`。HEAD、远端跟踪引用、服务器只读 `git ls-remote origin refs/heads/stable-search` 最终返回同一 SHA `660d818197694894d4997fba7cf2481a4ae9c829`。左右提交数 `0 0`，差异为空。沙箱内首次查询连接失败，授权网络下只读查询退出 0。

| 提交 | 内容 |
| --- | --- |
| `660d818`，12-24 22:31 | `experiments/README.md` 和张量学习示例，未修改 Trainer |
| `774a8ac`，12-24 22:22 | 跨版本证据映射、采集、D02.2 评分、离线产物及测试，均随提交 |
| `78d963a`、`19c9fb2` | 台账整合、D01 离线采集与诊断 |
| `bae6509`、`6f99a27`、`2f0b16a`、`faa9c91` | Query 对齐、Gold credit、Gold reward、独立筛选 |

已核对[当前研究路线](research/RESEARCH_REPORT.md)、[计划](../project_docs/PROJECT_PLAN.md)、[历史验收与命令](../project_docs/reference/PROGRESS.md#历史工程验收)、[架构](../project_docs/reference/architecture.md)和[交接](../project_docs/HANDOFF.md)。计划明确把 L05.4/L05.5 训练接入放在真实 D01/D02 诊断之后。缺失在线配置和算法入口属于待交付工作。审计产生的代码、测试和文档均为本地未暂存变更，未提交、未推送。已忽略的 `guides/`、`runs/` 与个人文件保留。

## 2. Wikipedia 与 HotpotQA

- D01.1 [标题映射](../stable_search/evidence_mapping.py)使用 NFC、下划线转空格、空白折叠，优先精确标题，然后允许唯一 casefold 候选。它要求标题唯一行及全语料内唯一的候选文档 ID，任一支持标题失败则题级 Gold ID 为 null。多分段或大小写实体变体可造成漏匹配或同名误配。历史口径只适合标题和文档 ID 诊断。
- D01.2 [跨版本映射](../stable_search/mapping_audit.py)以原始 `(title,sent_id)` 定位 HotpotQA `context` 的原句。正文保留大小写、数字、否定、标点，做 NFC 和空白折叠。标题大小写变体留待审查。重复/冲突的源 context 和标题头有失败记录。精确句边界支持一个或多个见证片段，每片记录语料行号、原类型文档 ID、正文摘要及标准化字符半开区间。跨 Passage 要求同标题、显式连续 `passage_index` 且顺序无歧义。相同正文和顺序去重。相似文本只供复核。连续 chunk 的已知句内边界仍按连续正文检查，原有回归确认避免把后半句误记为完整支持句。
- v2 的 `passage_index` 是可选源字段，行号是扫描定位；均不能直接代替检索索引行号。语料目标范围内冲突 ID 计数是诊断，无法证明全库 ID 唯一。可见性按标题及完整正文见证核对，重复 ID 或 ID 相同但正文错误不能单独构成 Fact Hit。重定向、版本改写、无可靠分段顺序会漏匹配。相同标准化句在同名文章重复出现仍有歧义，须通过版本和原文抽查验证。
- [可见证据](../stable_search/visible_evidence.py)区分 `unmapped/not_audited/mapping_unavailable`、`visibility_unknown`、完整可判定的零命中。返回零文档会记 `returned_documents=0`。新增 `truncated_fact_ids` 列出截至当前轮、完整返回正文足以成为见证但 Actor 可见前缀仍不足的事实。全见证未返回时只能判定本轨迹截至当轮未覆盖，服务错误应单独从作业日志核查。跨轮所有见证齐备时只记一次新增。旧档案缺正文时不能排除截断。
- 缓存核对问题摘要、split（归档提供时）、语料 ID 和规范化版本。在线服务并没有在响应里证明自己使用该语料及索引，必须核验索引与语料的版本、行序和 ID。D01 Prompt 只含问题及模板，Gold 独立放入诊断档案，IG 的 Gold 只作 teacher forcing 目标。v2 Gold 标签只应用于 HotpotQA，D02 真实入口拒绝混入其他数据源。合并训练 Parquet 的各数据源曾复用 `extra_info.index`，甚至缺省为 0，在线分组已改为批内 prompt 位置。历史和离线轨迹继续保持 `(data_source,uid,trajectory_id)`。训练、诊断、评估切分的题文重复及服务实际索引一致性仍需真实数据核验。开放域语料中自然出现答案属于检索任务本身，应排查的是将支持标注、标准答案或验证集记录注入 Prompt、检索建库或训练数据。
- [评估数据脚本](../scripts/data_process/qa_search_test_merge.py)曾将只有 train 的数据写成 `test.parquet` 并标记 test。现只接受已有 test、dev 或 validation，保留真实 split，缺 held-out 时退出。StrategyQA 历史绝对路径仍依赖其本地文件，当前 HotpotQA 命令不使用它。旧 Parquet 需核验来源或重新生成。

**本次证据范围。** 仓库、常用本地数据/模型路径及 HF 缓存未定位到正式 HotpotQA 原始分割、Wiki-18/FAISS、D01 真实档案及匹配 Policy。现有两份 `runs/d02.2-cpu-*/capture.jsonl` 的 manifest 均为 simulated，每份 3×2。真实联合映射率、假阳性率、漏匹配率、数据切分泄漏、索引连通性和真实截断率均未验证。单测覆盖合成 gzip、重复标题/段落、歧义、跨段、版本文本变化、重复文档、空检索及截断。HotpotQA 原始数据设计见论文。[HotpotQA](https://aclanthology.org/D18-1259/)

## 3. 实际数学、数据流与代码位置

### Baseline、Filtering 与 Gold credit

1. [采样与训练主链](../verl/trainer/ppo/ray_trainer.py)的 `_repeat_for_rollout` 在 prompt 扩增前给每个出现位置赋一个批内 UID。Search 路径按 `rollout.n_agent` 生成，要求内部 `rollout.n=1`。检索在 [run_llm_loop](../search_r1/llm_agent/generation.py) 形成 observation，`DataProto.reorder` 统一重排张量和 UID。先取 old/ref logprob，再由 [RewardManager](../verl/trainer/main_ppo.py) 对末段 Actor 生成的有效 answer 计算二值 EM。分数落在该段的最后一个 Actor Token。空 Actor 响应得 0。训练入口默认禁用独立 Reward Model，标准 Baseline 命令用 Actor KL loss，EM 在组内标准化前保持原值。通用配置仍支持显式开启 RM 及 reward-side KL，此时不能作为该 EM 消融配置。
2. `input_ids, attention_mask, info_mask` 为 `[N,P+R]`，`responses, token_level_scores, token_level_rewards, old/ref_log_prob, advantages, loss_mask` 为 `[N,R]`，UID 为 `[N]`。GRPO 取 `r_i=Σ_p M_attention(i,p)r_i,p`，组内 `A_i=(r_i−μ_g)/(s_g+1e−6)`，`s_g` 为样本标准差。同值组和单成员组优势为 0。计算在 no_grad 下，双精度缩放后求方差，拒绝非有限组回报。若采用 reward-side KL，先在 Actor Token 上扣 KL 再做标准化。
3. [Actor](../verl/workers/actor/dp_actor.py)对 `M_actor=info_mask[:,P:]` 有效位置计算 `ρ=exp(logπ−logπ_old)` 和 `L_pg=−mean_M(min(ρA,clip(ρ,1−ε,1+ε)A))`，其后加可配 KL、减熵奖励。[实现](../verl/trainer/ppo/core_algos.py)在求比率前屏蔽无效位置，显式 detach old logprob 与 advantage。空 mask 的有限输入给零损失和零直接梯度。Observation/padding 无直接策略梯度，但 Observation 仍参与后续 Actor Token 的条件上下文。零优势批次仍可能有 KL、Entropy 或优化器动量更新。
4. [独立筛选](../stable_search/rollout_filter.py)先按复合 UID 计算样本方差 `v_g=Σ_i(r_i−μ_g)^2/(n_g−1)`。SNR 排序后保留达到 `ρ×Σ_g v_g` 的最短正方差前缀。并列按稳定复合键。模块还支持 `none/nonzero/random`，随机策略匹配 SNR 组数并用局部种子。全零方差的后三种策略均返回空；RAGEN-2 论文和历史代码的边界细节见项目 L04。当前 Trainer 没有筛选调用。若将独立 EM 筛选排在恢复判定前，全错可恢复组会被丢弃。组合前须在原始完整组上识别可恢复性，再按评审通过的保留与空批策略选择，并在 Driver 筛选后重新保证分布式整除。[RAGEN-2 §3.3 与附录 G](https://arxiv.org/html/2604.06268v1#S3.SS3) [项目 L04](../project_docs/reference/l04_snr_filtering.md)
5. [Gold reward](../stable_search/evidence_reward.py)对每轨迹取 `Recall_t=|Gold ∩ ⋃_{j≤t} D_j|/|Gold|` 和 `Δ_t=Recall_t−Recall_{t−1}`，各为 `[N,T]`，最终 Recall 为 `[N]`。重复文档和重复检索不会重复给分。[Gold credit](../stable_search/credit_assignment.py)只接受完整、全错、Gold 一致且有效并满足 `Var(final_Recall)>1e−8` 的组，返回最终 Recall 的组内标准化 `[N]` 优势和恢复掩码。全正确有搜索差异时该机制依定义不给信号。[Query 对齐](../stable_search/action_mask.py)要求实际派发、完整标签和可信 fast-tokenizer offset，以 `[N,R]` 的轮次 ID（非 Query 为 -1）查找 `[N,T]` 的分值，可映射到同一轮多个 Token。独立查找为逐 Token 复制，无长度归一化，输出已 detach。Query 张量随 rollout 的 padding 排序及截断同行重排。默认 Trainer 不启用 Query tracking。
6. 固定 microbatch 路径先按本 microbatch 的有效 Token 数取平均，再按配置的梯度累积数缩放。长度不同的 microbatch/rank 在整体更新中的每 Token 权重因此可能不同。dynamic 路径重排时同步携带张量，old/ref logprob 恢复原行顺序，但实际 microbatch 数仍使用配置的固定累积因子。筛选后尾批、动态 microbatch、跨 rank 有效 Token 归一化及梯度尺度需形成统一口径并实测。单步 Baseline 保持固定 microbatch 与固定总轨迹数。[DeepSeekMath §4.1](https://arxiv.org/abs/2402.03300)

### 反事实 IG 与 IGPO

- [D02.2 上下文](../stable_search/ig_context.py)从原始问题和 D01 归档重放截至每轮关闭标签的上下文。前序生成段与真实 observation 保持一致，当轮只替换 observation 文本。各变体统一接 `<answer>`，未来生成、回答及完整正文未显示部分不进入上下文。D01 采集是字符级 observation 前缀、HF 生成和专用模板，在线训练则使用 Token 级裁剪、vLLM 和 Parquet prompt。两条路径的 Actor 上下文等价性待真实验证。
- 默认三路 donor 从同档案其他复合题 ID 选取，轮次不晚于目标，空与非空分别匹配，长度窗 `max(16,0.25×候选参照的真实正文 Token 数)`。对整个档案按稳定键排序，每目标用 `(seed,source,uid,trajectory,turn)` 派生局部 PRNG，并优先取不同题、非重复非空正文。属于无放回、受匹配约束的对照，三路样本并不统计独立。不同目标可复用 donor。候选不足时明确无效。同题组排除不等于跨题语义去重，同主题、近重复题、相同答案或重合 Passage 仍可能压低 IG。实际 donor 与真实正文重合比、候选不足率、同一评估 split 与训练集重叠待查。目标题组抽样默认以全错为主，可加混合对照，不能由选中组直接估计总体效果。
- [评分](../stable_search/ig_scoring.py)用 `S(C)=Σ_k log Pθ(a_k | C, a_<k)/|a|`。Answer 位置由字符 offset 和联合分词前缀一致性确定，并核对各变体答案 IDs 与 Query 前缀。输入最后一个目标 Token 不再作为模型输入，预测索引从首个答案 Token 的前一位置开始。右 padding 使用 attention mask，答案不计标签、padding 或特殊 Token。任一变体超预算、答案边界不可靠或非有限，整轮无效并留原因。Backbone 以 `[B,L]` 进入，hidden 为 `[B,L,H]`，只抽取 `[Σ_b |a_b|,H]` 通过输出头为 `[Σ_b |a_b|,V]`。以 FP32 算 `chosen−logsumexp`，用有限值的均值，输出 Python 浮点数。Scorer 为一次加载的本地 Qwen2/Qwen2.5，同版 Policy 的版本字符串与采集 manifest 对比，eval、requires_grad_(False)、inference_mode、无 KV cache。这个离线作业无参数更新。目录实际权重/Tokenizer 文件摘要仍需与版本字符串核对。
- [离线实现](../stable_search/ig_evaluation.py)最终 `IG=S(real)−mean_j S(rand_j)`，单位 nats/答案 Token，可为负。与 IG-Search v1 Eq. 2–3 一致的部分是比较同样的答案条件均值和历史固定。初版论文同训练 batch 交换文档与 refinement，支持多答案评分，并在在线 old policy 上重新评分。论文的轨迹奖励是 F1 和检索/refinement 分，并加入 `α×processed_IG/|Q_t|` 到 Query Token 优势，处理包含 dead zone、负分缩放和 soft clip。本实现只输出诊断 raw IG，单答案、D01 文档交换、冻结离线快照，无在线调制、refinement 或对应训练模式。论文 v2 已撤回，方法比较固定在 v1。[IG-Search v1 §2.2–2.4](https://arxiv.org/html/2604.15148v1#S2.SS2) [撤回记录](https://arxiv.org/abs/2604.15148)
- IGPO §3.2–3.3 用同轨迹相邻状态的 `stopgrad[S(C_t)−S(C_{t−1})]`，与终局奖励分别组内标准化，再按 `G_t=Σ_{k≥t}γ^(k−t)z_k` 传播，把 turn return 给该轮所有生成 Token，屏蔽工具响应。论文另有向量化可见性 Mask。仓库没有 IGPO 的相邻状态打分、回报组装、turn loss 或训练入口，两者没有在线耦合。[IGPO §3.2–3.3](https://arxiv.org/html/2510.14967#S3.SS2)

### 可手算的实测中间值

用实际 `PolicyScorer` CPU toy 前向。真实 + 三反事实的输入为 `[[3,1],[0,1],[1,1],[2,1]]`，形状 `[4,2]`，attention 全 1。每行预测位置 `[0,1]`，目标 `[1,1]`。隐藏向量形状 `[4,2,1]`，值为 `[[3,4],[0,1],[1,2],[2,3]]`；输出头输入 `[8,1]`、logits `[8,5]`。每个隐藏值 `h` 的 logits 是 `[0,h,−h,1,0]`，选 ID 1，因此每 Token 为 `h−log(2+exp(h)+exp(−h)+exp(1))`。例如 `h=0` 时为 `−log(4+e)`。四路平均为 `[-0.148099,-1.479763,-0.779810,-0.358965]`，反事实均值 `−0.872846`，样本标准差 `0.566161`，实际 raw IG `+0.724747`。交换真实与第一反事实得到 `−1.050805`，四路相同得到 0。一次 forward、8 个实际/填充输入 Token、8 个评分答案 Token。变长 padding 的单测另核对 `ids=[[1,2,4],[1,2,3]]`，mask=`[[1,1,0],[1,1,1]]`，仅投影 3 个答案预测位置。

Baseline 端到端 CPU fixture 用真实生成拼接逻辑、模拟检索响应、训练 RewardManager、DataProto 重排、GRPO 与生产 PPO loss。重排后 EM `[0,0,1,0,1,0,0,1]`。张量形状 `[8,264]`，有效 Actor Token 302 个。只有混合组在 `logπ=logπ_old` 时出现非零 outcome 梯度，组优势约 `±0.707106`，86 个 Token 的直接梯度为 `±0.00234141`。另将手算的 `+1,−1` 通过独立 Query 映射接到真实 PPO loss，验证第一轮 Query 上为 `−1/302`、第二轮为 `+1/302`，共 8 个 Token，其他直接梯度为 0。此接线在测试内完成，证明组件可传导和定位，在线 IG 更新仍待实现。Gold 路径同一测试识别 1 个可恢复组，重复搜索的 Gold 增量为 `[1,0]`。[CPU 集成测试](../tests/stable_search/test_pre_gpu_training.py)

## 4. Mode 功能矩阵

| Mode 或组件 | 终局 EM | 筛选 | 检索过程分 | Actor 更新 | 当前入口 |
| --- | --- | --- | --- | --- | --- |
| Baseline | 开启 | 无 | 无 | GRPO，Actor Token 掩码 | `verl.trainer.main_ppo`，`algorithm.mode=baseline`、`adv_estimator=grpo`、`state_masking=true`、`reward_model.enable=false` |
| Filtering-only | 可输入 EM | 独立 L04 | 无 | 无 | `stable_search.rollout_filter.filter_rollouts` |
| IG-Search-only | 归档 EM 选组 | 无训练筛选 | D02.2 raw IG | 无 | `python -m stable_search.ig_evaluation run` |
| IGPO-only | — | — | — | 无 | 未实现 |
| Gold credit 和 Query 对齐 | 输入 EM | 可恢复性诊断 | Gold Recall/增量 | 无 | `credit_assignment`、`action_mask`、D01 分析 |
| Filtering + IG / Gold，IG-Search + IGPO | — | — | — | 无 | 训练组合未实现 |

`algorithm.mode` 非 Baseline 会在启动 Ray 前报错。Hydra 未声明的旧/实验开关通常在解析时报错；使用 `+` 强行新增任意未知键绕开 Hydra schema 后，不能据此宣称模块启用。标准消融应使用明示的 mode 和已审配置。训练记录 resolved config，新增数据抽样与 shuffle 种子及 vLLM engine seed；多进程、GPU 非确定性与 checkpoint/Tokenizer 的真实版本仍须归档验证。D02 保存 seed、输入摘要、代码信息、版本、设备、dtype、评分预算和 donor provenance。

## 5. 分级问题及处理

| 等级 | 发现 | 状态 |
| --- | --- | --- |
| P0 | 复用数据集索引合并异题、缺字段时整批共 UID | 已修。同批 prompt 拷贝前分组，行重排后保持 UID |
| P0 | EM 从 prompt 与检索正文解析标签，空响应可写入列 -1 | 已修。以末段 Actor Token 评分，注入观察与空响应没有奖励位置 |
| P0 | 合并评估数据时可能把 train 写成 test，同时抹掉真实 dev 标签 | 已修并加 CPU Parquet 回归。既有 Parquet 是否受影响待核验 |
| P0 | 首轮可能使用超过 max_start_length 的 Prompt，Actor 重算用截断 Prompt。响应裁剪按标签种类而非第一实际动作 | 已修。采样与训练首轮 Prompt 一致，解码截在首个完整动作；搜索计数排除最终未派发动作 |
| P0 | GRPO 单成员未中心化，奖励极值可能溢出，空策略 mask 导致 NaN | 已修。单组单成员优势 0、分组计算缩放、有限校验、空策略 mask 安全归约，并明确 detach |
| P0 | Filtering、IG-Search、IGPO 与组合训练未接入，无法验证实际恢复或在线 Query-only 梯度 | 本次明确拒绝未知 mode；研究实现待确认。先按 D01/D02 计划验证，保留组与归一化策略另审 |
| P0 | 跨轮滚动裁剪保留尾部，最终训练张量保留起始 Prompt 和响应前缀，长历史可能在采样与重算之间不等价 | 未修。先用预算保证冒烟从不触发历史裁剪，真实 tokenizer 记录实际每轮输入 ID 后再确定通用修复。解码再分词也可能改变原采样 Token，尤其边界/EOS，CPU fixture 仅证实重建张量内部对齐 |
| P0 | 正式资源、分割隔离、检索版本和真实数据效果未验 | 阻塞整体就绪。按第 8 节验证并保存产物 |
| P1 | 顶层脚本的未设训练目录、管道退出状态、未校验模式及种子无显式配置 | 已修脚本输入检查和 pipefail，添加模式与 seed 配置；GPU 复现待实测 |
| P1 | 映射失败和截断未显式区分；Gold cache 可被异源同 UID 消费 | 已补全可见事实的截断诊断、源约束及对照复合 ID。真实 ID 别名、版本漂移和内容近重复仍需核验 |
| P1 | 对照相同正文仍会重复分词，在线成本缺失 | 离线每轮同正文共享编码和 forward，来源分别保留。全局候选扫描、不同上下文的双重分词、排序分桶、吞吐及 GPU 峰值待按实测再决定 |
| P1 | 动态 microbatch、筛选尾批、跨 rank Token 归一化与空批恢复；检索调用失败可能中断作业 | 实际筛选未接入，限定固定预算冒烟。训练检索 HTTP 失败、超时和空返回吞吐仍待检查。若采用动态或分布式筛选，提升为训练上线闸门 |
| P1 | 极端有效 Token 的 PPO 概率比及混合精度下的 forward/backward 尚未压测 | CPU 极值测试覆盖组归一化、非有限奖励拒绝和无效位置的溢出隔离。有效位置的 `exp(logπ−logπ_old)` 仍可能溢出，需在 GPU 冒烟确认 logprob、loss、KL 与 grad norm 有限 |
| P2 | 历史进度摘要存在旧数字，D01 与 Trainer 的统计口径不同 | 历史验收保留，现状和命令以本报告及实验台账为准 |

## 6. CPU 测试与证据

使用本机 `searchr1` 环境的 Python 3.10，PyTorch 2.4.0+cu121、Transformers 4.46.3、Ray 2.40.0、TensorDict 0.5.0、Hydra 1.3.2。无需安装依赖。原默认解释器无 torch，`searchr1` 无 pytest，因此按仓库约定运行 unittest。CUDA 不可用，`nvidia-smi -L` 报操作系统阻止 GPU 访问。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="$HOME/anaconda3/envs/searchr1/bin/python"
"$PY" -B -m unittest discover -s tests -t . -v
"$PY" -B -m unittest -v tests.stable_search.test_pre_gpu_training \
  tests.stable_search.test_mapping_audit tests.stable_search.test_ig_evaluation
"$PY" -B -m verl.trainer.main_ppo --cfg job algorithm.adv_estimator=grpo \
  actor_rollout_ref.actor.state_masking=true
bash -n train_grpo.sh
git diff --check
```

| 验证 | 实际结果 |
| --- | --- |
| 修复前完整 CPU 套件 | 122 项，退出 0 |
| 开发过程 | 单独 Passage 放宽一度触发既有句内断点回归，已撤销。新增集成测试曾在收集阶段导入训练依赖，触发两个离线导入隔离断言，已改为子进程核验 |
| 修复后专项 | 26 项，39.751 秒，退出 0 |
| 最终完整 CPU 套件 | 127 项，53.274 秒，退出 0 |
| Hydra 仅解析 | 退出 0，已核对 Baseline、GRPO、state masking 和两个种子，并用占位资源路径解析完整单步命令 |
| Hydra `algorithm.mode=igpo-only` | 预期退出 1，在 Ray 启动前拒绝 |
| `bash -n train_grpo.sh` 与缺文件负例 | 语法通过；本机执行脚本缺输入 Parquet，预期退出 1，未启动 Python 训练 |
| `python -B -m experiments.step01_tensor_flow` | 退出 0，昨日张量示例全部断言通过 |
| `stable_search.diagnostic_rollout analyze` | 读取 `runs/d02.2-cpu-aa7HLC/capture.jsonl` 及同目录 `mapping.json`，退出 0，复算 3 组 × 2 条的既有模拟档案 |
| 真实资源与 GPU | 未运行。无正式训练、无大资源下载 |

测试覆盖全错但过程分有差异、全对却有搜索与无搜索之别、EM/IG 同值、负 IG、两轮重复搜索、空检索、截断标签、空 mask/空组、极端有限优势与非有限奖励拒绝。真实 tokenizer 长历史的 Token 一致性不在这些合成证据范围内。

未限定目录的 `unittest discover -v` 会扫描生产包，环境缺 Megatron，且生产包导入先于离线隔离检查，因而退出失败。上表的完整 CPU 套件使用仓库约定的 `-s tests -t .`，覆盖所维护的单元测试。

## 7. GPU 成本与可观测性

设有效搜索步数为 `S`，每变体长度为 `L_s`（实际送 Backbone 的输入长度），每批最多 `B`。一般需 `4S` 条上下文，相比只评分真实结果增加 `3S`。无重复且无 OOM 时约 `ceil(4S/B)` 次批前向，模型只加载一次。实际 Token 为各变体长度之和，填充量为各批 `B_i×max L`，内核耗时还随 attention 长度、dtype 和显卡变化。以 24×8 轨迹、平均 2 个有效搜索、平均 1,024 Token、`B=4` 估算，384 步、1,536 上下文、384 次 forward、约 157 万实际输入 Token，其中反事实约 118 万。32×8、每轨迹 3 搜、`L≤8191` 的请求上限为 3,072 上下文、768 批、约 2,516 万实际输入 Token。空返回的相同上下文可共享评分，超长、无 donor 和 OOM 会改变实测分母；OOM 批会分拆重试。

按 30 亿参数的半精度估算，单独 Scorer 权重约 6 GB（约 5.6 GiB）；另有 `B×L×H` 激活、attention workspace 和答案位置 `P_answer×V` FP32 logits。假设 H=2048、B=4、L=8191，一块半精度 hidden 张量约 128 MiB，仅为单块规模。Actor、Reference、vLLM KV Cache、FSDP 通信与 optimizer 的峰值不能从该值推出。每步假设若在线共置一个 Scorer，还需计入其权重与工作区，当前代码没有这种训练实现。实测后可用 `processed_tokens / measured_tokens_per_second` 加模型加载、分词、候选构造与 OOM 重试估计具体时长。当前无 GPU 链路数据，训练时间增量和峰值均未验证，不外推论文报告的百分比。

| 指标 | 现有记录与缺口 |
| --- | --- |
| EM、Reward Mean、Reward Std | Search GRPO rule reward `reward/em`，`critic/score/mean`、`critic/rewards/mean`、`critic/rewards/std`；验证 `val/test_score/<source>` |
| 原始零方差比例及筛选前后组数 | Baseline 新增 `groups/raw_zero_variance_ratio`、`groups/before_filter`、`groups/after_filter`；后两者在 Baseline 相同。独立 L04 有筛选前后数、保留率及方差质量；训练中正信号组数和实际筛选需接入时补 |
| IG mean、variance、分布 | D02 保存逐步原始值、均值、样本 std、范围、分位数和正负零计数。样本 variance 可由 std² 或逐步分数计算。在线指标待实现 |
| 可恢复与实际恢复 | D01 Gold 可恢复组比例，D02 同题同跳 IG 离散度及覆盖。实际恢复组与训练有效组数待接入 |
| 搜索轮数和重复率 | Baseline `env/number_of_valid_search`，D01 有重复 Query/文档比例。Trainer 未记录重复比例 |
| IG 与 EM | D02 保留可按轨迹联接的 EM 和逐步 IG，已有按组类型与新增 Gold 的统计。直接相关系数缺失，需定义轨迹聚合及同题去均值口径。全错/全对组内相关系数未定义 |
| KL、Entropy、Clip Fraction、Grad Norm | Actor `actor/ppo_kl`、`actor/kl_loss`、`actor/entropy_loss`、`actor/pg_clipfrac`、`actor/grad_norm`，GPU 数值未验 |
| GPU memory、评分、Rollout、step | D02 `forward_seconds`、模型加载与评分总时间、峰值已分配/预留显存、padding Token、OOM 次数。Trainer 有 DEBUG 级阶段显存快照和 `timing_s/gen,reward,step`，缺每 worker 阶段峰值汇总，需 GPU 校验 |

## 8. 下次执行顺序与命令

在资源已有且执行获准后，先保存 Git SHA、工作区 diff、Python 依赖、GPU/驱动、模型及 tokenizer 文件版本、训练/验证数据和语料索引摘要。用服务查询核对 top-k、ID 及真实正文与冻结语料一致，并核查训练/评估问题 ID 与标准化题文交集、Parquet 不含注入的答案/证据模板、模型最大位置长度及 GPU 可见。运行 [R01 资源核验](../project_docs/reference/r01_resources.md)。以下环境变量按实际资源填写，输出目录用独立的新路径。

1. 首先在 CPU 扫 256 题，与人工抽查配套。真实采集另生成与其选题规模和种子完全对应的映射，勿假设不同规模的同种子采样必然嵌套。

```bash
CUDA_VISIBLE_DEVICES='' python -B -S -m stable_search.mapping_audit \
  --questions "$HOTPOT_PATH" --corpus "$CORPUS_PATH" \
  --dataset-id "$HOTPOT_ID" --corpus-id "$CORPUS_ID" --split "$DATASET_SPLIT" \
  --sample-size 256 --seed 42 --examples-per-status 10 --output "$D01_AUDIT_256"

CUDA_VISIBLE_DEVICES='' python -B -S -m stable_search.mapping_audit \
  --questions "$HOTPOT_PATH" --corpus "$CORPUS_PATH" \
  --dataset-id "$HOTPOT_ID" --corpus-id "$CORPUS_ID" --split "$DATASET_SPLIT" \
  --sample-size 8 --seed 42 --output "$D01_MAP_8"
```

2. 用已有 Qwen2.5-0.5B-Instruct 快照采集 D01 8×4，以真实 observation 和事实覆盖验收。随后用 3B-Instruct 的 `pilot` profile（64×8）及对应 64 题映射产出正式的先导档案。D02 必须用各档案对应的模型快照，先在 8×4 上验证覆盖与成本，再扩到 64×8。下例变量 `MODEL_PATH`、`MODEL_REVISION` 指向 8×4 的快照，`D01_ROLLOUTS`、`IG_OUT` 为新路径。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m stable_search.capture_rollouts \
  --profile local --batch-size 8 --questions "$HOTPOT_PATH" --split "$DATASET_SPLIT" \
  --mapping "$D01_MAP_8/mapping.json" --model-path "$MODEL_PATH" --model-revision "$MODEL_REVISION" \
  --corpus-id "$CORPUS_ID" --index-id "$INDEX_ID" --retriever-id "$RETRIEVER_ID" \
  --retriever-url "$RETRIEVER_URL" --seed 42 --output "$D01_ROLLOUTS"
CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_ROLLOUTS" --mapping "$D01_MAP_8/mapping.json"
python -B -m stable_search.ig_evaluation run \
  --rollouts "$D01_ROLLOUTS" --questions "$HOTPOT_PATH" --mapping "$D01_MAP_8/mapping.json" \
  --policy-path "$MODEL_PATH" --policy-revision "$MODEL_REVISION" --device cuda --dtype float16 \
  --all-wrong-groups 4 --mixed-groups 2 --n-counterfactuals 3 --seed 42 --batch-size 4 --output "$IG_OUT"
CUDA_VISIBLE_DEVICES='' python -B -m stable_search.ig_evaluation analyze "$IG_OUT"
```

3. 真实接口通过后，在一张获准的 GPU 上单独验证 Baseline 的一个更新。用两个已有的小型 Parquet（每个至少两行，真实模板分词后每条不超过 512 Token）。下例 `512+2×(128+128)=1024` 约束 rolling history，目标是取得一次有混合 EM 的更新和完整指标。若实际组全部同值，仍可测通流程，但需要获准的含非零优势 fixture 再验证 Actor 更新信号。此命令使用 4 条训练轨迹、固定 4/2 mini/microbatch，保留独立的训练日志。可先把 `--cfg job` 附加到同一命令只验证完整配置。顶层 `train_grpo.sh` 仍是原有八卡大批配置。

```bash
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
python -B -m verl.trainer.main_ppo \
  algorithm.mode=baseline algorithm.adv_estimator=grpo reward_model.enable=false \
  "data.train_files=$TRAIN_PARQUET" "data.val_files=$VAL_PARQUET" \
  data.train_batch_size=2 data.val_batch_size=2 data.seed=42 \
  data.max_prompt_length=1024 data.max_start_length=512 \
  data.max_response_length=128 data.max_obs_length=128 max_turns=2 \
  "actor_rollout_ref.model.path=$BASELINE_MODEL_PATH" \
  actor_rollout_ref.actor.state_masking=true actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size=2 \
  actor_rollout_ref.rollout.n_agent=2 actor_rollout_ref.rollout.n=1 actor_rollout_ref.rollout.engine_seed=0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.log_prob_micro_batch_size=2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=2 \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_epochs=1 trainer.total_training_steps=1 \
  '+trainer.val_before_train=false' 'trainer.logger=[console]' trainer.save_freq=-1 trainer.test_freq=-1 \
  trainer.default_hdfs_dir=null trainer.experiment_name=pre-gpu-baseline "retriever.url=$RETRIEVER_URL" \
  2>&1 | tee "$BASELINE_SMOKE_LOG"
```

4. 审阅真实证据覆盖、失败分类、旧/新 logprob 对齐、有效 Token 和非零优势组、梯度与显存峰值。过滤与两种 IG 的训练对照须等对应实现和 CPU 端到端验收通过，再安排 GPU 冒烟与预算复核。任何正式训练保持独立审阅。

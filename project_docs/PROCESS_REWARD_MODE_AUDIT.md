# A01 · Process Reward Mode 完整性审计

基线为用户已验收的 G00 提交 `9ef4e30`，审计日期为 2026-12-25。**真实 Trainer 仅接通 Baseline。** Gold Evidence 和 IG-Search 有离线实现，IGPO 尚无专用奖励或优势实现。G00 的部署准备及历史 CPU 验收见[单卡运行手册](../docs/SINGLE_GPU_BASELINE_RUNBOOK.md#8-g00-cpu-实测清单)。G01–G05 的真实运行是独立验收阶段。

本文的功能矩阵和数据流固定在 G00 提交。后续工作区的可选逐轮元数据及其验收见 [当前工程状态](reference/PROGRESS.md#当前状态)。

## 功能完成度矩阵

“接入”指从生产 Trainer 的配置入口可达 Actor 更新。GPU 验证单列，待接线功能仍按实际实现状态标记。

| Mode | 功能 | 状态 | 实现或证据 |
| --- | --- | --- | --- |
| Baseline | Mode 开关、终局 EM、GRPO、Actor 掩码 | 已完整实现并接入 | [`validate_training_config`、`RewardManager.__call__`](../verl/trainer/main_ppo.py)、[`fit`、`compute_advantage`、`_create_loss_mask`](../verl/trainer/ppo/ray_trainer.py) |
| Gold Evidence | 支持标题／支持句与语料映射、Actor 可见证据 | 已实现，但未接入 | [v1 `audit_mapping`](../stable_search/evidence_mapping.py)、[v2 `audit`](../stable_search/mapping_audit.py)、[`assess_trajectory`](../stable_search/visible_evidence.py) |
| Gold Evidence | 逐轮增量、轮内与跨轮去重 | 已实现，但未接入 | [`compute_evidence_rewards`](../stable_search/evidence_reward.py) 的文档 ID 路径、[`_fact_hits` / `_level`](../stable_search/visible_evidence.py) 的可见支持事实路径 |
| Gold Evidence | 全错可恢复组和轨迹级证据优势 | 已实现，但未接入 | [`compute_evidence_advantage`](../stable_search/credit_assignment.py)。D01 可另按可见 Fact Recall 统计恢复率 |
| Gold Evidence | Query Token 查表 | 已实现，但未接入 | [`align_executed_searches`、`map_step_rewards_to_query_tokens`](../stable_search/action_mask.py) |
| Gold Evidence | Query Length Normalization | 未实现 | 查表把整轮分复制给各有效 Query Token |
| Gold Evidence | Mode 开关、结构化检索到过程奖励、真实 Trainer 接线 | 未实现 | 当前检索结果经 `_passages2string` 成为观察文本。集成夹具手工构造证据 ID，只断言增量和可恢复组 |
| IG-Search | 标准答案似然评分及 Answer Length Normalization | 已实现，但未接入 | [`encode_context`、`PolicyScorer._forward`](../stable_search/ig_scoring.py)，离线单答案 teacher forcing |
| IG-Search | 默认三路随机反事实及 raw IG | 已实现，但未接入 | [`turn_contexts`、`sample_counterfactuals`](../stable_search/ig_context.py)、[`evaluate`](../stable_search/ig_evaluation.py)、[`information_gain`](../stable_search/ig_analysis.py) |
| IG-Search | Dead Zone、Asymmetric Negative Scaling、Soft Clipping | 未实现 | `steps.jsonl` 只写 raw IG 及诊断字段 |
| IG-Search | Query Length Normalization | 未实现 | `_prepare_step` 记录 `query_token_count`，未用它缩放过程分 |
| IG-Search | 有符号过程分到 Query 的直接梯度 | 仅有模拟测试 | [`check_baseline_and_component_gradient_routing_after_reorder`](../tests/stable_search/test_pre_gpu_training.py) 用手算分和独立查表直接调用 PPO loss |
| IG-Search | Mode 开关、在线 scorer、真实 Trainer 接线 | 未实现 | D02.2 是独立归档 CLI。无 old-policy 标准答案评分 worker 调用或 Query 优势调制 |
| IGPO | 初始状态及逐轮状态前缀评分 | 未实现 | 可复用 teacher-forcing scorer。D02.2 只重建实际搜索轮的真／假观察上下文，无初始状态评分与完整 turn 接口 |
| IGPO | 相邻状态信息增益 | 未实现 | 现有 `information_gain` 使用同轮反事实均值 |
| IGPO | 过程与终局奖励独立归一化 | 未实现 | 生产 GRPO 归一化单一轨迹回报。Gold 恢复归一化没有 IGPO 的组内有效 turn 统计 |
| IGPO | Turn-Level Discounted Return、映射到该轮全部 Actor Token | 未实现 | 配置 `algorithm.gamma` 用于 GAE。无 IGPO 回报、全轮 Token ID 或其测试夹具 |
| IGPO | Mode 开关、奖励接口、真实 Trainer 接线 | 未实现 | `compute_advantage` 仅分派 GAE、GRPO |
| 共用验收 | 真实 Policy／Tokenizer 的截断与对齐、在线评分及单步更新 | 需要 GPU 验证 | 各 Mode 接通后用真实检索复核评分／掩码、有限梯度和权重更新。Gold 真实语料的映射覆盖可先在 CPU 验证 |

## 生产数据流与测试证据

- [Hydra 配置](../verl/trainer/config/ppo_trainer.yaml)的 `algorithm.mode` 默认为 `baseline`，入口在 Ray 启动前拒绝所有其他值。G00 [启动器](../scripts/g00_baseline.sh)显式启用 Search GRPO、`state_masking=true` 和 Actor KL，禁用独立 RM。无三种过程模式的配置分支或超参开关。`reward_model.enable` 选择通用 RM 路径，不承载过程模式。
- [`fit`](../verl/trainer/ppo/ray_trainer.py)按批内 prompt 位置赋 UID，扩增采样后以 `DataProto` 合并、重排行字段。[`LLMGenerationManager.run_llm_loop`](../search_r1/llm_agent/generation.py)返回响应及 `info_mask`，`track_search_actions` 默认为 false，Trainer 调用未开启。当前无结构化逐轮文档／可见范围，也未保留用于还原真实逐轮 Policy 输入的状态元数据。old/ref logprob 对已有响应计算。规则奖励从 `reward_model.ground_truth` 读取答案，只在末段最后一个 Actor Token 写 EM，输出 `[N,R]`。随后计算 GRPO 优势并用 `info_mask` 去掉 Observation 和 padding，传给 [`DataParallelPPOActor.update_policy`](../verl/workers/actor/dp_actor.py)。
- Gold 的 [D01 采集](../stable_search/capture_rollouts.py)归档逐轮检索 ID、可见与原始文本，[`analyze_rollout_rows`](../stable_search/diagnostic_rollout.py)读取映射评估。IG-Search 的 [`ig_evaluation run`](../stable_search/ig_evaluation.py)读取 D01 档案、原始问答和同版冻结 Qwen2/Qwen2.5，产出逐轮分数与来源。可配置 `--n-counterfactuals`（默认 3）、长度窗、种子及算力预算，真实档案入口限单一 HotpotQA 分割。两条离线管线均不写训练 Batch。D01 使用 HF 生成、专用 prompt 与字符级观察截断。G00 使用 vLLM、Parquet prompt 和 Token 级观察截断，在线评分需要实际可见前缀。
- [Gold 套件](../tests/stable_search/test_evidence_reward.py)、[映射测试](../tests/stable_search/test_mapping_audit.py)、[恢复测试](../tests/stable_search/test_credit_assignment.py)及 [Query 掩码测试](../tests/stable_search/test_search_action_mask.py)覆盖重复、空检索、缺标注、可见截断、重排和组约束。[IG 套件](../tests/stable_search/test_ig_evaluation.py)用 toy／微型 Qwen2 核对 teacher forcing、三路采样、边界及档案复算。
- [CPU 集成夹具](../tests/stable_search/test_pre_gpu_training.py)使用模拟生成／检索和生产奖励、GRPO、PPO loss 函数。Gold 仅断言重复搜索增量 `[1,0]` 和一个可恢复组。IG 以假定似然生成 `+1/-1`，替换 `EvidenceRewards.step_rewards` 后直接传给 loss，未与终局优势合成。[G00 步数测试](../tests/stable_search/test_g00_deployment.py)调用生产 `fit`，关闭搜索并模拟 Actor 更新与 checkpoint。现有测试没有三种过程模式的完整入口到更新覆盖。

## 当前实际数学公式

- **生产 Baseline。** G00 的轨迹回报为末段答案的二值 EM。令同题组为 $g$，广播到响应的优势为 $A_i=(r_i-\mu_g)/(s_g+10^{-6})$，其中 $s_g$ 为样本标准差，同值组、单成员组给零。Actor 在有效 Token 上求 PPO clipped surrogate 的均值，并使用配置的 KL／熵项。当前没有过程奖励项。[GRPO 与 PPO loss](../verl/trainer/ppo/core_algos.py)
- **Gold Evidence。** 对轨迹的唯一 Gold 单元集合 $G$ 和截至第 $t$ 轮的累计唯一命中 $H_t$，$R_t=|H_t|/|G|$、$\Delta_t=R_t-R_{t-1}$，$R_0=0$。文档版 $H_t=G\cap\bigcup_{j\le t}D_j$，输出 `EvidenceRewards` 的逐轮分和有效轮掩码为 `[N,T]`、最终 Recall 和标注有效性为 `[N]`。空检索轮有效，padding 增量为零，缺标注为掩码零值。可见版按标题或 Fact ID 累积，跨段支持句须完整见证，可跨轮凑齐。映射缺失或可见性未知时可能返回空值。L05.2 的文档版只对完整全错、标注有效且组内一致、$\operatorname{Var}_g(R_{\rm final})>10^{-8}$ 的组返回 $(R_{i,\rm final}-\mu_g)/(s_g+10^{-6})$，其他组为零。独立查表给每个对齐 Query Token 同一份 $\Delta_t$，总分随有效 Token 数变化。
- **IG-Search。** $S(C)=|a|^{-1}\sum_k\log\pi_{\rm frozen}(a_k\mid C,a_{<k})$（nats／答案 Token），$IG_t=S(C_t^{\rm real})-N^{-1}\sum_{j=1}^N S(C_t^{\rm rand,j})$。保留历史和当前 Query，当前观察换成档案 donor，各版本追加相同的 `<answer>`。只计答案正文 Token。评分同时记录反事实样本标准差，$N=1$ 时为空。候选不足、任一变体超长或评分无效则该轮无分。没有稳定化或训练优势公式。
- **IGPO。** 当前无专用数学计算路径。下节公式为论文口径。

## 原论文与项目差异

- **IG-Search v1，式 2–6。** 原文用 rollout old policy、同训练批其他题的「文档＋refinement」对照和多答案别名平均。D02.2 用离线冻结同版快照、单答案及同一档案其他题的观察文本，无 refinement。donor 不晚于当前跳，空／非空匹配，默认长度窗 $\max(16,0.25\,L_{\rm obs})$。按种子无放回采样，优先不同题、去除相同非空正文，不足以凑齐不同题时可从同一 donor 题补不同观察。论文在 F1 与 refinement 检索奖励构成的 GRPO 优势上对 Query 加 $\alpha\,\widetilde{IG}_t/|Q_t|$。$\widetilde{IG}_t$ 依次经过 $|x|<\delta$ 置零、负分乘 $\lambda$、超过 $\eta$ 改为 $\mathrm{sign}(x)[\eta+\log(1+|x|-\eta)]$。论文默认 $\delta=0.5,\lambda=0.1,\eta=3,\alpha=0.3$。项目只有离线 raw IG 和生产 EM 基线。v2 已撤回，方法对照固定在 v1。[IG-Search v1 §2–3](https://arxiv.org/html/2604.15148v1#S2) · [撤回记录](https://arxiv.org/abs/2604.15148)
- **IGPO v2，式 2–7。** 对初始 prompt $C_0$ 与逐轮完整前缀 $C_t$ 评分，用 $r_{i,t}^{IG}=\operatorname{stopgrad}[S(C_{i,t})-S(C_{i,t-1})]$，终轮放 F1／格式惩罚。每题组内把所有有效过程轮放在一起做 z-normalization，终局回报另做一次。再把 $G_{i,t}=\sum_{k=t}^{T_i}\gamma^{k-t}\tilde r_{i,k}$ 分给该轮各生成 Token（含推理和工具调用），屏蔽工具响应。项目可复用单上下文评分和 Actor 掩码，仍缺前缀语义、turn 归属和回报实现。若采用现有 EM 与独立前缀批评分，分别是对论文终局口径与向量化可见性掩码的适配，待确认。[IGPO v2 §2.2、§3.2–3.3](https://arxiv.org/html/2510.14967v2#S3)

## 后续最小开发顺序

| 顺序 | 优先级 | 最小任务与验收 |
| --- | --- | --- |
| 1 | P0 | 确认各模式的奖励口径、无效轮处理及启用条件。统一 Trainer 中过程分接入点和可选逐轮元数据，保留真实可见前缀、执行轮次与行身份。在重排、截断、无搜索下验证对齐，关闭模式时复现 Baseline。 |
| 2 | P0 | 先接 Gold Evidence。用 CPU 真实子集确认映射口径与覆盖。打通检索 ID／可见范围、增量及去重，补 Query 长度归一化，明确缺标注与空 Query 的处理并验证优势已 detach。用真实 Trainer 入口和 CPU fixture 验证同一轮分在不同 Query 长度下总量一致，以及 Query 外辅助梯度为零。 |
| 3 | P1 | 复用 scorer 和前缀元数据接 IG-Search。先用真实归档核验评分与 donor 覆盖，再对同一 rollout policy 评分，补三段稳定化和 Query 长度归一化。手算验收阈值等号、负值、无 donor、无有效 Query 及终局优势合成。 |
| 4 | P1 | 在共享评分基础上接 IGPO。先实现初始及各轮前缀批评分、相邻差分、两套组内归一化，再计算折扣回报并分配到全轮 Actor Token。手算验收不同轮长、无搜索、同值组、终轮位置与 Observation 掩码。 |
| 5 | 验收门槛 | 各模式 CPU 入口验收后，获准时分别执行真实检索与单卡一步，记录 tokenizer 对齐、有效评分率、非零优势、有限梯度、参数更新和资源成本。论文式向量化及组合模式留待单模式验收之后复议。 |

顺序基于先验证低成本证据链，再复用评分接口。算法口径和 GPU 预算待用户确认。既有真实 D01/D02 诊断前置与 A01 的状态同步见[项目计划](PROJECT_PLAN.md)。

## 本次验证

在既有 `searchr1` 环境禁用 CUDA 和 Hugging Face 联网，运行 `python -B -m unittest discover -s tests -t .`，130 项通过，37.607 秒，退出 0。真实数据、检索服务和 GPU 未运行。

实际运行 `python -B -m verl.trainer.main_ppo algorithm.mode=<值>`，分别传入 `gold-evidence-only`、`ig-search-only`、`igpo-only`，三次均在初始化 Ray 前报告 `Unsupported training mode` 并按预期退出 1。

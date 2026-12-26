# Stable Search-Agent RL 项目计划

更新于 2026-12-25（Asia/Shanghai）。研究目标和认可路线见 [研究报告](../docs/research/RESEARCH_REPORT.md)。交接所用版本及资源阻塞见 [交接页](HANDOFF.md)。原任务参数可用 `git show 19c9fb2:PROJECT_PLAN.md` 查阅，既往验收见 [工程状态](reference/PROGRESS.md)。

## 已完成工作与验收范围

| 任务 | 状态及验收 | 实现与复用 |
| --- | --- | --- |
| L01 Git 与环境准备 | 已验收。个人私有仓库与同步已历史核验，GPU 就绪需要单独检查。 | [进度与环境记录](reference/PROGRESS.md) |
| L02 源码审计 | 已验收。完成调用链、分组、张量形状和候选插入点静态审计。 | [架构审计](reference/architecture.md) |
| L03 模拟 Rollout 与分组 | Implemented。27 项 CPU 测试验证分组、方差、异常边界和字段对齐。 | [分组工具](../stable_search/group_utils.py) |
| L04 SNR Filtering | Implemented。四种策略库验收通过，L03–L04 共 55 项 CPU 回归。SNR 采用累计样本方差；真实训练接入和分布式预算待验。 | [筛选模块](../stable_search/rollout_filter.py)、[验收与论文核对](reference/l04_snr_filtering.md) |
| L05.1 Evidence Reward | Implemented。8 项专项 CPU 测试验证 Recall、逐轮去重增量、空返回、padding、缺失标注与行对齐。 | [证据奖励](../stable_search/evidence_reward.py) |
| L05.2 可恢复组与轨迹级优势 | Implemented。10 项专项 CPU 测试覆盖全错完整组、有效一致标注、阈值与组内标准化。默认 `1e-8` 保留为旧 Gold 诊断口径。 | [信用分配模块](../stable_search/credit_assignment.py) |
| L05.3 Query Token Mask | Implemented。5 项 CPU 测试覆盖实际派发动作、offset、截断、重排和逐轮查表。真实 Tokenizer 与模型覆盖待实测。 | [掩码模块](../stable_search/action_mask.py)、[生成入口](../search_r1/llm_agent/generation.py)（跟踪默认关闭） |
| D01.1 训练前离线诊断 | Implemented，离线验收通过。11 项专项测试、89 项历史 CPU 回归及合成文件重分析。真实 HotpotQA、映射覆盖、模型与检索服务闭环均待实测。 | [证据映射](../stable_search/evidence_mapping.py)、[采集](../stable_search/capture_rollouts.py)、[分析](../stable_search/diagnostic_rollout.py) |
| D02.1 离线 E5 评价器 | Implemented，CPU 测试通过。当前暂停证据评价，E5 检索继续服务于 D01。 | `stable_search/e5_relevance.py`、`tests/stable_search/test_e5_relevance.py`、[历史评价协议](reference/diagnostic_experiment.md#历史-e5-离线评价与归档) |
| D02 通用可携带归档 | 原 D02.2 归档、完整组检查、导出和离线复算已实现，保留作 D01／历史评估工具。 | `stable_search/experiment_artifacts.py`、`stable_search/offline_metrics.py`、[数据规范](../docs/research/EXPERIMENTS.md#实验数据规范) |
| D02.2 反事实信息增益评价器 | Implemented，CPU 验证通过，待用户验收。当前可离线评分，真实先导与 IG-Search 训练接入待做。 | [上下文与采样](../stable_search/ig_context.py)、[模型评分](../stable_search/ig_scoring.py)、[离线统计](../stable_search/ig_analysis.py)、[运行入口](../stable_search/ig_evaluation.py) |
| G00 单卡 Baseline 部署准备 | 用户已验收，基线提交 `9ef4e30`。生产入口仅接通 Baseline，真实 GPU 运行按 G01–G05 单独验收。 | [运行手册](../docs/SINGLE_GPU_BASELINE_RUNBOOK.md) |
| A01 三种 Process Reward Mode 审计 | 已完成审计与顺序细化，G00 版本的 130 项 CPU 回归通过。 | [完成度、公式与最小任务](PROCESS_REWARD_MODE_AUDIT.md) |

历史验收使用的提交依次包括 L04 `faa9c91`、L05.1 `2f0b16a`、L05.2 `6f99a27`、L05.3 `bae6509` 和 D01 `19c9fb2`。各阶段 CPU 记录见 [历史工程验收](reference/PROGRESS.md#历史工程验收)。

## 过程奖励 Mode 开发状态

| Mode | 当前状态 | 尚欠验收 |
| --- | --- | --- |
| Gold Evidence | 映射、可见证据、去重增量及可恢复组在离线实现。Trainer 可选记录逐轮检索文档、可见观察 Token 与 Query 位置。 | 真实映射覆盖、文档级可见证据适配、Query 长度归一化、过程奖励与优势接线、GPU 验证。 |
| IG-Search | D02.2 已实现长度归一化的答案评分和默认三路反事实。 | 真实归档先导、稳定化、Query 长度归一化、在线评分及 Trainer 接线、GPU 验证。 |
| IGPO | 可复用答案评分与 Actor 掩码。IGPO 状态评分、优势和 Trainer 分支均未实现。 | 初始及逐轮前缀评分、相邻差分、两路归一化、逐轮折扣、Actor 接线、GPU 验证。 |

待确认的开发依赖顺序为 P0 共用数据契约 → P0 Gold → P1 IG-Search → P1 IGPO → 逐模式 GPU 验收。各模式须先通过对应 CPU 入口验收，并按下节完成依赖的真实诊断与资源确认。[A01 最小开发顺序](PROCESS_REWARD_MODE_AUDIT.md#后续最小开发顺序)

## 近期执行顺序

以下五项诊断均为 P0。D01.3 和 D02 各保留一个任务编号，按先导与正式两个执行节点推进。先完成每批 D01 的映射、采样验收和 Gold 诊断，再用其冻结档案运行 D02。各批配置见 [实验台账](../docs/research/EXPERIMENTS.md#实验配置)，接口见 [诊断运行手册](reference/diagnostic_experiment.md)。

| 顺序与任务 | 目标与状态 | 依赖 | 涉及文件 | 验收标准 |
| --- | --- | --- | --- | --- |
| 1. D01.2 跨版本证据映射与本地采集准备 | 映射与 Actor 可见评估已实现，CPU 验证通过，待用户验收。建议 256 题的真实 CPU 审计与原定 8×4 真实采集均待运行。 | D01.1、用户审阅、可用 HotpotQA 原始分割及 Wiki-18。真实采集另需模型、匹配索引、检索服务与 GPU。 | [映射审计](../stable_search/mapping_audit.py)、[可见证据](../stable_search/visible_evidence.py)、[专项测试](../tests/stable_search/test_mapping_audit.py)、[运行与抽查](reference/diagnostic_experiment.md#v2-语料映射审计)。 | 核对全语料标题／支持句／完整题映射率、歧义、失败和分母。抽查版本改写、分段与可见截断。资源齐备后采集 32 条完整轨迹，核验响应对齐、EM 解析、Fact Recall 覆盖及离线重跑。本地采样阻塞时在远端先导先完成同等接口核验。 |
| 2. D01.3 远端先导 | 在冻结 3B 和开放域检索配置下采集 64×8。 | D01.2 真实映射审计复核、档案检查及 R01 资源核验。 | `stable_search/capture_rollouts.py`、`stable_search/diagnostic_rollout.py`、`stable_search/experiment_artifacts.py`。 | 512 条完整轨迹。核对语料、索引及实际返回 ID，报告映射和可评分覆盖、典型失败、零方差／全错／全对比例、全错有效组 Fact Recall 差异及可恢复率、SNR 保留和总体及混合组内关联。记录解析异常、耗时及配置。覆盖或有效配对不足时标记受限。 |
| 3. D02.2 IG 离线先导 | 复用 D01 先导的 64×8 档案，先评 16～32 个完整组，以全错组为主，可选混合对照。 | D02.2 验收、完整未筛选档案、同版冻结 Policy 和 tokenizer、原始问答和 Gold 映射。 | [运行、统计与回传](reference/diagnostic_experiment.md#反事实-ig-作业与回传)、[专项测试](../tests/stable_search/test_ig_evaluation.py)。 | 核对有效覆盖、第一跳与后续跳 IG、同题同跳差异、N=1/N=3 稳定性、新增 Gold AUROC 及时间、Token、峰值显存。抽查可见内容、反事实来源、失败原因和分母。 |
| 4. D01.3 远端正式诊断 | 目标 256×8，采样规模随资源确定。待资源及规模确认。 | D01 先导、D02 先导的档案与指标审查；冻结采样配置、资源和规模。 | 复用先导的采集、映射与分析模块，登记到 [实验台账](../docs/research/EXPERIMENTS.md#正式诊断)。 | 目标 2,048 条完整轨迹，按获准规模验收。登记真实覆盖率、EM 组比例、Gold 差异、可恢复率与混合组内关联。归档可复分析产物及典型失败，报告正式样本与先导重叠情况。 |
| 5. D02 正式诊断 | 先导通过且规模获确认后，对正式 D01 档案复评 IG。 | D01 正式档案、先导复核、冻结采样与统计口径。 | 复用 D02.2 模块及 [实验台账](../docs/research/EXPERIMENTS.md)。 | 报告覆盖、各跳 IG 分布与稳定性、全错和混合组对照、新增 Gold 证据关系及成本。保存异常与抽查案例。提交审核后决定下一阶段。 |

## 后续开发任务与验收

| 原任务或方案 | 处置与原因 | 依赖及后续验收 |
| --- | --- | --- |
| L01–L04、L05.1–L05.3、D01.1 | 保留验收状态、原实现及测试。Gold 路线保留为参考及额外过程监督基线。 | 对新增调用分别验收真实映射、真实 Tokenizer 覆盖和实际训练数据流。 |
| L05.4 辅助策略损失、L05.5 联合筛选 | 暂缓，先确认评价器可信度与信用分配。既有 Gold 实现仍可复用。 | D01/D02 及用户确认后更新 [L05 设计](reference/l05_evidence_design.md) 和相关 Trainer／Actor 接入。验证 Query Mask 外辅助直接梯度为零、空掩码安全、`lambda=0` 回到相应基线、整组和预算约束。 |
| L06 评价指标 | 保留。D01/D02 优先解决核心诊断指标；F1、搜索成本和梯度等训练指标随正式接入推进。 | 复用 `stable_search/diagnostic_rollout.py` 与 [训练架构](reference/architecture.md)。验收真实分母、未定义值和生成／更新预算，覆盖旧统计口径。 |
| L07 数据准备 | 保留，优先核实 HotpotQA 分割、支持事实、开放域语料及索引；NQ 留作后续单跳评估候选。 | 先审计 [现有数据脚本](../scripts/data_process/qa_search_train_merge.py)；验收训练／诊断／评估切分、无标注注入、语料 ID 映射与可追溯覆盖。 |
| L08 本地最小闭环 | 本地采集验收并入 D01.2；优先复用已批准资源。 | 按 D01.2 验收。小语料若用于接口测试，记录其范围。 |
| R01、R02、R03 远端任务 | R01 审计已获用户验收，远端资源就绪情况待核实。见 [资源清单、容量和检查命令](reference/r01_resources.md)。R02 中现有资源检查服务于诊断；环境准备及 R03 训练冒烟、测速、预实验等待独立授权。 | R01 核验 GPU 可见性及额度、只读资源清单、服务和代码基线；R02 验收版本及服务；R03 在批准的训练配置下归档成功日志、耗时和失败原因。 |
| 正式实验与交付 | 保留四个基本对照及同监督 Reward Shaping。[研究决策归档](../docs/archive/DECISIONS.md)。 | 评价器、奖励与预算获确认后，验收实际 Token 预算、GPU Hours、可复现配置与日志、曲线、消融和失败案例。交付时维护 README、环境复现说明和算法架构资料，基于实测更新项目陈述。[主要实验矩阵](../docs/research/EXPERIMENTS.md#正式训练) |
| 其他扩展与消融 | 暂缓 LLDS、复杂动态筛选、混合评价器、Contrastive E5、多种 IG 变体、检索惩罚与折扣。保留 L04 的 nonzero/random 独立实现；Shuffled Evidence、均匀信用、检索干预与跨模型等在有明确诊断需求时复议。 | 关联核心问题，给出可检验收益和成本，经用户确认后再安排。 |

下一步涉及诊断的数据与资源确认。正式算法、实验组及 GPU 预算有变动时，按 [维护规则](AGENTS.md) 先取得确认。

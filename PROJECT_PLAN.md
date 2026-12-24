# Stable Search-Agent RL — PROJECT_PLAN

## 1. 项目目标

基于 Search-R1，研究多轮搜索智能体强化学习中的训练信号利用效率，复现 RAGEN-2 的 SNR Filtering，并探索 Evidence-aware Advantage。

核心研究问题：当同组轨迹最终答案奖励方差为零时，搜索行为是否仍然存在可利用的证据信号？

候选算法以支持文档召回率构造轨迹级 Advantage（E1）或逐轮证据权重（E2），通过 Search Action Mask 将辅助策略损失直接作用于搜索动作对应的 Token。

总损失：L_total = L_GRPO + λ × L_search。

该方案属于待验证的研究假设，不预设实验结论。

## 2. 开发环境

- 基础仓库：Search-R1
- 开发分支：stable-search
- 本地：WSL Ubuntu 22.04，RTX 3060 6GB
- 已有 Conda 环境：searchr1
- 远端：最多 8×H800，Slurm 调度
- 正式模型：Qwen2.5-3B-Instruct
- 技术栈：PyTorch、veRL、GRPO、Ray、vLLM、FSDP、E5、FAISS

## 3. 第一阶段：本地核心开发

### L01 — Git 与环境准备

- 配置个人 GitHub 私有仓库。
- 保留原作者仓库为 upstream，个人仓库为 origin。
- 检查个人文件、完善 gitignore。
- 记录环境与依赖，建立跨设备同步方式。
- 完成 Harness 初始化。

验收：代码能够安全提交及同步，原始代码和个人文件得到保留。

### L02 — 源码审计

追踪 train_grpo.sh、train_ppo.py、generation.py、retrieval_server.py、ray_trainer.py、core_algos.py、protocol.py、dp_actor.py。

明确：
- UID 创建与轨迹分组。
- Rollout、Reward、Old Log Prob、Advantage 与 Actor Update 的执行顺序。
- 关键 Tensor 形状。
- 检索结果 Loss Mask。
- SNR Filtering 与 Evidence Advantage 的插入位置。
- 两种机制如何组合，避免可恢复问题组被提前删除。

验收：生成 docs/architecture.md，明确源码调用链和修改位置。

### L03 — 模拟 Rollout 与分组工具

使用 B=4、G=4、L=128 的模拟数据，实现 UID 分组、奖励统计、索引转换及 Tensor／非 Tensor 字段同步筛选。

验证轨迹打乱、异常输入及边界条件。

产出：
- stable_search/group_utils.py
- tests/stable_search/mock_rollouts.py
- tests/stable_search/test_group_utils.py

### L04 — SNR Filtering

实现四种可配置策略：
- none：原始 GRPO。
- snr：累计奖励方差筛选。
- nonzero：去除零方差组。
- random：随机等量筛选。

初始筛选阈值 rho=0.8，论文公式与具体实现必须核对原文。

处理全零方差、并列值、随机种子及筛选后 Batch 兼容性。

产出：rollout_filter.py 及对应单元测试。

### L05 — Evidence-aware Advantage

| 任务 | 交付与验收 |
| --- | --- |
| L05.1 | Evidence Reward。计算最终召回率及逐轮增量奖励，输出证据标注与搜索轮次有效性。以 CPU 手算、padding、轨迹打乱及 L03/L04 回归验证。 |
| L05.2 | 可恢复组识别与轨迹级 Evidence Advantage。验证二值 EM、证据有效一致、组完整性、样本方差阈值、组内标准化、组比例和打乱后的行对齐。 |
| L05.3 | Search Action Mask 与搜索轮次映射。复用真实搜索派发和重分词 offset，验证最终 Response 对齐、截断、轨迹重排与逐轮奖励映射。 |
| L05.4 | 辅助策略损失及梯度验证。验证非搜索位置的辅助直接梯度为零、空 Mask 安全以及固定样本下 lambda=0 的基线等价。 |
| L05.5 | SNR 与证据可恢复组的联合筛选。验证先识别后筛选、整组保留、预算和 lambda=0 时回到 SNR 基线。 |

E1 结合 SNR 与组内标准化的轨迹级 Evidence Advantage。E2 结合 SNR 与非负逐轮增量权重，对每次 Query 内的 Token 求平均，再对有效搜索动作求平均。两者的辅助项只应用于完整且至少两条轨迹、全部答错、证据标注有效一致、最终证据奖励样本方差严格大于阈值的问题组。L05.2 默认方差阈值为 `1e-8`，标准化 epsilon 为 `1e-6`。

初始 lambda=0.1。搜索次数惩罚、重复检索惩罚和折扣累计奖励均列为条件触发的后续改进。候选方案、评价口径与待验证假设见 [L05 算法设计](docs/l05_evidence_design.md)。

## 4. 第二阶段：真实数据与本地验证

### L06 — 评价指标

保留 EM、F1、Group Reward Variance、Zero-Variance Ratio、平均搜索次数、重复搜索比例及检索文档重合度。

补充 All-Wrong Ratio、Recoverable Ratio、Conditional Recoverable Ratio、Evidence Mapping Coverage、Evidence Recall、Full Evidence Hit Rate、Zero-Gain Search Ratio、Evidence Gain per Search、不同搜索轮次的累计 Recall、EM given Full Evidence、辅助梯度比例和实际更新预算。口径见 [L05 评价指标](docs/l05_evidence_design.md#评价指标)。

### L07 — 数据准备

处理 NQ、HotpotQA；保留 HotpotQA 支持文档标注；检查文档 ID 映射、训练评估集划分及数据泄露。

缺少可靠证据标注的数据不得直接用于监督式证据奖励。

### L08 — 本地最小闭环

使用 1,000～10,000 篇文档构建小型 E5 + FAISS 索引，使用 Qwen2.5-0.5B 测试 50～100 道问题，保存真实轨迹并验证个人算法模块。

### D01 — 训练前真实 Rollout 诊断（独立任务）

冻结模型与检索配置，测量二值 EM 全错零方差问题组中的证据差异，以及最终证据 Recall 与答案正确性的关联。分析结果用于判断是否继续验证 E1/E2。

| 子任务 | 交付与验收 |
| --- | --- |
| D01.1 | 审计本地模型、数据、检索语料与索引、GPU。实施 supporting_facts 到实际检索 ID 的映射审计、独立 CPU 分析和合成数据手算回归。报告真实资源缺口并提供可复分析的轨迹格式和采集配置。 |
| D01.2 | 可选本地 Qwen2.5-0.5B-Instruct，B=8、G=4。保存 32 条真实轨迹，抽查检索 ID 和 EM 对齐并离线重跑全部指标。 |
| D01.3 | 远端 Qwen2.5-3B-Instruct，先 B=64、G=8，再 B=256～512、G=8。核实完整开放域语料、索引对应关系和证据映射覆盖，归档冻结配置、轨迹、指标及案例。 |

指标、数据要求、命令、验收及资源待办见 [D01 诊断实验](docs/diagnostic_experiment.md)。本任务只运行推理和离线统计。

## 5. 第三阶段：远端训练

- R01：服务器资源、网络及 Slurm 审计。
- R02：同步代码、配置环境、准备模型及数据、启动检索服务。
- R03：3～5 批冒烟测试、12 批测速、30 批预实验。

所有大规模下载及训练须征得用户同意。

## 6. 第四阶段：正式实验

初始参数：
- 模型：Qwen2.5-3B-Instruct
- GPU：4×H800 起测
- NQ、HotpotQA 各 10,000 个训练问题
- Batch Size：32 个问题
- Group Size：8
- 最大搜索次数：3
- Top-k：3
- Learning Rate：1e-6
- PPO Epoch：1
- Rollout Batches：约 300
- rho：0.8
- lambda：0.1

根据预实验调整并冻结正式配置。

实验优先级：

P0：
- A：Vanilla GRPO。
- 分析：零方差组及证据差异统计。
- B：SNR Filtering。
- E1：SNR + 轨迹级 Evidence Advantage（验证研究动机后执行）。
- E2：SNR + 逐轮增量证据权重（在 E1 后执行）。
- 评估：检索干预及跨数据集验证。

P1：
- C：Non-zero Filtering。
- F：Shuffled Evidence Advantage。
- 等训练预算对照，按实际更新 Token 数和优化器步数匹配。
- 均匀信用分配对照，固定搜索动作集合和轨迹证据权重总量，对照 E2 的逐轮信用分配。

P2：
- D：Random Filtering。
- 不同 Group Size、重复随机种子、跨模型验证。

核心实验路线为 A → B → E1 → E2。各候选的收益均为待验证假设。

记录实际采样轨迹数、保留组和轨迹数、主/辅助更新 Token 数、优化器步数及 GPU 耗时。

## 7. 第五阶段：项目交付

- 完整代码与 README。
- 环境复现说明。
- 算法架构图。
- 训练曲线与消融实验。
- 成功及失败案例分析。
- 基于真实结果更新简历。
- 面试知识与项目答辩准备。

## 8. 执行规范

按任务编号依次推进，不擅自改变研究方向。

优先使用 CPU 和模拟 Tensor 验证算法，再进行真实模型训练。

保留 Search-R1 原有架构，新增功能通过配置控制。

每项任务完成后运行测试、更新 PROGRESS.md、记录真实实验结果并进行 Git 版本管理。

不得虚构实验结果，不得将未经验证的功能标记为验收通过。

详细分析写入项目文档，聊天回复仅汇报核心结论、问题及下一步。

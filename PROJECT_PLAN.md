# Stable Search-Agent RL — PROJECT_PLAN

## 1. 项目目标

基于 Search-R1，研究多轮搜索智能体强化学习中的训练信号利用效率，复现 RAGEN-2 的 SNR Filtering，并探索 Evidence-aware Advantage。

核心研究问题：当同组轨迹最终答案奖励方差为零时，搜索行为是否仍然存在可利用的证据信号？

个人算法方案：基于支持文档召回率构造辅助 Advantage，通过 Search Action Mask 将辅助策略损失直接作用于搜索动作对应的 Token。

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

实现：
- 支持文档 Evidence Reward。
- 全部答错但证据质量存在差异的问题组识别。
- Evidence Advantage 组内标准化。
- Search Action Mask。
- 辅助策略损失。
- 与 SNR Filtering 的组合机制。

验证：
- 非搜索位置的辅助损失直接梯度为零。
- lambda=0 时退化为对应基线。
- 空 Mask、缺失标注、标签截断及零方差等边界情况。

产出：evidence_reward.py、credit_assignment.py、action_mask.py 及对应测试。

## 4. 第二阶段：真实数据与本地验证

### L06 — 评价指标

实现 EM、F1、Group Reward Variance、Zero-Variance Ratio、Recoverable Ratio、Evidence Recall、完整证据命中率、平均搜索次数、重复搜索比例及检索文档重合度。

### L07 — 数据准备

处理 NQ、HotpotQA；保留 HotpotQA 支持文档标注；检查文档 ID 映射、训练评估集划分及数据泄露。

缺少可靠证据标注的数据不得直接用于监督式证据奖励。

### L08 — 本地最小闭环

使用 1,000～10,000 篇文档构建小型 E5 + FAISS 索引，使用 Qwen2.5-0.5B 测试 50～100 道问题，保存真实轨迹并验证个人算法模块。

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
- E：SNR + Evidence Advantage（验证研究动机后执行）。
- 评估：检索干预及跨数据集验证。

P1：
- C：Non-zero Filtering。
- F：Shuffled Evidence Advantage。

P2：
- D：Random Filtering。
- 不同 Group Size、重复随机种子、跨模型验证。

核心实验路线：A → B → E。

记录实际采样轨迹数、保留样本数、更新 Token 数及 GPU 耗时，避免不公平比较。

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

# 研究决策与历史索引

当前研究陈述见 [研究报告](../research/RESEARCH_REPORT.md)，当前配置及运行结果见 [实验台账](../research/EXPERIMENTS.md)。

| 决策 | 原因与追溯 |
| --- | --- |
| 2026-12-24 · 将搜索价值评价和选择性信用恢复设为核心问题，保留 SNR 对照。撤下 A → B → E1 → E2 的默认顺序、固定 `lambda=0.1` 及旧 NQ/HotpotQA 联合训练规模。 | 先检验真实组的证据差异和评价器，再决定奖励公式与组合方式。以 HotpotQA 为主，按生成 Token 对齐，实际更新开销另记。原讨论见 `git show 78d963a:docs/RESEARCH_LOG.md` 与 `git show 19c9fb2:PROJECT_PLAN.md`。 |
| 2026-12-24 · 先审计 Gold 和采集完整轨迹，再离线验证候选评价器。最初选冻结 E5，随后暂停 E5 证据评分并转向反事实 IG 先导。 | 同档案可复用，支持逐步复核。E5 仍用于检索，历史评分及归档仍可复算。Gold 保留作诊断参照与显式标注监督基线。早期决定见上述研究日志，跨版本证据及 IG 实现见 `774a8ac`。 |
| 旧 L08 默认本地采样 50–100 题及新建小索引方案退出。 | 本地最小接口核验并入真实轨迹工作，优先复用用户批准的资源。小语料只作接口及部署验证。 |
| 暂缓 L05.4/L05.5、LLDS、复杂动态筛选、Contrastive E5、混合评价器、多种 IG 变体、检索惩罚等扩展。 | 保留独立实现与消融资料。依据真实诊断并经用户确认后复议。旧 E1/E2 公式、均匀信用对照和预算口径见 `git show 9ef4e30:project_docs/reference/l05_evidence_design.md` 的前两节。 |
| 2026-12-25 · 审计 Baseline、Gold Evidence、IG-Search、IGPO 的实现与入口。 | 开发依赖顺序和待确认设计见 [模式审计](../../project_docs/PROCESS_REWARD_MODE_AUDIT.md)。该顺序服务于逐模式验收。 |

旧研究说明、混合实验台账和交接快照可用 `git show 9ef4e30:project_docs/PROJECT.md`、`git show 9ef4e30:project_docs/EXPERIMENTS.md`、`git show 9ef4e30:project_docs/HANDOFF.md` 查阅。更早的验收和失败回溯见 `git show 78d963a:EXPERIMENTS.md` 与 `git show 78d963a:PROGRESS.md`。早期 v1 标题映射和采集命令见 `git show 9ef4e30:project_docs/reference/diagnostic_experiment.md`。上游说明、论文 BibTeX、模型资源和性能曲线见 `git show 9ef4e30:README.md`。上游实验与多机操作记录分别见 `git show 9ef4e30:docs/experiment_log.md` 和 `git show 9ef4e30:docs/multinode.md`。

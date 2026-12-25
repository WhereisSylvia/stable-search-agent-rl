# 项目进度

- G00 单卡部署准备见 [运行手册](../../docs/SINGLE_GPU_BASELINE_RUNBOOK.md)。审计修复及部署增量等待用户确认，真实 GPU 操作和验收尚未开始。
- Baseline CPU 审计、修复和启动命令见 [GPU 训练前审计](../../docs/PRE_GPU_AUDIT.md)。整体为 NOT READY，真实资源验收及实验模式训练接入仍待完成。
- L01–L04、L05.1–L05.3、D01.1 已通过相应工程验收；R01 资源审计已获验收。历史详见 `git show 78d963a:PROGRESS.md`。
- D02.1 评分器和 D02.2 产物与分析流程在当前工作区，5 项 D02.2 专项与 101 项全量 CPU 回归通过，压缩包解包后可离线复算。待用户验收及同步。真实 HotpotQA、真实 E5 评分和资源开销均待验证。
- 接手所需资源、基线与命令见 [交接](../HANDOFF.md)，任务依赖见 [项目计划](../PROJECT_PLAN.md)，实验与工程证据见 [实验台账](../EXPERIMENTS.md)。

### L03–L04 联合演示

- [演示脚本](../../experiments/demo_rollout_filter.py) 复用 CPU 模拟数据、UID 分组、样本方差统计和四种筛选策略。输出原始形状、轨迹回报、保留组和行级字段映射。
- 演示运行成功，实测结果与手算一致。现有 55 项 CPU 单元测试全部通过，命令和结果见 [EXPERIMENTS.md](../EXPERIMENTS.md)。

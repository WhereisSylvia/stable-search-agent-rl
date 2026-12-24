# 远端 Claude 交接

更新于 2026-12-24（Asia/Shanghai），分支 `stable-search`。当前可用算法基线为 `19c9fb277e0e712fbd97b826961cd98533fe97ca`。交接文档所在提交由 `git log -1 --format=%H -- HANDOFF.md` 查询，当前检出提交由 `git rev-parse HEAD` 查询。

## 当前状态

- L01–L04、L05.1–L05.3 和 D01.1 已完成各自的工程验收。R01 资源审计获用户验收，远端资源仍待核实。
- D02.1 独立评分器和测试在原工作区尚未提交，等待用户验收与单独同步。文件为 `stable_search/e5_relevance.py` 和 `tests/stable_search/test_e5_relevance.py`。原工作区含它们时通过 7 项专项测试和 96 项 CPU 回归。仅检出交接提交时，以现有 89 项 CPU 测试为准。
- 下一步核实远端资源及 D01 v1 档案契约。采集器已有 Query、文档 ID 和生成输出；逐轮完整正文、问答、实际注入内容仍要按诊断协议补齐或验证可由固定源文件逐字还原。通过接口核验后做 D01 先导，再使用同批冻结轨迹做 D02 评分。真实诊断、排序比较和耗时测量均待运行。
- 阻塞资源包括已冻结的 Qwen2.5 和 E5 快照、带 Supporting Facts 的 HotpotQA 分割、同一行序的 wiki-18 与 FAISS 索引、GPU/Slurm 配额及检索服务。先复用已获许可的资源。大规模下载、正式训练及 L05.4/L05.5 等待用户确认。

## 接手检查

```bash
git status --short --branch
git rev-parse HEAD
git log -1 --format=%H -- HANDOFF.md
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -t .
python -B -m stable_search.diagnostic_rollout --help
python -B -m stable_search.capture_rollouts --help
```

必读 [工作规则](AGENTS.md)、[研究说明](docs/PROJECT.md)、[实验台账](EXPERIMENTS.md) 和 [任务计划](PROJECT_PLAN.md)。远端只读检查、目录变量和数据校验见 [R01 资源审计](docs/r01_resources.md)，映射、采集、复分析及 E5 的命令见 [诊断运行手册](docs/diagnostic_experiment.md#配置与运行命令)。D02.1 同步后可运行 `python -B -m stable_search.e5_relevance --help`。

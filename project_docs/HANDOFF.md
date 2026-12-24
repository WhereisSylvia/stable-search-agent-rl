# 远端 Claude 交接

更新于 2026-12-24（Asia/Shanghai），分支 `stable-search`。历史 D01.1 算法基线为 `19c9fb277e0e712fbd97b826961cd98533fe97ca`。交接文档所在提交由 `git log -1 --format=%H -- project_docs/HANDOFF.md` 查询，当前检出提交由 `git rev-parse HEAD` 查询。

## 当前状态

- L01–L04、L05.1–L05.3 和 D01.1 已完成各自的工程验收。R01 资源审计获用户验收，远端资源仍待核实。
- D01.2 已纳入本分支并通过 CPU 测试，待验收。独立审计生成 v2 映射缓存。真实轨迹的 Fact Recall 依赖该缓存与 Actor 可见文本。建议先用远端现有 HotpotQA 与 Wiki-18 完成 256 题 CPU 审计和人工抽查。[命令及回传清单](EXPERIMENTS.md#d012-真实映射审计)
- D02.2 IG 已纳入本分支并通过 CPU 测试，待验收。暂停 E5 证据评价，E5 用于检索，D01 继续使用 Gold 诊断。既有 ZIP 归档可用于历史评估复算。
- D01.2 审计复核后采集完整 64×8 D01 档案。从同档案选择 16～32 个完整组，优先全错，按需加入混合组。用采集时的 Policy 和 tokenizer 验证第一跳效果、覆盖、N=1/N=3 稳定性、Gold 关系和成本。[远端命令及必传产物](EXPERIMENTS.md#d022-反事实信息增益先导)
- 待核实已有 Qwen2.5 Policy 和 E5 检索快照、带支持事实的 HotpotQA 分割、同一行序的 Wiki-18/FAISS、GPU/Slurm 及服务。拿到 D01 档案后，IG 作业从本地读取快照和档案。大规模下载、正式训练及 L05.4/L05.5 等待用户确认。

## 在另一台电脑克隆并运行 CPU 测试

以下命令适用于 Linux 或 WSL，使用有权访问私有仓库的 GitHub 账号及 Python 3.10。CPU 测试从仓库根目录直接运行，使用合成数据和微型模型。[PyTorch 2.4.0 安装说明](https://pytorch.org/get-started/previous-versions/#v240)

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git --hostname github.com
git clone --branch stable-search https://github.com/WhereisSylvia/stable-search-agent-rl.git
cd stable-search-agent-rl
git rev-parse --short HEAD

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 tensordict==0.5.0 transformers==4.46.3 requests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m unittest discover -s tests -t .
```

预期显示 `Ran 122 tests` 和 `OK`。已有兼容环境可从激活环境和运行测试开始。使用 GPU 采集或评分时，另参照 [Linux CUDA 环境快照](../environment/searchr1-pip-freeze.txt)与 [IG 作业命令](EXPERIMENTS.md#远端-ig-作业与回传)。

## 接手检查

```bash
git status --short --branch
git rev-parse HEAD
git log -1 --format=%H -- project_docs/HANDOFF.md
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -t .
python -B -S -m stable_search.mapping_audit --help
python -B -m stable_search.diagnostic_rollout --help
python -B -m stable_search.capture_rollouts --help
python -B -m stable_search.ig_evaluation --help
```

必读 [工作规则](AGENTS.md)、[研究说明](PROJECT.md)、[实验台账](EXPERIMENTS.md) 和 [任务计划](PROJECT_PLAN.md)。远端只读检查、目录变量和数据校验见 [R01 资源审计](reference/r01_resources.md)，D01 采集入口见 [诊断运行手册](reference/diagnostic_experiment.md#配置与运行命令)。用 `python -B -m stable_search.experiment_artifacts --help` 查看通用归档入口。

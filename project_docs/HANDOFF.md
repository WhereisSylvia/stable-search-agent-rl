# 开发交接

## 接手路径

1. 查阅 [仓库约定](AGENTS.md)，运行下方 Git 检查。历史 G00 基线为 `9ef4e30`。交接时以实际 HEAD 和工作区差异为依据，保留本地的 Gold 元数据改动及模式审计。
2. 打开 [工程状态与验收](reference/PROGRESS.md) 和 [任务依赖](PROJECT_PLAN.md) 确定当前入口。生产训练走 [训练前审计与调用链](../docs/PRE_GPU_AUDIT.md)，过程模式查 [功能矩阵](PROCESS_REWARD_MODE_AUDIT.md)，原始调用链和张量形状查 [架构审计](reference/architecture.md)。
3. 真实诊断先看 [研究计划与配置](../docs/research/EXPERIMENTS.md) 和 [资源审计](reference/r01_resources.md)，再用 [诊断运行手册](reference/diagnostic_experiment.md) 核验现有资源、精确映射缓存及采集档案。单卡部署和已知环境阻塞见 [部署手册](../docs/SINGLE_GPU_BASELINE_RUNBOOK.md) 与 [工程状态](reference/PROGRESS.md#当前状态)。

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

历史安装示例基于 Python 3.10。测试数量随版本变化，记录实际退出状态和结果。GPU 采集或评分参照 [CUDA 环境快照](../environment/searchr1-pip-freeze.txt) 与 [诊断手册](reference/diagnostic_experiment.md)。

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

用 `python -B -m stable_search.experiment_artifacts --help` 查看通用归档入口。

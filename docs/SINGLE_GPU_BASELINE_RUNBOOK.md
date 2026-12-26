# G00 单卡 GPU Baseline 部署手册

**G00 交付范围为 CPU 侧准备。** 历史审计基线为 `660d818197694894d4997fba7cf2481a4ae9c829`。审计修复及 G00 增量已收入 `9ef4e30`，云端核对方法见第 3 节。整体 [PRE_GPU_AUDIT](PRE_GPU_AUDIT.md) 仍为 **NOT READY**。单卡 Baseline 有明确的执行路径，GPU 启动与更新尚未实测。训练保持全参数 Qwen2.5-3B-Instruct。

执行顺序为批准提交 → 低价 Ampere 配置环境及可选无卡准备 → 保存私有系统盘镜像并单独迁移素材 → 启用 80GB 单卡并执行预检 → 启动小库 CPU 服务 → 验收 G01/G02 → 执行一次 G03 并验证权重 → 保存产物并关机。全库切换、G04 和 G05 都安排在前置验收通过后。

## 1. G00 历史审阅与提交

起始暂存区为空。复核了 Source UID、末段 Actor EM、评估 split、首轮 Prompt、截断、GRPO/空掩码、模式守卫、种子和离线指标。G00 增量补齐 3B 的 8×4 采集入口、全 CPU 检索、批内 Observation 前缀裁剪、Trainer 精确步数和更新显存/步数指标。新增回归使用合成文本和模拟 Worker/索引。提交为 `9ef4e30 fix: harden audited GRPO baseline and prepare single-GPU deployment`。

待审阅文件清单

| 范围 | 文件 |
| --- | --- |
| 文档 | `docs/PRE_GPU_AUDIT.md`、`docs/SINGLE_GPU_BASELINE_RUNBOOK.md`、`project_docs/reference/PROGRESS.md` |
| 数据与入口 | `scripts/data_process/qa_search_test_merge.py`、`scripts/g00_baseline.sh`、`train_grpo.sh` |
| 搜索 | `search_r1/llm_agent/generation.py`、`search_r1/search/retrieval_server.py` |
| 研究与采集 | `stable_search/action_mask.py`、`stable_search/capture_rollouts.py`、`stable_search/ig_context.py`、`stable_search/ig_evaluation.py`、`stable_search/visible_evidence.py` |
| 训练 | `verl/trainer/config/ppo_trainer.yaml`、`verl/trainer/main_ppo.py`、`verl/trainer/ppo/core_algos.py`、`verl/trainer/ppo/ray_trainer.py`、`verl/utils/reward_score/qa_em.py`、`verl/utils/torch_functional.py`、`verl/workers/actor/dp_actor.py`、`verl/workers/fsdp_workers.py`、`verl/workers/rollout/vllm_rollout/vllm_rollout.py` |
| 测试 | `tests/stable_search/test_g00_deployment.py`、`tests/stable_search/test_ig_evaluation.py`、`tests/stable_search/test_mapping_audit.py`、`tests/stable_search/test_pre_gpu_training.py` |

用 `git status --short --branch`、`git diff --stat`、`git diff --check`、`git ls-files --others --exclude-standard` 复核。清单只包含代码和文本。增量依文件类型、大小及常见凭据格式检查。个人目录、既有忽略产物及本地凭据未加入清单。CPU 实测与限制见第 8 节。

## 2. 单卡配置和显存

- 仓库内 vendored veRL `0.1` 使用 Ray 2.40.0、vLLM 0.6.3、PyTorch 2.4.0+cu121、FlashAttention 2.6.3、Transformers 4.46.3、TensorDict 0.5.0。FSDP 来自 PyTorch。CUDA 驱动支持 12.1 且 FlashAttention 扩展能运行是启动条件。FSDP Actor 即使关闭 remove-padding 也要求 FlashAttention 2。[固定依赖](../environment/searchr1-pip-freeze.txt)
- `nnodes=1,n_gpus_per_node=1,TP=1,SP=1,n=1` 满足全部 mesh 和分组整除条件。`2 prompts × n_agent 2 = 4` trajectories，mini=4、micro=1、old/ref logprob micro=1，固定 batch 每个 Trainer step 恰好一个 Actor optimizer step。Train 和 Val Parquet 仍各需至少 2 行。`max_start 384 + 2×(128 generation + 192 observation)=1024` 保持滚动历史在预算内，末轮最多再生成 128 Token。准备数据时分别用真实 Tokenizer 核对初始 Prompt ≤384。
- Ray 的一个 GPU Bundle 共置 Actor+Rollout 和 Reference。GRPO 无 Critic，`reward_model.enable=false`，使用 Actor KL loss。FSDP 有 world_size=1 分支，vLLM 走 `dummy_hf` 加完整参数同步。单 rank 走 NO_SHARD，无法兑现多卡分片的节省。vLLM rollout 阶段同步 Actor 权重，按阶段释放 vLLM 权重/KV，Reference 从 CPU 调入执行 logprob。静态路径可行，FlashAttention、单 rank FSDP 保存、Reference 卸载及旧 vLLM 驱动组合均属 GPU 实测门槛。[FSDP Worker](../verl/workers/fsdp_workers.py)
- 估算按约 3.09B 参数。Actor FP32 主权重约 11.5 GiB，梯度约 11.5 GiB，FP32 AdamW 两个动量合计约 23 GiB。BF16 计算副本、Reference 或 vLLM 权重各约 5.8 GiB。Actor 更新活跃期仅基础权重、梯度和动量约 46 GiB。再计 BF16 缓冲、完整词表 logits、激活、AdamW foreach 暂存及碎片，暂按 **55–76 GiB** 规划，峰值可能超出 80 GB。vLLM `gpu_memory_utilization=0.30` 是其缓存规划参数，并非全进程显存上限。Checkpoint 由 FP32 Actor 导出，按约 12.4 GB/份预留。
- 首轮采用 Reference 参数卸载、gradient checkpointing、每次一个 microbatch 样本、vLLM eager 和释放缓存；Actor 参数、梯度和 optimizer offload 保持关闭。仓库的手动 Actor/optimizer offload 在更新前重新搬回 GPU，能降低阶段间占用，更新峰值仍需实测。若更新期 OOM，先降低响应/观察预算并重新核验完整训练配置及数据流。若生成期 OOM，记录 vLLM 初始化或 KV 预算失败，分别调小上下文和并发。整条路径保留 FP32 主权重、全参数和原模型。单卡方案在降低预算后仍 OOM 时判定该环境不可行。

## 3. B01 实例选型、SSH 与后续安装

### 3.1 创建前核对

| 项目 | 下单前核对 |
| --- | --- |
| 准备实例 | 普通按量容器，1 张 RTX 3090 24GB，优先选与目标 80GB 同地区的主机。建议 8 vCPU、32 GiB RAM，供大型 wheel 解包、CPU 数据处理及小库准备。常规小库素材和安装缓存先用默认数据盘，核对剩余空间后再决定是否扩容。 |
| 目标实例 | 普通按量容器，1 张完整 A800 80GB 或 A100 80GB，建议至少 8 vCPU、64 GiB RAM，供 CPU 检索、Reference 参数卸载、Ray 和 checkpoint 导出。 |
| 镜像 | 官方 **PyTorch → 2.1.0 → Python 3.10（Ubuntu 22.04）→ CUDA 12.1**。以创建页实际组合为准，这是镜像底座。若缺货，选 Ubuntu 22.04 x86_64 的 Miniconda 基础镜像及支持 CUDA 12.x 的宿主驱动，项目依赖仍按同一锁文件安装。 |
| 目标数据盘 | 小库路线预留至少 **85 GB 可用空间**，创建时建议选 100 GB 档并确认挂载到 `/root/autodl-tmp`。按模型、数据、中间文件和约 12.4 GB/份的导出权重规划，迁移体积较大时按实测上调。完整 Wiki-18 自建检索建议独立 CPU 主机，且 ≥128 GiB RAM、200–250 GB 可用盘，见第 5 节。 |
| 费用 | 记录两张卡的创建页报价、无卡时数、两块扩容盘费用、镜像及共享存储费用，按第 7 节从同一 ¥100 预算扣除。以控制台确认实时报价和库存。优先在无卡或低价实例完成安装和数据准备，按第 3.5 节安排迁移，缩短 80GB 开机时间。 |

[AutoDL 镜像](https://www.autodl.com/docs/base_config/) · [单卡资源分配](https://www.autodl.com/docs/env/) · [公开卡价](https://www.autodl.com/) · [计费规则](https://www.autodl.com/docs/price/)

小库单卡配置使用全参数 Qwen2.5-3B-Instruct、GRPO、每次一个 microbatch 样本和 Reference 卸载。单 rank FSDP 走 NO_SHARD，估算更新峰值 **55–76 GiB**，80GB 有机会运行，vLLM 权重同步、初始化及 CUDA 临时缓冲仍可能 OOM。若两款 80GB Ampere 卡均无库存，可比较 **H800 80GB**，或控制台有货时比较 **H100 80GB**。两者是 Hopper，GPU 预检中的 `(8, 0)` 是 Ampere 专用判据。另行获准后要按 `(9, 0)` 核验并实测旧 vLLM、xFormers、FlashAttention 和 NCCL，费用也需重新计算。A100/A800 40GB、L40/L40S 48GB 和 24/32GB 消费卡低于当前显存估算，适合 SSH/部署练习，维持相同训练条件时应等 80GB 卡。[NVIDIA GPU 计算能力](https://developer.nvidia.com/cuda-gpus)

### 3.2 控制台和 VS Code 操作

1. 登录 AutoDL → **算力市场／租用实例** → **按量计费** → 选同地区有目标卡的机房 → 选 RTX 3090 **1 卡** → 选第 3.1 节官方基础镜像与数据盘。在订单页核对规格与价格，确认后才点创建。实例创建后通常会自动开机并开始计费。创建 80GB 目标实例时改选私有镜像，见第 3.5 节。[快速开始](https://www.autodl.com/docs/quick_start/)
2. 实例运行后，在 **控制台 → 容器实例 → SSH** 复制形如 `ssh -p PORT USER@HOST` 的登录指令。`USER` 常为 `root`，以控制台为准。只需提供这条指令即可开始配置。密码只在本地 SSH 提示中输入，或使用 AutoDL 登记的公钥认证。首次连接先核对 SSH 主机指纹。[AutoDL SSH](https://www.autodl.com/docs/ssh/)
3. 在本机 Windows 版 VS Code 安装或启用 Microsoft 的 **Remote - SSH**。`Ctrl+Shift+P` → `Remote-SSH: Add New SSH Host...` → 粘贴实际登录指令 → 选 Windows 用户的 `%USERPROFILE%\.ssh\config`。把生成的 `Host` 改成 `autodl-search-r1-b01`，保留真实的 `HostName`、`User` 和 `Port`。当前工作区终端在 WSL，WSL 的 `~/.ssh/config` 与 Windows 的文件各自独立。用 VS Code 的 `Remote-SSH: Open SSH Configuration File...` 核对它实际使用的文件，保留已有 SSH 条目。[AutoDL VS Code 指南](https://www.autodl.com/docs/vscode) · [Microsoft Remote SSH](https://code.visualstudio.com/docs/remote/ssh)
4. 在 Windows PowerShell 先运行 `ssh -o ConnectTimeout=10 autodl-search-r1-b01 "hostname; id -un"`。成功后在 VS Code 选择 `Remote-SSH: Connect to Host...` → `autodl-search-r1-b01` → `Linux`。核对左下角的 SSH 主机名，在 VS Code 远程终端用下方命令验收。首次连接可能需要部署 VS Code Server。当前 VS Code Server 要求 Linux kernel ≥4.18、glibc ≥2.28 和 libstdc++ 的 `GLIBCXX_3.4.25` 或更新符号，旧 Ubuntu 18.04 镜像可能出现 SSH 成功但 VS Code 失败。[Microsoft Linux 要求](https://code.visualstudio.com/docs/remote/linux)

手工配置时，用控制台的实际值替换模板中的示例主机、用户名及端口。目标卡实例使用新别名 `autodl-search-r1-b01-80gb`，分别保留两个实例的 SSH 条目。

```sshconfig
Host autodl-search-r1-b01
    HostName instance.example.invalid
    User root
    Port 12345
```

SSH 成功后，在**远程**终端运行下列只读检查。`nproc` 和 `free` 可能显示与租用配额不同的值，遇到这种情况用控制台和 cgroup 限额交叉核对。`nvidia-smi` 输出中的 CUDA 版本是驱动支持的上限，项目的 CUDA runtime 在环境安装后用 `torch.version.cuda` 核验。[NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

```bash
hostname
id -un
cat /etc/os-release
uname -mr
getconf GNU_LIBC_VERSION
nvidia-smi -L
nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap,mig.mode.current --format=csv
nvidia-smi
nproc
lscpu
free -h
cat /proc/self/cgroup
for limit in /sys/fs/cgroup/{cpu.max,memory.max,cpu/cpu.cfs_quota_us,cpu/cpu.cfs_period_us,memory/memory.limit_in_bytes}; do
  if [[ -r "$limit" ]]; then
    printf '%s: ' "$limit"
    cat "$limit"
  fi
done
df -hT / /root/autodl-tmp /dev/shm
findmnt -T /root/autodl-tmp
```

B01 需分别记录准备机和目标机报价及规格，确认两台实例的 VS Code 远程终端和挂载可用。GPU 型号、显存、驱动、正常 CPU/RAM 配额在对应 GPU 开机模式验收。无卡模式的 `nvidia-smi` 失败符合预期。

2026-12-25 用户从目标机 SSH 终端实测 Ubuntu 22.04.3、单张 A800-SXM4-80GB（81920 MiB，MIG 关闭）、驱动 580.126.09、`nproc=18`、`/dev/shm=60G`、系统盘可用约 30G，`/root/autodl-tmp` 已挂载且可用约 50G。`free` 所示 1.0 TiB 尚未由 cgroup 或控制台确认是实例配额。控制台显示可扩容 0GB，按第 3.6 节执行现有两盘方案。VS Code、实例 RAM 配额、固定环境与 GPU 算子待验收。

### 3.3 固定依赖与 GPU 架构

RTX 3090 为 `sm_86`，A800/A100 为 `sm_80`。NVIDIA 在同一主版本内支持低 minor 的 cubin 向高 minor 运行，`sm_80` 可覆盖 `sm_86`，只有 `sm_86` cubin 或 `compute_86` PTX 的产物不能反向供 `sm_80` 使用。[NVIDIA 计算能力](https://developer.nvidia.com/cuda/gpus) · [A800 规格](https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-pcie-gpu) · [Ampere 二进制兼容性](https://docs.nvidia.com/cuda/ampere-compatibility-guide/)

| 组件 | 迁移依据与验证 |
| --- | --- |
| Torch `2.4.0+cu121` | 本机 wheel 的编译列表同时包含 `sm_80`、`sm_86`，C++ ABI 为 `False`。两端固定使用官方 cu121 pip wheel，并用 `torch.version.cuda == "12.1"` 检查。 |
| vLLM `0.6.3` / xFormers `0.0.27.post2` | vLLM 该版本默认 Linux CUDA 12.1 wheel，要求 Torch 2.4.0，覆盖两卡的计算能力。本机 xFormers wheel 自报 `8.0+PTX`，且编译 Torch 为 `2.4.0+cu121`。Baseline rollout 选 XFORMERS。两卡各自实测 `vllm._C` 算子和 xFormers attention。 |
| FlashAttention `2.6.3` | 锁定 Linux x86_64、CPython 3.10、`cu123torch2.4cxx11abiFALSE` 且带 SHA256 的预编译 wheel。上游 2.6.3 的 Ampere 构建显式生成 `sm_80`，上游列出 A100 和 RTX 3090。已核对本机安装来源记录的 SHA256 与锁文件一致，无卡隐藏 GPU 时可导入。`cu123` 标签与 Torch 的 cu121 并存，仍需在两卡运行 BF16 前向和反向确认链接与内核。 |
| 源码扩展与 JIT | 首选预编译 wheel。若另行批准从源码构建，使用与锁定 Torch/ABI 相符的 CUDA toolkit、nvcc、编译器和足够的 RAM，并限并行。采用 PyTorch 扩展默认编译规则的项目显式设 `TORCH_CUDA_ARCH_LIST="8.0;8.6"`。FlashAttention 2.6.3 等传入自身 `-gencode` 的项目由其构建脚本决定目标，分别核对编译日志，必要时用 `cuobjdump --list-elf` 和 `--list-ptx` 检查产物。每张卡独立生成 Triton、Torch 扩展和 CUDA JIT 缓存。 |

两端优先选宿主驱动原生支持 CUDA 12.3 或更高（例如 Linux `545.23.06` 或更新）。较旧的 CUDA 12.x 驱动可能有小版本兼容，但 PTX JIT 等仍可能失败。驱动由 AutoDL 主机提供，镜像复用后重新核对。遇到 `undefined symbol`、`no kernel image` 或驱动报错，先查 ABI、架构、驱动和加载到的 CUDA 库，再按固定版本重验。[PyTorch cu121](https://pytorch.org/get-started/previous-versions/#v240) · [vLLM 安装说明](https://docs.vllm.ai/en/v0.6.3/getting_started/installation.html) · [vLLM 固定依赖](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/requirements-cuda.txt) · [FlashAttention 2.6.3 构建](https://github.com/Dao-AILab/flash-attention/blob/v2.6.3/setup.py) · [CUDA 12.3 驱动](https://docs.nvidia.com/cuda/archive/12.3.0/cuda-toolkit-release-notes/index.html)

### 3.4 目录布局与安装档期

| 位置 | 内容与迁移方式 |
| --- | --- |
| 系统盘 `/opt/search-r1/g00`、`/opt/search-r1/repo` | Conda 环境与同一绝对路径的批准代码 checkout，随私有系统盘镜像保存。`pip install -e .` 指向 checkout，迁移后路径须一致。`findmnt -T` 和 `readlink -f` 核验两个目录均在系统盘。可在 `/opt/search-r1/` 保存经过检查的版本清单。 |
| 数据盘 `$G00_ROOT=/root/autodl-tmp/search-r1-g00` | `models/` 存 Qwen/E5 快照；`data/` 存 raw、Parquet、语料和与其配对的 FAISS 索引；`hf/` 存可选的 Hugging Face 缓存；`logs/`、`runs/` 存校验、运行日志和 checkpoint；`conda-pkgs/`、`pip-cache/`、`cache/` 可按需复用或重建。素材与校验清单单独迁移。 |
| 可选共享盘 `/root/autodl-fs` | 同地区做公共中转，训练前复制到目标本地数据盘。迁移模型时优先用包含实际权重的固定快照目录。若使用 HF 缓存中的相对链接，一起迁移 `snapshots` 与 `blobs`，并在目标检查链接可读。迁移资料前核查文件存储配额与费用。 |

无卡模式公开配置为 **0.5 核、2 GB、¥0.10/h**。Python/pip、小型依赖、CPU FAISS、仓库 editable 安装和 `pip check` 不需要 GPU。Torch/torchvision、vLLM、xFormers、FlashAttention 和 CUDA runtime 的**预编译 wheel**也可下载及安装，资源瓶颈是依赖解析、解包和磁盘空间。无卡模式优先做已授权的顺序下载、轻量检查及复制准备，重型 wheel 解包或 Conda 求解卡住时转回 3090 或可用的较大内存 CPU 机器。GPU 驱动和 CUDA 内核验收需要真实 GPU。大型源码编译需要匹配工具链和较高 CPU/RAM，明确编译目标后可以在 CPU 上编译，运行验证留在真卡。HotpotQA raw JSON 解析与 E5/FAISS 小索引构建优先用 3090 实例的 CPU/RAM；全库按第 5 节的独立 CPU 规格准备。[AutoDL 无卡模式](https://www.autodl.com/docs/save_money/) · [实例磁盘布局](https://www.autodl.com/docs/env/) · [文件存储](https://www.autodl.com/docs/fs/)

获准后先从已授权的私有 GitHub 分支克隆到 `/opt/search-r1/repo`，核对批准 SHA 和干净工作区。先验 G00 基线记录为 `9ef4e30996943db390ea0e3da5a38d22c7e85595`，本轮及其他本地改动须以最终批准 SHA 为准。已有合格环境可复用。以下命令从仓库根目录执行。避免把 Git/HF 凭据、私钥或带 token 的历史记录写入将保存的系统盘和将复制的数据目录。

```bash
set -euo pipefail
export G00_ROOT=/root/autodl-tmp/search-r1-g00
export HF_HOME="$G00_ROOT/hf"
export PIP_CACHE_DIR="$G00_ROOT/pip-cache"
export CONDA_PKGS_DIRS="$G00_ROOT/conda-pkgs"
findmnt -M /root/autodl-tmp
mkdir -p "$G00_ROOT"/{models,data,runs,logs} "$HF_HOME"
df -h /opt/search-r1/repo "$G00_ROOT" /dev/shm
free -h

conda create --prefix /opt/search-r1/g00 --copy python=3.10.22 pip=24.3.1 -y
conda activate /opt/search-r1/g00
findmnt -T "$CONDA_PREFIX"
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.0 torchvision==0.19.0
python -m pip wheel --no-deps --no-build-isolation --no-binary=:all: \
  --wheel-dir "$G00_ROOT/wheelhouse" antlr4-python3-runtime==4.9.3 pyairports==0.0.1
python -m pip install --only-binary=:all: --find-links "$G00_ROOT/wheelhouse" \
  -r environment/searchr1-pip-freeze.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install --no-deps --only-binary=:all: faiss-cpu==1.8.0.post1
python -m pip check
python -m pip freeze > "$G00_ROOT/logs/cloud-pip-freeze.txt"
```

`antlr4-python3-runtime==4.9.3` 和 `pyairports==0.0.1` 在 PyPI 仅发布源码包，经上述步骤构建同版本的纯 Python wheel。已有对应 wheel 可复用。其余依赖沿用 `--only-binary=:all:`，避免静默编译 CUDA 扩展。基线依赖继续按锁文件，包含 Ray 2.40.0、Transformers 4.46.3、TensorDict 0.5.0 与仓库内 veRL 0.1。[固定依赖](../environment/searchr1-pip-freeze.txt)

### 3.5 控制台迁移与目标卡验收

1. 在 RTX 3090 装好固定环境后，执行下方预检的 `prepare` 阶段。得到 BF16、FlashAttention、vLLM 和 xFormers 正常的记录后关机。若计划下载获准素材，可通过 **更多 → 无卡模式开机**，用第 4–5 节的路径准备。CPU 密集步骤可在关机前用准备机的正常配额完成。关机后 GPU 不保留，无卡模式同账号只支持同时运行一台。[无卡模式](https://www.autodl.com/docs/save_money/)
2. 在准备机关机后选 **更多操作 → 保存镜像**，等待私有镜像状态就绪。记录镜像名、批准代码 SHA、环境版本和镜像容量。镜像包含系统盘上的环境与代码，素材另行迁移。确认系统盘上无待共享的登录凭据，镜像保持私有。[保存镜像](https://www.autodl.com/docs/save_image/) · [镜像计费](https://www.autodl.com/docs/price/#镜像计费)
3. 优先在同地区按量创建 A800/A100 80GB 实例，镜像选择 **我的镜像／私有镜像**。在准备机的 **更多操作 → 跨实例拷贝数据** 中选目标实例并复制数据盘；或提前把需要的素材放到同地区文件存储，再复制到目标数据盘。若只能跨地区，仍可尝试私有镜像，数据盘按平台指引经 SCP 或已授权的网盘转移。创建前确认目标盘容量、覆盖行为、迁移时是否须开机及费用。若平台支持先关机再拷贝，优先选此方式；若须登录传输，按账号无卡限制安排两端，尽量让付费运行的一端是 3090。在目标准备好前保留源数据盘。[同地区迁移](https://autodl.com/docs/migrate_instance_2/) · [跨地区迁移](https://www.autodl.com/docs/migrate_instance/) · [文件存储](https://www.autodl.com/docs/fs/)
4. 获取新的 SSH 指令和主机指纹，按第 3.2 节连接。核对 CUDA 驱动、整卡显存、CPU/RAM 配额、实际磁盘挂载及 `/dev/shm`。核对批准 SHA、`CONDA_PREFIX`、`python -m pip check` 和准备机版本清单。用源盘生成的 SHA256 清单校验模型 shard、tokenizer、问答、Parquet、索引与对应语料，检查 HF 缓存链接可读，复用现有素材。校验失败时优先从源盘补拷所缺文件。通过后用 `target` 阶段执行下方 GPU 预检。B01 至此关机并核对费用，正式运行另行授权。完整 vLLM 权重同步留到 G03。

两台主机分别进入同一工作目录和 Conda 路径。准备机保留 `B01_STAGE=prepare`，目标机改为 `B01_STAGE=target`。每次 GPU 检查建议封顶 5 分钟，保存各自结果。

```bash
set -euo pipefail
cd /opt/search-r1/repo
conda activate /opt/search-r1/g00
export G00_ROOT=/root/autodl-tmp/search-r1-g00
export B01_STAGE=prepare
findmnt -M /root/autodl-tmp
export TRITON_CACHE_DIR="$G00_ROOT/cache/$B01_STAGE/triton"
export TORCH_EXTENSIONS_DIR="$G00_ROOT/cache/$B01_STAGE/torch-extensions"
export CUDA_CACHE_PATH="$G00_ROOT/cache/$B01_STAGE/cuda"
mkdir -p "$G00_ROOT/logs" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH"
nvidia-smi | tee "$G00_ROOT/logs/nvidia-smi-$B01_STAGE.txt"
timeout 5m python -B - <<'PY' | tee "$G00_ROOT/logs/gpu-preflight-$B01_STAGE.log"
import importlib.metadata as meta
import os
import tempfile
from pathlib import Path

import ray
import torch
import torch.distributed as dist
import vllm._C
from flash_attn import flash_attn_func
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from vllm import _custom_ops as vllm_ops
from xformers.ops import memory_efficient_attention
from verl.third_party.vllm import vllm_version

expected = {"ray": "2.40.0", "vllm": "0.6.3", "transformers": "4.46.3",
            "tensordict": "0.5.0", "flash-attn": "2.6.3", "xformers": "0.0.27.post2"}
for package, version in expected.items():
    actual = meta.version(package)
    print(package, actual)
    assert actual.split("+")[0] == version, (package, actual)
assert torch.__version__ == "2.4.0+cu121" and torch.version.cuda == "12.1"
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
stage = os.environ["B01_STAGE"]
properties = torch.cuda.get_device_properties(0)
assert torch.cuda.get_device_capability() == {"prepare": (8, 6), "target": (8, 0)}[stage]
if stage == "target":
    assert "A800" in properties.name or "A100" in properties.name, properties
    assert properties.total_memory >= 70 * 2**30, properties
assert str(vllm_version) == "0.6.3"
print(properties, "NCCL", torch.cuda.nccl.version())
q = torch.randn(1, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
flash_attn_func(q, q, q, causal=True).float().mean().backward()
assert torch.isfinite(q.grad).all().item()
with torch.no_grad():
    attention = memory_efficient_attention(q, q, q)
    assert torch.isfinite(attention).all().item()
    inputs = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(inputs[:, :32], memory_format=torch.contiguous_format)
    vllm_ops.silu_and_mul(output, inputs)
    gate, value = inputs.chunk(2, dim=-1)
    torch.testing.assert_close(output, (torch.nn.functional.silu(gate.float()) * value.float()).bfloat16())
print("FlashAttention, xFormers and vLLM GPU operators passed")
if stage == "prepare":
    raise SystemExit(0)
with tempfile.TemporaryDirectory() as directory:
    dist.init_process_group("nccl", init_method=f"file://{Path(directory) / 'nccl'}", rank=0, world_size=1)
    model = FSDP(torch.nn.Linear(8, 8, device="cuda"), device_id=0)
    model(torch.ones(1, 8, device="cuda")).sum().backward()
    dist.destroy_process_group()
ray.init(num_gpus=1, include_dashboard=False)

@ray.remote(num_gpus=1)
def gpu_worker():
    import torch
    return torch.cuda.device_count(), torch.cuda.get_device_name()

print("Ray worker", ray.get(gpu_worker.remote(), timeout=45))
ray.shutdown()
PY
```

### 3.6 现有 30G 系统盘 + 50G 数据盘核算

此处 GiB 与 `df -h` 的 G 使用同一量级，实际开工用 `df -B1` 确认。以现有 G00 小库的 G01/G02 真实采集和 G03/G04 的 1、5、50 optimizer steps 解释 Level 1 Verification。保持现有题数、组大小、模型、参数更新和权重对照标准。若 Level 1 另要求完整 Wiki-18 或逐步导出 Trainer 原始轨迹，需先明确该验收口径。小语料诊断只反映部署链路及原有条件下的检索观测。

| 项目 | 规划占用（GiB） | 放置及依据 |
| --- | ---: | --- |
| Conda 安装后的文件、代码 | 8–10.5 | 系统盘。本机已有 `searchr1` 环境实测约 7.4 GiB，云端为规划值。于安装前后测 `du -sh /opt/search-r1/{g00,repo}`。 |
| Qwen2.5-3B-Instruct 单份、E5 单份 | 约 5.9 + 0.45 | 数据盘 `models/`。官方权重体积约 6.18 GB、439 MB。沿用同一模型快照供 G01/G02、训练、Reference 及评分读取，校验固定 revision、文件哈希及引用；下载/迁移只取所需权重格式并保留缓存链接目标。 |
| HotpotQA raw、Parquet、映射及小检索库 | ≤0.8 | 数据盘。raw 来源约 535+44 MB，保留训练 128 行、验证 16 行；10 条语料和 30 KiB 量级的 FAISS 向量文件很小，E5 已在上一项计入。 |
| Rollout 与诊断、日志 | 预算 1 | 数据盘。完整保留 G01 的 32 条、G02 的 512 条真实轨迹、manifest、映射及诊断，另保留训练日志、resolved config、GPU 采样、检索日志和参数对照。现有 G03/G04 脚本逐步记录指标，未导出逐步原始训练文本；G01/G02 按原入口保存完整真实采集。 |
| 已安装后的缓存、临时工作空间 | 预算 4–6 | 数据盘。含按阶段的 GPU runtime 缓存、数据准备临时文件及必要安装缓存余量；未给第二份模型预留常驻空间。安装阶段单独预留 8–12 GiB 峰值供 Conda 包缓存、wheel 与解包，指定数据盘 `TMPDIR`，避免把解包峰值堆到系统盘。用完后按实际剩余空间判定能否进入下一阶段。 |
| Actor 末步完整 Checkpoint | 每份预留 12，三份共 36 | 约 3.09B × 4 bytes，约 11.5 GiB/份，另计索引、tokenizer 和余量。只导出完整 FP32 Actor 模型及 tokenizer，Baseline 无 Critic，不含 optimizer 状态。 |

原 85 GB 是多阶段并存的宽松预留。三个末步权重约 37.2 GB、模型和小库素材约 7.4 GB，其余约 40 GB 用于依赖缓存、安装与下载峰值、运行产物、重跑或中间文件及安全余量。其中后者是规划余量，未实测为固定用量。当前采用单一快照和分盘写入，下载源及采集规模均按原方案。

`scripts/g00_baseline.sh` 把 `trainer.save_freq` 设为本次总步数，1、5、50 步分别只写一次末步权重。Trainer 仅在 `save_freq > 0` 且整除当前步时保存，`save_freq=-1` 会取消最后一步导出，因而无法满足现行权重可读与参数对照门槛。继续用末步保存，期间无额外完整权重。

- **1、5 步**写入数据盘，保留两份末步权重。预计数据盘共约 36–39 GiB（含模型、诊断、缓存和两份权重），加 6 GiB 安全余量后仍在 50 GiB 内。
- **50 步**在 5 步验收通过后，用系统盘的独立 `RUN_ROOT=/opt/search-r1/verification-runs` 直接写第三份权重，无需移动或删除旧数据。系统盘按环境与代码 10.5 GiB、末步权重及少量日志约 12.5 GiB、6 GiB 余量核算，总计约 29 GiB。模型和训练输入仍使用数据盘绝对路径。复制第三阶段的小日志到数据盘即可，完整权重保留在系统盘。镜像保存前留意系统盘也会包含这份权重。
- 每阶段开跑前按实际占用复核，两盘均保留至少 **6 GiB**。写入末步权重的分区，开跑前至少有 **19 GiB** 可用，用于 12 GiB 权重、约 1 GiB 写盘与日志余量和 6 GiB 安全余量。以实测的 G03 权重大小更新后续预留。三份都留数据盘的保守预算约需 54–57 GiB，50G 不做这个安排。若安装后系统盘不足 19 GiB，可先获得授权再把其中一份新 checkpoint 直接写至已有、具备足够额度的持久存储。若没有这样的空间，停止后续完整权重验收并报告差额。

安装时先核实盘状态、已有环境与仓库 SHA，复用已有内容。可对本次安装设 `TMPDIR="$G00_ROOT/install-tmp"` 并在 `mkdir -p` 创建目录后导出路径。大 wheel 使用现有锁定版本，安装结束后 `pip check` 并记录两盘剩余空间。本轮独立 SSH 检查通过主机校验后返回 `Permission denied (publickey,password)`，硬件取前述用户终端实测。环境盘点与安装待本机公钥获得实例授权或取得可用的已认证终端。当前磁盘结论只确认部署规划，50 步仍受显存、吞吐、验收和费用上限约束。

## 4. 素材、复用与 CPU 数据准备

| 文件 | 来源与网络体积 |
| --- | --- |
| Qwen2.5-3B-Instruct | 官方快照约 6.18 GB，两个 Safetensors shard、配置及 tokenizer。优先复用同 SHA 已有 snapshot。[官方文件列表](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/82fb6b13373667c7301a7d785746d66db51e3fa9) |
| E5 base v2 | 仅 HF PyTorch safetensors 和 tokenizer，约 439 MB。无需 .bin、ONNX 或 OpenVINO。[官方文件](https://huggingface.co/intfloat/e5-base-v2/tree/main) |
| HotpotQA 训练集和 distractor dev | 官方下载页标为 535 MB + 44 MB，保留 raw 原问答及 supporting facts。实际 bytes 与 SHA256 记录落盘。只运行 G01/G02 可先取 dev；G03/G04 才需要 train。[HotpotQA 官方下载](https://hotpotqa.github.io/) |
| 小语料 | 仓库已有 10 条 Wikipedia 格式段落，6,399 bytes，按段落文本和标题核实来源示例。E5 Flat 10×768×4=30,720 向量 bytes，另有索引头。无需另下载 Wikipedia 文件。[仓库语料](../example/corpus.jsonl) |
| 完整 Wiki-18 + 索引 | Wiki-18 gzip 5.12 GB，Flat 分片合计 64.6 GB，备选 HNSW64 75.7 GB。只挑一种索引。完整分支至少约 69.7 GB 网络量，不作为默认路线。[语料](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus/tree/main) [Flat](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index/tree/main) [HNSW64](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index-HNSW64/tree/main) |

有同版资源时直接设置本地路径，校验文件与摘要，跳过下载块。缺失时以下是获准后命令。单个模型最多 60 分钟，数据单文件最多 30 分钟。HF 本地目录含下载元数据，用相同目录重试可复用已经完整的文件。原始下载先写 `.part`，成功后再移动。失败或 JSON 不符合约定即停止。

```bash
export MODEL_REVISION=82fb6b13373667c7301a7d785746d66db51e3fa9
export E5_REVISION=f52bf8ec8c7124536f0efb74aca902b2995e5bcd
export MODEL_PATH="$G00_ROOT/models/qwen-$MODEL_REVISION"
export E5_PATH="$G00_ROOT/models/e5-$E5_REVISION"
export HOTPOT_DEV="$G00_ROOT/data/hotpot_dev_distractor_v1.json"
export HOTPOT_TRAIN="$G00_ROOT/data/hotpot_train_v1.1.json"

timeout 60m huggingface-cli download Qwen/Qwen2.5-3B-Instruct \
  --revision "$MODEL_REVISION" --local-dir "$MODEL_PATH" \
  --include '*.safetensors' '*.json' 'merges.txt' 'LICENSE'
timeout 60m huggingface-cli download intfloat/e5-base-v2 \
  --revision "$E5_REVISION" --local-dir "$E5_PATH" \
  --include 'model.safetensors' 'config.json' 'tokenizer*.json' 'special_tokens_map.json' 'vocab.txt'
sha256sum "$MODEL_PATH"/*.safetensors "$MODEL_PATH"/config.json "$MODEL_PATH"/tokenizer.json \
  "$E5_PATH"/model.safetensors "$E5_PATH"/tokenizer.json > "$G00_ROOT/logs/model-files.sha256"

get_hotpot() {
  local target=$1
  if [[ ! -s "$target" ]]; then
    curl -fL --connect-timeout 20 --max-time 1800 \
      -o "$target.part" "https://curtis.ml.cmu.edu/datasets/hotpot/${target##*/}" &&
      mv -- "$target.part" "$target"
  fi
}
get_hotpot "$HOTPOT_DEV"
# G03/G04 前再下载训练分割。
get_hotpot "$HOTPOT_TRAIN"
sha256sum "$HOTPOT_DEV" "$HOTPOT_TRAIN" > "$G00_ROOT/logs/hotpot.sha256"
```

用官方 dev 做 G01/G02 和独立评估，用官方 train 做 G03/G04。下面从训练分割抽 128 条，dev 抽 16 条，按实际 data contract 写 Parquet。先检查全分割的 UID 和标准化题文交集。排除交叠的训练行、记录交集规模，候选内也去重。试跑 Prompt 复用现有 Search-R1 数据模板。它与 D01 HF Capture 的 Prompt 和 Token 裁剪机制不同。输出新目录，训练输入无 Gold Evidence、无 dev Q/A。

```bash
export PARQUET_DIR="$G00_ROOT/data/baseline-parquet"
timeout 10m python -B - <<'PY'
import json, os, random, runpy, unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from stable_search.evidence_mapping import load_questions, question_id

make_prefix = runpy.run_path("scripts/data_process/qa_search_train_merge.py")["make_prefix"]
train, dev = (load_questions(os.environ[k]) for k in ("HOTPOT_TRAIN", "HOTPOT_DEV"))
assert len(train) == 90447 and len(dev) == 7405, (len(train), len(dev))

def question_key(row):
    return " ".join(unicodedata.normalize("NFKC", row["question"]).casefold().split()).rstrip(" ?")

dev_ids = {question_id(row) for row in dev}
dev_text = {question_key(row) for row in dev}
ids_overlap = sum(question_id(row) in dev_ids for row in train)
text_overlap = sum(question_key(row) in dev_text for row in train)
print("source overlap", ids_overlap, text_overlap)
train = [row for row in train if question_id(row) not in dev_ids and question_key(row) not in dev_text]
tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"], local_files_only=True)
out = Path(os.environ["PARQUET_DIR"])
out.mkdir(parents=True, exist_ok=False)
manifest = {"seed": 42, "source_train_id_overlap": ids_overlap, "source_train_text_overlap": text_overlap}
for split, rows, count in (("train", train, 128), ("dev", dev, 16)):
    rng = random.Random(42)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    selected, used_uids, used_questions = [], set(), set()
    for i in indices:
        raw = rows[i]
        uid, key = question_id(raw), question_key(raw)
        if uid in used_uids or key in used_questions:
            continue
        messages = [{"role": "user", "content": make_prefix(raw, "base")}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if len(tokenizer(prompt, add_special_tokens=False).input_ids) > 384:
            continue
        if not isinstance(raw["answer"], str) or not raw["answer"].strip():
            continue
        selected.append({"data_source": "hotpotqa", "prompt": messages, "ability": "fact-reasoning",
                         "reward_model": {"style": "rule", "ground_truth": {"target": [raw["answer"]]}},
                         "extra_info": {"split": split, "index": i, "uid": str(uid)}})
        used_uids.add(uid)
        used_questions.add(key)
        if len(selected) == count:
            break
    assert len(selected) == count, split
    pq.write_table(pa.Table.from_pylist(selected), out / f"{split}.parquet")
    manifest[split] = {"rows": count, "uids": [item["extra_info"]["uid"] for item in selected]}
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
PY
export TRAIN_PARQUET="$PARQUET_DIR/train.parquet"
export VAL_PARQUET="$PARQUET_DIR/dev.parquet"
sha256sum "$TRAIN_PARQUET" "$VAL_PARQUET" > "$PARQUET_DIR/parquet.sha256"
```

## 5. 两套检索服务

### 默认小语料，全 CPU

先用现有真实 Wikipedia 段落验证接口、轨迹、Mask 和训练闭环。10 条包含抽查过的 Pavia Cathedral 固定段落。该语料独立于目标问题，所得分数只用于部署诊断。用真实 E5 做 CPU 编码和 CPU FAISS，GPU 显存为零，服务内存先预算 1–3 GiB。使用 FP32 归一化向量和 inner product，索引严格按 JSONL 原行序构建。[Wikipedia 对照](https://en.wikipedia.org/wiki/Pavia_Cathedral)

```bash
export CORPUS_PATH="$PWD/example/corpus.jsonl"
export INDEX_PATH="$G00_ROOT/data/small-e5-flat.index"
export CORPUS_ID="repo-example-$(sha256sum "$CORPUS_PATH" | cut -d' ' -f1)"
export RETRIEVER_ID="e5-base-v2-$E5_REVISION-cpu"
export RETRIEVER_URL=http://127.0.0.1:8000/retrieve

if [[ ! -e "$INDEX_PATH" ]]; then
  CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 timeout 5m python -B - <<'PY'
import os
import faiss
from stable_search.evidence_mapping import jsonl
from search_r1.search.retrieval_server import Encoder

docs = [row["contents"] for _, row in jsonl(os.environ["CORPUS_PATH"])]
encoder = Encoder("e5", os.environ["E5_PATH"], "mean", 180, False, device="cpu")
vectors = encoder.encode(docs, is_query=False)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
assert index.ntotal == 10
faiss.write_index(index, os.environ["INDEX_PATH"])
PY
fi
export INDEX_ID="e5-flat-$(sha256sum "$INDEX_PATH" | cut -d' ' -f1)"
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 \
  python -B -m search_r1.search.retrieval_server --host 127.0.0.1 --port 8000 \
  --encoder_device cpu --batch_size 4 --topk 3 --retriever_name e5 \
  --retriever_model "$E5_PATH" --corpus_path "$CORPUS_PATH" --index_path "$INDEX_PATH" \
  > "$G00_ROOT/logs/retriever-small.log" 2>&1 &
echo "$!" > "$G00_ROOT/logs/retriever-small.pid"

curl -fsS --max-time 15 -H 'Content-Type: application/json' \
  --data '{"queries":["Pavia Cathedral","Horatio Hale"],"topk":3,"return_scores":true}' "$RETRIEVER_URL"
```

等服务就绪最多 2 分钟，确认两个 query 各有最多 3 条带 score 的 `document.id/contents`，人工核对命中标题、ID 与原文。向量数不匹配或 FAISS 返回缺项时，服务会拒绝错配索引或过滤无效行标记。缓存按 corpus、encoder、index 摘要成组复用。以小库运行的 G01–G05 全部保留小库标识。

若仅给小库 E5 编码器使用 GPU，半精度权重约 0.21 GiB，小批量含运行时暂预留 1–2 GiB。10 条向量放在 CPU 或 GPU 对容量几乎没有影响。默认阶段使用纯 CPU 服务。

### 完整 Wiki-18，优先复用独立 CPU 主机

默认优先复用验证过的完整现有端点，并要求提供语料、E5、索引和行序出处。自建时建议 **≥128 GiB RAM，200–250 GB 可用盘**，Flat CPU 索引驻留约 60.2 GiB，HNSW64 约 70.5 GiB；另需 Arrow/JSONL page cache、建缓存、索引加载和 E5。完整 Flat exact 查询扫描量大，先测延迟。HNSW64 是 CPU 备选，召回与延迟口径单独记录。若不可在独立主机提供内存与期限，跳过完整分支，保留小库结果。

本机新下载用以下已固定的 Wiki-18 和 Flat 快照。已有成品索引不再下载分片。CPU 端单次下载分阶段计时，6 小时上限，带宽以平台实测为准。该体量在 20 MB/s 的理想传输时间近 1 小时，解压、拼接与缓存另算。在单卡付费时段内避免这一路线。

```bash
export WIKI_DIR="$G00_ROOT/data/wiki18"
mkdir -p "$WIKI_DIR"
if [[ ! -s "$WIKI_DIR/wiki-18.jsonl" ]]; then
  timeout 6h huggingface-cli download PeterJinGo/wiki-18-corpus wiki-18.jsonl.gz \
    --repo-type dataset --revision 69c1c00ffe7c5554c68d8548355cb22e46aabc51 --local-dir "$WIKI_DIR"
  timeout 1h gzip -dc "$WIKI_DIR/wiki-18.jsonl.gz" > "$WIKI_DIR/wiki-18.jsonl.part"
  mv -- "$WIKI_DIR/wiki-18.jsonl.part" "$WIKI_DIR/wiki-18.jsonl"
fi
if [[ ! -s "$WIKI_DIR/e5_Flat.index" ]]; then
  timeout 6h huggingface-cli download PeterJinGo/wiki-18-e5-index part_aa part_ab \
    --repo-type dataset --revision a4d31160a035f30764604f4827cd8f1d0315eb86 --local-dir "$WIKI_DIR"
  timeout 1h cat "$WIKI_DIR/part_aa" "$WIKI_DIR/part_ab" > "$WIKI_DIR/e5_Flat.index.part"
  mv -- "$WIKI_DIR/e5_Flat.index.part" "$WIKI_DIR/e5_Flat.index"
fi
export CORPUS_PATH="$WIKI_DIR/wiki-18.jsonl"
export INDEX_PATH="$WIKI_DIR/e5_Flat.index"
sha256sum "$CORPUS_PATH" "$INDEX_PATH" > "$WIKI_DIR/corpus-index.sha256"
wc -l "$CORPUS_PATH"
export CORPUS_ID="wiki18-$(sed -n '1s/ .*//p' "$WIKI_DIR/corpus-index.sha256")"
export INDEX_ID="wiki18-flat-$(sed -n '2s/ .*//p' "$WIKI_DIR/corpus-index.sha256")"
export RETRIEVER_ID="e5-base-v2-$E5_REVISION-cpu-flat"
export RETRIEVER_URL=http://127.0.0.1:8001/retrieve
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 \
  python -B -m search_r1.search.retrieval_server --host 127.0.0.1 --port 8001 \
  --encoder_device cpu --batch_size 8 --topk 3 --retriever_name e5 \
  --retriever_model "$E5_PATH" --corpus_path "$CORPUS_PATH" --index_path "$INDEX_PATH" \
  > "$G00_ROOT/logs/retriever-full.log" 2>&1 &
echo "$!" > "$G00_ROOT/logs/retriever-full.pid"
```

服务启动后核验 `d=768, ntotal=21,015,324`、inner product、同版索引与语料行号及至少 10 个实际 query 的正文抽查。进程加载索引超过 30 分钟或内存不足时停止。跨主机服务用已授权的内网/SSH 转发，启动参数保持 loopback，避免暴露端点。HNSW CPU 需使用对应发布分片按 `part_aa part_ab` 合并，更新整个资源标识。[上游索引用法](retriever.md)

可选完整 Flat GPU 检索使用独立 GPU 服务实例和隔离环境，在该环境安装 `faiss-gpu=1.8.0`（`conda install -c pytorch -c nvidia faiss-gpu=1.8.0`），确认 `hasattr(faiss,"index_cpu_to_all_gpus")` 后给服务添加 `--faiss_gpu --encoder_device cuda`，并去掉隐藏 CUDA 的环境设置。隔离环境的 Torch 与 Python 版本遵循本手册。可在 `git show 9ef4e30:README.md` 的 Retriever environment 小节查阅上游安装示例。FP16 Flat 向量约 30.1 GiB VRAM，另计 CUDA workspace、E5、加载瞬时峰值及 ≥60 GiB CPU 索引副本。CPU HNSW 图走 CPU 搜索，服务可独立选择 E5 的设备。完整 GPU FAISS 与 3B 全参训练共享这张 80 GB 卡不纳入 G03，且第二张付费 GPU 需另做预算决策。

## 6. G01–G05 启动顺序和门槛

每次开机先检查报价、余量和持久路径。验收顺序为 G01 → G02 → G03 → G04-short → G04-extended，G05 可在 G02 后另择窗口。中止、缺资源或结果不通过时由人工决定下一步。小库和全库运行用不同 `RUN_ROOT`，训练脚本拒绝覆盖已有阶段目录。

### G01 和 G02 · 真实轨迹

G01 用 8×4，最多 15 分钟，G02 固定先导规模 64×8（不超过上限），最多 60 分钟。两者同一 3B 快照，真实 tokenizer、真实检索与采样 RNG。Capture 不加载训练 Worker、不更新参数。先 CPU 生成相同规模和种子的映射；如果使用全库，映射扫描安排在无 GPU 计费的节点。小库全部或大部分未映射属于预期，必须保留真实覆盖率。脚本中每次仅执行一阶段，G02 前检查 G01 报告及服务日志。

```bash
export RUN_ROOT="$G00_ROOT/runs/small-seed42"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set -euo pipefail
mkdir -p "$RUN_ROOT"
prepare_mapping() {
  local stage=$1 questions=$2
  mkdir "$RUN_ROOT/$stage"
  CUDA_VISIBLE_DEVICES='' timeout 45m python -B -S -m stable_search.mapping_audit \
    --questions "$HOTPOT_DEV" --corpus "$CORPUS_PATH" \
    --dataset-id hotpotqa-official-v1 --corpus-id "$CORPUS_ID" --split dev \
    --sample-size "$questions" --seed 42 --output "$RUN_ROOT/$stage/mapping" \
    > "$RUN_ROOT/$stage/mapping.log"
}
capture_stage() {
  local stage=$1 profile=$2 questions=$3 wall=$4
  test -r "$RUN_ROOT/$stage/mapping/mapping.json"
  timeout --signal=INT --kill-after=30s "$wall" python -B -m stable_search.capture_rollouts \
    --profile "$profile" --batch-size "$questions" --questions "$HOTPOT_DEV" --split dev \
    --mapping "$RUN_ROOT/$stage/mapping/mapping.json" \
    --model-path "$MODEL_PATH" --model-revision "$MODEL_REVISION" \
    --corpus-id "$CORPUS_ID" --index-id "$INDEX_ID" --retriever-id "$RETRIEVER_ID" \
    --retriever-url "$RETRIEVER_URL" --seed 42 --output "$RUN_ROOT/$stage/rollouts.jsonl" \
    2>&1 | tee "$RUN_ROOT/$stage/capture.log" || return
  CUDA_VISIBLE_DEVICES='' timeout 5m python -B -m stable_search.diagnostic_rollout analyze \
    --rollouts "$RUN_ROOT/$stage/rollouts.jsonl" --mapping "$RUN_ROOT/$stage/mapping/mapping.json" \
    > "$RUN_ROOT/$stage/diagnostics.json"
}

# CPU 准备，可在无 GPU 节点执行并同步映射目录。
prepare_mapping g01 8
# prepare_mapping g02 64
# GPU 第一阶段。重新登录后载入相同变量及此处函数定义。
capture_stage g01 smoke 8 15m
# 第一阶段验收后，在下一次显式执行
# capture_stage g02 pilot 64 60m
```

| 阶段 | 验收及停止条件 |
| --- | --- |
| G01 | `rollouts.jsonl` 有 manifest + 32 条轨迹，`diagnostics.json` 校验完整分组。抽查实际 dispatch、返回 ID、可见文本、长度和 EM。若全程无搜索，只记录生成通过，先排查模型动作和服务，再确认是否进入 G02。缺行、HTTP 失败、持续标签解析失败或超时则停。 |
| G02 | manifest + 512 条轨迹，恰 64 个完整组。归档按组的 EM 样本方差、全对/全错/混合比例、搜索轮数与重复、无返回和终止率。抽查跨轮上下文。全部零方差本身是有效诊断结果，只能用于计划下一轮的采样核验。缺少完整档案或服务日志、预算将超限则停。 |

### G03 · 一个完整 optimizer step

先运行只解析配置的命令，可在 CPU 上做。随后显式运行一次训练，超时 25 分钟，包括启动与最后保存。读取第 4 节训练及 dev Parquet，默认 4 条轨迹；评估 Parquet 参与数据入口检查，训练时段不额外做验证生成。

```bash
bash scripts/g00_baseline.sh g03 config
bash scripts/g00_baseline.sh g03 run
```

先核对 `train.log` 只有一个训练指标步且 `actor/optimizer_steps=1`。要求 `state_tokens/total>0`，当有 Observation 时 `state_tokens/observation>0`，`nonzero_advantage>0`、原始零方差比例小于 1、有限 grad norm、PG/Entropy/KL/clip 和显存/耗时。非零 GRPO 优势、梯度及下方权重对照同时通过，才可签为参数更新验收。全组 EM 同值、没有实际 Observation、OOM、NCCL/vLLM 启动失败、Checkpoint 不可读、预算将超限，均停在 G03 并保存证据。权重差异单独不足以证明有效 GRPO，AdamW 有 weight decay。

```bash
export G03_CKPT="$RUN_ROOT/g03/checkpoints/actor/global_step_1"
CUDA_VISIBLE_DEVICES='' python -B - <<'PY' | tee "$RUN_ROOT/g03/parameter-verification.log"
import json, os
from pathlib import Path

import torch
from safetensors import safe_open

def weight(root, key):
    root = Path(root)
    manifest = root / "model.safetensors.index.json"
    filename = json.loads(manifest.read_text())["weight_map"][key] if manifest.exists() else "model.safetensors"
    with safe_open(root / filename, framework="pt", device="cpu") as reader:
        return reader.get_tensor(key).float()

layers = json.loads((Path(os.environ["MODEL_PATH"]) / "config.json").read_text())["num_hidden_layers"]
changed = 0
for layer in (0, layers // 2, layers - 1):
    key = f"model.layers.{layer}.self_attn.q_proj.weight"
    before = weight(os.environ["MODEL_PATH"], key)
    after = weight(os.environ["G03_CKPT"], key)
    assert before.shape == after.shape and torch.isfinite(after).all()
    delta = (after - before).abs()
    total = torch.count_nonzero(delta).item()
    changed += total
    print(key, "changed", total, "max_delta", delta.max().item())
assert changed > 0
PY
```

### G04 · 短跑后扩展

先 5–10 个 optimizer steps（默认 5，35 分钟上限）；通过后另启动 20–50 steps（默认 20，90 分钟上限）。只有显式设置才扩大到 10 或 50。每次从同一原始 3B 模型开始。当前 checkpoint 只有模型与 tokenizer，缺 optimizer、scheduler 与采样状态，无法作严格续训。产物为最后一步的 `checkpoints/actor/global_step_N`、完整日志、resolved config 与 `gpu.csv`。检查日志从 1 到 N 连续并且每步 optimizer_steps=1，有限指标、非零优势覆盖及实际 checkpoint 可读。按 G03 同样执行权重对照时替换 `G03_CKPT` 路径。若短跑步耗时高、疑似缺页抖动、没有有效组、显存超过先导余量、OOM 或任何数值异常，停止扩展。

```bash
G04_SHORT_STEPS=5 bash scripts/g00_baseline.sh g04-short run
# 短跑审核通过、复核剩余预算后分开执行。
# G04_EXTENDED_STEPS=20 bash scripts/g00_baseline.sh g04-extended run
```

### G05 · 可选离线评分

用已有 G02 档案、同版原始 dev、同版 Mapping、同一冻结 Policy。Gold 只用 CPU，5 分钟上限，覆盖率不足时仅报告失败类别和分母。IG-Search 相关 D02.2 只跑最多 8 个选中组（默认 6 全错 + 2 混合），25 分钟上限，输出逐跳 real/三路反事实、分母、token/耗时、峰值和 `summary.json`。空评分、版本错配、反事实不足或 OOM 时停止，保留失败原因。IGPO 相邻前缀 scorer 未实现，G05 无 IGPO 命令，也不能用 D02 的反事实分数代替。

```bash
CUDA_VISIBLE_DEVICES='' timeout 5m python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$RUN_ROOT/g02/rollouts.jsonl" --mapping "$RUN_ROOT/g02/mapping/mapping.json" \
  > "$RUN_ROOT/g02/gold-diagnostic.json"
timeout --signal=INT --kill-after=30s 25m python -B -m stable_search.ig_evaluation run \
  --rollouts "$RUN_ROOT/g02/rollouts.jsonl" --questions "$HOTPOT_DEV" \
  --mapping "$RUN_ROOT/g02/mapping/mapping.json" --policy-path "$MODEL_PATH" \
  --policy-revision "$MODEL_REVISION" --device cuda --dtype float16 \
  --all-wrong-groups 6 --mixed-groups 2 --n-counterfactuals 3 --batch-size 4 --seed 42 \
  --output "$RUN_ROOT/g05-ig"
CUDA_VISIBLE_DEVICES='' timeout 5m python -B -m stable_search.ig_evaluation analyze "$RUN_ROOT/g05-ig"
```

## 7. 费用和安全停止

以 AutoDL 创建页 80GB 实时报价 `P`（元/小时）记账。`B` 为 3090 和无卡开机费用，`S` 为镜像、两台机的扩容盘、共享存储、迁移和网络等附加费用，预留至少 15 元。80GB GPU 时数上限 `(100−B−S−15)/P`，上限还要扣除已用 80GB 时数。开卡至 G03 的 GPU 时间上限为预检 5 + G01 15 + G02 60 + G03 25 ≈105 分钟，另预算 15 分钟人工检查，按假设的 `P=6` 约 12 元 GPU 费。完整可选 G04 35+90、G05 25 和停机核验 10 分钟后约 4.7 小时、约 28 元 GPU 费。实际账单以控制台为准，按量以实例开机时长计费。对付费存储核对关机后的日费。[AutoDL 计费与数据盘](https://www.autodl.com/docs/price/)

用于排班的单步未实测，先估 **20–120 秒/step**（4 条轨迹、小库 CPU 检索），另加进程/模型初始化 3–10 分钟与一次 checkpoint 写盘 1–5 分钟。20 步按 7–40 分钟计算；50 步按 17–100 分钟，较慢时无法满足 90 分钟 cap。用 G03/G04-short 的 `timing_s/step` 及 checkpoint 时间替换估计，确认剩余预算后再启动下一段。完整 Flat 的查询和首进程启动时间单独测量。

每阶段结束即检查日志与 `global_step_N`，复制小型日志和 manifest 到本机或批准的持久位置。在 timeout 前可用 Ctrl-C 停止；检查进程是否退出，若本实例仅运行本作业，再用 `ray stop` 清理遗留 Ray。对检索进程先核对 pid 对应的命令再发 TERM。保存完执行 `sync`，在 AutoDL 控制台选择**关机**并确认状态及账单停止；退出 SSH 不会关机。关机后保留数据盘会继续产生其适用存储费用，完成备份后再人工决定保留或释放实例。超时退出码 124，强杀可能为 137，失败目录和残缺 checkpoint 不作验收产物。[AutoDL 开关机与数据保留](https://www.autodl.com/docs/quick_start/)

## 8. G00 CPU 实测清单

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest discover -s tests -t .
python -B -m unittest -v tests.stable_search.test_g00_deployment tests.stable_search.test_pre_gpu_training
bash -n scripts/g00_baseline.sh && bash -n train_grpo.sh
git diff --check
```

| 检查 | 实际结果 |
| --- | --- |
| G00 开始前的审计回归 | 127 项，51.386 秒，退出 0 |
| 最终 CPU 全量套件 | 130 项，58.650 秒，退出 0，含 G00 的 3 项新增回归 |
| 单卡启动器 | 1、5、50 步均通过 Hydra 解析和整除/上下文断言。51 步预期退出 2 |
| 数据准备片段 | 以合成的 90,447/7,405 条源记录、一个跨 split 重叠和本地微型 tokenizer，生成并用生产 Dataset 读取 128/16 行，退出 0 |
| CPU 检索 | 模拟 Encoder/FAISS 的端点函数测试通过，覆盖缺邻居、返回形式和非法 top-k。初版本地 ASGI 调用超时。真实 E5、FAISS 与网络服务仍由 G01 的 curl 检查验收 |
| 环境和文本检查 | 本地 `pip check`、脚本语法和 `git diff --check` 通过。待提交范围 26 个文本文件，最大 54,410 bytes，常见凭据格式扫描无匹配 |

实际检查不涉及租赁、GPU、模型/数据下载或训练。单卡实时报价、真实数据、FlashAttention/Ray/FSDP 联合启动、训练峰值、checkpoint 正常保存和实测吞吐必须按阶段在云端验收。

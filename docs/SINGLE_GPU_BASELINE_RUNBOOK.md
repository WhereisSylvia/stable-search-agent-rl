# G00 单卡 GPU Baseline 部署手册

**G00 交付范围为 CPU 侧准备。** 当前分支 `stable-search` 的审计基线是 `660d818197694894d4997fba7cf2481a4ae9c829`，与本地保存的 `origin/stable-search` 引用一致。审计修复及 G00 增量均在工作区，待审阅后才能从云端拉取。整体 [PRE_GPU_AUDIT](PRE_GPU_AUDIT.md) 仍为 **NOT READY**。单卡 Baseline 有明确的执行路径，GPU 启动与更新尚未实测。训练保持全参数 Qwen2.5-3B-Instruct。

执行顺序为批准提交 → 核定实例报价、内存与数据盘 → 在无 GPU 计费时段准备依赖和素材 → 启用 80GB 单卡并执行预检 → 启动小库 CPU 服务 → 验收 G01/G02 → 执行一次 G03 并验证权重 → 保存产物并关机。全库切换、G04 和 G05 都安排在前置验收通过后。

## 1. 审阅范围与提交

起始暂存区为空。复核了 Source UID、末段 Actor EM、评估 split、首轮 Prompt、截断、GRPO/空掩码、模式守卫、种子和离线指标。G00 增量补齐 3B 的 8×4 采集入口、全 CPU 检索、批内 Observation 前缀裁剪、Trainer 精确步数和更新显存/步数指标。新增回归使用合成文本和模拟 Worker/索引。等候用户确认，建议单次提交信息 `fix: harden audited GRPO baseline and prepare single-GPU deployment`。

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

## 3. 租卡前置与环境安装

AutoDL 选择按量、单张 A800/A100 80GB。优先选择官方 **PyTorch 2.1.0 / Python 3.10 / CUDA 12.1** 基础镜像作为宿主，并在独立 `g00` 环境中安装项目实际版本。镜像中预装的 2.1 不用于本项目。相同镜像不可用时可用 Miniconda + 支持 CUDA 12.1 的驱动。小路线建议 8 vCPU、64 GiB RAM、至少 85 GB 可用数据盘。完整索引另见第 5 节。准备依赖与素材尽量在无 GPU 计费环境完成。AutoDL 无卡模式文档为 0.5 核/2 GB，适合下载，不适合全库加载和 raw JSON 大内存预处理。[镜像说明](https://www.autodl.com/docs/base_config/) [省钱说明](https://www.autodl.com/docs/save_money/)

在用户确认提交并同步后，用已授权的 GitHub 登录克隆私有分支，从仓库根目录执行命令。若已有 checkout，核对远端及批准 SHA。模型、HF 缓存、数据、日志和 checkpoints 均放持久数据盘，例如 `/root/autodl-tmp`。安装时先核验同名环境是否已满足版本，满足则复用。以下只在获准的云端执行。

```bash
set -euo pipefail
export G00_ROOT=/root/autodl-tmp/search-r1-g00
export HF_HOME="$G00_ROOT/hf"
export PIP_CACHE_DIR="$G00_ROOT/pip-cache"
mkdir -p "$G00_ROOT"/{models,data,runs,logs} "$HF_HOME"
df -h "$G00_ROOT" /dev/shm
free -h

conda create -n g00 python=3.10.22 pip=24.3.1 -y
conda activate g00
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.0 torchvision==0.19.0
python -m pip install -r environment/searchr1-pip-freeze.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install --no-deps --only-binary=:all: faiss-cpu==1.8.0.post1
python -m pip check
python -m pip freeze > "$G00_ROOT/logs/cloud-pip-freeze.txt"
```

FlashAttention 用锁文件中的带 SHA256 的预编译 cp310 Linux wheel，标记 cu123、torch2.4、CXX11 ABI False。以实际 CUDA 扩展运行作为兼容性判据。禁止用升级 Torch、vLLM 或 veRL 替代 ABI 验证。使用较新驱动可减少二进制兼容风险。启动前确认 `uname -m` 为 `x86_64`，记录驱动和 CUDA 运行时而非只看 `nvcc --version`。若 Conda 解析、wheel 或 `pip check` 失败，停止租卡时钟，先从批准的版本修复环境。[PyTorch cu121 安装](https://pytorch.org/get-started/previous-versions/#v240) [vLLM 0.6.3 依赖](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/requirements-cuda.txt) [FlashAttention v2.6.3](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.6.3)

获准启动 GPU 后先执行扩展与最小 Ray/FSDP 检查，建议 5 分钟封顶。完整 vLLM 权重同步待 G03。测试输出已存日志目录。

```bash
nvidia-smi | tee "$G00_ROOT/logs/nvidia-smi.txt"
timeout 5m python -B - <<'PY' | tee "$G00_ROOT/logs/gpu-preflight.log"
import importlib.metadata as meta, tempfile
from pathlib import Path

import ray
import torch
import torch.distributed as dist
import vllm._C
from flash_attn import flash_attn_func
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from verl.third_party.vllm import vllm_version

expected = {"ray": "2.40.0", "vllm": "0.6.3", "transformers": "4.46.3",
            "tensordict": "0.5.0", "flash-attn": "2.6.3", "xformers": "0.0.27.post2"}
for package, version in expected.items():
    actual = meta.version(package)
    print(package, actual)
    assert actual.split("+")[0] == version, (package, actual)
assert torch.__version__ == "2.4.0+cu121" and torch.version.cuda == "12.1"
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
assert torch.cuda.get_device_capability() == (8, 0)
assert torch.cuda.get_device_properties(0).total_memory >= 70 * 2**30
assert str(vllm_version) == "0.6.3"
print(torch.cuda.get_device_properties(0), "NCCL", torch.cuda.nccl.version())
q = torch.randn(1, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
flash_attn_func(q, q, q, causal=True).float().mean().backward()
assert torch.isfinite(q.grad).all().item()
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

可选完整 Flat GPU 检索使用独立 GPU 服务实例和隔离环境，在该环境安装 `faiss-gpu=1.8.0`（`conda install -c pytorch -c nvidia faiss-gpu=1.8.0`），确认 `hasattr(faiss,"index_cpu_to_all_gpus")` 后给服务添加 `--faiss_gpu --encoder_device cuda`，并去掉隐藏 CUDA 的环境设置。可按仓库 [Retriever 环境](../README.md#retriever-environment-optional) 建立隔离环境，Torch 与 Python 版本仍遵循本手册。FP16 Flat 向量约 30.1 GiB VRAM，另计 CUDA workspace、E5、加载瞬时峰值及 ≥60 GiB CPU 索引副本。CPU HNSW 图走 CPU 搜索，服务可独立选择 E5 的设备。完整 GPU FAISS 与 3B 全参训练共享这张 80 GB 卡不纳入 G03，且第二张付费 GPU 需另做预算决策。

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

以 AutoDL 创建页实时报价 `P`（元/小时）记账，存储等附加额 `S`，预留至少 15 元。支付 GPU 时数上限 `(100−S−15)/P`，上限还要扣除已用时。档期举例 `P=6、S=10` 时可用 12.5 小时，**仅为情景算术，实际报价未核实**。开卡至 G03 的 GPU 时间上限为预检 5 + G01 15 + G02 60 + G03 25 ≈105 分钟，另预算 15 分钟人工检查，按该例约 12 元 GPU 费。完整可选 G04 35+90、G05 25 和停机核验 10 分钟后约 4.7 小时、约 28 元 GPU 费。购买实际数据盘、迁移、网络费和失败重跑从同一预算扣减。按平台实例开机时长计费，不以是否占用 GPU 计费。[AutoDL 计费与数据盘](https://www.autodl.com/docs/price/)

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

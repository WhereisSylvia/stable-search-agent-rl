# R01 真实 HotpotQA Rollout 资源审计

2026-12-24（Asia/Shanghai）。本地为当前 WSL 工作区及可访问缓存。远端未连接，所有远端资源均为**尚未核实**。本地**缺失**指在检查范围内未找到或当前解释器无法导入，**已具备**指已看到对应文件、解释器或软件，**尚未核实**指当前权限或证据不足以确认可用性。

| 资源 | 本地状态与路径 | 获取方式与单份存储 |
| --- | --- | --- |
| Qwen2.5-3B-Instruct | 缺失。D01 先导及正式使用既有本地快照目录 `MODEL_PATH`，记录完整 `MODEL_REVISION`。 | 优先复用远端快照。获准后按 SHA 通过 Hugging Face 下载含两片 Safetensors、权重索引、模型配置及 tokenizer 的快照，约 **6.18 GB**。[Qwen 文件清单](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/main) |
| E5-base-v2 | 缺失。检索端及 D02 指向本地 `E5_PATH`，记录 SHA 和建库参数。 | 使用 `intfloat/e5-base-v2` 的 Safetensors、配置及 tokenizer，约 **0.44 GB**。全仓库含其他格式，约 2.19 GB。[E5 文件清单](https://huggingface.co/intfloat/e5-base-v2/tree/main) |
| HotpotQA 与 Supporting Facts | 缺失。D01 读取 `HOTPOT_PATH`，需保留原始 `_id` 或 `id`、`question`、`answer`、`supporting_facts`。 | 优先冻结官网 Fullwiki Dev（**45 MB**）用于诊断，训练集另约 535 MB，仅在需要时准备。检查 ID 唯一、标签合法和分割重叠；原始 context 只用于离线核对，Policy 输入只有问题及实际检索观测。[HotpotQA 官方下载](https://hotpotqa.github.io/#getting-started) |
| Wikipedia wiki-18 | 缺失。仓库仅有已具备的 10 行样例；真实 `CORPUS_PATH` 需绑定固定快照、摘要及行序。 | Search-R1 发布的 `wiki-18.jsonl.gz` 为 **5.12 GB**。解压 JSONL 先预算 **15–25 GB**，此范围为预留，实际大小以落盘核验为准。[语料文件](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus/tree/main) |
| 匹配的 FAISS 索引 | 缺失。 `INDEX_PATH` 和 `INDEX_ID` 待绑定语料及编码器。 | 优先复用 Search-R1 发布的 wiki-18 Flat，`part_aa`、`part_ab` 共约 **64.6 GB**，获准后按发布顺序合并。保留分片与成品时约 **129 GB**。HNSW64 可作为已部署候选，其文件大小与兼容性尚未核实。[Flat 分片](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index/tree/main)、[上游检索文档](../../docs/retriever.md) |
| Python 与依赖 | 已具备 `/home/liu/anaconda3/envs/searchr1/bin/python`（3.10.22）、torch 2.4.0（CUDA 构建 12.1）、Transformers 4.46.3、Accelerate 1.1.1、NumPy 1.26.4、datasets 3.1.0、FastAPI 0.162.5、uvicorn 0.54.0、tqdm 4.70.2、huggingface-hub 0.36.2。缺失 `faiss` 模块。 | 优先复用已有远端环境或服务。采集环境需要 CUDA 与支持 `stop_strings` 的 Transformers。自建检索端即使用 CPU FAISS，当前 E5 编码器仍调用 CUDA。GPU FAISS 另查 GPU API 和索引驻留能力。 |
| 存储、GPU、服务 | 已具备工作区所在文件系统约 **880 GiB** 可用空间。GPU 与检索服务尚未核实，当前沙盒 NVML 受限且 PyTorch 返回 CUDA 不可用。 | 检索端与采集端可分开部署。核实 Slurm 分区、可用 GPU/显存、CPU 内存、磁盘配额和挂载、服务可达性。 |

Flat 成品、压缩与解压语料、精选模型及 Dev 合计约 **91–102 GB**；同时保留发布分片约 **156–166 GB**。建议在使用分片组装的文件系统预留 **200 GB**，覆盖缓存和诊断档案，另核实共享盘配额。磁盘容量与 CPU RAM／GPU 显存分别核对。大型 Flat 加载前依据现有服务配置核算索引和数据集内存，避免在登录节点加载全量索引。

## 远端只读检查

在已授权节点设置绝对路径。记录 `MODEL_PATH`、`E5_PATH`、`HOTPOT_PATH`、`CORPUS_PATH`、`INDEX_PATH`、`D01_OUT`、`RETRIEVER_URL`（以 `/retrieve` 结尾）及 `MODEL_REVISION`、`E5_REVISION`、`CORPUS_ID`、`INDEX_ID`、`RETRIEVER_ID`。示例启动脚本含机器特定路径，按实际路径配置。保留模型 SHA、软件版本、语料和索引摘要、建库行序清单、768 维与归一化及 FAISS 距离口径。维度和行数相同仅是必要条件。当前检索器用索引返回位置访问语料行，审计要对照实际 `document.id` 及正文抽样，核实顺序、ID 唯一性和覆盖。

```bash
git rev-parse HEAD
sinfo -o '%P %a %G %l'
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
free -h
df -h "$MODEL_PATH" "$E5_PATH" "$CORPUS_PATH" "$INDEX_PATH" "$(dirname "$D01_OUT")"
du -shL "$MODEL_PATH" "$E5_PATH" "$HOTPOT_PATH" "$CORPUS_PATH" "$INDEX_PATH"
python -B -m pip check
python -B -c 'import sys,torch,transformers; print(sys.executable, torch.__version__, transformers.__version__, torch.version.cuda, torch.cuda.is_available())'
# 在检索服务环境运行
python -B -c 'import faiss,datasets,fastapi,uvicorn; print(faiss.__version__, hasattr(faiss, "index_cpu_to_all_gpus"))'
# 读取原始分割，输出条数以及关键标注字段覆盖，不打印答案内容
python -B -c 'import sys; from stable_search.evidence_mapping import load_questions; rows=load_questions(sys.argv[1]); print(len(rows), sum(bool((r.get("_id") or r.get("id")) and r.get("question") and r.get("answer") and r.get("supporting_facts")) for r in rows))' "$HOTPOT_PATH"
# 仅查询已运行且获准访问的检索服务
curl --fail --max-time 20 -H 'Content-Type: application/json' \
  --data '{"queries":["Wikipedia"],"topk":1,"return_scores":true}' "$RETRIEVER_URL"
```

在已分配、内存足够的节点，另对可信索引执行 `faiss.read_index(INDEX_PATH)` 并记录 `d`、`ntotal`、`metric_type`，与语料记录数、建库 manifest 及索引 checksum 交叉检查。可用 `sha256sum` 核实本地文档与冻结发布件。映射覆盖统计入口及输出要求见 [D01 配置](diagnostic_experiment.md#配置与运行命令)。本次未进行真实采样、模型加载或服务启动。R01 审计已获验收，远端核验待资源信息与权限，D01.3 就绪状态仍待核实。

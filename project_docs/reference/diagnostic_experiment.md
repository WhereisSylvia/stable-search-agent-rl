# D01 真实 Rollout 与 D02 轻量评价器诊断

D01 在冻结模型和检索配置下采样，先报告映射覆盖、EM 组分布和 Gold Evidence Recall，再将同一份冻结档案交给 D02 离线评分。先导和正式诊断各执行一次这套流程，评价器对照共用档案。任务顺序见 [项目计划](../PROJECT_PLAN.md)，当前研究路线见 [研究说明](../../docs/research/RESEARCH_REPORT.md)。

实验矩阵和结果状态见 [实验台账](../../docs/research/EXPERIMENTS.md)。本文维护工程接口、运行命令与产物交接。

## 数据及标注审计

采用保留 `_id` 或 `id`、`question`、`answer`、`supporting_facts` 的 HotpotQA 单一冻结评估分割。输入为原始 JSON 数组、JSONL 或 JSONL.gz。支持 `[[title,sent_id],...]` 和 `{"title":[...],"sent_id":[...]}`。仓库已有 [训练数据转换](../../scripts/data_process/qa_search_train_merge.py) 输出答案奖励字段，需另行保留原始支持标注。

- 检索语料用与 FAISS 建库行序一致的 JSONL 或 JSONL.gz。原 [DenseRetriever](../../search_r1/search/retrieval.py) 用 FAISS 标签定位语料行，`/retrieve` 返回的 `document.id` 才是诊断 ID。保留字符串和整数类型的区别，禁止把 FAISS 行号当成 `document.id` 补写。
- 真实诊断使用 v2 跨版本映射，标题与支持句规则见 [映射协议](../../docs/research/EXPERIMENTS.md#跨版本证据映射协议)。
- 正式诊断使用包含大量自然干扰文档的独立开放域语料，使用完整 wiki-18 或事先冻结的等价索引。保持问题与语料来源和版本独立可追溯，题目采样覆盖全映射及无效映射，防止条件指标掩盖覆盖问题。保留仅供接口检查的玩具语料标记。

最新依赖、存储预算及远端检查命令见 [R01 资源审计](r01_resources.md)。

## 轨迹文件与统计

新 D01 档案在兼容 v1 的基础上保存完整文档、实际注入文本、生成段、Query 字符区间、题目元数据及非特殊生成 Token 计数。历史 v1 缺失字段按 N/A 处理；在核验原始快照后可关联问答及文档。完整数据契约、统计分母和缺失条件统一见 [实验台账](../../docs/research/EXPERIMENTS.md#实验数据规范)。

Policy 提示只含问题，后续拼入生成及实际检索观测。Gold 答案和证据标签写入分析侧元数据；EM 由闭合的生成答案标签计算。[采集器](../../stable_search/capture_rollouts.py)、[离线分析器](../../stable_search/experiment_artifacts.py)

## 配置与运行命令

采样规模、模型、采样参数与冻结条件见 [实验配置](../../docs/research/EXPERIMENTS.md#实验配置)。以下示例按该台账执行。

### CPU 模拟与重分析

从仓库根目录执行。可将新的 `D01_OUT` 指向任意已有空目录。

```bash
D01_OUT="$(mktemp -d)"
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t .
python -B -c 'import sys; from tests.stable_search.test_diagnostic_rollout import write_simulation; write_simulation(sys.argv[1])' "$D01_OUT/simulated.jsonl"
CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_OUT/simulated.jsonl" > "$D01_OUT/simulated-report.json"
CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_OUT/simulated.jsonl" --rho 0.5 > "$D01_OUT/simulated-rho05.json"
```

### v2 语料映射审计

在已同步 D01.2 的仓库根目录执行。设定 `HOTPOT_PATH`、`CORPUS_PATH` 为已有输入，`HOTPOT_ID`、`CORPUS_ID` 为已核验的快照标识，`DATASET_SPLIT` 为实际分割，`D01_MAP_OUT` 为新输出目录。

```bash
set -o pipefail
mkdir -p "$(dirname "$D01_MAP_OUT")"
{
  git rev-parse HEAD
  git status --short
  CUDA_VISIBLE_DEVICES='' python -B -S -m stable_search.mapping_audit \
    --questions "$HOTPOT_PATH" --corpus "$CORPUS_PATH" \
    --dataset-id "$HOTPOT_ID" --corpus-id "$CORPUS_ID" --split "$DATASET_SPLIT" \
    --sample-size 256 --seed 42 --examples-per-status 10 --output "$D01_MAP_OUT"
} 2>&1 | tee "${D01_MAP_OUT}.log"
```

需回传 `report.json`（版本、摘要、配置及分母）、`samples.json`（按状态抽查）、`mapping.json`（按 UID 复用的评分缓存）、`target_passages.jsonl.gz`（带原语料行号的目标 Passage 子集）和同名作业日志。该子集用于复核全量扫描结果，后续离线评分读取 `mapping.json` 即可。采集器使用 v2 缓存时需覆盖每个入选 UID，可用相同采样规模和种子重建同一选题，或确认现有缓存覆盖计划中的 UID。对已归档轨迹运行 `python -B -m stable_search.diagnostic_rollout analyze --rollouts "$D01_ROLLOUTS" --mapping "$D01_MAP_OUT/mapping.json"`。可携带归档的 `experiment_artifacts run` 接收相同的 `--mapping` 参数，并保留逐文档、逐轮和题组结果。

### 资源到位后的映射和采集

使用上节生成的 v2 缓存。为本次采集设置已存在的输出父目录 `D01_OUT`，为当前采样规模准备对应的 `D01_MAP_OUT`。采样规模或种子变化时重新核对所选 UID 是否全部在缓存内。等资源就绪并获得授权后执行。事先设置 `DATASET_SPLIT`（实际分割）、`HOTPOT_PATH`（问题文件）、`CORPUS_PATH`、`INDEX_PATH`、`E5_PATH`（本地目录）、`CORPUS_ID`、`INDEX_ID`、`RETRIEVER_ID`（已核验的固定版本或文件摘要）。使用已有检索服务时，`RETRIEVER_URL` 指向对应的 `/retrieve`，并验证服务响应中的 ID 属于审计时使用的语料。

```bash
# 没有现成服务时，在已有 FAISS/E5 环境的独立终端运行。
HF_HUB_OFFLINE=1 python -B -m search_r1.search.retrieval_server \
  --index_path "$INDEX_PATH" --corpus_path "$CORPUS_PATH" \
  --retriever_name e5 --retriever_model "$E5_PATH" --topk 3
```

在采集环境设置 `MODEL_PATH` 为该 profile 对应的已有本地快照目录，`MODEL_REVISION` 为该目录的提交 SHA 或摘要。检索服务地址按部署填写，例如同一主机的 `http://127.0.0.1:8000/retrieve`。

```bash
capture_d01() {
  HF_HUB_OFFLINE=1 python -B -m stable_search.capture_rollouts \
    --profile "$1" --batch-size "$2" --questions "$HOTPOT_PATH" --split "$DATASET_SPLIT" \
    --mapping "$D01_MAP_OUT/mapping.json" --model-path "$MODEL_PATH" \
    --model-revision "$MODEL_REVISION" --corpus-id "$CORPUS_ID" \
    --index-id "$INDEX_ID" --retriever-id "$RETRIEVER_ID" \
    --retriever-url "$RETRIEVER_URL" --output "$D01_OUT/$1-$2.jsonl"
}

# 本地采集接口验收用 0.5B 快照和对应的 8 题映射。
# capture_d01 local 8

# 远端开放域先导用 3B 快照和对应的 64 题映射。
capture_d01 pilot 64

CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_OUT/pilot-64.jsonl" --mapping "$D01_MAP_OUT/mapping.json" > "$D01_OUT/pilot-64-report.json"

# 完成 D02 先导并确认正式资源与规模后，在独立阶段使用对应 v2 映射及冻结配置。
# capture_d01 formal 256
```

各阶段验收与依赖见 [任务计划](../PROJECT_PLAN.md#近期执行顺序)，实验运行状态见 [实验台账](../../docs/research/EXPERIMENTS.md#运行归档与分析记录)。

## 反事实 IG 作业与回传

设 `D01_ROLLOUTS`、`HOTPOT_PATH`、`D01_MAP_OUT` 指向已核验的 D01 原始轨迹、原始问答及映射目录。设置 `MODEL_PATH`、`MODEL_REVISION` 为 D01 使用的现有本地快照与 manifest 中的版本。使用新目录 `IG_OUT`。示例选择 20 个全错组及 4 个混合组，保存实际选中数量。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m stable_search.ig_evaluation run \
  --rollouts "$D01_ROLLOUTS" --questions "$HOTPOT_PATH" \
  --mapping "$D01_MAP_OUT/mapping.json" --policy-path "$MODEL_PATH" \
  --policy-revision "$MODEL_REVISION" --device cuda --dtype float16 \
  --all-wrong-groups 20 --mixed-groups 4 --n-counterfactuals 3 \
  --seed 42 --batch-size 4 --output "$IG_OUT"

CUDA_VISIBLE_DEVICES='' python -B -m stable_search.ig_evaluation analyze "$IG_OUT"
```

必须下载保存 `config.json`（代码摘要、模型与数据版本、种子、配置、输入和结果摘要及耗时）、`groups.jsonl`（原始分母、入选 UID 和 EM）、`steps.jsonl`（评分、三路来源、长度、Gold 增量和失败状态）、`summary.json` 和 `run.log`。独立保留一份可定位的 D01 原始档案、对应问答、v2 映射缓存，已有采集日志一并保留。IG 目录仅引用这些输入和校验摘要。

模型在 `eval` 和 `inference_mode` 下批量前向。右填充由 attention mask 屏蔽。先从 `[batch, length, hidden]` 取预测每个答案 Token 的前一位置，再用原 LM head 投影为 `[待评分答案 Token 数, vocab]`，仅对这些 logits 用 FP32 归一化。上下文相同的真实或反事实输入可复用同一次分数，并保留各自的抽样来源。

## 历史 E5 离线评价与归档

历史 E5 评分已暂停。当前通用归档工具继续用于 Gold 分析与离线复算。历史 E5 评分可用以下示例复算。实际评分前安装的 E5 快照应与记录的 revision 一致。新档案内嵌返回文本；旧档案使用 `--corpus` 指向经核验的原始语料进行补齐。可传入 `--saved-scores` 复用 D02.1 输出；仅做 Gold 诊断时省略两种 E5 参数。完整数据规范与指标定义见 [实验台账](../../docs/research/EXPERIMENTS.md#指标定义)。

```bash
# 采集被中断时，检查已写入的完整组和可读前缀。
python -B -m stable_search.experiment_artifacts inspect "$D01_ROLLOUTS"

# 资源齐备后在 CPU 上离线分析，D02_RUN 必须是不存在的路径。
HF_HUB_OFFLINE=1 python -B -m stable_search.experiment_artifacts run \
  --rollouts "$D01_ROLLOUTS" --questions "$HOTPOT_PATH" --mapping "$D01_OUT/mapping.json" \
  --encoder-path "$E5_PATH" --encoder-revision "$E5_REVISION" --output "$D02_RUN"

python -B -m stable_search.experiment_artifacts verify "$D02_RUN"
python -B -m stable_search.experiment_artifacts pack "$D02_RUN" "$D02_RUN.zip"
# 下载到本地后，解包、核验并重算。先将下列变量换成实际路径。
scp "$REMOTE_HOST:$REMOTE_ZIP" "$LOCAL_ZIP"
python -B -m stable_search.experiment_artifacts unpack "$LOCAL_ZIP" "$LOCAL_RUN"
python -B -m stable_search.experiment_artifacts replay "$LOCAL_RUN" "$LOCAL_REPLAY"
```

`replay` 使用归档的 E5 分数和本地文档子集，无需检索服务。如果需要重新编码，使用解包后的 `rollouts.jsonl`、`questions.json` 和 `documents.jsonl`，在新目录运行 `run` 并指定本地 E5 快照。可添加 `--capture-log` 保存原采集日志，`--bridge-labels` 保存经过独立复核的文档标注。

| 历史指标 | 口径 |
| --- | --- |
| E5–EM 关联 | 逐轨迹最高有效 E5 文档分与 EM 的总体关联。混合组内只纳入同时含正确与错误已评分轨迹的组。 |
| E5–Gold 排序（历史口径） | E5 逐轨迹最高有效文档分对比最终 Gold Recall，按 Gold 有效一致的同题组计算 Spearman（平均秩，组间取定义组均值）与 Pairwise Accuracy（Gold 不同且两轨迹分数有效的配对为分母，E5 并列计半分）。全错组单列同口径。另在轨迹内用每轮最高 E5 对比该轮增量 Recall，并在同轮去重后比较 Gold 与非 Gold 文档对。 |

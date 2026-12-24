# D01 真实 Rollout 与 D02 轻量评价器诊断

D01 在冻结模型和检索配置下采样，先报告映射覆盖、EM 组分布和 Gold Evidence Recall，再将同一份冻结档案交给 D02 离线评分。先导和正式诊断各执行一次这套流程，评价器对照共用档案。任务顺序见 [项目计划](../PROJECT_PLAN.md)，当前研究路线见 [研究说明](../PROJECT.md)。

研究假设、实验矩阵和结果状态见 [实验台账](../EXPERIMENTS.md)。本文提供数据契约、指标计算口径和运行命令。

## 数据及标注审计

采用保留 `_id` 或 `id`、`question`、`answer`、`supporting_facts` 的 HotpotQA 单一冻结评估分割。输入为原始 JSON 数组、JSONL 或 JSONL.gz。支持 `[[title,sent_id],...]` 和 `{"title":[...],"sent_id":[...]}`。仓库已有 [训练数据转换](../../scripts/data_process/qa_search_train_merge.py) 输出答案奖励字段，需另行保留原始支持标注。

- 检索语料用与 FAISS 建库行序一致的 JSONL 或 JSONL.gz。原 [DenseRetriever](../../search_r1/search/retrieval.py) 用 FAISS 标签定位语料行，`/retrieve` 返回的 `document.id` 才是诊断 ID。保留字符串和整数类型的区别，禁止把 FAISS 行号当成 `document.id` 补写。
- 优先取 corpus `title` 字段，否则读出 `contents` 首行的引号标题。先用 Unicode NFC、空白折叠和下划线转空格做精确匹配，只有唯一标题变体时才回退到 casefold。相同标题的多行、大小写回退歧义、缺标题、缺 ID 或全语料中重复的候选 ID 均记录失败。缺失或格式错误的 `supporting_facts` 分开计数。
- 每道题去重后，只有所有支持标题都能映射时才输出有效的 `gold_document_ids`。部分匹配仍保留逐标题审计，题级标签为 `null`。报告完整映射题数／全部题数、完整映射题数／有合法标注题数、已映射支持标题实例数／支持标题实例数。标题实例按题去重。题级失败原因可以重叠。
- 同标题多分块可能包含不同支持句，精确文档 ID 口径暂不合并分块。标题相同也不能保证 Wikipedia 版本、段落和支持句一致。重定向、别名、同名消歧、返回排序、截取后模型能看到的证据以及模型是否使用证据，都需要单独核验。完整覆盖只说明这套规则找到了所有支持标题对应的 ID。
- 正式诊断使用包含大量自然干扰文档的独立开放域语料，使用完整 wiki-18 或事先冻结的等价索引。保持问题与语料来源和版本独立可追溯，题目采样覆盖全映射及无效映射，防止条件指标掩盖覆盖问题。保留仅供接口检查的玩具语料标记。

最新依赖、存储预算及远端检查命令见 [R01 资源审计](r01_resources.md)。

## 轨迹文件与统计

新 D01 档案在兼容 v1 的基础上保存完整文档、实际注入文本、生成段、Query 字符区间、题目元数据及非特殊生成 Token 计数。历史 v1 缺失字段按 N/A 处理；在核验原始快照后可关联问答及文档。完整数据契约、统计分母和缺失条件统一见 [实验台账](../EXPERIMENTS.md#实验数据规范)。

Policy 提示只含问题，后续拼入生成及实际检索观测。Gold 答案和证据标签写入分析侧元数据；EM 由闭合的生成答案标签计算。[采集器](../../stable_search/capture_rollouts.py)、[离线分析器](../../stable_search/experiment_artifacts.py)

## 配置与运行命令

采样规模、模型、采样参数与冻结条件见 [实验配置](../EXPERIMENTS.md#实验配置)。以下示例按该台账执行。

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

### 资源到位后的映射和采集

以下命令是现有 v1 入口参考。等档案字段满足采集验收、获得资源许可后再用于真实诊断。事先设置 `DATASET_SPLIT`（实际分割）、`HOTPOT_PATH`（问题文件）、`CORPUS_PATH`、`INDEX_PATH`、`E5_PATH`（本地目录）、`CORPUS_ID`、`INDEX_ID`、`RETRIEVER_ID`（已核验的固定版本或文件摘要）。使用已有检索服务时，`RETRIEVER_URL` 指向对应的 `/retrieve`，并验证服务响应中的 ID 属于审计时使用的语料。

```bash
CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout audit \
  --questions "$HOTPOT_PATH" --corpus "$CORPUS_PATH" --corpus-id "$CORPUS_ID" \
  > "$D01_OUT/mapping.json"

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
    --mapping "$D01_OUT/mapping.json" --model-path "$MODEL_PATH" \
    --model-revision "$MODEL_REVISION" --corpus-id "$CORPUS_ID" \
    --index-id "$INDEX_ID" --retriever-id "$RETRIEVER_ID" \
    --retriever-url "$RETRIEVER_URL" --output "$D01_OUT/$1-$2.jsonl"
}

# 本地环境使用 0.5B 快照。
capture_d01 local 8

# 远端环境切换到 3B 快照，先运行先导。
capture_d01 pilot 64

CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_OUT/pilot-64.jsonl" > "$D01_OUT/pilot-64-report.json"

# 完成 D02 先导并确认正式资源与规模后，按冻结配置执行。
capture_d01 formal 256
```

各阶段验收与依赖见 [任务计划](../PROJECT_PLAN.md#近期执行顺序)，实验运行状态见 [实验台账](../EXPERIMENTS.md#真实结果失败分析与决策)。

## D02 离线评价协议

D02.2 负责归档、评分、分组统计及导出。实际评分前安装的 E5 快照应与记录的 revision 一致。新档案内嵌返回文本；旧档案使用 `--corpus` 指向经核验的原始语料进行补齐。可传入 `--saved-scores` 复用 D02.1 输出；仅做 Gold 诊断时省略两种 E5 参数。完整数据规范与指标定义见 [实验台账](../EXPERIMENTS.md#指标定义)。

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

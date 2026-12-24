# D01 真实 Rollout 与 D02 轻量评价器诊断

D01 在冻结模型和检索配置下采样，先报告映射覆盖、EM 组分布和 Gold Evidence Recall，再将同一份冻结档案交给 D02 离线评分。先导和正式诊断各执行一次这套流程，评价器对照共用档案。任务顺序见 [项目计划](../PROJECT_PLAN.md)，当前研究路线见 [研究说明](PROJECT.md)。

研究假设、实验矩阵和结果状态见 [实验台账](../EXPERIMENTS.md)。本文提供数据契约、指标计算口径和运行命令。

## 数据及标注审计

采用保留 `_id` 或 `id`、`question`、`answer`、`supporting_facts` 的 HotpotQA 单一冻结评估分割。输入为原始 JSON 数组、JSONL 或 JSONL.gz。支持 `[[title,sent_id],...]` 和 `{"title":[...],"sent_id":[...]}`。仓库已有 [训练数据转换](../scripts/data_process/qa_search_train_merge.py) 输出答案奖励字段，需另行保留原始支持标注。

- 检索语料用与 FAISS 建库行序一致的 JSONL 或 JSONL.gz。原 [DenseRetriever](../search_r1/search/retrieval.py) 用 FAISS 标签定位语料行，`/retrieve` 返回的 `document.id` 才是诊断 ID。保留字符串和整数类型的区别，禁止把 FAISS 行号当成 `document.id` 补写。
- 优先取 corpus `title` 字段，否则读出 `contents` 首行的引号标题。先用 Unicode NFC、空白折叠和下划线转空格做精确匹配，只有唯一标题变体时才回退到 casefold。相同标题的多行、大小写回退歧义、缺标题、缺 ID 或全语料中重复的候选 ID 均记录失败。缺失或格式错误的 `supporting_facts` 分开计数。
- 每道题去重后，只有所有支持标题都能映射时才输出有效的 `gold_document_ids`。部分匹配仍保留逐标题审计，题级标签为 `null`。报告完整映射题数／全部题数、完整映射题数／有合法标注题数、已映射支持标题实例数／支持标题实例数。标题实例按题去重。题级失败原因可以重叠。
- 同标题多分块可能包含不同支持句，精确文档 ID 口径暂不合并分块。标题相同也不能保证 Wikipedia 版本、段落和支持句一致。重定向、别名、同名消歧、返回排序、截取后模型能看到的证据以及模型是否使用证据，都需要单独核验。完整覆盖只说明这套规则找到了所有支持标题对应的 ID。
- 正式诊断使用包含大量自然干扰文档的独立开放域语料，使用完整 wiki-18 或事先冻结的等价索引。保持问题与语料来源和版本独立可追溯，题目采样覆盖全映射及无效映射，防止条件指标掩盖覆盖问题。保留仅供接口检查的玩具语料标记。

最新依赖、存储预算及远端检查命令见 [R01 资源审计](r01_resources.md)。

## 轨迹文件与统计

采集和分析各有独立入口。现有版本化 JSONL 分析器也读取 JSONL.gz，可复用同一文件扫描 `rho` 和证据方差阈值。首行包含采样类型、预期组大小、轮数和版本配置。轨迹由 `(data_source, uid, trajectory_id)` 唯一标识。分析拒绝少组、部分组或重复轨迹 ID，采集中断后重试使用新路径。

**现有 v1 能力。** 采集器已写入逐轮 Query、顺序不变的文档 ID、生成段落、模型最终答案、终止原因、EM、Gold ID 与运行配置。检索正文仅在采集中用于拼装上下文，原始问题和标准答案也未落盘。现有 v1 输出可用于已实现的 EM 和 Gold 诊断。[采集器](../stable_search/capture_rollouts.py)、[离线分析器](../stable_search/diagnostic_rollout.py)

**真实采集前的验收要求。** 轨迹档案需包含原始问题、标准答案、完整生成段落、解析后的答案、EM、终止原因，以及每次实际搜索的轮次、原始派发 Query、按返回顺序排列的文档 ID 和完整文档文本。另保留实际注入模型的上下文或足以逐字还原的字段与截断参数，区分检索可见和模型可见文本。空检索用空列表；保留文档 ID 类型。归档映射报告与原始问题及语料的固定版本或摘要。验证 v1 分析兼容，旧数据用于 D02 前须按摘要核验问题和语料，并能据 ID 唯一、完整地恢复分数所需文档与原问题答案。任何评分缺口保留缺失标记。

**信息隔离。** Policy 的初始输入由问题构造，后续只拼接其生成与所调用检索的观测。请求继续由 Policy 发出的 Query 构造。标准答案和 Gold 标签只进入独立档案、EM 与离线评价流程。使用固定生成与检索响应，在采集测试中核对修改标准答案或 Gold 标签只会影响评价侧字段。

```jsonl
{"type":"manifest","schema_version":1,"kind":"simulated","groups":1,"group_size":2,"max_search_rounds":3}
{"data_source":"hotpotqa","uid":"q1","trajectory_id":0,"answer_em":0,"gold_document_ids":["a"],"searches":[]}
{"data_source":"hotpotqa","uid":"q1","trajectory_id":1,"answer_em":0,"gold_document_ids":["a"],"searches":[{"query":"query","document_ids":["a"]}]}
```

二值 EM 由落盘的 `answer_em` 提供。采集器仅从模型新生成的片段提取闭合的 `<answer>`，使用 [Search-R1 EM 归一化](../verl/utils/reward_score/qa_em.py)。格式错误、截断或用尽搜索预算后仍请求搜索的轨迹 EM 为 0，终止原因保留供复核。题目提示只使用问题文本，不注入黄金答案、支持标题或 HotpotQA 自带上下文。

| 指标 | 计算口径 |
| --- | --- |
| 零方差／全错／全对比例 | 各组分别以组内二值 EM 样本方差为零、全 0 或全 1 判定，分母为全部问题组。分别报告计数及总体 EM |
| 整体／条件可恢复率 | 复用 L05.2。分子为全错、标签有效一致、完整且最终证据样本方差严格大于 `1e-8` 的组。分母分别为全部组、证据有效一致的完整全错组 |
| Evidence Reward 方差 | L05.1 的累积文档 Recall，重复命中只加一次。报告标签有效一致组的逐组样本方差及平均，并单列有效全错组平均 |
| Evidence–EM 相关性 | 用有效标签下的最终 Recall 和二值 EM 算总体 Pearson。真实诊断另在有效且标签一致的混合组内去均值并汇总 Pearson，报告组数、轨迹数和有效配对数。当前分析器的组内项对所有有效一致组去均值，真实诊断需单列混合组口径 |
| 不同 Recall 下的 EM | 各自报告 `Recall=0`、`0<Recall<1`、`Recall=1` 桶的轨迹数、答对数及 EM |
| SNR 保留比例 | 复用 L04，默认 `rho=0.8`。报告保留组、轨迹、答案样本方差质量、可恢复组各自的保留比 |
| 搜索次数与有效搜索 | 报告总调用数、至少搜索一次的轨迹数和每轨迹平均搜索次数。有效搜索比例为有至少一个返回文档的实际调用数／实际调用总数 |
| 零增益搜索 | L05.1 Recall 增量为零的次数／有效标签轨迹的实际搜索次数，其中包括空返回 |
| 重复检索 | 对 Query 做 casefold 与空白折叠。此前已搜索的 Query 次数／搜索总数。至少返回一个历史出现文档的次数／搜索总数。按轮去重、跨轮出现的文档计数／按轮去重的返回文档总数 |

先报告真实题目及标题覆盖、映射失败原因和有效配对分母，再解读证据指标。`null`、空证据集合、经复核发现错误的映射仅参与 EM 与通用搜索指标。组内证据集合不一致时，排除该组的证据方差、组内相关与可恢复资格。若某轨迹标签经核实有效，仍可按其自身标签纳入总体相关、Recall 分桶及逐轮增量。空分母与未定义相关输出 JSON `null`。总答案方差为零时，SNR 保留 0 个组，方差质量保留比例为 `null`。真实诊断另报告有效全错组的 Recall 范围、结果分布及代表性排序；组内 EM 无变化时只分析证据差异。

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

以下命令是现有 v1 入口参考。等档案字段满足采集验收、获得资源许可后再用于真实诊断。事先设置 `HOTPOT_PATH`（问题文件）、`CORPUS_PATH`、`INDEX_PATH`、`E5_PATH`（本地目录）、`CORPUS_ID`、`INDEX_ID`、`RETRIEVER_ID`（已核验的固定版本或文件摘要）。使用已有检索服务时，`RETRIEVER_URL` 指向对应的 `/retrieve`，并验证服务响应中的 ID 属于审计时使用的语料。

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
    --profile "$1" --batch-size "$2" --questions "$HOTPOT_PATH" \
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

**D02.1 在原工作区通过 CPU 测试，评分器待单独同步。** 现有 D01 v1 轨迹通过 UID 关联原始问答文件，并以逐轮返回顺序和类型不变的 `document_ids` 关联冻结语料 JSONL／JSONL.gz 的 `id`、`contents`。真实轨迹核对问答摘要，每次评分使用单一数据源。语料版本须按 R01 清单核验。E5 使用完整返回文本对应的语料正文，按 tokenizer 上限截断；实际注入上下文、截断比例和真实评分成本待后续核验。

编码器以本地快照加载，在 `eval` 和推理模式下对非 padding token 做均值池化。先对唯一的 `query: Question: … Answer: …` 与 `passage: …` 批量编码得到 `[B, D]`，统一作 FP32 L2 归一化，再对每个实际返回位置计算 `dot(unit_query, unit_document)`。重复文本只编码一次，每轮保留原始返回顺序、重复位置和最高有效分。空轮及缺失或无效文档使用 JSON `null`，文档状态区分缺失和正文无效。歧义 ID、错误问答摘要和非法向量直接报错。输出保留 D01 manifest 和轨迹键，作为离线评分结果。同步后，从仓库根目录运行以下命令。

```bash
HF_HUB_OFFLINE=1 python -B -m stable_search.e5_relevance \
  --rollouts "$D01_ROLLOUTS" --questions "$HOTPOT_PATH" --corpus "$CORPUS_PATH" \
  --model-path "$E5_PATH" --batch-size 32 --device cpu > "$D01_OUT/e5-scores.json"
```

| 分析项 | 提议口径，先导后冻结 |
| --- | --- |
| 排序一致性 | 同一问题内比较同轨迹和同轮结果。轮级 E5 max 对比 Gold Recall 增量；轨迹级暂用已评分轮的最高分对比最终 Gold Recall。报告可比较对的排序一致率、平局和分母，单列全错组；按搜索轮数检查 max 聚合偏差。此处轨迹汇总用于诊断。 |
| 支持证据区分 | 映射有效时比较已标注支持文档与其余返回文档的分数，同时用每轮是否命中已标注支持文档分层。报告样本数、分数分布和组内可比的区分结果；标注外文档仍可能有用。 |
| 桥接证据 | 在源数据可识别的 bridge 问题中，人工复核少量已有标注案例，区分桥接文档和直接提及标准答案的支持文档，单列不含答案字符串的桥接例与答词重合误判。复核仅作离线评价，报告覆盖及样本量。 |
| EM 关联 | 用明确的轨迹级汇总分数分别报告整体关联和混合组内去均值关联，同批给出 Gold Recall 对照和有效分母。全错组改看证据排序和可信案例。 |
| 实际成本 | 分别记录载入、文档及问题编码、聚合和总墙钟耗时，附设备、批大小、任务规模、缓存状态和吞吐量，与 D01 采集耗时对照。 |

非零分数方差作为描述统计。阶段决策和验收见 [实验台账](../EXPERIMENTS.md#真实结果失败分析与决策)。

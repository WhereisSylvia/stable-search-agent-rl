# D01 训练前真实 Rollout 诊断

D01 在冻结模型上采样，先测量 GRPO 二值答案奖励全错且零方差的组中有多少具备可区分的证据奖励，再估计证据召回与最终 EM 的关联。诊断支持决定是否继续评估 E1/E2。任务编号见 [项目计划](../PROJECT_PLAN.md)，奖励和优势定义见 [L05 设计](l05_evidence_design.md)。

## 研究假设

- **H1**：部分全错组在文档级最终 Recall 上存在超过 L05.2 阈值的组内差异。
- **H2**：最终 Recall 更高的轨迹具有更高的 EM。总体 Pearson 包含题目间差异，同时报告组内去均值 Pearson 和分层 EM。探索结果按问题组解读，组内轨迹共享题目和标注。相关性只能描述关联，检索干预才能检验证据的因果作用。
- **补充诊断**：对同一批轨迹运行 L04 SNR，量化仅基于答案方差时保留的组、轨迹、方差质量和可恢复组。D01 使用二值 EM 作为 GRPO 奖励代理。若后续训练使用混合奖励，需要在对应真实奖励上重新测量零方差与 SNR。

## 数据及标注审计

采用保留 `_id` 或 `id`、`question`、`answer`、`supporting_facts` 的 HotpotQA 单一冻结评估分割。输入为原始 JSON 数组、JSONL 或 JSONL.gz。支持 `[[title,sent_id],...]` 和 `{"title":[...],"sent_id":[...]}`。仓库已有 [训练数据转换](../scripts/data_process/qa_search_train_merge.py) 输出答案奖励字段，需另行保留原始支持标注。

- 检索语料用与 FAISS 建库行序一致的 JSONL 或 JSONL.gz。原 [DenseRetriever](../search_r1/search/retrieval.py) 用 FAISS 标签定位语料行，`/retrieve` 返回的 `document.id` 才是诊断 ID。保留字符串和整数类型的区别，禁止把 FAISS 行号当成 `document.id` 补写。
- 优先取 corpus `title` 字段，否则读出 `contents` 首行的引号标题。先用 Unicode NFC、空白折叠和下划线转空格做精确匹配，只有唯一标题变体时才回退到 casefold。相同标题的多行、大小写回退歧义、缺标题、缺 ID 或全语料中重复的候选 ID 均记录失败。缺失或格式错误的 `supporting_facts` 分开计数。
- 每道题去重后，只有所有支持标题都能映射时才输出有效的 `gold_document_ids`。部分匹配仍保留逐标题审计，题级标签为 `null`。报告完整映射题数／全部题数、完整映射题数／有合法标注题数、已映射支持标题实例数／支持标题实例数。标题实例按题去重。题级失败原因可以重叠。
- 同标题多分块可能包含不同支持句，精确文档 ID 口径暂不合并分块。标题相同也不能保证 Wikipedia 版本、段落和支持句一致。重定向、别名、同名消歧、返回排序、截取后模型能看到的证据以及模型是否使用证据，都需要单独核验。完整覆盖只说明这套规则找到了所有支持标题对应的 ID。
- 正式诊断使用包含大量自然干扰文档的独立开放域语料，使用完整 wiki-18 或事先冻结的等价索引。保持问题与语料来源和版本独立可追溯，题目采样覆盖全映射及无效映射，防止条件指标掩盖覆盖问题。保留仅供接口检查的玩具语料标记。

### 本地资源实查

| 资源 | 本次状态 |
| --- | --- |
| 模型 | 在 Hugging Face 本地缓存及扫描路径内未找到 Qwen2.5-0.5B/3B-Instruct 或 E5 检索模型 |
| 数据 | 未找到含 `supporting_facts` 的 HotpotQA 原始分割 |
| 语料与索引 | 只有仓库内 10 行 `example/corpus.jsonl` 可用于接口核对，未找到开放域语料或配套 FAISS 索引，现有 `searchr1` 环境也无 `faiss` |
| GPU | 沙盒内 NVML 受限、PyTorch 可见设备数为 0。沙盒外只读查询识别 RTX 3060 Laptop GPU，6144 MiB 总显存、当时空闲 5164 MiB，驱动 555.97 |

扫描覆盖项目及 `~/learn`、`~/mnt`、`~/tmp`、常见 Hugging Face 缓存和可读的 Windows 用户目录。用两条合成支持标注验证仓库样例语料，完整映射 1/2、标题覆盖 3/4，命中真实样例文档 ID `"0"` 和 `"1"`。另一题缺一个标题。真实 HotpotQA 与部署索引的覆盖率待远端审计。

## 轨迹文件与统计

采集和分析各有独立入口。分析只读取版本化 JSONL，可复用同一文件扫描 `rho` 和证据方差阈值。普通 JSONL 和 JSONL.gz 均可读。首行声明采样类型、预期组数、每组轨迹数和最大搜索轮次。轨迹行按 `(data_source,uid,trajectory_id)` 唯一，可任意打乱。真实采集另外记录模型/数据/语料/索引/检索器版本、采样参数、逐次生成、最终答案和终止原因。只有实际成功调用的搜索写入历史，空返回写为 `[]`。采集中断会留下不完整文件，分析拒绝少组、部分组或重复轨迹 ID。重试使用新输出路径。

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
| Evidence–EM 相关性 | 有有效标签的轨迹上计算最终 Recall 与二值 EM 的 Pearson。同时对证据有效一致的每个组内两变量分别去均值后，汇总计算组内 Pearson |
| 不同 Recall 下的 EM | 各自报告 `Recall=0`、`0<Recall<1`、`Recall=1` 桶的轨迹数、答对数及 EM |
| SNR 保留比例 | 复用 L04，默认 `rho=0.8`。报告保留组、轨迹、答案样本方差质量、可恢复组各自的保留比 |
| 搜索次数与有效搜索 | 报告总调用数、至少搜索一次的轨迹数和每轨迹平均搜索次数。有效搜索比例为有至少一个返回文档的实际调用数／实际调用总数 |
| 零增益搜索 | L05.1 Recall 增量为零的次数／有效标签轨迹的实际搜索次数，其中包括空返回 |
| 重复检索 | 对 Query 做 casefold 与空白折叠。此前已搜索的 Query 次数／搜索总数。至少返回一个历史出现文档的次数／搜索总数。按轮去重、跨轮出现的文档计数／按轮去重的返回文档总数 |

`null` 和空证据集合仅参与 EM 与通用搜索指标，排除在证据统计外。组内证据集合不一致时，排除该组的证据方差、组内相关与可恢复资格，仍可按各轨迹自身有效标签纳入总体相关、Recall 分桶及逐轮增量。空分母一律输出 JSON `null`。Pearson 在有效配对不足两条或任一变量恒定时也输出 `null`。总答案方差为零时，SNR 保留 0 个组且方差质量保留比例为 `null`。

## 配置与运行命令

| 阶段 | 模型 | B（问题数） | G | 轨迹数 | 默认推理微批 |
| --- | --- | ---: | ---: | ---: | ---: |
| D01.2 可选本地冒烟 | Qwen2.5-0.5B-Instruct | 8 | 4 | 32 | 1 |
| D01.3 远端先导 | Qwen2.5-3B-Instruct | 64 | 8 | 512 | 4 |
| D01.3 远端正式诊断 | 同一 3B 快照 | 256～512 | 8 | 2048～4096 | 4 |

初始提案固定 FP16、温度 0.8、top-p 0.95、最大真实搜索 3 次、检索 top-k=3，每个生成轮次最多 256 个新 Token。每篇返回文档最多注入 1600 字符。上下文超过 8192 Token 时停止并报告，避免静默截断。默认种子为 42，冻结同一分割、语料和生成配置再复测。先导检查端到端耗时、标签覆盖、回答解析和搜索截断后再冻结正式配置。远端使用预先分配的一张 GPU 运行采集，检索服务可在另一资源上运行。推理微批可根据显存调整，调整后记录配置。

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

事先设置 `HOTPOT_PATH`（问题文件）、`CORPUS_PATH`、`INDEX_PATH`、`E5_PATH`（本地目录）、`CORPUS_ID`、`INDEX_ID`、`RETRIEVER_ID`（已核验的固定版本或文件摘要）。使用已有检索服务时，`RETRIEVER_URL` 指向对应的 `/retrieve`，并验证服务响应中的 ID 属于审计时使用的语料。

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

# 远端环境切换到 3B 快照，再分别运行先导和正式诊断。
capture_d01 pilot 64
capture_d01 formal 256  # 也可在正式配置冻结后选择 512

CUDA_VISIBLE_DEVICES='' python -B -m stable_search.diagnostic_rollout analyze \
  --rollouts "$D01_OUT/pilot-64.jsonl" > "$D01_OUT/pilot-64-report.json"
```

## 验收与待办

| 阶段 | 验收条件 | 状态 |
| --- | --- | --- |
| D01.1 | 核查本地资源。用样例及模拟语料验证标题和 ID、覆盖率、失败原因。所有离线指标与手算一致。模拟落盘可反复重分析且拒绝残缺输入。CPU 回归通过 | 离线验收通过，真实数据覆盖待测 |
| D01.2 | 保存 8 个完整问题组共 32 条真实轨迹。抽查生成的 Query、服务返回 ID、空返回及 EM 解析，统计能离线重跑。说明映射和行为异常 | 本地可选，资源缺失 |
| D01.3 | 核验真实标注覆盖、索引和语料行序。先验收 64×8 的采集和资源开销，再按冻结配置采集 256～512×8，归档覆盖率、各指标及代表样例 | 待远端资源和执行 |

远端待办包括取得获准使用的 HotpotQA 分割、两款模型的已审批快照、冻结开放域语料和 FAISS 索引、与建库相同的 E5 编码器和 GPU 运行权限。确认索引构建清单、行序、ID 唯一性和样本返回 ID。对频发的标题缺失、多分块及版本错配抽样人工复核。若证据标签覆盖或有效对比不足，记录限制并保留 H1/H2 待验证状态。检查相关方向和分母，并报告全错组的证据差异及其对采样种子的敏感性。任何大规模资源下载及后续训练另行授权。

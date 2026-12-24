# 实验计划与记录

本项目唯一的实验台账。研究方向见 [PROJECT](PROJECT.md)，数据契约、指标计算及命令见 [诊断运行手册](reference/diagnostic_experiment.md)。当前科研实验全部待运行，工程验收记录集中在本文下半部。

## 研究假设

| 假设 | 验证方法 | 状态 |
| --- | --- | --- |
| 困难多跳题可能频繁出现全错零方差组，组内二值 EM 缺少相对学习信号。 | D01 在筛选前统计零方差、全错、全对和混合组。以实际训练奖励做后续对照。 | 待运行 |
| 同样答错的轨迹可能检索到不同质量的证据。 | D01 报告 Gold 映射覆盖、全错组内最终 Recall 方差与可恢复率。Recall 与 EM 关联在总体和混合组内单列。 | 待运行 |
| 冻结 Rollout Policy 的反事实 IG 能区分同为答错的搜索步骤。 | D02.2 比较 Actor 可见真实检索与长度相近的反事实。检验 IG 稳定性、与新增 Gold 的关系和评分成本。 | 待运行 |

## 主要实验矩阵

| 阶段 | 样本或训练对照 | 状态 |
| --- | --- | --- |
| D01.2 跨版本映射审计 | 建议 256 题，完整扫描已冻结 Wiki-18 | CPU fixtures 已验证，真实数据待运行 |
| D01 本地接口冒烟 | 8 题 × 4 轨迹 | 待运行，资源与档案检查未齐 |
| D01 远端先导 | 64 题 × 8 轨迹 | 待运行 |
| D02.2 IG 远端先导 | 复用 D01 64×8 档案，从中选 16～32 组评分，以全错组为主 | CPU 测试通过，真实数据待运行 |
| D01 正式诊断 | 目标 256 题 × 8 轨迹，规模待确认 | 待运行 |
| D02 正式诊断 | 同一份 D01 正式档案，使用先导后冻结的评价口径 | 待运行 |
| Baseline Search-R1 GRPO | 原始训练基线 | 待运行 |
| GRPO + SNR Filtering | 隔离筛选效应 | 待运行 |
| GRPO + Evidence Advantage | 隔离辅助优势效应，评价器与公式待定 | 待运行 |
| GRPO + SNR Filtering + Evidence Advantage | 检验组合及其相互作用 | 待运行 |
| 同等监督的 Reward Shaping | 选定评价器后确定。Gold 监督基线单独标明支持标注来源。 | 待运行 |

## 实验配置

- D01 冻结保留支持事实的 HotpotQA 分割、Qwen2.5-0.5B-Instruct（本地冒烟）或 Qwen2.5-3B-Instruct（远端）与匹配的语料/索引。本地微批默认 1，远端 4。现有采集默认 FP16、温度 0.8、top-p 0.95、最多 3 次实际搜索、检索 top-k=3、每轮至多 256 个新 Token。每篇文档最多注入 1600 字符，超过 8192 Token 上下文预算会报错。默认种子为 42。记录分割、采样 UID 清单、模型及检索配置、资源和微批大小。使用实际 UID 清单记录先导与正式样本交集。
- D02.2 使用与 D01 采集相同的冻结 Policy 和 tokenizer，默认三个反事实。暂停 E5 证据评价，E5 检索和 Gold 诊断继续用于 D01。旧 E5 评分和可携带归档保留作历史复算。
- 正式训练在先导通过后冻结模型、数据划分、索引、评价器、种子与训练超参。主对照按生成 Token 预算对齐。同时记录采样轨迹数、保留组数、Actor Update Token（主／辅助）、检索次数、优化器步数、阶段耗时及 GPU Hours。用 HotpotQA 主评测，后续评估其他多跳及单跳 QA 的泛化与过度搜索。

## 实验数据规范

输入兼容 D01 schema v1。采集器逐微批追加并刷新 JSONL，首行 manifest 指定种子、资源版本、划分、预期组数和组大小。新采集带 `archive_fields=1`。解析按 `(data_source, uid, trajectory_id)` 验重，不依赖行序。中断用 `inspect` 检查可读前缀、完整组、部分组、缺组与读错误；正式分析拒绝不完整或重复的档案。重新采集写新路径。

| 粒度 | 原始材料及派生字段 |
| --- | --- |
| 问题 | `questions.json` 保存用于核验摘要的原始问答表，按 UID 关联 question、type、answer、context 和 Supporting Facts。划分由采集 manifest 标识；旧档案无标识为 N/A。可附 `mapping.json`（D01.2 跨版本映射缓存，历史 D01.1 为 v1 标题审计）及 `bridge_labels.json`（独立核验的 `[{uid, bridge_document_ids}]`）。 |
| 轨迹 | `rollouts.jsonl` 保留 source、UID、Rollout ID、完整解码生成段 `generated_turns`、预测答案、已记录 EM、终止原因。分析输出 F1、搜索次数、生成 Token 数与非 answer 终止标记。 |
| 搜索步骤 | 轨迹内 `turn_id` 从 0 开始，记录模型派发的 Query。新档案 `query_span` 指向生成段及半开字符区间，供冻结 tokenizer 和解码文本复核；该区间无需假定等于 GRPO 张量索引。分析保存 Gold 命中 ID、新增 ID、累计 Recall、增量奖励及 E5 最高分。 |
| 文档 | 按 1 起始返回排名保存类型不变的 ID、标题、完整返回正文及实际注入的 `model_text`（不含可复现的 `Doc <rank>:` 包装）。旧档案可用匹配语料补正文，旧 `model_text` 保持 N/A。评分保留 Gold／桥接匹配、重复标记、Answer Hit 和 E5。 |

`run` 输出独立目录，包含 `config.json`（代码 SHA、离线源码摘要、采样 manifest、评价选项）、原始 `rollouts.jsonl`、`questions.json`、返回文档子集 `documents.jsonl`、逐轮与逐文档 `trajectory_scores.jsonl`、`groups.jsonl`、`summary.json`、`run.log` 和完整性清单 `integrity.json`。有输入时保存映射、桥接标签、E5 分数及捕获日志。目录中无需 Logits、Hidden States 或 Embedding。`pack` 导出 ZIP，传输后以 `unpack`／`verify` 核对 SHA-256、大小与组完整性，`replay` 使用已归档分数，完全离线复算统计。

## 指标定义

JSON `null` 表示 N/A，缺失值不进入有效分母，保留可用条数与总量。若调用失败或输出部分组，通过运行日志与 `inspect` 报告，不纳入正式比较。

| 指标 | 粒度、分母与适用条件 |
| --- | --- |
| EM、F1、组比例与 Reward Variance Distribution | 用 D01 的二值 EM。按同题组统计 EM 全 0、全 1 和样本方差为 0 的比例，总分母为完整问题组数。方差分布为完整组 EM 样本方差频数（小数 12 位归并），EM 是奖励代理。F1 在有预测字段的轨迹上按 Search-R1 归一化后的词袋重叠统计，空预测为 0，yes/no/noanswer 使用类别精确匹配。 |
| Gold 映射覆盖 | 单列完整语料审计与轨迹有效覆盖。语料审计报告标题、支持句、完整题、歧义及失败分母。轨迹报告可评分、未映射、未审计、缓存缺失和可见性未知的条数，并以全部完整组为分母报告有效一致组覆盖。 |
| Gold Recall、新增证据与 Recoverable Ratio | 真实轨迹以 Actor 可见支持句为主要 Gold 单位，另报可见标题 Recall。累计 Recall = 去重可见命中数 / 题目该层级全部 Gold 单位数。相邻两轮累计 Recall 均确定时计算差值；首轮基线为 0。可恢复组要求所有轨迹的最终 Fact Recall 均确定、Gold 一致、EM 全错且组内 Recall 样本方差严格超过阈值（默认 1e-8）。同时报告相对全部组及有效全错组的比例。 |
| Evidence–EM Correlation | 有 Gold 的轨迹上报告最终 Recall 与 EM 的 Pearson；另报有效一致混合组内，两列分别去均值再汇总的 Pearson。全错组和全对组不单独计算 EM 相关系数。D01 历史兼容字段含所有有效一致组去均值结果，真实实验以明确标记的混合组指标为准。E5 最高分与 EM 也分别报告总体及仍同时含正确／错误已评分轨迹的混合组内关联。 |
| E5–Gold 排序（历史口径） | E5 逐轨迹最高有效文档分对比最终 Gold Recall，按 Gold 有效一致的同题组计算 Spearman（平均秩，组间取定义组均值）与 Pairwise Accuracy（Gold 不同且两轨迹分数有效的配对为分母，E5 并列计半分）。全错组单列同口径。另在轨迹内用每轮最高 E5 对比该轮增量 Recall，并在同轮去重后比较 Gold 与非 Gold 文档对。 |
| 桥接证据识别 | 只有显式桥接 ID，且属于该题有效 Gold 集时计算。报告至少检索到一个桥接文档的轨迹比例，以及同一轮内 E5 对桥接/非桥接文档的去重配对准确率；无标注则 N/A，不根据标题猜测桥接标签。 |
| Answer Hit、重复与 Query 长度 | 用归一化标准答案的连续词序检查全文和模型实际接收正文，分别按可判定搜索轮报告命中率；部分正文缺失且未见命中时为 N/A。D01 重复 Query 采用空白折叠与 casefold，重复文档指标按轮去重、检查此前轮；文档明细另标记同轮更早位置的重复。报告搜索次数及每次实际 Query 的字符和空白分词长度。 |
| 计算开销 | 汇总已观测的非特殊生成 Token 并报告覆盖轨迹数，旧轨迹缺失为 N/A。检索调用数按已归档的实际搜索计算，空返回仍计一次。评价阶段记录准备、E5 加载、E5 编码评分和统计墙钟耗时；replay 沿用旧分数时 E5 耗时为 N/A。实际 GPU Hours／训练预算只在有日志时增加，CPU 合成验收不作估计。 |

## D01.2 真实映射审计

在 D01 先导前，测量 Wikipedia 版本变化与文章分段对 HotpotQA 支持事实的覆盖影响。建议从带原始 `context` 与 `supporting_facts` 的冻结分割中按种子 42 抽取 256 题，保留 UID，完整扫描与检索配置一致的 Wiki-18。审计可在独立 CPU 作业运行，直接读取本地 JSON 或 JSONL 问题文件及普通或 gzip JSONL 语料。

| 审计指标 | 分子 / 分母 |
| --- | --- |
| Title Mapping Rate | 精确映射的支持文章数 / 所有可识别的支持文章数。按题和标准化标题去重。 |
| Fact Mapping Rate | 在语料中精确映射的支持句数 / 所有已枚举支持事实数。同题同文章同标准化句去重，异常事实条目计入分母。整体缺失或无法枚举的标注计入题级失败。 |
| Fully Mapped Question Rate | 所有支持标题与支持事实均映射的题数 / 所有抽样题数。 |
| Ambiguous Rate | 含至少一种歧义的题数 / 所有抽样题数。典型原因含标题大小写冲突、源 context 冲突及无法核实的跨分块顺序。题、标题和事实层级的失败计数可重叠。 |

源 sentence ID 只用于定位 HotpotQA 原句。标题应用 NFC、下划线转空格和空白折叠。正文应用 NFC 和空白折叠。保留大小写、数字、否定、标点和标题消歧义后缀。正文按句边界核对精确文本。对同一标题的多个 Passage 分别查证。句内跨 Passage 只采用连续、无冲突的显式 `passage_index`。缺少可验证顺序、存在间隙或文本无法精确拼接时保持未映射。相似句与可疑拼接行只供人工复核。

轨迹的 Title Recall 以 `model_text` 中真实展示的标题为准。Fact Recall 以语料审计已确认的支持句片段是否完整出现在 `model_text` 中为准。完整归档正文只用于核对是哪个 Passage 及该句的位置。跨 Passage 的支持句在 Actor 已接收全部片段的首轮记一次命中。完全映射且观察完整、零命中的题记 0 Recall。部分映射或缺少可见文本导致 Recall 无法确定时记 N/A。旧真实轨迹缺少 v2 缓存时也记 N/A。历史 v1 合成测试仍可重放文档 ID 口径。

### 远端 CPU 作业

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

人工复核优先各抽 10 个成功、失败、歧义题，类别不足时全查并记实际数量。对照原版 context 的标题、句子索引和原支持句，逐条用原语料行号核查单 Passage 和跨 Passage 命中。失败样本核查数字、否定、消歧义、版本改写、正文缺失和分段顺序。后续另从真实档案抽查 `model_text` 中的截断边界、重复 Passage 及首次可见轮。记录人工判断、代码分歧、实际分母和原因，并在冻结评价口径前复审分歧。

## D02.2 反事实信息增益先导

复用未经筛选的 D01 64 题 × 8 轨迹档案。先给 16～32 个完整题组评分，按种子抽取全错组，可加入少量混合组对照。全部 64 组可提供反事实。先导验证可评分覆盖、第一跳和后续跳的 IG 区分度、三个随机基准的稳定性、与新增支持句的关系，以及 GPU 评分成本。方法参考 IG-Search v1 的逐步反事实比较。arXiv 最新版本已撤回，本文实验独立验证实际效果。[方法初稿](https://arxiv.org/html/2604.15148v1#S2.SS2)、[撤回记录](https://arxiv.org/abs/2604.15148)

对每轮重建 D01 问题提示和截至当前 Query 关闭标签的已执行历史，使用 `query_span` 核对派发内容，并记录 L05 对齐到的 Query Token 数。D01 已派发但不符合 L05 角色规则的 Query 仍可做离线对照，另记对齐状态。固定回答前缀为 `<answer>`，Gold Answer 只在此后作为 Teacher Forcing 目标，最终生成答案不进入上下文。真实与反事实输入只替换本轮 `<information>` 内的 Actor 可见内容。用冻结模型计算 `S(C) = mean_j log P(gold_j | C, gold_<j)`，并保存 `IG_t = S(C_real) - mean_i S(C_rand_i)`。分数单位为每答案 Token 的自然对数概率。

默认 N=3。每个反事实来自同一档案里的其他题，候选搜索轮次不晚于当前轮。按可见结果的 Token 数匹配，默认窗口为 `max(16, 0.25 × 真实结果 Token 数)`。采样优先使用不同题，排除重复非空正文。空返回可与其他题确实记录的空返回比较。记录来源、长度和候选数。反事实数量不足、缺档、答案分词边界重叠或任一变体超长时，整轮记为无效并保留原因。保留原有历史和候选文本，用相同上下文预算判定各变体。

模型在 `eval` 和 `inference_mode` 下批量前向。右填充由 attention mask 屏蔽。先从 `[batch, length, hidden]` 取预测每个答案 Token 的前一位置，再用原 LM head 投影为 `[待评分答案 Token 数, vocab]`，仅对这些 logits 用 FP32 归一化。上下文相同的真实或反事实输入可复用同一次分数，并保留各自的抽样来源。

| 统计 | 口径 |
| --- | --- |
| 全错比例与覆盖 | 全错组 / 原始完整组。评分覆盖为有效步骤 / 入选轨迹实际搜索步骤。另报有搜索、至少一条可评分及所有实际搜索均可评分的组数。 |
| IG 与组内差异 | 总体、全错、混合及逐跳报告 IG 分位数、正负零计数、反事实 logprob 样本标准差。同题同跳至少有两条有效轨迹时计算组内 IG 标准差和极差。第一跳为 `search_turn_id=0`。 |
| 新增 Gold | 用 D01.2 Actor 可见 Fact Recall 的当轮增量。正类为新增至少一条支持句，负类为增量确定且为零。报告有效正负样本、Pearson 和并列计半分的 AUROC。无映射或可见性未知的轮次保留 N/A。 |
| N=1 与 N=3 | 基于同一轮已保存的前三个反事实。第一抽为主比较，另外两抽单列作为敏感性检查。报告正负零方向一致率、整体和同题同跳 Spearman 及有效分母。可独立离线复算。 |
| 成本 | 记录模型加载、评价及前向墙钟耗时，成功前向的实际输入 Token、含 padding 的输入 Token、评分答案 Token 及 CUDA 峰值显存（已分配与已预留）。 |

### 远端 IG 作业与回传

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

必须下载保存 `config.json`（代码摘要、模型与数据版本、种子、配置、输入和结果摘要及耗时）、`groups.jsonl`（原始分母、入选 UID 和 EM）、`steps.jsonl`（评分、三路来源、长度、Gold 增量和失败状态）、`summary.json` 和 `run.log`。独立保留一份可定位的 D01 原始档案、对应问答、v2 映射缓存，已有采集日志一并保留。IG 目录仅引用这些输入和校验摘要。人工抽查第一跳及后续跳的有效正负 IG、长度匹配、已见 Gold、异常长上下文与混合组，核对 D01 源轨迹中的历史和当前观察。

## 真实结果、失败分析与决策

- **结果与结论**：真实 HotpotQA Rollout、IG 先导和正式训练均待运行。研究假设待验证。
- **已知阻塞**：远端冻结 Policy、带支持事实的数据、匹配索引、GPU 和服务待核实。D01 真实档案的 Query 和可见检索字段待验。[资源审计](reference/r01_resources.md)、[交接](HANDOFF.md)
- **先导失败分析**：记录映射缺失或歧义、未对齐的 Query、反事实不足、分词或预算失败、有效分母、随机基准波动和第一跳成本。全错组内 EM 恒定，先分析步骤 IG 与新增证据和同题同跳差异。
- **下一步**：完成 D01.2 真实审计、人工复核和 64×8 采集。用该档案运行 IG 先导，按覆盖、Gold AUROC、N=1 与 N=3 稳定性和成本决定是否扩大诊断。训练接入及正式规模待用户确认。

## 新增真实运行记录

每次记录任务、状态（待运行／完成／失败／阻塞）、代码 SHA 与工作区状态、冻结配置和种子、数据规模与预算、命令及退出码、可定位的产物和日志、实测结果及有效分母、结论与局限、失败原因和下一步决策。配置尚未冻结时写明待确认项。

## 工程验收状态

L01–L04、L05.1–L05.3、D01.1 与 R01 保留既往工程验收状态。D02.1 本地通过 7 项专项测试、96 项 CPU 回归与模拟 CLI 冒烟。历史运行命令、测试明细和失败回溯见 `git show 78d963a:EXPERIMENTS.md`。

D01.2 为 Implemented，待用户验收。10 项专项测试和 111 项 CPU 回归通过，以下命令均实测退出 0。专项测试用 `python -B -S` 两次运行 gzip 语料审计，逐字节核对缓存及报告，并用合成档案核验采集、D01 分组及离线重放。台账中的远端命令已用 256 道合成题跑通，真实 HotpotQA 和 Wiki-18 审计待运行。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest -v tests.stable_search.test_mapping_audit
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -t .
git diff --check
```

D02.2 为 Implemented，待用户验收。11 项 IG 专项测试和 122 项 CPU 回归通过。CPU Mock 验证三反事实均值、正负与零 IG、因果偏移、padding、空返回、分词边界、异常和 Gold 分母。微型 Qwen2 的标准因果 LM 与答案位置评分一致。使用随机初始化的本地微型快照运行 CLI，2 个合成步骤的 8 个上下文完成评分，缓存复算与原统计一致。上述验证未使用真实 Rollout 或 GPU。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m unittest -v tests.stable_search.test_ig_evaluation
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m unittest discover -s tests -t .
git diff --check
```

## L03–L04 联合演示

从仓库根目录运行以下命令，两条命令均实测退出 0。

```bash
CUDA_VISIBLE_DEVICES='' python -B -m experiments.demo_rollout_filter
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t .
```

原始 `responses` 为 `(16, 128)`。按 `nq/0`、`nq/1`、`hotpotqa/0`、`hotpotqa/1` 排列的样本方差依次为 0、0、1/3、1/4，总和为 7/12。

| 策略（rho=0.8，seed=0） | 保留组 | 轨迹数 | 方差占比 |
| --- | --- | ---: | ---: |
| none | 全部四组 | 16 | 100% |
| snr | hotpotqa/0、hotpotqa/1 | 8 | 100% |
| nonzero | hotpotqa/0、hotpotqa/1 | 8 | 100% |
| random | nq/1、hotpotqa/1 | 8 | 42.86% |

SNR 在 rho=0.5 时保留 1 组，方差占比为 (1/3)/(7/12)=4/7≈57.14%。rho=0.8、0.9、1.0 时均保留 2 组和全部方差。

验收时逐行核对了 rho=0.8 的 SNR 输出。原始行 8–15 对应输出行 0–7，首 token、trajectory_id 和奖励标签 row_id 在筛选前后一致。`responses` 变为 `(8, 128)`。现有 55 项 CPU 单元测试全部通过。

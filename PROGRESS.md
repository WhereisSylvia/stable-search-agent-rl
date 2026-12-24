# 项目进度

## 当前状态（2026-12-24，Asia/Shanghai）

- D02.1 已实现独立 E5 评分器与 Mock Encoder CPU 测试，待用户验收与单独同步。真实 E5、Gold 排序一致性与耗时待先导。[交接](HANDOFF.md)
- R01 本地资源审计验收通过。模型、真实问答、语料及索引在已扫范围内缺失，远端资源待核实。[R01 清单](docs/r01_resources.md)

- 已完成研究路线审计，后续先做真实 HotpotQA Rollout 的 Gold 诊断和同档案 E5 Answer-Aware Relevance 验证。当前路线与调整原因见 [研究说明](docs/PROJECT.md) 和 [研究日志](docs/RESEARCH_LOG.md)。
- L04、L05.1–L05.3 和 D01.1 保留既有离线验收状态。本次复跑 89 项 CPU 测试通过。真实 HotpotQA、评价器表现及训练效果待验证。[本轮复核](EXPERIMENTS.md#2026-12-24-研究路线审计与回归)
- 采集器的逐轮文档正文、实际注入内容和标准答案仍待落盘，真实数据、模型和索引待到位。L05.4、L05.5 暂缓。待用户审阅后按 [近期任务](PROJECT_PLAN.md#近期执行顺序) 从采集档案准备开始。

## 仓库基线与个人文件

- 路径：`/home/liu/learn/Search-R1`。
- 初始分支：`main`，HEAD：`598e61bd1d36895726d28a8d06b3a15bed19f5d3`。
- 初始 remote：`origin`，fetch/push 均为 `https://github.com/PeterGriffinJin/Search-R1.git`。
- 初次检查时已跟踪文件无修改，暂存区为空。
- 本地缓存 `origin/main` 与 HEAD 领先/落后均为 0；未 fetch，远端最新状态未知。
- 当前分支：`stable-search`；上游 remote 已更名为 `upstream`；个人 `origin` 为 `https://github.com/WhereisSylvia/stable-search-agent-rl.git`。首个 Harness 提交已推送，跟踪 `origin/stable-search`。
- Git 身份已配置：`user.name=liu`，邮箱已配置；尚未核实其与 GitHub 账号的关联。

以下 8 个文件在本次工作前即为未跟踪个人文件，必须保留：

- `docs/first_training_step_beginner_zh.md`
- `docs/local_environment_zh.md`
- `docs/ray_trainer_fit_reading_guide_zh.md`
- `docs/search_r1_rollout_dataflow_zh.md`
- `environment/searchr1-pip-freeze.txt`
- `experiments/README.md`
- `experiments/step01_tensor_flow.py`
- `search-r1.md`（空文件）

目录中的既有缓存也不清理。原有 `docs/experiment_log.md` 为上游实验文档，保留不改；本项目新记录使用根目录 `EXPERIMENTS.md`。

## 结构与环境检查结果

- 保留 `search_r1/llm_agent/`（生成与张量操作）、`search_r1/search/`（检索）、`verl/`（训练框架）及原有脚本架构。
- 系统：WSL2，Ubuntu 22.04.5，Linux x86_64。
- Python：3.10.22；解释器 `/home/liu/anaconda3/envs/searchr1/bin/python`。
- 元数据版本：torch 2.4.0、vLLM 0.6.3、Transformers 4.46.3、TensorDict 0.5.0、NumPy 1.26.4、FlashAttention 2.6.3、Ray 2.40.0、verl 0.1。
- `search_r1` 与 `verl` 模块定位于当前仓库；未安装 pytest，未发现独立自动化测试目录。
- `python -B -m pip check` 通过：`No broken requirements found.`；pip 缓存不可写提示未影响检查。
- 检查时可见内存约 7.5 GiB、交换空间 2 GiB、所在磁盘可用约 880 GiB，均为当时快照。
- `nvidia-smi` 报告 `GPU access blocked by the operating system`，本轮未确认 GPU 可用性。
- 历史环境文档描述 RTX 3060 Laptop 6GB 及 2026-12-17 的算子验证，仅作为历史记录，不计为本轮测试。

## L01 最终验收过程

- 四份 Harness 文档齐全；`AGENTS.md` 包含用户指定交互规范；完整计划已在本轮开始前由用户补齐。
- 个人文件在本轮开始前发生整理：三份 `docs/` 学习文档与空的 `search-r1.md` 已移至 `guides/`，不是本轮操作。本轮对其内容建立哈希快照并保留不改。
- 当前账号由 `gh api user` 核实为 `WhereisSylvia`。普通沙箱的认证失败提示受网络限制影响；获准联网后 API 访问成功，无需再次登录。
- 已创建 `WhereisSylvia/stable-search-agent-rl`；GitHub API 实测 `private=true`、`visibility=private`，当前账号有管理和推送权限。
- `origin` 指向个人私有仓库；`upstream` 保留 `https://github.com/PeterGriffinJin/Search-R1.git`。
- `.gitignore` 已补充凭据目录、环境文件、密钥、模型权重、数据集、检索索引、归档与缓存规则。
- 检查工作区及历史 313 个 blob：常见凭据模式无命中；历史中无超过 10 MiB 的 blob。此为规则检查，不是所有隐私风险均不存在的保证。
- 16 个代表性敏感/大型/缓存路径忽略测试通过；6 个源码与文档路径保持可跟踪。
- 个人文档含本机用户名与绝对路径，已向用户确认是否纳入私有仓库；在答复前不暂存或上传个人文件。
- 当前未修改业务代码、安装依赖、下载资源或启动训练；GPU 运行能力仍未复核。

## 个人文件版本管理评估

| 文件 | 评估与处理 |
| --- | --- |
| `docs/local_environment_zh.md` | 适合环境复现，含本机绝对路径；等待用户上传范围确认 |
| `environment/searchr1-pip-freeze.txt` | 适合记录历史依赖快照；未发现私有源或凭据，等待确认 |
| `experiments/README.md`、`experiments/step01_tensor_flow.py` | 适合保留独立 CPU 学习实验，不作为 L01 定义或 L02 新实现，等待确认 |
| `guides/first_training_step_beginner_zh.md` | 适合学习文档，含历史验证陈述；未作为本次实测，等待确认 |
| `guides/ray_trainer_fit_reading_guide_zh.md` | 适合源码学习资料，等待确认 |
| `guides/search_r1_rollout_dataflow_zh.md` | 适合源码学习资料，含本机路径，等待确认 |
| `guides/search-r1.md` | 空文件，无实质版本内容，保留本地，不纳入本次提交 |

## 跨设备同步约定

- 新设备获得该账号私有仓库访问权限后，运行 `git clone --branch stable-search https://github.com/WhereisSylvia/stable-search-agent-rl.git`。
- 新克隆仅自动配置个人 `origin`；需要跟踪原作者时再执行 `git remote add upstream https://github.com/PeterGriffinJin/Search-R1.git`。
- 每次工作前查看 `git status`，工作区安全时 `git pull --ff-only`；修改后按任务测试、更新文档并提交，再 `git push origin stable-search`。
- Git 只同步代码、文档与经审核的小文件；凭据、模型、数据、索引及机器环境不随仓库同步，资源准备需另行许可。

## L02 交接（历史记录：L02 审计前）

- 依据 `PROJECT_PLAN.md` 的 L02 做只读源码审计，产出 `docs/architecture.md`，明确调用链、UID/轨迹分组、执行顺序、关键形状、Loss Mask 及候选插入位置。
- 计划列出的 `train_ppo.py` 在当前根目录未找到；实际入口存在 `verl/trainer/main_ppo.py`，L02 应先核对入口对应关系，不能擅自改写任务方向。
- 现有 `guides/` 是学习资料，不能直接视为 L02 已验收；不提前修改业务代码或实现后续算法。
- L02 尚未开始。Git 与 Harness 同步已验证；个人文件同步独立等待确认，不随本次上传。

## 提交范围与隐私处理

- 本次先仅提交 `.gitignore` 与四份 Harness 文档；8 个个人文件全部保持本地，等待上传范围确认，不擅自代答。
- 当前 Git 身份邮箱为个人邮箱。为避免在新增提交中暴露，提交命令使用已核实账号对应的 GitHub noreply 邮箱 `142184802+WhereisSylvia@users.noreply.github.com`；不修改全局或本地已有身份配置。
- 四文档非空、UTF-8、结尾换行、行尾空白、相对链接及计划 L01–L08 结构检查通过；个人文件哈希不变；本轮 `pip check` 再次通过。

## 最终验收证据

| 验收项 | 结果 |
| --- | --- |
| 个人私有仓库 | `https://github.com/WhereisSylvia/stable-search-agent-rl`，推送后 API 再次确认 `private=true` |
| 远端与分支 | `origin` 为个人私有仓库，`upstream` 为原 Search-R1；本地 `stable-search` 跟踪 `origin/stable-search`，远端默认分支也是 `stable-search` |
| 首次提交与真实远端 | `abf1422e44acaaf0fbe56aa80830361acf352b3d` 已推送；`git ls-remote --heads origin stable-search` 与当时本地 HEAD、跟踪分支 SHA 完全一致，领先/落后为 `0 0` |
| Harness 与安全检查 | 四份文档已提交；完整计划保留；忽略规则与格式测试通过，未改业务代码 |
| 个人文件保留 | 8 个个人文件仍未跟踪、内容哈希不变；不是工作区完全干净，未将“未跟踪”误写成“已同步” |
| 环境边界 | `pip check` 通过；GPU 运行能力本轮未验证，不据此宣布正式训练就绪 |
| 验收记录归档 | 本节与实验记录将在后续文档提交中归档；归档提交推送后的 SHA 以 Git 和最终回复为准，避免记录自引用哈希 |

个人文件是否上传仍是待用户确认事项；Git 管理与 Harness 交付已经具备安全跨设备同步条件。没有推进 L02 或后续算法。

## L01 补充：个人学习文档忽略规则

- 用户明确要求个人学习文档不纳入版本管理；已将根目录 `/guides/` 加入 `.gitignore`。
- 该目录此前没有已跟踪文件，无需取消跟踪；目录和文件保留本地、不删除、不上传。
- `git check-ignore` 验证目录下全部现有文件被忽略；内容哈希未变；`docs/architecture.md` 和 Harness 文档未被误排除。
- 其他个人文件仍保持本地未跟踪状态，本次不扩大处理范围；未推进 L02。

## L02 源码审计验收（2026-12-23）

- 基线：`bb0c40234ce09c7e49cf9421d74f077475ea623b`，`stable-search`。开始时已跟踪文件及暂存区无修改；未跟踪的 `docs/local_environment_zh.md`、`environment/`、`experiments/` 与忽略的 `guides/` 均保留。
- 产出：[源码架构审计](docs/architecture.md)。覆盖调用链、UID/分组、Reward、Old Log Prob、Advantage、Loss Mask、Tensor 形状，以及 SNR Filtering / Evidence Advantage 的候选修改位置和组合约束。
- 入口核实：计划中的 `train_ppo.py` 不存在；根脚本实际调用 `verl/trainer/main_ppo.py`。
- 核心发现：搜索路径 n=1 时 G=n_agent，UID 来自数据 index；balance 打乱组的连续排列。检索文本保留 attention，但 info_mask 排除其直接 Actor 损失；该 Mask 不是 Search Action Mask。
- 风险：多数据源局部 index 可能误合组；证据文档 ID/逐轮命中未传入训练 batch；meta_info 的逐轨迹列表不随 reorder 自动同步。未在本轮修训练代码。
- 候选插入边界：Reward/证据统计之后、Advantage 之前做组合选择；先识别可恢复组再筛选。辅助损失位于 Actor update_policy，搜索 Mask 必须与最终 Token 对齐。
- 待确认：SNR 原文公式、支持文档身份映射与可见证据口径、搜索标签 Mask 边界、辅助损失及组合预算、过滤后的 batch 兼容策略。这些不作为已实现功能。
- 验收：源码定位、文档格式/相对链接、关键主题覆盖、Git 差异范围与原文件哈希检查通过，命令与退出状态见 `EXPERIMENTS.md`。未安装依赖、调用检索服务、下载资源或启动训练；未提交或推送。
- 下一步：按计划进入 L03（模拟 Rollout 与分组工具）；L04 再核对论文公式，L05 再实现证据信号。本轮未启动后续任务。


## L03 模拟 Rollout 与分组工具验收（2026-12-23）

- 用户本轮明确授权 L03 实现与 Git 提交，覆盖 AGENTS.md 此前阶段限制；未修改约定或原训练架构。
- 产出：`stable_search/group_utils.py`、`tests/stable_search/mock_rollouts.py`、`tests/stable_search/test_group_utils.py` 及必要包初始化文件。详细契约与技术分析见 [L03 工具文档](docs/l03_group_utils.md)。
- CPU 模拟 B=4、G=4、L=128，N=16；覆盖全错、全对、两种混合奖励，两个来源刻意共享局部 UID。
- 分组采用 `(data_source, uid)`，支持打乱、不等长组、可选严格 G；提供奖励统计、组序号到轨迹行号转换及 Tensor/非 Tensor 同步选择。来源必填；同源不同问题 UID 冲突仍需上游保障。
- 验收：27 项 unittest 全通过，含 20 个随机排列子用例、独立 NumPy 方差对照、空输入/单成员/非法索引/NaN/Inf/字段错位/嵌套标签保留。命令与实际状态见 `EXPERIMENTS.md`。
- 仅统计与显式选择工具；未实现过滤策略、Advantage 或 Loss，未加载模型、安装依赖、启动训练或修改 `search_r1/`、`verl/`。
- Git：本轮仅提交 L03 新文件及本轮进度/检查记录；先前 L02 的未提交文档差异保留在工作区，未将个人文件纳入提交；不推送。
- 下一步：L04 需核对 SNR 论文原文和公式，再确定过滤与 batch 兼容规则；本轮未开始 L04。


## L02/L03 版本归档与同步检查（2026-12-24）

- 复核 L03 提交 `b406754ad174966ef0b588c6ee775ebb12f03e2a`：9 个路径仅含独立分组工具、CPU 测试、技术文档及进度记录；未修改原训练代码。
- 本轮纳入版本管理：`docs/architecture.md` 与此前未提交的 L02 进度/验收记录；统一当前同步状态，不覆盖既有个人文件。
- 继续仅保留本地：`docs/local_environment_zh.md`、`environment/searchr1-pip-freeze.txt`、`experiments/README.md`、`experiments/step01_tensor_flow.py`；`guides/` 仍被忽略，不将此次项目归档授权扩大为个人文件上传授权。
- 实测：27 项 CPU unittest 通过；GitHub API 确认个人 origin 为 private、默认分支 stable-search 且有 push 权限。fetch 后本地领先 1、落后 0，仅 L03 待推送；未写 upstream。
- 推送前核对文档格式、链接、敏感信息模式、提交范围及个人文件哈希；本轮执行事实见 `EXPERIMENTS.md`。实际推送与远端核验结果将在后续记录中补齐。


### 本轮同步验收结果

- L02 归档提交：`f040d5eff320132f3b57447d01510574c9a1d1ed`，仅 architecture.md、PROGRESS.md、EXPERIMENTS.md；保留原 L03 提交 `b406754`，无历史改写。
- 普通快进推送 `origin stable-search` 退出 0；`git ls-remote` 实查远端 stable-search、HEAD、origin/stable-search 均为上述归档 SHA，领先/落后为 `0 0`。
- 推送后 GitHub API 再次确认 private=true、visibility=private、默认分支 stable-search；未推送 upstream。
- 已跟踪文件及暂存区干净；其他个人文件仍未跟踪，guides 仍被忽略，266 个基线文件除授权日志外哈希不变。
- 本段为同步核验记录，将另作文档提交同步；最终归档提交 SHA 以 Git 与最终交付回复为准，避免记录自引用哈希。


## L04 独立 SNR Filtering 验收（2026-12-24）

- 产出：`stable_search/rollout_filter.py`、`tests/stable_search/test_rollout_filter.py` 与 [L04 技术文档](docs/l04_snr_filtering.md)；L03 文件及原训练代码未改。
- 复用 L03 的复合 UID 分组、correction=1 统计、组到行索引展开和同步选择；整组保留并维持输入行序。
- 策略：none 全保留；snr 样本方差累计 Top-p（默认 rho=0.8）；nonzero 保留严格正方差；random 从全部组中随机选与 snr 同数量的问题组，局部 seed 不影响全局 RNG。
- 已核对论文与官方固定 commit；章节号及官方“标准差质量/绝对 epsilon”与用户要求存在差异，逐项记录于技术文档。本模块按用户明确要求实施方差公式，不宣称完整官方实现等价复现。
- 工程约定：全零 snr/nonzero/random 返回空；零总方差的质量比为 None；样本数不足 2 报错；并列按复合键稳定排序；float64 与相对舍入容差；无填样、无分布式兼容处理。
- 验收：55 项 CPU 单元测试全通过（原 L03 27 + L04 28），包括手算、50 个随机等量子用例和 40 个策略/打乱组合。未加载模型、启动训练或实现 Evidence Advantage；运行记录见 `EXPERIMENTS.md`。
- Git 范围限定为新增模块、测试、技术文档及两份根日志；仅推送个人私有 origin，个人环境/学习文件不纳入。
- 下一步：待用户授权后推进 L05；真实训练接入与可恢复组组合策略尚未实施。


### L04 提交与私有远端核验

- 功能提交：`faa9c914eb55f26f2ad931f77b557d0b4b309cb9`，5 个文件，仅 L04 模块、测试、文档和两份根日志。
- 普通快进 push origin stable-search 成功；ls-remote 实查个人远端、HEAD、origin/stable-search 三者一致，领先/落后 `0 0`。
- 推送后再次确认 private=true、visibility=private、默认分支 stable-search；未写 upstream。已跟踪文件干净，仅既有个人文件未跟踪。
- 266 个基线文件除授权日志外哈希不变；本节核验记录另作文档提交同步，最终 SHA 以 Git 及交付回复为准。

## L05.1 Evidence Reward 验收

- [奖励模块](stable_search/evidence_reward.py) 接收与 L03 UID、轨迹索引对齐的文档字段，按规范化 ID 精确计分。实际空检索记为有效搜索，尾部 padding 延续 Recall，缺失和空证据标注显式无效。
- [CPU 单测](tests/stable_search/test_evidence_reward.py) 采用 `B=4, G=4, T=3`，覆盖手算、无搜索与空结果、重复和无关检索、轮数与 padding、无效标注、打乱对齐及奖励恒等式。
- 下一步按计划进入 L05.2，识别可恢复组并验证轨迹级 Evidence Advantage。真实 HotpotQA 标注到检索文档 ID 的映射在 L07 验证。

## L05.2 Evidence Advantage 验收

- [信用分配模块](stable_search/credit_assignment.py) 复用 L03 复合 UID 分组、样本方差和 L05.1 奖励。按全零 EM、标准文档集合有效一致、预期完整组大小和证据样本方差筛选辅助项，轨迹输出维持输入行序。
- 方差阈值默认 `1e-8`，标准化 epsilon 默认 `1e-6`。保留 E2 所需的逐轮增量奖励。统计分母和边界见 [L05 设计文档](docs/l05_evidence_design.md#l052-可恢复组与轨迹级-evidence-advantage)。
- [CPU 单测](tests/stable_search/test_credit_assignment.py) 覆盖 `B=4, G=4` 四类问题组、异常输入、标注缺失与不一致、跨源 UID、轨迹打乱、组大小边界和手算标准化。

## L05.3 Search Action Mask 验收

- [独立模块](stable_search/action_mask.py) 使用实际派发的动作跨度和同次重新分词 offset。在生成入口通过 `track_search_actions=True` 启用；掩码和轮次 ID 沿实际的 Response padding、排序和截断路径对齐。
- 空 Query、最终补生成中的未派发搜索、标签被裁切的动作及其他角色均无 Query credit。证据奖励查表沿真实搜索次序保留轮次。见 [技术文档](docs/l05_evidence_design.md#l053-search-action-mask-与轮次映射)。
- [CPU 测试](tests/stable_search/test_search_action_mask.py) 通过模拟 Worker 和检索响应运行原生成循环，并对照默认生成、Query Token、截断边界、轨迹重排与奖励查表。

## D01.1 训练前 Rollout 离线诊断

- [诊断文档](docs/diagnostic_experiment.md) 固定 D01.1～D01.3 的口径、命令及阶段验收。[映射审计](stable_search/evidence_mapping.py) 从检索语料提取实际 ID，[离线分析](stable_search/diagnostic_rollout.py) 复用 L03～L05.2，[采集入口](stable_search/capture_rollouts.py) 独立落盘真实轨迹。
- D01.1 离线验收通过。11 项专项测试和 89 项全量 CPU 回归通过。CLI 在同一份模拟文件上切换 rho 与证据阈值成功。采用严格组完整性校验、显式证据无效标注与空分母输出 `null`。指标和试验记录见 [EXPERIMENTS.md](EXPERIMENTS.md)。
- 样例语料的合成标注完整题映射 1/2、按题去重标题覆盖 3/4。真实 HotpotQA 标注及开放域索引缺失，真实映射覆盖、相关性及 H1/H2 仍待测。
- 原 D01.2／D01.3 推理入口及离线验收保留。当前档案验收、真实诊断规模及 D02 依赖见 [近期执行顺序](PROJECT_PLAN.md#近期执行顺序)。

# 实验计划与记录

本项目唯一的实验台账。研究方向见 [PROJECT](docs/PROJECT.md)，数据契约、指标计算及命令见 [诊断运行手册](docs/diagnostic_experiment.md)。当前科研实验全部待运行，工程验收记录集中在本文下半部。

## 研究假设

| 假设 | 验证方法 | 状态 |
| --- | --- | --- |
| 困难多跳题可能频繁出现全错零方差组，组内二值 EM 缺少相对学习信号。 | D01 在筛选前统计零方差、全错、全对和混合组。以实际训练奖励做后续对照。 | 待运行 |
| 同样答错的轨迹可能检索到不同质量的证据。 | D01 报告 Gold 映射覆盖、全错组内最终 Recall 方差与可恢复率。Recall 与 EM 关联在总体和混合组内单列。 | 待运行 |
| 冻结 E5 可低成本识别部分可信搜索差异，并为恢复训练信号提供候选分数。 | D02 对同一档案测 Gold/E5 排序、证据区分、桥接证据与耗时。模型训练收益由后续等预算对照检验。 | 待运行 |

## 主要实验矩阵

| 阶段 | 样本或训练对照 | 状态 |
| --- | --- | --- |
| D01 本地接口冒烟 | 8 题 × 4 轨迹 | 待运行，资源与档案检查未齐 |
| D01 远端先导 | 64 题 × 8 轨迹 | 待运行 |
| D02 远端先导 | 同一份 D01 先导档案，Gold Recall 与 E5 离线对比 | 待运行 |
| D01 正式诊断 | 目标 256 题 × 8 轨迹，规模待确认 | 待运行 |
| D02 正式诊断 | 同一份 D01 正式档案，使用先导后冻结的评价口径 | 待运行 |
| Baseline Search-R1 GRPO | 原始训练基线 | 待运行 |
| GRPO + SNR Filtering | 隔离筛选效应 | 待运行 |
| GRPO + Evidence Advantage | 隔离辅助优势效应，评价器与公式待定 | 待运行 |
| GRPO + SNR Filtering + Evidence Advantage | 检验组合及其相互作用 | 待运行 |
| 同等监督的 Reward Shaping | 选定评价器后确定。Gold 监督基线单独标明支持标注来源。 | 待运行 |

## 实验配置

- D01 冻结保留支持事实的 HotpotQA 分割、Qwen2.5-0.5B-Instruct（本地冒烟）或 Qwen2.5-3B-Instruct（远端）与匹配的语料/索引。本地微批默认 1，远端 4。现有采集默认 FP16、温度 0.8、top-p 0.95、最多 3 次实际搜索、检索 top-k=3、每轮至多 256 个新 Token。每篇文档最多注入 1600 字符，超过 8192 Token 上下文预算会报错。默认种子为 42。记录分割、采样 UID 清单、模型及检索配置、资源和微批大小。使用实际 UID 清单记录先导与正式样本交集。
- D02 使用冻结 E5-base-v2，一次离线编码原始问题加标准答案及已返回文档。记录版本、最大长度、批大小、截断、设备、实际耗时和缓存状态。标准答案留在离线评价侧。
- 正式训练在先导通过后冻结模型、数据划分、索引、评价器、种子与训练超参。主对照按生成 Token 预算对齐。同时记录采样轨迹数、保留组数、Actor Update Token（主／辅助）、检索次数、优化器步数、阶段耗时及 GPU Hours。用 HotpotQA 主评测，后续评估其他多跳及单跳 QA 的泛化与过度搜索。

## 真实结果、失败分析与决策

- **结果与结论**：尚无真实 HotpotQA Rollout、真实 E5 指标或正式训练结果。三个研究假设均待验证。
- **已知阻塞**：远端模型、带支持事实的数据、匹配索引、GPU 和服务待核实。D01 采集器目前主要保存文档 ID，须验证固定版本的正文、完整问答和注入内容可核对。D02.1 本地实现待独立同步。[资源审计](docs/r01_resources.md)、[交接](HANDOFF.md)
- **先导失败分析**：运行后记录映射缺失／歧义、档案或格式失败、分母及有效配对、桥接漏判、答案重合误判、截断与成本。全错组内 EM 恒定时采用证据排序或组内差异。E5 有分差不足以证明可恢复有效训练信号。
- **下一步**：先核验资源和档案，运行 D01 映射及 64×8 先导，再同步并验收评分器，用同批档案执行 D02。根据覆盖、排序、桥接和成本决定扩大诊断或修正方案。评价器进入训练、门控、归一化、权重、SNR 组合及正式实验规模需经用户确认。

## 新增真实运行记录

每次记录任务、状态（待运行／完成／失败／阻塞）、代码 SHA 与工作区状态、冻结配置和种子、数据规模与预算、命令及退出码、可定位的产物和日志、实测结果及有效分母、结论与局限、失败原因和下一步决策。配置尚未冻结时写明待确认项。

## 工程验收历史

下列内容为环境检查、静态审计、CPU 单元测试、合成轨迹及离线 CLI 验证。它们支持实现验收，真实研究结论记录在上方。

### 2026-12-23：L01 仓库与环境检查

- 类型：只读检查，不属于算法实验。
- 基线：`598e61bd1d36895726d28a8d06b3a15bed19f5d3`；初始分支 `main`；8 个未跟踪个人文件，详见 `PROGRESS.md`。
- 环境：WSL2 Ubuntu 22.04.5，Python 3.10.22，`searchr1` conda 环境。

| 命令或检查 | 实际结果与结论边界 |
| --- | --- |
| `git status --short --branch`、`git diff --stat`、`git diff --cached --stat` | 已跟踪文件与暂存区无修改；个人文件未跟踪 |
| `git remote -v`、`git log -5 --oneline` | remote 为原 Search-R1；HEAD 已记录 |
| `git rev-list --left-right --count HEAD...origin/main` | `0 0`；仅针对本地缓存，未 fetch |
| `python -B -m pip check` | 退出码 0，`No broken requirements found.`；不代表 GPU 或训练可运行 |
| Python `importlib.metadata` 与 `find_spec` | 依赖版本和仓库模块位置已记录；不是模块完整导入或算子测试 |
| `nvidia-smi` | GPU 访问被系统阻止；未验证 CUDA 算子 |
| `gh auth status` | 退出码 1，现有 GitHub 凭据被报告无效；需要用户登录，未读取或输出 token |
| `git switch -c stable-search` | 普通沙箱首次失败：`.git` 只读；获准提权后退出码 0，分支创建成功 |

未运行：已有 CPU 张量实验、模型推理、检索调用、Ray 任务、GPU 算子、正式训练。未安装依赖或下载模型、数据、索引。

### 2026-12-23：Harness 文档验收

- 变更范围：仅根目录四份 Markdown 文档；完整计划仍待用户提供。
- 已在修改前记录 8 个个人文件的 SHA-256，临时快照位于 `/tmp/stable-search-l01-personal-files.json`（本次会话使用，不作为长期存档）。
- 验证：通过 `python -B` 内联检查（退出码 0）：四份文档非空、UTF-8 可读、带结尾换行、无行尾空白；交互规范、L01 定义与完整计划缺失状态已明确；8 个个人文件 SHA-256 全部不变；原已跟踪文件和暂存区无修改；当前分支为 `stable-search`，HEAD 与基线一致。
- `git diff --check` 退出码 0；新增未跟踪文档不在该命令检查范围内，已由上述内联检查覆盖内容格式。
- L01 整体验收：未完成，受完整计划、GitHub 登录和私有仓库目标阻塞。

### 2026-12-23：L01 最终验收运行记录

- 本轮开始前用户已补齐完整计划并将学习资料整理到 `guides/`。此前“完整计划待提供”属于历史状态，现已解除。
- `gh api user --jq '{login: .login, id: .id}'`：获准联网后退出码 0，账号 `WhereisSylvia`；未读取或输出凭据。
- `gh repo create WhereisSylvia/stable-search-agent-rl --private ...`：退出码 0，创建空的私有仓库。
- 最初 `gh repo view --json visibility,...` 因旧版 CLI 不支持 `visibility` 字段失败；改用 `gh api repos/WhereisSylvia/stable-search-agent-rl`，退出码 0，确认 `private=true`、`visibility=private` 及账号管理权限。
- `git remote rename origin upstream` 与 `git remote add origin ...`：退出码 0，保留原作者来源并设定个人推送目标。
- Python 内联规则检查：16 个敏感/大型/缓存路径被忽略，6 个源码文档路径不被误排除，退出码 0。
- 工作区常见凭据模式无命中；历史 313 个 blob 常见凭据模式无命中；历史无超过 10 MiB 的 blob。只报告命中数量，不打印疑似秘密内容；规则检查存在漏检边界。
- 个人文件哈希快照：`/tmp/l01-final-personal-hashes.json`，用于验证本轮不修改既有个人内容。
- 本轮个人文件范围：因尚未收到确认，8 个个人文件全部保留本地；Harness 提交与同步证据如下。

- 提交前终检：四文档结构/格式/链接、计划 L01–L08、8 个个人文件哈希及业务代码保留检查通过；`git diff --check` 通过；再次 `python -B -m pip check` 退出码 0（缓存不可写提示仍存在）。
- 初次暂存范围限定为 `.gitignore` 与四份 Harness 文档；未收到个人文件上传范围答复，保持全部个人文件本地不上传。
- 提交采用账号 noreply 邮箱，保留用户原有 Git 身份设置。

#### 提交与远端验证

- `git diff --cached --check`：退出码 0；明确暂存的 5 个文件为 `.gitignore`、`AGENTS.md`、`PROJECT_PLAN.md`、`PROGRESS.md`、`EXPERIMENTS.md`。
- 首次 commit：`abf1422e44acaaf0fbe56aa80830361acf352b3d`，消息 `chore: initialize L01 project harness and safe Git ignores`，退出码 0。
- `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin stable-search`：退出码 0；认证交由 GitHub CLI，不把 token 写入 URL 或文件。
- 真实远端 `ls-remote` 返回上述 commit；本地 HEAD 与 `origin/stable-search` 同 SHA；领先/落后 `0 0`。
- 推送后 GitHub API 再确认 `private=true`，默认分支 `stable-search`。
- 当时已跟踪文件干净；8 个个人文件仍未跟踪并保留本地。验收记录更新将另作文档提交，随后重新核对真实远端，最终 SHA 以 Git/交付回复为准。

#### L01 补充：忽略个人学习文档

- 修改：`.gitignore` 增加根目录规则 `/guides/`。
- Python 内联检查通过：目录内所有现有文件均被 `git check-ignore` 命中，SHA-256 与修改前一致；`git ls-files guides` 为空；项目架构文档与 Harness 文档不被忽略。
- 无业务代码修改，不运行模型或训练；仅提交忽略规则与对应记录。

### 2026-12-23：L02 静态源码审计与文档验收

- 类型：源码只读审计与文档检查，不是模型实验；用户本轮明确授权 L02，覆盖此前“仅 L01”的阶段限制。
- 基线：`bb0c40234ce09c7e49cf9421d74f077475ea623b`，分支 `stable-search`。未 fetch，远端最新状态未知；本地状态显示跟踪 `origin/stable-search`。
- 起始 `git status --short --branch`：已跟踪文件无修改、暂存区为空；未跟踪 `docs/local_environment_zh.md`、`environment/`、`experiments/`，忽略的个人学习资料保持本地。
- `git remote -v`：origin 为个人仓库 `WhereisSylvia/stable-search-agent-rl`，upstream 为原作者 `PeterGriffinJin/Search-R1`；本轮未提交或推送，未重新联网验证私有性。
- 产出：`docs/architecture.md`；更新 `PROGRESS.md` 及本记录。没有修改 AGENTS.md、PROJECT_PLAN.md、训练入口、`search_r1/` 或 `verl/`。

| 实际命令/检查 | 退出状态 | 实际结果与限制 |
| --- | --- | --- |
| `cat AGENTS.md PROJECT_PLAN.md PROGRESS.md`；`cat EXPERIMENTS.md` | 0 | 读取约定、完整计划、既有进度与历史记录；原进度“L02 尚未开始”已标为历史 |
| `git status --short --branch`、`git remote -v`、`git log -1 --format='%H %s'`、`git diff --cached --stat` | 0 | 基线与初始状态如上；暂存区为空 |
| `rg --files`、`rg -n`、`sed -n`、`cat` 对审计源文件的定向读取 | 0 | 追踪入口、生成、检索、训练、算法、协议、Actor/FSDP/vLLM、dataset、QA EM 与 TensorHelper；根目录无 train_ppo.py，实际入口为 main_ppo.py |
| `python -B` 内联 SHA-256 快照脚本 | 0 | 保存 258 个已跟踪及既有个人文件哈希到 `/tmp/l02-baseline.json`；仅用于本轮保留检查 |
| `python -B /tmp/l02_validate_docs.py` | 0 | 三份文档 UTF-8、结尾换行、无行尾空白、代码围栏配对、全部 Markdown 相对链接目标存在；架构主题齐全；7 个源码文件关键函数通过 AST 定位；258 个基线文件除允许文档外哈希不变；暂存区为空，HEAD/分支不变；当前进度一致 |
| `git diff --check` | 0 | 已跟踪修改无空白错误；新增 architecture.md 由上述 Python 检查覆盖，不能仅靠 git diff 检查未跟踪文件 |
| `git diff -- PROGRESS.md EXPERIMENTS.md`；`git diff --no-index -- /dev/null docs/architecture.md` | 0 / 1 | 人工审阅更新及新增文档内容、范围；no-index 的 1 表示存在新增差异，不是验收失败 |

验收脚本只使用 Python 标准库，不导入训练模块；检查源码函数存在性不等于执行其实现。脚本与哈希快照位于 `/tmp`，不纳入项目交付。完成记录后再次运行同一文档检查与 `git diff --check`，均通过。

核心静态发现：搜索模式 UID 来自 index，组大小由 n_agent 控制（n=1）；balance 打乱顺序；info_mask 排除 observation 的直接策略、熵和 KL 损失，但保留其上下文作用。多数据源局部索引可能碰撞，证据元数据在文本化后未保留。完整分析、形状表、候选修改位置、组合约束与待确认问题见 `docs/architecture.md`。

L02 验收：静态源码与文档验收通过。SNR 原文公式未核对，Evidence Reward/Advantage/Search Mask/辅助 Loss 均未实现或测试，不宣称算法、GPU 或训练可运行。未运行已有个人 Tensor 实验、模型推理、HTTP 检索服务、Ray/FSDP/vLLM 任务或正式训练；未安装依赖、下载模型/数据/索引。L03 及后续任务未启动。


### 2026-12-23：L03 CPU 模拟 Rollout 与轨迹分组工具

- 类型：独立 CPU 工具单元测试，不是训练实验。用户本轮授权 L03 实现、验收及本地 Git 提交，不推送。
- 起始 HEAD：`bb0c40234ce09c7e49cf9421d74f077475ea623b`，分支 `stable-search`；暂存区为空。上轮 L02 的 `PROGRESS.md`、`EXPERIMENTS.md` 修改及未跟踪 `docs/architecture.md` 已存在，保留而不整体暂存。
- 解释器：`/home/liu/anaconda3/envs/searchr1/bin/python`，Python 3.10；torch、NumPy 已存在，pytest 不存在，采用标准库 unittest，没有安装依赖。
- 输入：B=4、G=4、L=128、16 条 CPU 模拟轨迹；确定性奖励、占位 Token 与标签；使用局部 torch.Generator 的种子 0–19 检查打乱，不改全局随机状态。
- 产出与详细设计：`stable_search/group_utils.py`、计划指定的模拟数据与测试、包初始化文件、`docs/l03_group_utils.md`；未修改原训练代码，未实现 L04。

| 命令/检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| `cat AGENTS.md PROJECT_PLAN.md PROGRESS.md docs/architecture.md` | 0 | 读取约定、计划、进度及审计文档；用户本轮授权覆盖旧阶段限制 |
| `git status --short --branch`、`git log -3 --oneline`、`git remote -v` | 0 | 保留上轮 L02 差异和个人文件；origin 为个人仓库，upstream 为原作者仓库 |
| `python -B` 内联依赖定位与保留快照脚本 | 0 | 既有依赖可用；259 个既有文件 SHA-256 保存于 `/tmp/l03-baseline.json`；不是模型加载 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v`（首轮） | 0 | 26 项测试通过，0.244s；无失败 |
| 同一 unittest 命令（补充默认设备边界后） | 0 | 最终 27 项测试通过，0.235s，含 20 个排列子用例；无失败；meta 默认设备测试不访问 GPU |
| `gh api repos/WhereisSylvia/stable-search-agent-rl --jq '{private: .private, visibility: .visibility}'`（普通沙箱） | 1 | 本地代理网络被沙箱阻止，不视为认证失败 |
| 同一 gh API 命令（获准联网后） | 0 | `private=true`、`visibility=private`，未输出凭据 |

测试覆盖：跨源局部 UID 碰撞、组成员及顺序、不同组大小、单成员和空数据、总体/样本方差（NumPy 独立对照）、显式组到行索引展开、全字段同步选择、嵌套对象复制、Tensor 梯度链路、非法索引/字段长度/奖励值及溢出。测试未导入 verl、ray、vllm、transformers 或 search_r1。

提交范围仅为 7 个 L03 新文件及 `PROGRESS.md`、`EXPERIMENTS.md` 的 L03 更新，共 9 个路径。对两个根文档按 HEAD 构建本轮内容的精确暂存补丁，不纳入上轮 L02 的审计记录；保留工作区完整内容，不覆盖个人文件。新提交使用已有账号 noreply 邮箱，不修改 Git 身份配置；实际提交 SHA 以 Git 和最终交付回复为准。

未运行：模型推理、HTTP 检索、CUDA 计算、Ray/FSDP/vLLM、正式训练、SNR 或 Evidence 算法实验；未安装依赖、下载资源或推送。统计函数的 GPU 行为、DataProto 与分布式训练接入不在本阶段验收范围内。L03 工具验收通过，后续 L04 仍需核对论文公式及筛选后的 batch 兼容规则。

文档与保留验收：`python -B /tmp/l03_validate.py` 退出码 0；259 个基线文件除两个允许日志外哈希未变，先前 L02 历史内容保留，9 个拟提交路径的 Python 语法、Markdown 格式/链接与常见凭据模式检查通过（无命中，规则检查不保证无漏检）。`git diff --check` 退出码 0。验收脚本与快照只在 `/tmp`，不纳入交付；新源码与测试通过上述 unittest，不据文档检查推断功能正确。


### 2026-12-24：L02/L03 归档与推送前检查

- 用户授权：检查 L03 与 L02 遗留差异，完成必要提交并推送个人私有仓库；未授权上传此前范围待确认的个人环境与学习文件。
- 起始 HEAD：`b406754ad174966ef0b588c6ee775ebb12f03e2a`；分支 stable-search；暂存区为空。已跟踪修改仅 PROGRESS.md/EXPERIMENTS.md 的 L02 遗留内容，architecture.md 尚未跟踪。
- 已复核 L03 9 个提交路径，保留该提交，不改写历史。L02 architecture.md 为正式计划产出，应与此前验收记录一起归档；个人文件继续保持原状态。

| 实际命令/检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| `git status --short --branch`、`git log -3 --oneline`、`git remote -v`、`git diff -- PROGRESS.md EXPERIMENTS.md`、`git show --stat --oneline HEAD` | 0 | L03 只有 1 个本地提交待同步；已审阅 L02 差异；origin 为个人仓库，upstream 为原作者 |
| `python -B` 内联 SHA-256 快照脚本 | 0 | 266 个既有文件哈希保存到 `/tmp/l02-l03-sync-baseline.json`，用于本轮保留检查 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v` | 0 | 本轮实测 27 项通过，0.248s；未加载模型或启动训练 |
| `gh api repos/WhereisSylvia/stable-search-agent-rl --jq '{full_name: .full_name, private: .private, visibility: .visibility, default_branch: .default_branch, push: .permissions.push}'` | 0 | 获准联网后确认 full_name 为个人目标、private=true、visibility=private、default_branch=stable-search、push=true |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' fetch origin` | 0 | 仅刷新个人远端引用，不更改工作区；无冲突 |
| `git rev-list --left-right --count HEAD...origin/stable-search`、`git log --oneline origin/stable-search..HEAD` | 0 | `1 0`，唯一待推送提交为 b406754；远端当前 SHA 为 bb0c40234ce09c7e49cf9421d74f077475ea623b |

本轮只归档 architecture.md 与两个根日志，不修改原训练代码或 L03 实现，不安装依赖、下载资源或启动训练。使用已核实账号 noreply 邮箱提交，不更改现有 Git 身份配置；认证交由 gh，不输出 token。推送与验证事实在完成后另行追加，不把准备状态写成已同步。

归档前验收：`python -B /tmp/check_l02_l03_sync.py` 与 `git diff --check` 均退出 0；266 个基线文件除两个授权日志外哈希不变，architecture.md 保持 L02 原文。文档格式/相对链接、L02/L03 拟推送范围、常见凭据模式与文件大小检查通过；个人文件仍未跟踪，guides 仍未纳入版本管理。模式检查存在漏检边界，未据此宣称绝对无敏感内容。


#### L02/L03 实际提交、推送与远端核验

| 实际命令/检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| `git add -- docs/architecture.md PROGRESS.md EXPERIMENTS.md`；`git diff --cached --check` 与暂存路径集合检查 | 0 | 严格限定 3 个项目文档；未暂存个人文件；暂存内容无空白错误 |
| `git -c user.name=liu -c user.email=142184802+WhereisSylvia@users.noreply.github.com commit -m "docs: archive L02 architecture audit and L02-L03 sync checks"` | 0 | 生成 f040d5eff320132f3b57447d01510574c9a1d1ed，3 个文件；原 L03 提交 b406754 保留 |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin stable-search` | 0 | 普通快进 bb0c402..f040d5e，一并推送 L03 与 L02 归档；无强推、无 upstream 写入 |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' ls-remote --heads origin stable-search` | 0 | 真实远端 refs/heads/stable-search 为 f040d5eff320132f3b57447d01510574c9a1d1ed |
| `git rev-parse HEAD origin/stable-search`、`git rev-list --left-right --count HEAD...origin/stable-search` | 0 | 本地两 SHA 与真实远端一致；领先/落后 `0 0` |
| `gh api repos/WhereisSylvia/stable-search-agent-rl --jq '{private: .private, visibility: .visibility, default_branch: .default_branch}'` | 0 | 推送后仍 private=true、visibility=private、default_branch=stable-search |
| `git status --short --branch`、`python -B /tmp/check_l02_l03_sync.py` | 0 | 已跟踪文件和暂存区干净，仅原有个人文件未跟踪；266 个基线文件除允许日志外哈希不变 |

本节记录已经完成的 f040d5e 推送与核验事实。本节和最终进度将再作一次文档归档提交并普通推送，最终 SHA 通过实际 Git 结果与交付回复核对，不编造自引用提交号。未改模型或训练代码，未推进 L04，未覆盖、删除或上传个人环境与学习文件。

### 2026-12-24：L04 SNR Filtering 独立模块

- 用户明确授权 L04、CPU 测试与 Commit/Push；不加载模型、不接入训练、不实施 Evidence Advantage。
- 基线：`7715820d9611416e6262427a3d4f93d9d4aa9d4c`，stable-search，已跟踪文件/暂存区干净；原有 docs/local_environment_zh.md、environment/、experiments/ 未跟踪，guides 被忽略，全部保留。
- 范围：新增 rollout_filter.py、对应 CPU 单元测试及 docs/l04_snr_filtering.md，只更新 PROGRESS.md/EXPERIMENTS.md；L03 与原训练代码不改。
- 保留快照：`python -B` 内联 SHA-256 脚本退出 0，266 个既有文件摘要保存至 `/tmp/l04-baseline.json`。

#### 原文与官方实现核对事实

- web 访问 arXiv:2604.06268 的 abstract/HTML/PDF，核实 v1 日期及用户指定章节。在本次版本中 §4.1/H.1 不是筛选定义；实际规则在 §3.3/G.1。论文链接、公式和差异定位归档到 `docs/l04_snr_filtering.md`。
- 官方仓库树路径查询 `gh api 'repos/mll-lab-nu/RAGEN/git/trees/main?recursive=1' ...` 获准联网后退出 0，定位 ragen/trainer/rollout_filter.py。
- `gh api repos/mll-lab-nu/RAGEN/commits/main --jq '{sha: .sha, tree: .commit.tree.sha, date: .commit.committer.date}'` 退出 0，确认 commit=9d021fc782a4a9e8e047f13c1cd706b32f16d8f2，tree=4dbf92c3e0e65742127ed18a6100b534ddb2ec3a，commit 日期 2026-10-28；未把根树对象当作版本提交。
- web 读取上述固定 commit 的原始 rollout_filter.py，核实 std 评分和绝对 selection_eps；未执行或复制官方训练代码。若干官方 guide/test raw 链接与 PDF 截图工具不可用，未把这些访问失败当作读过或测试通过；公式由可访问的 HTML 及 PDF 文本核对。
- 采用用户指定的样本方差累计公式；与官方代码差异、全零/并列/浮点/随机等自行决定的工程处理明确区分。未宣称复现论文训练结果。

#### CPU 测试及仓库状态

| 实际命令/检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| `cat AGENTS.md PROJECT_PLAN.md`、读取 PROGRESS.md/docs/architecture.md/L03 实现与测试、`git status --short --branch` | 0 | 完整计划已读取，范围由本轮用户指令扩展至 L04；原先个人文件保持本地 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v` | 0 | 55 项全部通过，0.496s（L03 27 + L04 28）；没有测试失败；只执行 CPU 工具 |
| `gh api repos/WhereisSylvia/stable-search-agent-rl --jq '{private: .private, visibility: .visibility, default_branch: .default_branch, push: .permissions.push}'` | 0 | 个人仓库仍 private=true、visibility=private，default_branch=stable-search，push=true |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' fetch origin` | 0 | 刷新个人远端引用，不更改工作区 |
| `git rev-list --left-right --count HEAD...origin/stable-search` | 0 | 提交前 `0 0`，远端无待合并更新 |

手算预期：回报 [0,4]/[0,2]/[1,1] 的样本方差为 [8,2,0]，rho=.8 保留第一组，方差质量比 .8，组/轨迹保留比均 1/3。另有 [8,2,.5] 方差、rho=.75 的案例，专门排除标准差累计与固定数量的误实现。

覆盖事实：四策略、50 个 rho/seed 等量随机子用例、40 个策略/排列组合、完整组与跨源 UID、稳定并列、全零/空 Batch、单成员拒绝、非等长组分别记录两种保留率、相对精度边界、1e-100/1e100 奖励缩放、NaN/Inf/溢出、字段同步复制、私有 RNG。指标为模拟数据统计，不是训练收益。

未运行：官方测试、模型/Tokenizer、真实检索、Ray/vLLM/FSDP、CUDA 计算、正式训练、Evidence 算法。未安装依赖或下载大型模型/数据/索引。不承诺分布式整除/更新 Token 数或 GPU 时间已验收。后续 Evidence 组合必须先判断可恢复组，当前模块没有证据保护逻辑。

归档前验收：`python -B /tmp/l04_validate.py` 和 `git diff --check` 均退出 0；266 个基线文件除两份授权日志外哈希不变，L03、原训练代码与个人文件保留。五个拟提交路径的 Python 语法、Markdown 格式/相对链接、大小、常见凭据模式与 origin 目标检查通过；模式检查无命中但不保证无漏检。验收脚本/快照仅在 `/tmp`，不纳入版本管理。


#### L04 提交、推送与真实远端验证

| 实际命令/检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| 精确 `git add` 五个 L04 路径；`git diff --cached --check`、暂存集合与工作文件内容一致性检查 | 0 | 只暂存 rollout_filter.py、test_rollout_filter.py、l04_snr_filtering.md、PROGRESS.md、EXPERIMENTS.md；无个人文件 |
| `git -c user.name=liu -c user.email=142184802+WhereisSylvia@users.noreply.github.com commit -m "feat: add L04 sample-variance rollout filtering strategies"` | 0 | faa9c914eb55f26f2ad931f77b557d0b4b309cb9，5 个文件；原代码未改 |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin stable-search` | 0 | 普通快进 7715820..faa9c91；无强推、无 upstream 写入 |
| `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' ls-remote --heads origin stable-search` | 0 | 真实远端 refs/heads/stable-search 返回 faa9c914eb55f26f2ad931f77b557d0b4b309cb9 |
| `git rev-parse HEAD origin/stable-search`、`git rev-list --left-right --count HEAD...origin/stable-search` | 0 | 与真实远端一致；`0 0` |
| 推送后 GitHub API private/visibility/default_branch 查询 | 0 | private=true、visibility=private、stable-search |
| `git status --short --branch`、`python -B /tmp/l04_validate.py` | 0 | 已跟踪文件和暂存区干净；266 个基线文件除允许日志外哈希不变；仅既有个人文件未跟踪 |

本节为已完成的功能提交同步实测；核验记录本身另作纯文档归档提交推送，再次核对最终真实远端 SHA，避免写入自引用哈希。没有新增算法或重复启动训练。

### L05.1 Evidence Reward 验收

本次基线为 `6bbb558`。L05.1 使用 CPU 模拟数据 `B=4, G=4, T=3`，以下命令均在现有 `searchr1` 环境执行。

| 实际命令或检查 | 退出状态 | 实测结果 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_evidence_reward -v` | 0 | 8 项通过，0.086 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_group_utils tests.stable_search.test_rollout_filter` | 0 | 55 项通过，0.464 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t .` | 0 | 63 项通过，0.451 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -` 执行 [文档演示](docs/l05_evidence_design.md#手算演示) 并断言所有输出 | 0 | 累计 Recall 为 `[0.5, 0.5, 1.0]`，增量为 `[0.5, 0.0, 0.5]`，最终为 `1.0`，三轮和标注均有效 |
| `gh api repos/WhereisSylvia/stable-search-agent-rl`（仅输出可见性、默认分支和推送权限） | 0 | `private=true`、`visibility=private`、`default_branch=stable-search`、`push=true` |
| `git ls-remote --heads origin stable-search`（使用已有 GitHub CLI 凭据） | 0 | 提交前个人远端分支与本地基线一致 |
| `python -B /tmp/l051-7l3bcxr7/prepare.py`、`git diff --check`、`git apply --cached --check /tmp/l051-7l3bcxr7/commit.patch` | 0 | 拟提交的 6 个路径通过语法、链接、计划一致性、常见凭据模式及补丁校验。验证 266 个既有文件内容及两份本地演示段落保留 |

测试覆盖标注缺失与空标注、真实零分、打乱后的 UID/轨迹对齐、逐轮累计单调、增量求和、值域及 `T=0`。未运行真实数据、检索服务、模型或训练，表中数值均为 CPU 模拟结果。E1/E2 的效果、GPU 预算和 HotpotQA 映射覆盖均待验证。

### L05.2 Evidence Advantage 验收

本次基线为 `2f0b16a`。验收在现有 `searchr1` 环境使用 CPU 模拟数据，`B=4, G=4`，并保留 `T=3` 的 L05.1 轮次输出。

| 实际命令或检查 | 退出状态 | 实际结果 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_credit_assignment -v` | 0 | 10 项通过，0.211 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_group_utils tests.stable_search.test_rollout_filter tests.stable_search.test_evidence_reward` | 0 | L03～L05.1 的 63 项回归通过，0.509 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t .` | 0 | 73 项通过，0.571 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -`，对单组手算例断言掩码、方差、优势与逐轮增量 | 0 | 方差 `0.16666666666666666`，优势 `[-1.2247418713989375, 0, 0, 1.2247418713989375]`。组可恢复，最后一条轨迹增量仍为 `[0.5, 0.5, 0]` |
| `gh api repos/WhereisSylvia/stable-search-agent-rl` 与 `git ls-remote --exit-code --heads origin stable-search` | 0 | `private=true`、`visibility=private`、`push=true`，远端起始 SHA 与本地基线一致 |
| `python -B /tmp/l052-uep5aliw/prepare.py`、`git diff --check`、`git apply --cached --check /tmp/l052-uep5aliw/commit.patch` | 0 | 核对 6 个路径的语法、文档链接、内容一致性、提交范围和常见凭据模式。268 个既有文件内容及两份本地演示段落保留 |

四组模拟 Batch 实测 Zero-Variance Ratio 为 `3/4`，All-Wrong Ratio 为 `2/4`，Recoverable Ratio 为 `1/4`，Conditional Recoverable Ratio 为 `1/2`。两个条件分母组均完整且标注有效一致，其中一组证据奖励恒定。组大小异常和无效证据用例保留诊断方差，辅助 Advantage 为零。测试只验证 CPU 逻辑与行级对齐，未加载模型、运行真实检索或启动训练。E1/E2 的训练效果仍待验证。

### L05.3 Search Action Mask 验收

基线为 `6f99a27`。当前环境使用已有 PyTorch、tokenizers、Transformers 和 veRL DataProto。端到端用例以 CPU 内存 tokenizer、模拟 Worker 和模拟检索响应执行原生成循环，未加载模型或启动训练。

| 实际命令或检查 | 退出状态 | 实测结果 |
| --- | --- | --- |
| 首次 `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_search_action_mask -v` | 1 | 两个生成循环用例发现原生 `int32` 搜索计数不能直接写入 `int64` 轮次 Tensor。改为写入整数标量后复测通过 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_group_utils tests.stable_search.test_rollout_filter tests.stable_search.test_evidence_reward tests.stable_search.test_credit_assignment` | 0 | 既有 73 项回归通过，0.562 秒 |
| 最终 `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_search_action_mask -v` | 0 | 5 项通过，12.192 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t .` | 0 | 全量 78 项通过，12.559 秒 |
| 按模块显式运行 L03、L04、L05.1、L05.2 和 L05.3 的 `unittest` | 0 | 78 项通过，12.881 秒。覆盖范围为当期项目测试 |
| `gh api repos/WhereisSylvia/stable-search-agent-rl` 与 `git ls-remote --exit-code --heads origin stable-search` | 0 | 个人 origin 私有且有推送权限，起始远端 SHA 等于本地基线 |
| `python -B /tmp/l053-avkyom4e/prepare.py`、`git diff --check`、`git apply --cached --check /tmp/l053-avkyom4e/commit.patch` | 0 | 核对 7 个路径的语法、文档链接、内容一致性、提交范围和常见凭据模式。两份既有本地演示段落保留 |

四条模拟轨迹验证了活跃行回填、GPU 整除补行与移除、跨轮 padding、Unicode、重复出现在 Think 中的同文 Query、特殊 Token、Answer 和 Observation 的排除。第一条轨迹的两轮证据增量按 Token 正确映射为 `1/3` 和 `2/3`。包含真实派发空 Query 的轨迹把后续 Query 标记为轮次 1。最终补生成中的完整搜索未派发。单独的裁切用例中两次检索均已派发，第二次结束标签残缺时只保留第一轮 Query 的标记。启用和关闭跟踪时，原有生成 Tensor、元数据和派发顺序一致。

### D01.1 本地审计与 CPU 模拟验收

本节记录 2026-12-24 的 D01.1 检查。CPU 环境为已有 `searchr1`，Python 3.10.22、PyTorch 2.4.0+cu121、Transformers 4.46.3。资源和命令详见 [诊断文档](docs/diagnostic_experiment.md)。

| 实际命令或检查 | 退出状态 | 实测结果 |
| --- | --- | --- |
| `find ~/.cache/huggingface -maxdepth 5 …`、`rg --files --hidden --no-ignore` 扫描项目、用户学习/挂载路径及可读 Windows 用户目录 | 缓存枚举 0；文件扫描有目录不可读的诊断 | 未发现 Qwen 0.5B/3B、E5、HotpotQA 原始支持标注、开放域语料或 FAISS 索引。`wc -l -c example/corpus.jsonl` 退出 0，仓库样例 10 行、6399 字节 |
| `nvidia-smi -L`（沙盒内）及 PyTorch CUDA 查询 | 255、0 | NVML 访问受限，PyTorch CUDA `False`、设备数 0，`find_spec("faiss")` 无结果 |
| `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader`（沙盒外只读） | 0 | RTX 3060 Laptop GPU，6144 MiB 总显存、5164 MiB 空闲，驱动 555.97 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest tests.stable_search.test_diagnostic_rollout -v` | 0 | 11 项专项测试通过，0.070 秒 |
| `CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v` | 0 | 89 项全量回归通过，13.520 秒，含并行完成的 L05.3 的 5 项测试 |
| `python -B -m stable_search.diagnostic_rollout audit --questions example-questions.json --corpus example/corpus.jsonl --corpus-id repo-example`（问题文件在临时目录） | 0 | 2 题 4 标题实例为手工标注；题覆盖 1/2、标题覆盖 3/4，1 个 `missing_title` |
| `python -B -m stable_search.diagnostic_rollout analyze --rollouts mock-rollouts.jsonl`（文件位于临时目录） | 0 | 默认参数与手算一致。同一文件以 `--rho 0.5 --variance-threshold 0.5` 重跑退出 0，SNR 保留组由 2 变 1，可恢复组由 1 变 0，轨迹文件字节未变 |
| `python -B -m stable_search.capture_rollouts --help`；导入现有 `qa_em.em_check` 验证大小写、冠词和标点归一化 | 0 | 三个 profile、参数及 EM 接口可解析；采集用模拟生成器和检索接口测试，未进行真实推理 |
| `python -B /tmp/search-r1-d01-verify.py`、`git diff --check`、`git apply --cached --check /tmp/search-r1-d01-docs.patch` | 0 | Python 语法、文档相对链接和范围、已有本地演示段落、常见凭据模式及仅含本轮日志的补丁检查通过 |
| GitHub API 及 `git ls-remote --exit-code --heads origin stable-search` | 0 | 个人 origin 为私有仓库，有推送权限。提交前本地分支与远端均为 `bae6509` |

模拟数据为 B=6、G=2，共 12 条轨迹。零方差 4/6、全错 3/6、全对 1/6、可恢复 1/6、条件可恢复 1/2。有效一致组的平均证据样本方差为 0.15625，有效全错组为 0.25。总体 Pearson 0.14744，组内 Pearson 0.44721。零／部分／完整 Recall 桶的 EM 为 1/3、1/3、2/4。默认 SNR 保留 2/6 个组、4/12 条轨迹、全部答案方差和 0/1 个可恢复组。共搜索 13 次，非空 12/13，零增益 4/12，重复 Query 1/13，含历史文档的搜索 2/13，重复返回文档 2/15。这些数值来自覆盖边界条件的合成轨迹。

实际 HotpotQA、检索服务、模型推理和训练均未运行。未安装依赖或下载资源。真实证据覆盖与相关性无实测结果。

### 2026-12-24 研究路线审计与回归

基线为 `19c9fb277e0e712fbd97b826961cd98533fe97ca`，分支 `stable-search`。本节类型为静态审计与 CPU 模拟回归，使用已有 `searchr1` 环境。方案与研究决策见 [研究日志](docs/RESEARCH_LOG.md)。

| 检查 | 退出码 | 实际结果 |
| --- | ---: | --- |
| `git status --short --branch`、`git log -15 --oneline --decorate` | 0 | 核对 L04、L05、D01 提交与工作区，发现既有本地演示日志及个人未跟踪文件 |
| `CUDA_VISIBLE_DEVICES='' /home/liu/anaconda3/envs/searchr1/bin/python -B -m unittest discover -s tests -t .` | 0 | 89 项通过，15.827 秒；生成循环用例使用模拟组件 |
| `rg --files --hidden --no-ignore` 按模型权重、HotpotQA 文件名、语料和索引通配规则扫描项目、`~/learn`、`~/mnt`、`~/tmp` 和默认 Hugging Face 缓存 | 0 | 仅定位仓库的 `example/corpus.jsonl`（10 行）。另查默认缓存目录清单，未发现 Qwen2.5 或 E5。初轮扫入的一个假定 Windows 路径不存在，未计入检查范围 |
| `/home/liu/anaconda3/envs/searchr1/bin/python -B` 通过 `importlib.util.find_spec` 检查依赖 | 0 | 找到 `torch` 和 `transformers`，未找到 `faiss` |
| `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` | 255 | 沙盒内 NVML 访问被操作系统阻止；未确认 GPU 可用性 |
| `python -B /tmp/search-r1-route-check.nScGeW/validate.py /tmp/search-r1-route-baseline-2f64oq__.json`、`git diff --check` | 0 | 10 份 Markdown、127 个本地链接目标与锚点、12 条规则及 5 个里程碑通过；273 份本轮未编辑文件的哈希、既有演示段落、HEAD 和暂存区均保持原样；检查脚本与快照仅在临时目录 |

未执行真实 HotpotQA 采样、检索服务、E5 评分及正式训练。无真实覆盖率、证据排序、EM 关联、评分成本或 GPU Hours 结果。远端资源未实查。本轮未安装依赖或下载实验资源。

### 2026-12-24 R01 资源实查

- `rg --files --hidden --no-ignore` 按 HotpotQA、权重、语料及 FAISS 文件模式扫描工作区、`~/learn`、`~/mnt`、`~/tmp` 和默认 HF 缓存，退出 0，仅定位仓库样例语料。缓存目录清单未发现目标模型。 `df -h .` 退出 0，工作区所在文件系统约 880 GiB 可用。
- `/home/liu/anaconda3/envs/searchr1/bin/python -B` 内联查询包元数据、FAISS 模块和 PyTorch CUDA，退出 0。Python 3.10.22，未发现 FAISS，torch 构建 CUDA 12.1，运行时返回不可用。 `nvidia-smi -L` 失败，NVML 访问受阻。具体包版本和范围见 [R01 资源审计](docs/r01_resources.md)。
- 远端、真实采样、E5 推理和检索服务均未运行。公开来源仅读取文件列表和数据说明，未下载实验资源或启动训练。

### 2026-12-24 D02.1 CPU 验收

以下 unittest 使用现有 `searchr1` Python 3.10，设置 `CUDA_VISIBLE_DEVICES=''` 和 `HF_HUB_OFFLINE=1`。

| 命令 | 退出码 | 结果 |
| --- | ---: | --- |
| `python -B -m unittest tests.stable_search.test_e5_relevance -v` | 0 | 7 项通过，0.049 秒。覆盖前缀、冻结、池化、批量归一化、重复位置、空轮、缺失和异常输入。 |
| `python -B -m unittest discover -s tests -t .` | 0 | 96 项通过，13.435 秒，含既有 89 项。初跑因测试导入 Transformers 影响两项隔离断言，改用本地替身后通过。中间修改池化后处理作用域时的一次专项运行因缩进错误退出 1，修正后两套通过。 |
| `python -B -m stable_search.e5_relevance --help` | 0 | 显示独立 CLI 参数。 |
| `python -B` 内联构造临时随机初始化 tiny BERT，再离线调用 `python -B -m stable_search.e5_relevance` | 0 | D01 模拟档案的 2 条文档分数成功输出，测试权重与文件仅存于临时目录。 |

真实 E5、HotpotQA、版本匹配的开放域语料与排序表现仍待先导验证。本次只有离线合成测试，无真实评分或训练结果。

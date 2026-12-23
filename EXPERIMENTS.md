# 检查与实验记录

记录实际执行事实；未运行不等于通过。当前没有模型实验或 RL 训练结果。

## 2026-12-23：L01 仓库与环境检查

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

## 2026-12-23：Harness 文档验收

- 变更范围：仅根目录四份 Markdown 文档；完整计划仍待用户提供。
- 已在修改前记录 8 个个人文件的 SHA-256，临时快照位于 `/tmp/stable-search-l01-personal-files.json`（本次会话使用，不作为长期存档）。
- 验证：通过 `python -B` 内联检查（退出码 0）：四份文档非空、UTF-8 可读、带结尾换行、无行尾空白；交互规范、L01 定义与完整计划缺失状态已明确；8 个个人文件 SHA-256 全部不变；原已跟踪文件和暂存区无修改；当前分支为 `stable-search`，HEAD 与基线一致。
- `git diff --check` 退出码 0；新增未跟踪文档不在该命令检查范围内，已由上述内联检查覆盖内容格式。
- L01 整体验收：未完成，受完整计划、GitHub 登录和私有仓库目标阻塞。

## 后续运行记录模板

- 关联任务与目的：
- 时间、Git commit、分支及工作区修改：
- 环境、输入、配置、随机种子（如适用）：
- 原样命令与日志位置：
- 退出状态、实际输出与指标：
- 结论与限制：
- 未运行项目、失败或阻塞原因：

## 2026-12-23：L01 最终验收运行记录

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

### 提交与远端验证

- `git diff --cached --check`：退出码 0；明确暂存的 5 个文件为 `.gitignore`、`AGENTS.md`、`PROJECT_PLAN.md`、`PROGRESS.md`、`EXPERIMENTS.md`。
- 首次 commit：`abf1422e44acaaf0fbe56aa80830361acf352b3d`，消息 `chore: initialize L01 project harness and safe Git ignores`，退出码 0。
- `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin stable-search`：退出码 0；认证交由 GitHub CLI，不把 token 写入 URL 或文件。
- 真实远端 `ls-remote` 返回上述 commit；本地 HEAD 与 `origin/stable-search` 同 SHA；领先/落后 `0 0`。
- 推送后 GitHub API 再确认 `private=true`，默认分支 `stable-search`。
- 当时已跟踪文件干净；8 个个人文件仍未跟踪并保留本地。验收记录更新将另作文档提交，随后重新核对真实远端，最终 SHA 以 Git/交付回复为准。

### L01 补充：忽略个人学习文档

- 修改：`.gitignore` 增加根目录规则 `/guides/`。
- Python 内联检查通过：目录内所有现有文件均被 `git check-ignore` 命中，SHA-256 与修改前一致；`git ls-files guides` 为空；项目架构文档与 Harness 文档不被忽略。
- 无业务代码修改，不运行模型或训练；仅提交忽略规则与对应记录。

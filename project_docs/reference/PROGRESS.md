# 工程状态与验收

## 当前状态

- G00 单卡 Baseline 部署准备已获用户验收，提交为 `9ef4e30`。真实 GPU 运行按 G01–G05 单独验收。[运行手册](../../docs/SINGLE_GPU_BASELINE_RUNBOOK.md)
- B01 用户已 SSH 登录目标 A800 80GB。按 [50G 数据盘与 30G 系统盘预算](../../docs/SINGLE_GPU_BASELINE_RUNBOOK.md#36-现有-30g-系统盘--50g-数据盘核算)，磁盘上预计可分盘保留 1、5、50 步末步权重，待安装后核对剩余空间。代理 SSH 缺少实例登录认证，固定环境安装尚未执行。
- A01 已核对 Gold Evidence、IG-Search、IGPO 的组件、数学公式、生产调用与测试，G00 版本的 130 项 CPU 回归通过。审计固定在 G00 提交，后续元数据变更见下条。[审计](../PROCESS_REWARD_MODE_AUDIT.md)
- 本地工作区含 Gold 接入准备。`algorithm.track_search_metadata=true` 时，生产 `fit` 按轨迹记录逐轮 Query、原始检索文档和下一轮实际可见的观察 Token ID，保留 Query 对齐。开关默认关闭。文档级可见证据适配与过程优势仍待接入。[生成](../../search_r1/llm_agent/generation.py) · [集成测试](../../tests/stable_search/test_pre_gpu_training.py)
- 在既有 `searchr1` 环境屏蔽 CUDA、开启 Hugging Face 离线模式后，`python -B -m unittest discover -s tests -t .` 通过 131 项，退出 0。`python -B -m verl.trainer.main_ppo --cfg job algorithm.track_search_metadata=true` 退出 0。CPU Trainer 夹具覆盖空检索、观察和上下文截断、行重排及开关前后 Baseline 张量一致性。
- GPU 基线审计、修复与 CPU 证据见 [训练前审计](../../docs/PRE_GPU_AUDIT.md)。目前生产训练入口仅支持 Baseline，真实采集及训练尚待分阶段验收。D01.2 映射和 D02.2 反事实评分已提交并通过 CPU 验证，用户验收与真实运行待完成。

上述 131 项为既有本地工作区实测，绑定该轮实现与环境。每次接手先查实际 HEAD 和未提交差异。任务依赖见 [开发计划](../PROJECT_PLAN.md)，真实科学实验见 [实验台账](../../docs/research/EXPERIMENTS.md)。

## 历史工程验收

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

早期 E5 归档曾以 D02.2 命名，其 5 项专项、101 项全量 CPU 回归及解包复算为历史工程记录。后续 D02.2 指反事实 IG 评价器。其余早期验收见 [历史索引](../../docs/archive/DECISIONS.md)。

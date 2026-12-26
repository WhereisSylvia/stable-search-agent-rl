# 参考文献与版本说明

## Search-R1

- Jin et al. *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*. COLM 2025。提供交替生成与搜索、检索 Token 掩码及结果奖励基线。上游训练设置和结果需按其版本解读。 [会议版](https://openreview.net/attachment?id=Rwhi91ideu&name=pdf) · [arXiv v5](https://arxiv.org/abs/2503.09516v5)
- 上游扩展研究涵盖奖励设计、模型与检索器。上游模型、训练日志、论文 BibTeX、衍生工作与致谢可从 [Git 历史索引](../archive/DECISIONS.md) 查阅。 [上游扩展论文](https://arxiv.org/abs/2505.15117)

## DeepSeekMath and GRPO

- Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 本项目引用 2024 年 arXiv 预印本 v3 的 §4.1。原文提供 GRPO，本文在搜索问答的二值 EM 设定下研究其组内信号。 [arXiv v3](https://arxiv.org/abs/2402.03300v3)

## RAGEN-2

- Wang et al. *RAGEN-2: Reasoning Collapse in Agentic RL*. ICML 2026。本文方差对照以 arXiv v1（2026-04-07）的 §3.3 和 G.1 为准。§4.1/H.1 在此版本分别是实验设置和理论定义。 [会议版](https://proceedings.mlr.press/v306/wang26bn.html) · [arXiv v1 方法](https://arxiv.org/html/2604.06268v1#S3.SS3) · [v1 PDF](https://arxiv.org/pdf/2604.06268v1)
- 项目累计样本方差。2026-10-28 固定的官方代码路径累计样本标准差，还包含阈值容差、候选排除与整组展开的特殊处理。二者的排序可以相同，但累计覆盖不同。 [固定源码](https://github.com/mll-lab-nu/RAGEN/blob/9d021fc782a4a9e8e047f13c1cd706b32f16d8f2/ragen/trainer/rollout_filter.py) · [逐项实现审计](../../project_docs/reference/l04_snr_filtering.md#来源核对及版本差异)

## IG-Search

- Liang et al. *IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning*. arXiv v1 于 2026-04-16 发布，v2 于 2026-12-21 更新为撤回记录。保留 v1 §2–3、式 2–6 作为历史方法参考，原文性能数字不进入本项目证据。 [v1 方法](https://arxiv.org/html/2604.15148v1#S2) · [撤回记录](https://arxiv.org/abs/2604.15148)
- 原方法在训练时用 rollout old policy，交换其他问题的检索文档和 refinement，对多答案别名平均，并把稳定化的 IG 按 Query 长度分给各 Token。本项目使用同版冻结策略、单答案和同档案 donor，离线保存 raw IG。训练用途待真实诊断和确认。 [本项目评分协议](EXPERIMENTS.md#反事实评分协议) · [公式与实现差异审计](../../project_docs/PROCESS_REWARD_MODE_AUDIT.md#原论文与项目差异)

## IGPO

- Wang et al. *Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents*. ICLR 2026。本文方法比较固定在 arXiv v2（2026-03-24）§2.2、§3.2–3.3、式 2–7。 [会议版](https://openreview.net/pdf/0e5fc869fbcb9a87b028dd6bb0da34f43cbe7494.pdf) · [arXiv v2 方法](https://arxiv.org/html/2510.14967v2#S3)
- IGPO 比较同一轨迹的相邻前缀，分别标准化过程与终局回报，并把折扣回报分给该轮全部生成 Token。本项目的反事实评分针对同一轮的不同检索结果，不能替代 IGPO 状态差分。IGPO 专用训练路径尚未实现。 [公式和适配边界](../../project_docs/PROCESS_REWARD_MODE_AUDIT.md#原论文与项目差异)

## HotpotQA

- Yang et al. *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. EMNLP 2018。支持句作为独立诊断参照及额外标注监督来源。跨版本语料覆盖与策略实际可见性需单独审计。 [ACL Anthology](https://aclanthology.org/D18-1259/) · [数据说明](https://hotpotqa.github.io/#getting-started)

## E5

- Wang et al. *Text Embeddings by Weakly-Supervised Contrastive Pre-training*. 本项目引用 arXiv 预印本 v2（2024-02-22）。E5 向量用于检索。答案相关性曾用作离线证据代理，但语义相似可能偏向答案词重叠而遗漏桥接证据。 [arXiv v2](https://arxiv.org/abs/2212.03533v2) · [历史评价协议](../../project_docs/reference/diagnostic_experiment.md#历史-e5-离线评价与归档)

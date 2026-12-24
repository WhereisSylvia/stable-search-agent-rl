# L04：独立 SNR Filtering 模块与验收

日期：2026-12-24。基线 `7715820d9611416e6262427a3d4f93d9d4aa9d4c`。本轮按用户明确要求实现 L04，不接入训练、不加载模型、不实现 Evidence Advantage。原训练代码与 L03 文件保持不变。

## 来源核对及版本差异

已阅读用户指定的 arXiv:2604.06268v1（2026-04-07）的 §4.1/H.1：在本次访问版本中，它们分别是实验设置、理论定义；筛选公式实际位于 **§3.3、G.1**。HTML 与 PDF 的对应内容一致，未将章节号差异当作算法差异。[arXiv 原文](https://arxiv.org/html/2604.06268v1)、[PDF](https://arxiv.org/pdf/2604.06268v1)。

对问题 i 的 G_i 条轨迹回报，论文核心规则可写为：

```text
m_i = sum_g R_ig / G_i
v_i = sum_g (R_ig - m_i)^2 / (G_i - 1)
排序 v_σ1 >= ... >= v_σB
k = min { k : sum_(j<=k) v_σj >= rho * sum_i v_i }
保留 σ1,...,σk 的全部轨迹
```

本次同时核对官方仓库 `mll-lab-nu/RAGEN` 的 commit **9d021fc782a4a9e8e047f13c1cd706b32f16d8f2**（commit API 再核实，日期 2026-10-28）。[固定源码](https://github.com/mll-lab-nu/RAGEN/blob/9d021fc782a4a9e8e047f13c1cd706b32f16d8f2/ragen/trainer/rollout_filter.py) 中：

- 行 323–333、390–395：reward_variance 路径选择的是样本标准差；排序相同，但累计质量不同。
- 行 64–120：线性 Top-p 转 float32，阈值减 selection_eps（默认 0.01）；rho>=1 提前返回候选集合。
- 行 69–75：可选排除绝对评分不超过 1e-10 的候选；行 172–190 按相邻固定组扩展并筛选。

因此，本项目遵循用户要求的**样本方差累计公式**，不声称与上述官方实现逐项等价。默认 rho=0.8 来自项目计划。没有复制官方训练框架或执行其代码；未实现其 softmax、top-k、min-p 等额外策略。

## 产出与最小用法

- [rollout_filter.py](../../stable_search/rollout_filter.py)
- [test_rollout_filter.py](../../tests/stable_search/test_rollout_filter.py)
- 复用 [group_utils.py](../../stable_search/group_utils.py)，未修改 L03。

```python
from stable_search.rollout_filter import filter_rollouts

result = filter_rollouts(
    tensor_fields, non_tensor_fields,
    strategy='snr', rho=0.8, seed=0, expected_group_size=4,
)
# result.tensor_fields / non_tensor_fields：筛选后数据
# result.trajectory_indices：输入 Batch 中被保留的行，维持输入行序
# result.groups / reward_stats：筛选前分组及样本方差统计
# result.selected_group_indices：所选组在本次 groups 中的序号
# result.metrics：可 JSON 序列化的筛选事实
```

non_tensor_fields 必须有 uid 与 data_source，tensor_fields 默认有 token_level_rewards，可用 reward_key 指定别名。支持 `[N]` 回报或 `[N,L]` Token 奖；后者沿 L 求和，不自动猜测 padding/loss mask。输入必须是已对齐的 CPU 字段；整个模块只依赖已有 PyTorch、NumPy 与标准库。

## 四策略与 L03 复用

| 策略 | 选择规则 | 全零方差且非空时 |
| --- | --- | --- |
| none | 所有组；所有字段、行顺序、dtype 与形状保留 | 全保留 |
| snr | 样本方差降序的最短累计质量前缀，rho 默认 0.8 | 空保留 |
| nonzero | 严格 v_i>0，不设任意“近零”阈值 | 空保留 |
| random | 从全部问题组中均匀无放回选 k 个，k 为相同输入和 rho 的 snr 保留数 | 空保留 |

调用 L03 的 group_by_uid、compute_group_reward_stats(correction=1)、group_indices_to_trajectory_indices、select_trajectories。键为 `(data_source, uid)`，无需相邻排列，也不 reshape 为 B×G。展开完整组后按输入行号排序，none 对已打乱 Batch 也保持原行序。

每次选择都同步所有 Tensor/非 Tensor 字段；结果独立存储、嵌套对象深复制，不修改输入。只给出新字段映射，不创建 DataProto，不带入 meta_info。

## 本项目工程处理（不是论文额外结论）

| 情况 | 本项目约定与原因 |
| --- | --- |
| 全零方差 | snr/nonzero/random 返回空选择，不补样、不强留一组；none 保留全部。不能把空输出直接传入训练更新 |
| 空 Batch | 返回相同空形状；问题组/轨迹保留比例记 0；不触发随机全局状态变化 |
| 单成员 | 所有策略均拒绝 G_i<2，包括 none；不沿用 L03 的单成员方差 0 约定来冒充无偏估计 |
| 不等长组 | 默认允许每组 G_i>=2，并保留组的所有行；可传 expected_group_size 严格检查。未知预期 G 时，无法识别输入本身已经缺失的组成员 |
| 跨源 UID | 复合键隔离不同来源；同一来源的 UID 仍须唯一对应问题，未改上游 UID |
| 并列方差 | 按 `(data_source, UID 类型, UID 值)` 确定稳定顺序，整数在字符串之前；不扩大到保留整批并列组，保证前缀最小性 |
| 输出顺序 | 保留输入 Batch 的行顺序，不按评分重排输出；组序号属于当前 Batch，外部不能跨 Batch 复用 |
| 浮点 | L03 先转 float64 计算统计；Top-p 按最大方差缩放并使用补偿求和，比较放宽量仅为 8×float64 epsilon 的相对舍入容差；不是绝对信号门槛 |
| rho=1 | 保留所有严格正方差组；即使某些正值相对总量极小，也不丢掉它们；零方差组仍不保留 |
| 极小方差 | 正且可表示的方差正常参与；float64 统计已下溢为 0 的信号无法恢复，float32 输入先前丢失的精度也无法恢复 |
| 随机性 | 私有 random.Random(seed)，从按复合键稳定排序的全部组抽样；同 seed 与相同组身份在打乱后仍选同一集合；不修改 Python/NumPy/PyTorch 全局 RNG |
| 非法参数 | 所有策略都校验；rho 为有限实数且 0<rho<=1，拒绝 bool；seed 为非 bool 整数且 0<=seed<2**63；期望 G 为整数且 >=2 |
| 非法数据 | 缺字段、UID/来源异常、字段第一维错位、NaN/Inf/非实数奖励、组统计或总方差溢出报错，不静默当作低信号 |

舍入容差可能令恰在边界附近的实际质量比比 rho 小几个浮点 ULP；明显低于阈值时必须增加下一组。它与官方绝对 0.01 容差有意不同，避免奖励单位缩放改变弱信号是否整批消失。模块没有额外的“最小保留数”或证据保护逻辑。

random 与 snr 相同的是**问题组数**。固定 G 时轨迹数也相同；不等长组时不保证轨迹数或更新 Token 数相同，需分别记录。随机算法的跨 Python 版本逐位复现未承诺。

## 指标定义

metrics 包含：strategy、rho、seed、groups_before/after、trajectories_before/after、group_retained_ratio、trajectory_retained_ratio、variance_before/after、variance_retained_ratio、variance_mass_defined、zero_variance_groups、snr_reference_groups、empty_selection。

variance_before/after 是各问题组**组内样本方差的无权求和**，不是把所有轨迹混合后计算总体方差；variance_retained_ratio 为两者之比。总量为 0 时记 None、variance_mass_defined=false，避免用 0/0 或“100% 信号保留”误导；JSON 序列化无需允许 NaN。

不在本阶段记录真实 GPU 耗时或更新 Token 数，因为没有执行模型/训练。筛选后 DataProto 行级元数据、global_token_num、负载均衡和分布式整除仍需未来接入时处理；模块不偷偷填补样本以满足训练 Batch。

## 手工案例与验收证据

手工组回报分别为 `[0,4]`、`[0,2]`、`[1,1]`，样本方差为 `[8,2,0]`，总量 10；rho=0.8 时只保留第一组，2/6 轨迹、1/3 问题组、80% 方差质量。rho 稍高于 0.8 且超过舍入容差时应保留前两组。

区分标准差实现的案例：回报 `[0,4]`、`[0,2]`、`[0,1]`，方差 `[8,2,0.5]`；rho=0.75 时方差累计只需第一组，而标准差累计需要两组。这个测试防止把平方根统计误当作方差质量。

L03 的 B=4、G=4、L=128 模拟数据产生样本方差 `[0,0,1/3,1/4]`；默认 snr 保留两组、8 条轨迹、100% 方差质量，原始响应尾部维度仍为 128。

```bash
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v
```

本轮首次执行：**55 项全部通过，退出码 0，0.496s**（L03 27 项 + L04 28 项）。L04 测试覆盖手算、标准差/固定数量误实现识别、四策略、50 组 rho/seed 随机对照子用例、40 次策略/排列组合、并列顺序、极小/极大奖励缩放、边界舍入、全零/空 Batch、单成员、不等长组、缺字段及异常奖励、私有 RNG 与输入保留。未导入 verl/ray/vllm/transformers/search_r1。

这只是独立模块与 CPU 验收，不是 RAGEN 完整训练复现或性能提升证据。后续 Evidence 组合必须在筛选前识别可恢复组，本模块没有提前实现该逻辑。运行事实和版本管理记录见 [EXPERIMENTS.md](../EXPERIMENTS.md)。

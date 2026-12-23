# L03：模拟 Rollout 与轨迹分组工具

日期：2026-12-23。依据 [PROJECT_PLAN.md](../PROJECT_PLAN.md) 的 L03；用户本轮已明确授权实现与本地 Git 提交。工具独立于原训练代码，不加载模型、Tokenizer、Ray、vLLM 或 veRL，不安装依赖，不实现 L04 的任何筛选策略。

## 产出与运行

- [group_utils.py](../stable_search/group_utils.py)：分组、奖励统计、索引展开、字段同步选择。
- [mock_rollouts.py](../tests/stable_search/mock_rollouts.py)：B=4、G=4、L=128 的确定性 CPU 数据。
- [test_group_utils.py](../tests/stable_search/test_group_utils.py)：标准库 unittest 测试，无 pytest 依赖。
- 包初始化文件只保证从仓库根目录可稳定导入；未更改原有打包配置或训练入口。

在仓库根目录、已有 searchr1 环境中运行：

```bash
CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -t . -v
```

本次实际运行 27 项测试全部通过，退出码 0；20 个不同局部随机种子生成的轨迹排列作为子用例。该结果只证明 CPU 工具行为，不代表真实检索或分布式训练可用。

## 数据与独立验收预期

模拟 N=B×G=16 条轨迹，responses、attention_mask、token_level_rewards、old_log_probs 均为 `[16,128]`，row_id 为 `[16]`。有效响应长度为 128 至 113，padding 为 0；答案标量奖放到每行最后一个有效 Token，其他位置奖为 0。old_log_probs 是人造占位值，不是模型输出。

non_tensor_fields 包含 uid、data_source、嵌套 reward_model 对象数组，以及 trajectory_id 列表。局部 uid 刻意在两个来源间重复，用来验证复合键隔离；ground_truth 内容只是占位字符串，不用于推理或真实奖励计算。

| 复合键 | 奖励 | 总和 | 均值 | 总体方差 | 样本方差 |
| --- | --- | --- | --- | --- | --- |
| `(nq,0)` | 0,0,0,0 | 0 | 0 | 0 | 0 |
| `(nq,1)` | 1,1,1,1 | 4 | 1 | 0 | 0 |
| `(hotpotqa,0)` | 0,1,0,1 | 2 | 0.5 | 0.25 | 1/3 |
| `(hotpotqa,1)` | 0,0,0,1 | 1 | 0.25 | 0.1875 | 0.25 |

期望值由固定奖励数组手工给定，另用 NumPy 对带负数的奖励核对两种方差，避免只验证实现自己的中间结果。

## 接口契约

### `group_by_uid(uids, data_sources, expected_group_size=None)`

输出不可变的 TrajectoryGroups，包含 keys、rows、num_trajectories。GroupKey 是 `(data_source, uid)` 的结构化键，不通过字符串拼接，避免分隔符歧义。UID 支持非空字符串与整数；NumPy 整数规范化为 Python int；整数 1 与字符串 `'1'` 保持不同。空白 UID、None、bool、浮点 UID 与缺失来源拒绝，避免 Python bool/int 等值和 NaN 不等性造成不稳定分组。

必须显式传入来源，即使只有一个数据源也不默认省略命名空间。来源名称需非空字符串；不自动 trim/大小写归一化，调用方负责统一名称。

组按当前输入中第一次出现的键排序，组内行号按出现顺序排序；不要求相同 UID 连续。支持不等长组、单成员和空 batch；传 expected_group_size=4 时检查每组为 4，空 batch 合法但没有可更新数据。

**组序号不是稳定问题 ID。** 打乱后按新 batch 重新分组，通过 GroupKey 比较组身份，不能复用旧 batch 的组序号。TrajectoryGroups 构造器验证 keys 唯一、无空组，所有 rows 恰好分割 `[0,N)`，不允许漏行或重复行。

复合键解决跨来源碰撞；同一 data_source 内多个文件、划分或问题复用相同 UID 的问题仍不能自动识别。真实接入前需确保来源命名空间和 UID 在目标 batch 内唯一对应一个问题，必要时在上游编码文件/划分/问题身份。本阶段不修改数据预处理或 trainer 的 UID。

### `compute_group_reward_stats(groups, rewards, correction=0)`

rewards 接受 `[N]` 的标量奖或 `[N,L]` 的 Token 奖（沿 L 求和）；要求有限实数 Tensor，拒绝 bool、复数、NaN/Inf、错误形状与统计溢出。不会自动推断 padding/loss mask，调用方需先准备所需统计口径。

返回 GroupRewardStats：count、total、mean、variance、std、minimum、maximum，每项 `[组数]`。count 为 long，其余为 float64，设备随 rewards；本次仅 CPU 验证。计算处于 no_grad，不修改奖励或建立统计梯度。

默认 correction=0 是总体方差；correction=1 是样本方差，可在多成员组对照原 GRPO 的 torch.std 口径。单成员两种模式都明确约定 variance/std=0，避免 NaN；这不是对原 GRPO 单成员 Advantage 特例的复现。空输入返回空统计，`[N,0]` 的 Token 奖求和为零。没有奖励阈值、组排序或自动删组。

### `group_indices_to_trajectory_indices(groups, group_indices)`

输出 CPU long `[所选轨迹数]`。遵循“请求的组顺序 → 每组在当前 batch 的行顺序”，例如交错组 rows=`((0,2),(1,3))` 选择 `[1,0]` 得 `[1,3,0,2]`，不会暗中重排回原序。空选择返回形状 `(0,)` 的 long Tensor。重复、负数、越界、浮点/布尔索引与多维索引拒绝；空 Python 列表合法，浮点 dtype 的空 NumPy/torch 索引仍拒绝。

该函数仅展开用户给定组，不决定哪些组应被保留。实际筛选策略属于 L04。

### `select_trajectories(tensor_fields, non_tensor_fields, trajectory_indices)`

返回两个新字典，所有字段沿第一维使用相同索引。Tensor 保留 dtype、device、尾部维度和原 autograd 链路，但具有独立存储；非 Tensor 支持 ndarray/list/tuple，保留容器类型、数组 dtype 与尾部维度，选中对象递归深复制，修改嵌套 ground_truth 不影响输入。

所有字段必须具有相同 N 且存在行维度；至少提供一个字段，另一字典可为空。支持 N=0、全空选择、全选和指定顺序；拒绝重复行索引，不隐式做有放回采样。错误发生时不修改输入。

此为通用行选择，可手工选择部分组成员；要保持整组，调用方应先使用 group_indices_to_trajectory_indices，再同步选择。工具没有将“完整组”约束偷偷附加到所有行选择操作，也没有自行填充数据。

## 与 DataProto 的边界

当前接口只处理两个字段映射，不直接返回 DataProto，不导入 verl.protocol。未来接入可显式传入 batch 和 non_tensor_batch 的字段，另行构造协议对象；**本阶段不实现或声称通过 DataProto/Ray 分发兼容验收**。

meta_info 不在接口内，不默默保留已有逐轨迹列表。真实接入前须将 turns_stats 等行级信息迁移到同步字段或显式重排，并重建 global_token_num 等派生元数据。分布式整除、mini/micro batch 尾部、全空更新和再次负载均衡仍待 L04/集成阶段决定，不能把本工具的空选择支持解释为训练可接受空 batch。

## 测试与验收范围

27 项测试覆盖：

- B/G/L、CPU 设备、有效 Token 末端奖励和零 padding 奖励；即使默认设备上下文为 meta，模拟数据和组展开索引仍显式位于 CPU。
- 跨源局部 UID 碰撞、整数/字符串区分、含分隔符的键、来源必填和输入合法性。
- 20 个确定性随机排列下的成员集合、均值和方差；预期成员根据原 row_id 独立确定。
- 首次出现组序、组内行序、不等长组、单成员、空组集合、严格 G 检查与分割结构异常。
- 显式组序展开、空选、全选，重复/负数/越界/浮点/布尔/多维索引拒绝。
- 手工奖励统计、NumPy 方差对照、零 Token 宽度、NaN/Inf/溢出、无统计梯度与输入保留。
- 全字段同步选择、dtype/形状保留、嵌套标签复制、独立存储、选择操作的 autograd 链路。
- 未导入 verl/ray/vllm/transformers/search_r1。

验收标准：计划三项源码产出齐全；上述 CPU 测试全通过；文档格式/链接、Git 范围、旧代码及个人文件保留检查通过。实际命令、退出状态及提交范围见 [EXPERIMENTS.md](../EXPERIMENTS.md)。没有运行训练或实现 L04，下一阶段需先核对 SNR 论文公式。

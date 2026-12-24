# 本地代码学习实验

`experiments/` 存放学习用的小程序：可以打印变量、修改输入、设置断点。
以后需要长期维护的自动化回归测试可以放到 `tests/`，按功能分成
`test_*.py`。当前第一步用普通 Python 程序和 `assert` 即可，不需要安装 pytest。
实验代码单独存放，原项目代码暂时不用改。

## 第一步的目标（约 45–60 分钟）

理解 3 条样本中只有 2 条继续生成时，程序如何选出它们，并将输出放回
原来的位置。同时看懂 Tensor 的行、列、形状、布尔索引和 padding。

不要求先读懂训练器。本实验只在 CPU 上创建几个小张量，不下载模型、数据或索引，
不调用 HTTP 接口。token ID 和模型输出都是手工指定的。

## 1. 在终端运行（5 分钟）

打开项目目录，在终端执行：

```bash
cd /home/liu/learn/Search-R1
conda activate searchr1
python -m experiments.step01_tensor_flow
```

如果终端尚未启用 conda，可以直接使用已安装环境的解释器：

```bash
cd /home/liu/learn/Search-R1
/home/liu/anaconda3/envs/searchr1/bin/python -m experiments.step01_tensor_flow
```

`-m experiments.step01_tensor_flow` 表示从项目根目录按模块运行这个文件，
让它可以导入项目的 `search_r1` 包。不要把命令中的点改成斜线。

成功时会打印 3 个实验的输入、输出、形状及 PASS，最后显示“全部通过”。
`assert` 表示“检查这个条件是否成立”；失败时会抛出 `AssertionError`。

## 2. 对照输出逐行读（15 分钟）

打开 `experiments/step01_tensor_flow.py` 和
`search_r1/llm_agent/tensor_helper.py`，每次只看一个实验。

| 实验 | 要看的实际实现 | 要解释的问题 |
| --- | --- | --- |
| 1 | `create_attention_mask`、`create_position_ids` | `!=`、`where`、`cumsum(dim=1)` 分别算出了什么？ |
| 2 | 布尔索引、`_example_level_pad` | 为什么 3 行变成 2 行？为什么恢复后中间一行全是 0？ |
| 3 | `concatenate_with_padding`、`convert_pad_structure` | `cat(dim=1)` 沿哪个方向拼接？`argsort` 和 `gather` 如何移动 padding？ |

这里有两种 mask：`attention_mask` 的形状是 `[样本数, 序列长度]`，用来区分
有效 token 和 padding；`active_mask` 的形状是 `[样本数]`，用来选择还要生成的样本。
它们不是一回事。

本实验里的 position ID 可以为 0；不能靠“position ID 是否为 0”判断 padding，
因为每行第一个有效 token 的 position ID 也是 0。

每句都用这四句话记笔记：输入类型、输入值、使用的操作、输出值与形状。
读不懂的操作可以在终端或调试控制台单独算一遍。

## 3. 设置断点观察真实执行（10 分钟）

在 VS Code 中选择 `/home/liu/anaconda3/envs/searchr1/bin/python` 作为解释器。
在实验 2 的 `active_inputs = input_ids[active_mask]` 那一行左侧点断点。
保持该实验文件为当前文件，通过 Python 调试器调试当前文件，工作目录使用项目根目录。
如果调试器报找不到 `search_r1`，先使用上面的终端模块命令完成本课，之后再处理调试配置。

停住时，这一行还没有执行。先查看 `input_ids` 和 `active_mask`，再按 F10 单步执行，
查看新生成的 `active_inputs`。

接着在 `helper._example_level_pad(...)` 调用处停住，用 F11 进入项目函数，
观察 `padded_responses`、`padded_responses[active_mask] = responses` 和
字符串循环中的 `i`、`s`。`i` 是原 batch 的位置，`s` 是活跃输出的位置。

## 4. 每次只改一个输入（15–20 分钟）

先预测，再运行。原脚本中的断言对应原输入；修改输入后，应独立手算新的期望结果，
再修改相应断言。不要直接把实际输出复制成期望值。

1. 把实验 1 的 `11` 改成 `0`。先只跑到实验 1，预测 attention mask 和 position IDs。
   可以在实验 1 结束后临时加 `return`。核对后恢复输入和 `return`。
2. 把 `active_mask` 改成 `[False, True, True]`。模拟输出仍为两行，
   将 `responses_str` 改为第 2、3 条的描述。手算被选中的两行、恢复后的三行，
   以及最终拼接结果，更新对应断言。
3. 把 `active_mask` 改成 `[True, False, False]`，暂时保留两行 responses。
   预测 `_example_level_pad` 会在哪里触发断言，再运行核对。
   然后把 responses 改成一行，字符串列表改成一个元素，更新后续期望值再运行。

第 3 项预期会失败：活跃样本数必须等于传入的输出行数。
通过这次失败理解函数的输入约束，而不是删除断言绕过它。

## 完成标准与下一步

能不看输出，画出 `[3, 4] → [2, 4]` 的筛选，以及 `[2, 2] → [3, 2]`
的恢复过程；能解释 `padded_responses[active_mask] = responses` 具体改了哪些行，
就完成第一步。

下一次再单独学习 `postprocess_predictions()` 的字符串解析：准备合法 search、
合法 answer、缺失闭合标签三个输入。之后才把字符串解析、模拟检索、张量更新连接起来。
完整模型推理和训练不属于这一步的完成条件。

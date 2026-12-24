"""第一课：用 CPU 和假 token，观察 Search-R1 的批数据操作。

从项目根目录运行：python -m experiments.step01_tensor_flow
整数只是人为指定的 token ID，没有加载 tokenizer 或模型。
"""

import torch

from search_r1.llm_agent.tensor_helper import TensorConfig, TensorHelper


def show(name, value):
    print(f"\n{name}")
    if isinstance(value, torch.Tensor):
        print(f"shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}")
    print(value)


def main():
    # 只构造张量辅助工具，不创建模型。这里约定 0 表示 padding。
    helper = TensorHelper(TensorConfig(
        pad_token_id=0,
        max_prompt_length=16,
        max_obs_length=8,
        max_start_length=8,
    ))

    print("实验 1：区分 padding 和有效 token")
    # 每行是一条样本，每列是一个 token 位置，所有数据都在 CPU。
    input_ids = torch.tensor([
        [0, 0, 11, 12],
        [0, 21, 22, 23],
        [0, 0, 0, 31],
    ])
    show("input_ids（输入）", input_ids)
    attention_mask = helper.create_attention_mask(input_ids)
    show("attention_mask（项目函数输出）", attention_mask)
    expected_mask = torch.tensor([
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [0, 0, 0, 1],
    ])
    assert torch.equal(attention_mask, expected_mask), "有效 token 应为 1，padding 应为 0"

    position_ids = helper.create_position_ids(attention_mask)
    show("position_ids（有效 token 从 0 开始编号）", position_ids)
    assert torch.equal(position_ids, torch.tensor([
        [0, 0, 0, 1],
        [0, 0, 1, 2],
        [0, 0, 0, 0],
    ])), "padding 的位置编号为 0，有效位置按顺序编号"
    print("PASS：mask 和位置编号符合预期")

    print("\n实验 2：只选择尚未结束的样本")
    # 假定第 2 条已经回答完毕；第 1、3 条还需要模型生成。
    active_mask = torch.tensor([True, False, True])
    show("active_mask（我们手动设定的状态）", active_mask)
    active_inputs = input_ids[active_mask]
    show("active_inputs = input_ids[active_mask]", active_inputs)
    assert torch.equal(active_inputs, torch.tensor([
        [0, 0, 11, 12],
        [0, 0, 0, 31],
    ])), "应该选中原 batch 的第 1、3 行"

    # 手动模拟这两条活跃样本的模型输出；这里没有执行模型推理。
    responses = torch.tensor([[101, 102], [301, 302]])
    responses_str = ["第一条的模拟输出", "第三条的模拟输出"]
    show("responses（手写的两条模拟输出）", responses)
    padded_responses, padded_strings = helper._example_level_pad(
        responses, responses_str, active_mask,
    )
    show("padded_responses（恢复原 batch 的 3 个位置）", padded_responses)
    show("padded_strings（字符串也恢复原位置）", padded_strings)
    assert torch.equal(padded_responses, torch.tensor([
        [101, 102],
        [0, 0],
        [301, 302],
    ])), "第 2 条已结束，应填 padding；第 3 条输出应放回第 3 行"
    assert padded_strings == ["第一条的模拟输出", "", "第三条的模拟输出"]
    print("PASS：活跃样本的输出恢复到了正确位置")

    print("\n实验 3：拼接旧输入和新输出，再整理左侧 padding")
    combined = helper.concatenate_with_padding([input_ids, padded_responses])
    show("combined（每行有效 token 的相对顺序保持不变）", combined)
    assert torch.equal(combined, torch.tensor([
        [0, 0, 11, 12, 101, 102],
        [0, 0, 0, 21, 22, 23],
        [0, 0, 0, 31, 301, 302],
    ])), "拼接后的 padding 应集中到左侧"
    print("PASS：拼接与 padding 整理符合预期")
    print("\n全部通过。这只验证张量操作，没有运行模型、搜索或完整 rollout。")


if __name__ == "__main__":
    main()

"""CPU tests for Query alignment, including the original generation loop."""

import re
import subprocess
import sys
import unittest

import torch

from stable_search.action_mask import align_executed_searches, map_step_rewards_to_query_tokens
from stable_search.evidence_reward import compute_evidence_rewards
from stable_search.group_utils import select_trajectories


class SearchActionMaskTests(unittest.TestCase):
    def test_offsets_exclude_tag_boundary_special_and_padding_tokens(self):
        text = "<search>abcde</search>"
        action = re.search(r"<(search)>(.*?)</search>", text)
        # The first and fifth lexical tokens straddle tag boundaries.
        ids = torch.tensor([[11, 12, 13, 0, 15, 16, 18, 0]])
        offsets = torch.tensor([[[0, 9], [9, 10], [10, 11], [11, 12],
                                 [12, 14], [14, len(text)], [0, 0], [0, 0]]])
        result = align_executed_searches(
            ids, offsets, [action], [1], torch.tensor([2]), pad_token_id=0, special_token_ids=[13],
        )
        self.assertEqual(result.step_ids.tolist(), [[-1, 2, -1, -1, -1, -1, -1, -1]])
        self.assertEqual(result.closing_columns.tolist(), [5])

        offsets[0, 5] = 0  # The offsets no longer cover the whole closing tag.
        result = align_executed_searches(
            ids, offsets, [action], [1], torch.tensor([2]), pad_token_id=0, special_token_ids=[13],
        )
        self.assertTrue((result.step_ids == -1).all().item())
        self.assertEqual(result.closing_columns.tolist(), [-1])

    def test_unexecuted_and_nested_role_contents_are_excluded(self):
        for text, executed in (
            ("<search>candidate</search>", 0),
            ("<think><search>in thought</search></think>", 1),
            ("<answer><search>in answer</search></answer>", 1),
            ("<information><search>in observation</search></information>", 1),
            ("<search><think>nested</think></search>", 1),
            ("<search> \t </search>", 1),
            ("<search>cut", 0),
        ):
            with self.subTest(text=text):
                action = re.search(r"<(search)>(.*?)</search>", text)
                offsets = torch.tensor([[[i, i + 1] for i in range(len(text))]])
                result = align_executed_searches(
                    torch.ones((1, len(text)), dtype=torch.long),
                    offsets, [action], [executed], torch.tensor([0]),
                    pad_token_id=0, special_token_ids=[],
                )
                self.assertTrue((result.step_ids == -1).all().item())

    def test_reward_lookup_checks_bounds_and_search_validity(self):
        evidence = compute_evidence_rewards([{"a"}], [[set()]], max_search_rounds=3)
        self.assertEqual(map_step_rewards_to_query_tokens(torch.tensor([[0, -1]]), evidence).tolist(), [[0, 0]])
        for invalid in (-2, 1, 3):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                map_step_rewards_to_query_tokens(torch.tensor([[invalid]]), evidence)
        with self.assertRaises(ValueError):
            map_step_rewards_to_query_tokens(torch.zeros(2, 3, dtype=torch.long), evidence)
        no_search = compute_evidence_rewards([None], [[]], max_search_rounds=0)
        mapped = map_step_rewards_to_query_tokens(torch.tensor([[-1, -1]]), no_search)
        self.assertEqual(mapped.tolist(), [[0, 0]])
        empty = compute_evidence_rewards([], [], max_search_rounds=0)
        self.assertEqual(map_step_rewards_to_query_tokens(torch.empty((0, 0), dtype=torch.long), empty).shape, (0, 0))

    def test_search_r1_generation_loop_with_tracking_and_default(self):
        self.run_generation_check("check_generation_alignment")

    def test_search_r1_right_side_clipping_drops_entire_partial_query(self):
        self.run_generation_check("check_clipped_action")

    def run_generation_check(self, check):
        # Keep veRL imports inside a separate process for the standalone L03/L04 tests.
        command = (
            f"from tests.stable_search.test_search_action_mask import {check}\n"
            f"{check}()"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", command], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def make_fast_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocabulary = {token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    for token in ("[PAD]", "[EOS]", "[UNK]"):
        vocabulary[token] = len(vocabulary)
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
        clean_up_tokenization_spaces=False,
    )


def run_generation(tokenizer, rounds, doc_ids, *, width=512, num_gpus=1, track=True, track_metadata=False):
    from search_r1.llm_agent.generation import GenerationConfig, LLMGenerationManager
    from verl import DataProto

    class ScriptedWorker:
        def __init__(self):
            self.rounds = iter(rounds)

        def generate_sequences(self, batch):
            texts = list(next(self.rounds))
            # Model the worker receiving duplicated rows from _generate_with_gpu_padding.
            extra = (-len(texts)) % num_gpus
            texts += texts[:1] * extra
            assert batch.batch["input_ids"].shape[0] == len(texts)
            ids = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").input_ids
            return DataProto.from_dict({"responses": ids})

    config = GenerationConfig(
        max_turns=len(rounds) - 1, max_start_length=16, max_prompt_length=width,
        max_response_length=128, max_obs_length=100, num_gpus=num_gpus,
    )
    manager = LLMGenerationManager(tokenizer, ScriptedWorker(), config)
    dispatched = []

    def search(queries):
        dispatched.append(list(queries))
        return {"result": [
            [{"document": {"contents": f"{doc}\n<search>inside observation</search>"}} for doc in doc_ids[query]]
            for query in queries
        ]}

    manager._batch_search = search
    prompts = tokenizer(
        [f"prompt {row}" for row in range(len(rounds[0]))], padding=True, return_tensors="pt",
    ).input_ids
    attention = (prompts != tokenizer.pad_token_id).long()
    batch = DataProto.from_dict(
        {"input_ids": prompts, "attention_mask": attention, "position_ids": attention.cumsum(1) - 1}
    )
    output = manager.run_llm_loop(batch, prompts, track_search_actions=track, track_search_metadata=track_metadata)
    return output, dispatched


def check_generation_alignment():
    tokenizer = make_fast_tokenizer()
    rounds = [
        ["<think>plan alpha</think><search>  alpha  </search><search>ignored</search>",
         "<answer>direct</answer><search>later</search>", "<search>   </search>", "<search>cut"],
        ["<search>β fox</search>[EOS]", "<search>delta</search>",
         "<information><search>spoof</search></information>"],
        ["<answer>done</answer>", "<answer>done</answer>", "</think><search>real</search>"],
        ["<search>never</search>"],
    ]
    docs = {"alpha": ["a"], "β fox": ["b", "c"], "": [], "delta": ["x"], "spoof": [], "real": ["z"]}
    output, dispatched = run_generation(tokenizer, rounds, docs, num_gpus=3)
    baseline, baseline_dispatched = run_generation(tokenizer, rounds, docs, num_gpus=3, track=False)
    expected = [["alpha", ""], ["β fox", "delta", "spoof"], ["real"]]
    assert dispatched == baseline_dispatched == expected, dispatched
    old_fields = set(baseline.batch.keys())
    assert set(output.batch.keys()) - old_fields == {"query_token_mask", "search_step_ids"}
    for name in old_fields:
        torch.testing.assert_close(output.batch[name], baseline.batch[name])
    assert output.meta_info == baseline.meta_info

    response = output.batch["responses"]
    steps = output.batch["search_step_ids"]
    mask = output.batch["query_token_mask"]
    assert response.shape == steps.shape == mask.shape and mask.dtype == torch.bool and steps.dtype == torch.long
    assert torch.equal(mask, steps >= 0)
    assert (steps[response == tokenizer.pad_token_id] == -1).all().item()
    prefix = output.batch["prompts"].shape[1]
    assert output.batch["info_mask"][:, prefix:][mask].all().item()
    assert output.batch["attention_mask"][:, prefix:][mask].all().item()
    for row, expected_steps in enumerate(({0: "alpha", 1: "β fox"}, {}, {1: "delta"}, {1: "real"})):
        assert set(steps[row, mask[row]].tolist()) == set(expected_steps)
        for step, query in expected_steps.items():
            assert tokenizer.decode(response[row, steps[row] == step]) == query
    assert not (response == tokenizer.eos_token_id).any().item()

    gold = [{"a", "b", "c"}, None, {"x"}, {"z"}]
    retrieved = [[docs["alpha"], docs["β fox"]], [], [docs[""], docs["delta"]], [docs["spoof"], docs["real"]]]
    evidence = compute_evidence_rewards(gold, retrieved, max_search_rounds=3)
    weights = map_step_rewards_to_query_tokens(steps, evidence)
    for row, step, expected_weight in ((0, 0, 1 / 3), (0, 1, 2 / 3), (2, 1, 1), (3, 1, 1)):
        torch.testing.assert_close(
            weights[row, steps[row] == step], torch.full_like(weights[row, steps[row] == step], expected_weight)
        )
    assert weights[~mask].count_nonzero().item() == 0

    order = torch.tensor([3, 0, 2, 1])
    tensors, metadata = select_trajectories(
        {"ids": steps, "response": response, "mask": mask},
        {"gold": gold, "retrieved": retrieved, "uid": [0, 0, 1, 1], "row": list(range(4))}, order,
    )
    assert metadata["row"] == order.tolist()
    assert metadata["uid"] == [1, 0, 1, 0]
    torch.testing.assert_close(tensors["mask"], mask[order])
    torch.testing.assert_close(tensors["response"], response[order])
    aligned_evidence = compute_evidence_rewards(metadata["gold"], metadata["retrieved"], max_search_rounds=3)
    torch.testing.assert_close(map_step_rewards_to_query_tokens(tensors["ids"], aligned_evidence), weights[order])


def check_clipped_action():
    tokenizer = make_fast_tokenizer()
    first, second = "<search>a</search>", "<search>bc</search>"
    observation = "\n\n<information></information>\n\n"
    width = len(tokenizer.encode(first + observation + second, add_special_tokens=False)) - 1
    output, dispatched = run_generation(
        tokenizer, [[first], [second], ["<answer>done</answer>"]], {"a": [], "bc": []}, width=width,
        track_metadata=True,
    )
    assert dispatched == [["a"], ["bc"]]
    response = output.batch["responses"][0]
    steps = output.batch["search_step_ids"][0]
    assert tokenizer.decode(response).endswith("<search>bc</search")
    assert set(steps[steps >= 0].tolist()) == {0}
    assert tokenizer.decode(response[steps == 0]) == "a"
    searches = output.non_tensor_batch["search_metadata"][0]
    assert [search["query"] for search in searches] == ["a", "bc"]
    assert [search["documents"] for search in searches] == [[], []]


if __name__ == "__main__":
    unittest.main()

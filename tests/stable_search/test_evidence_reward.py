"""L05.1 CPU tests using the L03 trajectory and UID layout."""

import unittest
from dataclasses import fields

import numpy as np
import torch

from stable_search.evidence_reward import EvidenceRewards, compute_evidence_rewards
from stable_search.group_utils import group_by_uid, select_trajectories
from tests.stable_search.mock_rollouts import B, G, make_mock_rollouts

T = 3


class EvidenceRewardTests(unittest.TestCase):
    def setUp(self):
        self.tensors, self.non_tensors = make_mock_rollouts()
        gold_by_question = ({"a", "b"}, {"x", "y", "z"}, None, set())
        gold_docs = np.empty(B * G, dtype=object)
        for row in range(B * G):
            gold_docs[row] = gold_by_question[row // G]
        self.non_tensors["gold_docs"] = gold_docs
        self.non_tensors["retrieved_docs"] = [
            [{"a", "b", "noise"}],
            [{"a"}, {"a", "b"}],
            [{"a"}, {"a"}, {"a", "noise"}],
            [{"noise"}, {"unrelated"}],
            [],
            [set()],
            [set(), {"x", "y"}],
            [{"x"}, {"y"}, {"z"}],
            [{"a", "b"}],
            [],
            [set()],
            [{"x"}, {"y"}, {"z"}],
            [{"a"}],
            [],
            [set(), {"z"}],
            [{"x"}, {"y"}, {"z"}],
        ]
        self.result = self.score(self.non_tensors)

    def score(self, non_tensors):
        return compute_evidence_rewards(
            non_tensors["gold_docs"], non_tensors["retrieved_docs"], max_search_rounds=T
        )

    def assert_row(self, row, recall, rewards, final, search_valid):
        self.assertEqual(self.result.cumulative_recall[row].tolist(), recall)
        torch.testing.assert_close(
            self.result.step_rewards[row], torch.tensor(rewards, dtype=torch.float64)
        )
        self.assertEqual(self.result.final_rewards[row].item(), final)
        self.assertEqual(self.result.search_valid[row].tolist(), search_valid)

    def test_full_hit_progressive_hit_repeat_and_unrelated(self):
        self.assert_row(0, [1, 1, 1], [1, 0, 0], 1, [True, False, False])
        self.assert_row(1, [0.5, 1, 1], [0.5, 0.5, 0], 1, [True, True, False])
        self.assert_row(2, [0.5, 0.5, 0.5], [0.5, 0, 0], 0.5, [True, True, True])
        self.assert_row(3, [0, 0, 0], [0, 0, 0], 0, [True, True, False])

    def test_no_search_empty_results_varying_round_counts_and_maximum(self):
        self.assert_row(4, [0, 0, 0], [0, 0, 0], 0, [False, False, False])
        self.assert_row(5, [0, 0, 0], [0, 0, 0], 0, [True, False, False])
        self.assert_row(6, [0, 2 / 3, 2 / 3], [0, 2 / 3, 0], 2 / 3, [True, True, False])
        self.assert_row(7, [1 / 3, 2 / 3, 1], [1 / 3] * 3, 1, [True, True, True])

    def test_missing_and_empty_annotations_are_invalid(self):
        self.assertEqual(self.result.evidence_valid.tolist(), [True] * (2 * G) + [False] * (2 * G))
        self.assertEqual(self.result.cumulative_recall[2 * G:].count_nonzero().item(), 0)
        self.assertEqual(self.result.step_rewards[2 * G:].count_nonzero().item(), 0)
        self.assertEqual(self.result.final_rewards[2 * G:].count_nonzero().item(), 0)
        self.assert_row(8, [0, 0, 0], [0, 0, 0], 0, [True, False, False])
        self.assert_row(9, [0, 0, 0], [0, 0, 0], 0, [False, False, False])
        self.assert_row(14, [0, 0, 0], [0, 0, 0], 0, [True, True, False])

    def test_shapes_cpu_bounds_monotonicity_and_telescope(self):
        n = B * G
        for name, shape, dtype in (
            ("cumulative_recall", (n, T), torch.float64),
            ("step_rewards", (n, T), torch.float64),
            ("final_rewards", (n,), torch.float64),
            ("evidence_valid", (n,), torch.bool),
            ("search_valid", (n, T), torch.bool),
        ):
            value = getattr(self.result, name)
            self.assertEqual(value.shape, shape)
            self.assertEqual(value.dtype, dtype)
            self.assertEqual(value.device.type, "cpu")
        for scores in (self.result.cumulative_recall, self.result.step_rewards, self.result.final_rewards):
            self.assertTrue(((0 <= scores) & (scores <= 1)).all().item())
        self.assertTrue((self.result.cumulative_recall.diff(dim=1) >= 0).all().item())
        self.assertTrue((self.result.step_rewards[~self.result.search_valid] == 0).all().item())
        torch.testing.assert_close(self.result.step_rewards.sum(dim=1), self.result.final_rewards)

    def test_shuffle_preserves_uid_trajectory_and_reward_alignment(self):
        order = torch.tensor([15, 3, 8, 6, 10, 13, 0, 5, 14, 9, 7, 2, 11, 4, 1, 12])
        tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, order)
        shuffled = self.score(non_tensors)
        groups = group_by_uid(non_tensors["uid"], non_tensors["data_source"], expected_group_size=G)
        original = group_by_uid(self.non_tensors["uid"], self.non_tensors["data_source"])
        self.assertEqual(
            {key: set(tensors["row_id"][list(rows)].tolist()) for key, rows in zip(groups.keys, groups.rows)},
            {key: set(rows) for key, rows in zip(original.keys, original.rows)},
        )
        for row, original_row in enumerate(order.tolist()):
            self.assertEqual(non_tensors["trajectory_id"][row], f"traj-{original_row}")
            self.assertEqual(non_tensors["reward_model"][row]["row_id"], original_row)
        for field in fields(EvidenceRewards):
            with self.subTest(field=field.name):
                torch.testing.assert_close(
                    getattr(shuffled, field.name), getattr(self.result, field.name)[order]
                )

    def test_matching_uses_exact_ids_and_deduplicated_gold(self):
        result = compute_evidence_rewards(
            [["a", "a", 1, "1"]], [[{"A", " a"}, {np.int64(1)}, {"a", "1"}]], max_search_rounds=T
        )
        self.assertEqual(result.cumulative_recall.tolist(), [[0, 1 / 3, 1]])
        self.assertEqual(result.final_rewards.tolist(), [1])

    def test_zero_width_and_empty_batch(self):
        no_search = compute_evidence_rewards([{"a"}, None], [[], []], max_search_rounds=0)
        self.assertEqual(no_search.final_rewards.tolist(), [0, 0])
        self.assertEqual(no_search.evidence_valid.tolist(), [True, False])
        for n, width, result in (
            (0, T, compute_evidence_rewards([], [], max_search_rounds=T)),
            (0, 0, compute_evidence_rewards([], [], max_search_rounds=0)),
            (2, 0, no_search),
        ):
            for name in ("cumulative_recall", "step_rewards", "search_valid"):
                self.assertEqual(getattr(result, name).shape, (n, width))
            self.assertEqual(result.final_rewards.shape, (n,))
            self.assertEqual(result.evidence_valid.shape, (n,))

    def test_malformed_or_misaligned_input_is_rejected(self):
        for gold, retrieved, width, error in (
            ([{"a"}], [], T, ValueError),
            ([{"a"}], [[set()] * (T + 1)], T, ValueError),
            ([{"a"}], [[set()]], 0, ValueError),
            ([], [], -1, ValueError),
            ([], [], True, TypeError),
            ([], [], 3.0, TypeError),
            ([{"a"}], [None], T, TypeError),
            ([{"a"}], [[None]], T, TypeError),
            ([None], [[{"bad": "a"}]], T, TypeError),
            (["a"], [[{"a"}]], T, TypeError),
            ([{True}], [[{1}]], T, TypeError),
        ):
            with self.subTest(gold=gold, retrieved=retrieved, width=width), self.assertRaises(error):
                compute_evidence_rewards(gold, retrieved, max_search_rounds=width)


if __name__ == "__main__":
    unittest.main()

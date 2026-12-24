"""L05.2 CPU checks on the L03 batch layout with L05.1 evidence rewards."""

import json
import math
import unittest
from dataclasses import fields, replace

import numpy as np
import torch

from stable_search.credit_assignment import compute_evidence_advantage
from stable_search.evidence_reward import EvidenceRewards, compute_evidence_rewards
from stable_search.group_utils import GroupKey, select_trajectories
from tests.stable_search.mock_rollouts import B, G, make_mock_rollouts

T = 3


class EvidenceCreditTests(unittest.TestCase):
    def setUp(self):
        self.tensors, self.non_tensors = make_mock_rollouts()
        answers = self.tensors["token_level_rewards"].sum(dim=1)
        answers[2 * G:3 * G] = 0  # Second all-wrong group, with constant evidence.
        self.tensors["answer_rewards"] = answers
        self.non_tensors["gold_docs"] = [
            [f"{source}-a", f"{source}-b"] for source in self.non_tensors["data_source"]
        ]
        self.non_tensors["gold_docs"][1] = ["nq-b", "nq-a", "nq-b"]
        variable = [[], [{"a"}], [{"b"}], [{"a"}, {"b"}]]
        histories = variable * 2 + [[{"a"}]] * G + variable
        self.non_tensors["retrieved_docs"] = [
            [{f"{source}-{doc}" for doc in documents} for documents in rounds]
            for source, rounds in zip(self.non_tensors["data_source"], histories)
        ]

    def score(self, tensors=None, non_tensors=None, evidence=None, **kwargs):
        tensors = self.tensors if tensors is None else tensors
        non_tensors = self.non_tensors if non_tensors is None else non_tensors
        gold = non_tensors["gold_docs"]
        if evidence is None:
            evidence = compute_evidence_rewards(gold, non_tensors["retrieved_docs"], max_search_rounds=T)
        return compute_evidence_advantage(
            non_tensors["uid"], non_tensors["data_source"], tensors["answer_rewards"], evidence, gold,
            **{"expected_group_size": G, **kwargs},
        )

    def test_masks_variances_and_metrics_for_four_group_types(self):
        result = self.score()
        self.assertEqual(
            result.groups.keys,
            (GroupKey("nq", 0), GroupKey("nq", 1), GroupKey("hotpotqa", 0), GroupKey("hotpotqa", 1)),
        )
        self.assertEqual(result.recoverable_group_mask.tolist(), [True, False, False, False])
        self.assertEqual(result.recoverable_trajectory_mask.tolist(), [True] * G + [False] * (3 * G))
        torch.testing.assert_close(
            result.answer_reward_variance, torch.tensor([0, 0, 0, 1 / 4], dtype=torch.float64)
        )
        torch.testing.assert_close(
            result.evidence_reward_variance, torch.tensor([1 / 6, 1 / 6, 0, 1 / 6], dtype=torch.float64)
        )
        self.assertEqual(result.metrics, {
            "groups": 4,
            "zero_variance_groups": 3,
            "all_wrong_groups": 2,
            "eligible_all_wrong_groups": 2,
            "recoverable_groups": 1,
            "zero_variance_ratio": 3 / 4,
            "all_wrong_ratio": 1 / 2,
            "recoverable_ratio": 1 / 4,
            "conditional_recoverable_ratio": 1 / 2,
        })
        json.dumps(result.metrics, allow_nan=False)

    def test_advantage_matches_hand_calculation_and_is_detached(self):
        original = self.score().evidence_rewards
        evidence = replace(original, final_rewards=original.final_rewards.clone().requires_grad_())
        result = self.score(evidence=evidence)
        amplitude = 0.5 / (math.sqrt(1 / 6) + 1e-6)
        torch.testing.assert_close(
            result.evidence_advantage[:G],
            torch.tensor([-amplitude, 0, 0, amplitude], dtype=torch.float64),
            rtol=1e-13, atol=1e-13,
        )
        self.assertAlmostEqual(result.evidence_advantage[:G].mean().item(), 0, places=13)
        self.assertEqual(result.evidence_advantage[G:].count_nonzero().item(), 0)
        self.assertFalse(result.evidence_advantage.requires_grad)
        self.assertFalse(result.evidence_reward_variance.requires_grad)
        self.assertIs(result.evidence_rewards, evidence)
        self.assertEqual(result.evidence_rewards.step_rewards[3].tolist(), [0.5, 0.5, 0])
        self.assertEqual(result.evidence_rewards.search_valid[0].tolist(), [False] * T)
        for output, shape, dtype in (
            (result.recoverable_group_mask, (B,), torch.bool),
            (result.recoverable_trajectory_mask, (B * G,), torch.bool),
            (result.answer_reward_variance, (B,), torch.float64),
            (result.evidence_reward_variance, (B,), torch.float64),
            (result.evidence_advantage, (B * G,), torch.float64),
        ):
            self.assertEqual(output.shape, shape)
            self.assertEqual(output.dtype, dtype)
            self.assertEqual(output.device.type, "cpu")

    def test_missing_empty_and_inconsistent_annotations_exclude_whole_group(self):
        for invalid in (None, [], {"nq-a", "different"}):
            with self.subTest(invalid=invalid):
                self.non_tensors["gold_docs"][1] = invalid
                result = self.score()
                self.assertGreater(result.evidence_reward_variance[0].item(), 0)
                self.assertFalse(result.recoverable_group_mask.any().item())
                self.assertFalse(result.recoverable_trajectory_mask.any().item())
                self.assertEqual(result.evidence_advantage.count_nonzero().item(), 0)
                self.assertEqual(result.metrics["eligible_all_wrong_groups"], 1)
                self.assertEqual(result.metrics["conditional_recoverable_ratio"], 0)

    def test_evidence_validity_mask_is_required_even_for_consistent_labels(self):
        original = self.score().evidence_rewards
        valid = original.evidence_valid.clone()
        valid[0] = False
        result = self.score(evidence=replace(original, evidence_valid=valid))
        self.assertFalse(result.recoverable_group_mask[0].item())
        self.assertEqual(result.evidence_advantage[:G].count_nonzero().item(), 0)

    def test_shuffle_preserves_uid_trajectory_alignment_and_step_rewards(self):
        # Make both cross-source UID=0 groups eligible, with distinct score patterns.
        self.non_tensors["retrieved_docs"][2 * G] = [{"hotpotqa-a", "hotpotqa-b"}]
        baseline = self.score()
        self.assertEqual(baseline.recoverable_group_mask.tolist(), [True, False, True, False])
        for seed in range(5):
            order = torch.randperm(B * G, generator=torch.Generator().manual_seed(seed))
            tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, order)
            shuffled = self.score(tensors, non_tensors)
            group_order = [baseline.groups.keys.index(key) for key in shuffled.groups.keys]
            for name in ("recoverable_group_mask", "answer_reward_variance", "evidence_reward_variance"):
                torch.testing.assert_close(getattr(shuffled, name), getattr(baseline, name)[group_order])
            for name in ("recoverable_trajectory_mask", "evidence_advantage"):
                torch.testing.assert_close(getattr(shuffled, name), getattr(baseline, name)[order])
            for field in fields(EvidenceRewards):
                torch.testing.assert_close(
                    getattr(shuffled.evidence_rewards, field.name),
                    getattr(baseline.evidence_rewards, field.name)[order],
                )
            self.assertEqual(shuffled.metrics, baseline.metrics)
            for i, row in enumerate(tensors["row_id"].tolist()):
                self.assertEqual(non_tensors["trajectory_id"][i], f"traj-{row}")

    def test_incomplete_and_oversized_groups_keep_diagnostics_and_get_zero_credit(self):
        self.non_tensors["retrieved_docs"][2 * G] = [{"hotpotqa-a", "hotpotqa-b"}]
        tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, list(range(1, B * G)))
        partial = self.score(tensors, non_tensors)
        self.assertEqual(partial.recoverable_group_mask.tolist(), [False, False, True, False])
        self.assertGreater(partial.evidence_reward_variance[0].item(), 0)
        self.assertEqual(partial.evidence_advantage[:G - 1].count_nonzero().item(), 0)
        self.assertEqual(partial.metrics["all_wrong_groups"], 2)
        self.assertEqual(partial.metrics["eligible_all_wrong_groups"], 1)
        self.assertEqual(partial.metrics["conditional_recoverable_ratio"], 1)
        oversized = self.score(expected_group_size=G - 1)
        self.assertFalse(oversized.recoverable_group_mask.any().item())
        self.assertIsNone(oversized.metrics["conditional_recoverable_ratio"])

    def test_singleton_and_empty_batch(self):
        for rows in ([0], []):
            with self.subTest(rows=rows):
                tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, rows)
                result = self.score(tensors, non_tensors, expected_group_size=1)
                self.assertEqual(result.recoverable_group_mask.tolist(), [False] * len(rows))
                self.assertEqual(result.recoverable_trajectory_mask.tolist(), [False] * len(rows))
                self.assertEqual(result.evidence_advantage.tolist(), [0] * len(rows))
                self.assertEqual(result.answer_reward_variance.tolist(), [0] * len(rows))
                self.assertEqual(result.evidence_reward_variance.tolist(), [0] * len(rows))
                self.assertEqual(result.evidence_rewards.step_rewards.shape, (len(rows), T))
                self.assertIsNone(result.metrics["conditional_recoverable_ratio"])
                self.assertEqual(result.metrics["zero_variance_ratio"], 1.0 if rows else None)
                self.assertEqual(result.metrics["all_wrong_ratio"], 1.0 if rows else None)
                self.assertEqual(result.metrics["recoverable_ratio"], 0.0 if rows else None)

    def test_strict_variance_threshold_and_independent_epsilon(self):
        # The exact variance of [0, 0, 0, 1] is 1/4.
        self.non_tensors["retrieved_docs"][1] = []
        self.non_tensors["retrieved_docs"][2] = []
        at_threshold = self.score(variance_threshold=0.25, eps=1e-12)
        self.assertFalse(at_threshold.recoverable_group_mask[0].item())
        below = self.score(variance_threshold=math.nextafter(0.25, 0), eps=0.5)
        self.assertTrue(below.recoverable_group_mask[0].item())
        self.assertEqual(below.evidence_advantage[:G].tolist(), [-0.25, -0.25, -0.25, 0.75])
        self.assertEqual(at_threshold.evidence_reward_variance.tolist(), below.evidence_reward_variance.tolist())

    def test_nonfinite_and_out_of_range_rewards(self):
        evidence = self.score().evidence_rewards
        for invalid in (math.nan, math.inf, -math.inf, -0.01, 1.01):
            answers = self.tensors["answer_rewards"].clone()
            answers[0] = invalid
            with self.subTest(invalid=invalid, field="answer_rewards"), self.assertRaises(ValueError):
                self.score(tensors=dict(self.tensors, answer_rewards=answers))
            for name in ("final_rewards", "step_rewards", "cumulative_recall"):
                scores = getattr(evidence, name).clone()
                scores.flatten()[0] = invalid
                with self.subTest(invalid=invalid, field=name), self.assertRaises(ValueError):
                    self.score(evidence=replace(evidence, **{name: scores}))
        answers[0] = 0.5
        with self.assertRaises(ValueError):
            self.score(tensors=dict(self.tensors, answer_rewards=answers))

    def test_invalid_configuration_types_shapes_and_alignment(self):
        options = (
            ("expected_group_size", 0, ValueError), ("expected_group_size", True, TypeError),
            ("variance_threshold", -1, ValueError), ("variance_threshold", math.nan, ValueError),
            ("eps", 0, ValueError), ("eps", math.inf, ValueError), ("eps", "1e-6", TypeError),
        )
        for key, val, err in options:
            with self.subTest(key=key, val=val), self.assertRaises(err):
                self.score(**{key: val})
        for answer, error in (
            (torch.zeros(B * G, 1), ValueError), (torch.zeros(B * G - 1), ValueError),
            (torch.zeros(B * G, dtype=torch.bool), TypeError),
            (torch.zeros(B * G, dtype=torch.complex128), TypeError),
            (torch.empty(B * G, device="meta"), ValueError), ([0] * (B * G), TypeError),
        ):
            with self.subTest(answer=answer), self.assertRaises(error):
                self.score(tensors=dict(self.tensors, answer_rewards=answer))
        evidence = self.score().evidence_rewards
        with self.assertRaises(ValueError):
            self.score(evidence=replace(evidence, final_rewards=evidence.final_rewards[:-1]))
        with self.assertRaises(ValueError):
            self.score(evidence=replace(evidence, step_rewards=evidence.step_rewards[:, 1:]))
        with self.assertRaises(TypeError):
            self.score(evidence=replace(evidence, evidence_valid=evidence.evidence_valid.long()))
        with self.assertRaises(ValueError):
            self.score(evidence=evidence, non_tensors=dict(self.non_tensors, gold_docs=[]))
        with self.assertRaises(ValueError):
            self.score(evidence=evidence, non_tensors=dict(self.non_tensors, data_source=[]))
        self.assertEqual(self.score(expected_group_size=np.int64(G)).metrics["recoverable_groups"], 1)


if __name__ == "__main__":
    unittest.main()

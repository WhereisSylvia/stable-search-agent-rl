"""CPU integration of the existing rollout, outcome reward and PPO components."""

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from stable_search.action_mask import map_step_rewards_to_query_tokens
from stable_search.credit_assignment import compute_evidence_advantage
from stable_search.evidence_reward import compute_evidence_rewards
from stable_search.ig_analysis import information_gain
from tests.stable_search.test_search_action_mask import make_fast_tokenizer, run_generation


class TrainingChecks:
    def check_eval_merge_never_uses_training_rows(self):
        import runpy

        import datasets
        import pyarrow.parquet as parquet

        script = Path(__file__).resolve().parents[2] / "scripts/data_process/qa_search_test_merge.py"
        train = datasets.Dataset.from_list([{"question": "Training question?", "golden_answers": ["training"]}])
        heldout = datasets.Dataset.from_list([{"question": "Held-out question?", "golden_answers": ["held-out"]}])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.parquet"
            argv = [str(script), "--local_dir", directory, "--data_sources", "hotpotqa"]
            with patch.object(sys, "argv", argv), patch.object(datasets, "load_dataset", return_value={"train": train}):
                with self.assertRaisesRegex(ValueError, "no held-out"):
                    runpy.run_path(str(script), run_name="__main__")
            self.assertFalse(path.exists())
            with patch.object(sys, "argv", argv), patch.object(
                datasets, "load_dataset", return_value={"train": train, "dev": heldout},
            ):
                runpy.run_path(str(script), run_name="__main__")
            row = parquet.read_table(path).to_pylist()[0]
            self.assertEqual(row["extra_info"]["split"], "dev")
            self.assertEqual(row["reward_model"]["ground_truth"]["target"], ["held-out"])

    def check_baseline_and_component_gradient_routing_after_reorder(self):
        from verl.trainer.main_ppo import RewardManager
        from verl.trainer.ppo.core_algos import compute_policy_loss
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer, _repeat_for_rollout, compute_advantage

        tokenizer = make_fast_tokenizer()
        responses, dispatched = run_generation(tokenizer, [
            ["<search>gain</search>", "<search>miss</search>", "<search>gain</search>", "<answer>right</answer>",
             "<answer>wrong</answer>", "<answer>wrong</answer>", "<search>gain</search>", "<search>miss</search>"],
            ["<search>gain</search>", "<answer>wrong</answer>", "<answer>right</answer>",
             "<answer>right</answer>", "<answer>wrong</answer>"],
            ["<answer>wrong</answer>"],
        ], {"gain": ["<answer>right</answer>"], "miss": []})
        self.assertEqual(dispatched, [["gain", "miss", "gain", "gain", "miss"], ["gain"]])
        actual_searches = responses.meta_info["valid_search_stats"]
        self.assertEqual(actual_searches, [2, 1, 1, 0, 0, 0, 1, 1])

        batch = _repeat_for_rollout({
            "example": torch.arange(4),
            "index": np.zeros(4, dtype=object),
            "data_source": np.array(["hotpotqa", "hotpotqa", "nq", "hotpotqa"], dtype=object),
            "reward_model": np.array([{"ground_truth": {"target": ["right"]}}] * 4, dtype=object),
        }, n_agent=2, do_search=True).union(responses)
        order = torch.tensor([7, 1, 3, 4, 6, 0, 5, 2])
        batch.reorder(order)
        em = RewardManager(tokenizer, 0)(batch)
        torch.testing.assert_close(em.sum(-1), torch.tensor([0, 0, 1, 0, 1, 0, 0, 1.]))
        batch.batch["token_level_rewards"] = em
        batch = compute_advantage(batch, "grpo")
        batch, mask_metrics = RayPPOTrainer._create_loss_mask(None, batch, {})
        mask = batch.batch["loss_mask"].bool()
        self.assertFalse((em.bool() & ~mask).any())
        self.assertEqual(mask_metrics["state_tokens/nonzero_advantage"], 86)

        log_prob = torch.zeros_like(em, requires_grad=True)
        loss, _, _ = compute_policy_loss(torch.zeros_like(em), log_prob, batch.batch["advantages"], mask, .2)
        loss.backward()
        expected_outcome_gradient_mask = mask & (torch.tensor([7, 1, 3, 4, 6, 0, 5, 2])[:, None] >= 6)
        self.assertTrue(torch.equal(log_prob.grad != 0, expected_outcome_gradient_mask))
        self.assertTrue((log_prob.grad[4, mask[4]] < 0).all())

        retrieved = [[["gold"], ["gold"]], [[]], [["gold"]], [], [], [], [["gold"]], [[]]]
        gold = [{"gold"}] * 8
        evidence = compute_evidence_rewards([gold[i] for i in order], [retrieved[i] for i in order], max_search_rounds=2)
        credit = compute_evidence_advantage(batch.non_tensor_batch["uid"], batch.non_tensor_batch["data_source"],
                                            em.sum(-1), evidence, gold, expected_group_size=2)
        self.assertEqual(credit.recoverable_group_mask.sum().item(), 1)
        self.assertEqual(credit.evidence_rewards.step_rewards[5].tolist(), [1, 0])

        # Manually connect signed D02 component values in this fixture only.
        signed = torch.zeros(8, 2)
        signed[5, 0], _ = information_gain(-1, [-2, -2, -2])
        signed[5, 1], _ = information_gain(-3, [-2, -2, -2])
        signed.requires_grad_()
        steps = batch.batch["search_step_ids"]
        token_credit = map_step_rewards_to_query_tokens(steps, replace(evidence, step_rewards=signed))
        self.assertFalse(token_credit.requires_grad)
        log_prob = torch.zeros_like(em, requires_grad=True)
        loss, _, _ = compute_policy_loss(torch.zeros_like(em), log_prob, token_credit, mask, .2)
        loss.backward()
        torch.testing.assert_close(log_prob.grad, -token_credit / mask.sum())
        self.assertTrue((log_prob.grad[5, steps[5] == 0] < 0).all())
        self.assertTrue((log_prob.grad[5, steps[5] == 1] > 0).all())
        self.assertFalse(log_prob.grad[~mask].any())
        self.assertIsNone(signed.grad)

    def check_empty_masks_groups_and_extreme_rewards(self):
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss

        empty = torch.zeros(0, 2)
        self.assertEqual(compute_grpo_outcome_advantage(empty, empty.bool(), [])[0].shape, (0, 2))
        rewards = torch.tensor([[1e250, 0], [-1e250, 0]], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, False], [True, False]])
        advantages, _ = compute_grpo_outcome_advantage(rewards, mask, torch.tensor([1, 1]))
        self.assertFalse(advantages.requires_grad)
        torch.testing.assert_close(advantages[:, 0], torch.tensor([.5 ** .5, -(.5 ** .5)], dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "finite trajectory rewards"):
            compute_grpo_outcome_advantage(rewards * float("inf"), mask, [1, 1])

        log_prob = torch.full((2, 2), 1000., requires_grad=True)
        loss, frac, kl = compute_policy_loss(torch.zeros_like(log_prob), log_prob, advantages,
                                             torch.zeros_like(mask), .2)
        self.assertEqual([item.item() for item in (loss, frac, kl)], [0, 0, 0])
        loss.backward()
        self.assertFalse(log_prob.grad.any())

    def check_unimplemented_and_incompatible_modes_fail_before_ray(self):
        from verl.trainer.main_ppo import validate_training_config

        path = Path(__file__).resolve().parents[2] / "verl/trainer/config/ppo_trainer.yaml"
        cfg = OmegaConf.load(path)
        validate_training_config(cfg)
        for mode in ("filtering-only", "ig-search-only", "igpo-only", "filtering+ig-search"):
            cfg.algorithm.mode = mode
            with self.assertRaisesRegex(ValueError, "Unsupported training mode"):
                validate_training_config(cfg)
        cfg.algorithm.mode = "baseline"
        cfg.actor_rollout_ref.rollout.n = 2
        with self.assertRaisesRegex(ValueError, "rollout.n=1"):
            validate_training_config(cfg)
        cfg.actor_rollout_ref.rollout.n = 1
        cfg.algorithm.adv_estimator = "grpo"
        with self.assertRaisesRegex(ValueError, "state_masking=true"):
            validate_training_config(cfg)


class PreGPUTrainingTests(unittest.TestCase):
    def _run_isolated(self, check):
        # The offline unit tests assert that training modules have not been imported.
        command = (f"from {__name__} import TrainingChecks\n"
                   "from unittest import TestCase\n"
                   f"class Check(TrainingChecks, TestCase): pass\nCheck().{check}()")
        result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_baseline_and_component_gradient_routing_after_reorder(self):
        self._run_isolated("check_baseline_and_component_gradient_routing_after_reorder")

    def test_eval_merge_never_uses_training_rows(self):
        self._run_isolated("check_eval_merge_never_uses_training_rows")

    def test_empty_masks_groups_and_extreme_rewards(self):
        self._run_isolated("check_empty_masks_groups_and_extreme_rewards")

    def test_unimplemented_and_incompatible_modes_fail_before_ray(self):
        self._run_isolated("check_unimplemented_and_incompatible_modes_fail_before_ray")

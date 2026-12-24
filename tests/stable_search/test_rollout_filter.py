"""CPU tests with hand-computable sample-variance and top-p examples."""

import json
import math
import random
import sys
import unittest
from copy import deepcopy

import numpy as np
import torch

from stable_search.group_utils import GroupKey, group_by_uid, select_trajectories
from stable_search.rollout_filter import filter_rollouts
from tests.stable_search.mock_rollouts import make_mock_rollouts


def batch_from_rewards(group_rewards, keys=None):
    """Small independent oracle fixture: scalar rewards and persistent row IDs."""
    if keys is None:
        keys = [('s', i) for i in range(len(group_rewards))]
    values, uids, sources = [], [], []
    for (source, uid), rewards in zip(keys, group_rewards):
        values.extend(rewards)
        uids.extend([uid] * len(rewards))
        sources.extend([source] * len(rewards))
    tensors = {
        'token_level_rewards': torch.tensor(values, dtype=torch.float64, device='cpu'),
        'row_id': torch.arange(len(values), device='cpu'),
    }
    non_tensors = {
        'uid': np.array(uids, dtype=object),
        'data_source': np.array(sources, dtype=object),
        'labels': [{'row': i} for i in range(len(values))],
    }
    return tensors, non_tensors


def selected_keys(result):
    return {result.groups.keys[i] for i in result.selected_group_indices.tolist()}


class RolloutFilterTests(unittest.TestCase):
    def setUp(self):
        self.tensors, self.non_tensors = make_mock_rollouts()

    def run_filter(self, **kwargs):
        return filter_rollouts(self.tensors, self.non_tensors, **kwargs)

    def test_manual_sample_variance_and_minimal_prefix(self):
        # Sample variances [8,2,0], total 10; rho .8 needs exactly first group.
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 2], [1, 1]])
        result = filter_rollouts(tensors, non_tensors)
        torch.testing.assert_close(result.reward_stats.variance, torch.tensor([8., 2., 0.], dtype=torch.float64))
        self.assertEqual(result.selected_group_indices.tolist(), [0])
        self.assertEqual(result.trajectory_indices.tolist(), [0, 1])
        self.assertEqual(result.metrics['variance_before'], 10)
        self.assertEqual(result.metrics['variance_after'], 8)
        self.assertEqual(result.metrics['variance_retained_ratio'], .8)
        self.assertEqual(result.metrics['group_retained_ratio'], 1 / 3)
        self.assertEqual(result.metrics['trajectory_retained_ratio'], 1 / 3)
        self.assertEqual(result.metrics['trajectories_after'], 2)

    def test_variance_mass_not_standard_deviation_or_fixed_count(self):
        # Variance [8,2,.5]: .75 * 10.5 = 7.875, so only group 0.
        # Std mass would need TWO groups; floor(.75 * 3) also gives TWO.
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 2], [0, 1]])
        result = filter_rollouts(tensors, non_tensors, rho=.75)
        self.assertEqual(result.selected_group_indices.tolist(), [0])
        self.assertEqual(result.metrics['snr_reference_groups'], 1)

    def test_default_mock_snr_sample_stats_and_metrics(self):
        result = self.run_filter(expected_group_size=4)
        torch.testing.assert_close(result.reward_stats.variance, torch.tensor([0., 0., 1 / 3, .25], dtype=torch.float64))
        self.assertEqual(result.selected_group_indices.tolist(), [2, 3])
        self.assertEqual(result.trajectory_indices.tolist(), list(range(8, 16)))
        for key, value in {'groups_before': 4, 'groups_after': 2, 'trajectories_before': 16, 'trajectories_after': 8, 'group_retained_ratio': .5, 'trajectory_retained_ratio': .5, 'variance_retained_ratio': 1., 'zero_variance_groups': 2}.items():
            self.assertEqual(result.metrics[key], value)
        json.dumps(result.metrics, allow_nan=False)

    def test_none_is_identity_even_with_interleaved_rows(self):
        order = torch.tensor([8, 0, 4, 12, 9, 1, 5, 13, 10, 2, 6, 14, 11, 3, 7, 15])
        tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, order)
        result = filter_rollouts(tensors, non_tensors, strategy='none')
        self.assertEqual(result.trajectory_indices.tolist(), list(range(16)))
        for name, value in tensors.items():
            torch.testing.assert_close(result.tensor_fields[name], value)
        for name, value in non_tensors.items():
            self.assertEqual(list(result.non_tensor_fields[name]), list(value))
        self.assertEqual(result.metrics['group_retained_ratio'], 1)
        self.assertEqual(result.metrics['variance_retained_ratio'], 1)

    def test_nonzero_keeps_all_positive_variances(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 2], [1, 1], [0, 1e-12]])
        result = filter_rollouts(tensors, non_tensors, strategy='nonzero', rho=.1)
        self.assertEqual(result.selected_group_indices.tolist(), [0, 1, 3])
        self.assertEqual(result.metrics['variance_retained_ratio'], 1)

    def test_random_matches_snr_group_count_for_many_seeds(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 2], [0, 1], [0, 0], [1, 1]])
        for rho in (.1, .5, .8, .99, 1.):
            snr = filter_rollouts(tensors, non_tensors, strategy='snr', rho=rho)
            for seed in range(10):
                result = filter_rollouts(tensors, non_tensors, strategy='random', rho=rho, seed=seed)
                self.assertEqual(result.metrics['groups_after'], snr.metrics['groups_after'])
                self.assertEqual(result.metrics['trajectories_after'], snr.metrics['trajectories_after'])
                self.assertEqual(len(set(result.trajectory_indices.tolist())), result.metrics['trajectories_after'])

    def test_random_can_select_zero_variance_groups(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 0], [1, 1], [2, 2]])
        selections = [filter_rollouts(tensors, non_tensors, strategy='random', seed=i) for i in range(12)]
        self.assertTrue(any(r.metrics['variance_retained_ratio'] == 0 for r in selections))
        self.assertGreater(len({tuple(r.selected_group_indices.tolist()) for r in selections}), 1)

    def test_seed_reproducibility_and_global_rng_preservation(self):
        before_python = random.getstate()
        before_torch = torch.random.get_rng_state().clone()
        before_numpy = deepcopy(np.random.get_state())
        a = self.run_filter(strategy='random', seed=213)
        b = self.run_filter(strategy='random', seed=np.int64(213))
        torch.testing.assert_close(a.trajectory_indices, b.trajectory_indices)
        self.assertEqual(random.getstate(), before_python)
        torch.testing.assert_close(torch.random.get_rng_state(), before_torch)
        now = np.random.get_state()
        self.assertEqual(now[0], before_numpy[0])
        np.testing.assert_array_equal(now[1], before_numpy[1])
        self.assertEqual(now[2:], before_numpy[2:])

    def test_shuffle_invariance_and_complete_groups(self):
        for strategy in ('none', 'snr', 'nonzero', 'random'):
            baseline = self.run_filter(strategy=strategy, seed=19)
            for seed in range(10):
                with self.subTest(strategy=strategy, seed=seed):
                    order = torch.randperm(16, generator=torch.Generator().manual_seed(seed))
                    tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, order)
                    result = filter_rollouts(tensors, non_tensors, strategy=strategy, seed=19, expected_group_size=4)
                    self.assertEqual(selected_keys(result), selected_keys(baseline))
                    ids = result.tensor_fields['row_id'].tolist()
                    self.assertEqual(set(ids), set(baseline.tensor_fields['row_id'].tolist()))
                    self.assertEqual(result.trajectory_indices.tolist(), sorted(result.trajectory_indices.tolist()))
                    groups = group_by_uid(result.non_tensor_fields['uid'], result.non_tensor_fields['data_source'], expected_group_size=4)
                    self.assertEqual(set(groups.keys), selected_keys(baseline))
                    for j, original_row in enumerate(ids):
                        self.assertEqual(result.non_tensor_fields['reward_model'][j]['row_id'], original_row)

    def test_tie_break_is_canonical_not_first_seen(self):
        tensors, non_tensors = batch_from_rewards(
            [[0, 1]] * 4, [('z', 1), ('a', '1'), ('a', 1), ('a', -1)]
        )
        result = filter_rollouts(tensors, non_tensors, rho=.5)
        self.assertEqual(selected_keys(result), {GroupKey('a', -1), GroupKey('a', 1)})
        self.assertEqual(result.metrics['groups_after'], 2)
        order = torch.tensor([7, 2, 5, 0, 3, 6, 1, 4])
        tensors, non_tensors = select_trajectories(tensors, non_tensors, order)
        shuffled = filter_rollouts(tensors, non_tensors, rho=.5)
        self.assertEqual(selected_keys(shuffled), selected_keys(result))

    def test_scale_invariance_no_absolute_point_zero_one_cutoff(self):
        for scale in (1., 1e-100, 1e100):
            tensors, non_tensors = batch_from_rewards([[0, 4 * scale], [0, 2 * scale], [1 * scale, 1 * scale]])
            result = filter_rollouts(tensors, non_tensors)
            self.assertEqual(result.selected_group_indices.tolist(), [0])
            self.assertAlmostEqual(result.metrics['variance_retained_ratio'], .8)

    def test_roundoff_at_boundary_and_meaningful_threshold_change(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 2]])
        near = filter_rollouts(tensors, non_tensors, rho=np.nextafter(.8, 1.))
        above = filter_rollouts(tensors, non_tensors, rho=.8 + 1e-10)
        self.assertEqual(near.metrics['groups_after'], 1)
        self.assertEqual(above.metrics['groups_after'], 2)

    def test_rho_one_keeps_every_positive_but_not_zero(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 1e-50], [1, 1]])
        result = filter_rollouts(tensors, non_tensors, rho=1)
        self.assertEqual(result.selected_group_indices.tolist(), [0, 1])
        self.assertEqual(result.metrics['variance_retained_ratio'], 1)

    def test_tiny_rho_keeps_one_positive_group(self):
        result = self.run_filter(rho=float.fromhex('0x0.0000000000001p-1022'))
        self.assertEqual(result.selected_group_indices.tolist(), [2])

    def test_all_zero_variance_policy_and_undefined_mass(self):
        tensors, non_tensors = batch_from_rewards([[0, 0], [1, 1], [-2, -2]])
        for strategy in ('none', 'snr', 'nonzero', 'random'):
            for rho in (.8, 1.):
                result = filter_rollouts(tensors, non_tensors, strategy=strategy, rho=rho)
                self.assertEqual(result.metrics['groups_after'], 3 if strategy == 'none' else 0)
                self.assertIsNone(result.metrics['variance_retained_ratio'])
                self.assertFalse(result.metrics['variance_mass_defined'])
                json.dumps(result.metrics, allow_nan=False)

    def test_empty_batch_all_strategies(self):
        tensors, non_tensors = batch_from_rewards([])
        for strategy in ('none', 'snr', 'nonzero', 'random'):
            result = filter_rollouts(tensors, non_tensors, strategy=strategy, expected_group_size=4)
            self.assertEqual(result.metrics['groups_before'], 0)
            self.assertEqual(result.metrics['groups_after'], 0)
            self.assertEqual(result.metrics['group_retained_ratio'], 0)
            self.assertEqual(result.metrics['trajectory_retained_ratio'], 0)
            self.assertIsNone(result.metrics['variance_retained_ratio'])
            self.assertEqual(result.trajectory_indices.dtype, torch.long)
            self.assertEqual(result.trajectory_indices.shape, (0,))

    def test_unequal_groups_preserved_and_separate_retention_ratios(self):
        # G=2 variance 8; G=3 variance 1. Default snr keeps only G=2.
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 1, 2]])
        result = filter_rollouts(tensors, non_tensors)
        self.assertEqual(result.metrics['group_retained_ratio'], .5)
        self.assertEqual(result.metrics['trajectory_retained_ratio'], .4)
        self.assertEqual(result.tensor_fields['row_id'].tolist(), [0, 1])
        with self.assertRaises(ValueError):
            filter_rollouts(tensors, non_tensors, expected_group_size=2)

    def test_singleton_rejected_for_every_strategy(self):
        tensors, non_tensors = batch_from_rewards([[1], [0, 1]])
        for strategy in ('none', 'snr', 'nonzero', 'random'):
            with self.assertRaises(ValueError):
                filter_rollouts(tensors, non_tensors, strategy=strategy)

    def test_cross_source_uid_collision_is_isolated(self):
        tensors, non_tensors = batch_from_rewards([[0, 4], [0, 0]], [('nq', 0), ('hotpotqa', 0)])
        result = filter_rollouts(tensors, non_tensors)
        self.assertEqual(selected_keys(result), {GroupKey('nq', 0)})
        self.assertEqual(result.reward_stats.count.tolist(), [2, 2])

    def test_selected_outputs_do_not_mutate_original(self):
        before = {key: value.clone() for key, value in self.tensors.items()}
        labels = deepcopy(self.non_tensors['reward_model'])
        result = self.run_filter()
        for key in before:
            torch.testing.assert_close(self.tensors[key], before[key])
        result.tensor_fields['row_id'][0] = -1
        result.non_tensor_fields['reward_model'][0]['ground_truth']['target'].append('changed')
        torch.testing.assert_close(self.tensors['row_id'], before['row_id'])
        self.assertEqual(list(self.non_tensors['reward_model']), list(labels))

    def test_all_fields_and_shapes_preserved(self):
        result = self.run_filter()
        self.assertEqual(set(result.tensor_fields), set(self.tensors))
        self.assertEqual(set(result.non_tensor_fields), set(self.non_tensors))
        for name, value in result.tensor_fields.items():
            self.assertEqual(value.dtype, self.tensors[name].dtype)
            self.assertEqual(value.shape[1:], self.tensors[name].shape[1:])
            self.assertEqual(value.device.type, 'cpu')
        self.assertEqual(result.tensor_fields['responses'].shape, (8, 128))

    def test_invalid_rho(self):
        for rho in (True, np.bool_(False), '.8', None, complex(.8, 0)):
            with self.subTest(rho=rho), self.assertRaises(TypeError):
                self.run_filter(rho=rho)
        for rho in (0, -1, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                self.run_filter(rho=rho)

    def test_invalid_strategy_seed_and_group_size(self):
        for strategy in ('top_p', '', 'SNR', [], None):
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                self.run_filter(strategy=strategy)
        for seed in (True, np.bool_(False), 1.5, None, '3'):
            with self.assertRaises(TypeError):
                self.run_filter(seed=seed)
        for seed in (-1, 2**63):
            with self.assertRaises(ValueError):
                self.run_filter(seed=seed)
        for size in (0, -1, 1):
            with self.assertRaises(ValueError):
                self.run_filter(expected_group_size=size)
        for size in (True, 4.0):
            with self.assertRaises(TypeError):
                self.run_filter(expected_group_size=size)

    def test_nonfinite_invalid_rewards_and_field_alignment(self):
        for value in (math.nan, math.inf, -math.inf):
            tensors, non_tensors = batch_from_rewards([[0, value], [0, 1]])
            with self.assertRaises(ValueError):
                filter_rollouts(tensors, non_tensors)
        for rewards in (torch.zeros(16, dtype=torch.bool), torch.zeros(16, dtype=torch.complex128)):
            fields = dict(self.tensors, token_level_rewards=rewards)
            with self.assertRaises(TypeError):
                filter_rollouts(fields, self.non_tensors)
        fields = dict(self.tensors, token_level_rewards=torch.zeros(15))
        with self.assertRaises(ValueError):
            filter_rollouts(fields, self.non_tensors)
        with self.assertRaises(ValueError):
            filter_rollouts(self.tensors, dict(self.non_tensors, labels=[1]))

    def test_variance_mass_overflow_rejected(self):
        tensors, non_tensors = batch_from_rewards([[0, 1e154]] * 5)
        with self.assertRaises(ValueError):
            filter_rollouts(tensors, non_tensors)

    def test_reward_field_override_and_missing_keys(self):
        tensors = dict(self.tensors)
        tensors['scores'] = tensors.pop('token_level_rewards')
        result = filter_rollouts(tensors, self.non_tensors, reward_key='scores')
        self.assertEqual(result.metrics['groups_after'], 2)
        with self.assertRaises(KeyError):
            filter_rollouts(tensors, self.non_tensors)
        fields = dict(self.non_tensors)
        del fields['uid']
        with self.assertRaises(KeyError):
            filter_rollouts(self.tensors, fields)
        for reward_key in ('', None):
            with self.assertRaises(ValueError):
                self.run_filter(reward_key=reward_key)

    def test_scalar_and_token_rewards_agree(self):
        result = self.run_filter()
        fields = dict(self.tensors, token_level_rewards=self.tensors['token_level_rewards'].sum(1))
        scalar = filter_rollouts(fields, self.non_tensors)
        torch.testing.assert_close(scalar.reward_stats.variance, result.reward_stats.variance)
        torch.testing.assert_close(scalar.trajectory_indices, result.trajectory_indices)

    def test_no_training_imports(self):
        for module in ('verl', 'ray', 'vllm', 'transformers', 'search_r1'):
            self.assertNotIn(module, sys.modules)


if __name__ == '__main__':
    unittest.main()

"""Run with: python -B -m unittest discover -s tests -t . -v"""

import sys
import unittest

import numpy as np
import torch

from stable_search.group_utils import (
    GroupKey,
    TrajectoryGroups,
    compute_group_reward_stats,
    group_by_uid,
    group_indices_to_trajectory_indices,
    select_trajectories,
)
from tests.stable_search.mock_rollouts import B, G, L, make_mock_rollouts


class GroupUtilsTests(unittest.TestCase):
    def setUp(self):
        self.tensors, self.non_tensors = make_mock_rollouts()
        self.groups = group_by_uid(
            self.non_tensors['uid'], self.non_tensors['data_source'], expected_group_size=G
        )

    def test_mock_shapes_and_rewards(self):
        self.assertEqual((B, G, L), (4, 4, 128))
        for value in self.tensors.values():
            self.assertEqual(value.device.type, 'cpu')
            self.assertEqual(value.shape[0], B * G)
        self.assertEqual(self.tensors['responses'].shape, (16, 128))
        rewards = self.tensors['token_level_rewards']
        torch.testing.assert_close(rewards.sum(1), torch.tensor([0.] * 4 + [1.] * 4 + [0., 1., 0., 1., 0., 0., 0., 1.]))
        self.assertEqual((rewards * (1 - self.tensors['attention_mask'])).sum().item(), 0)
        self.assertEqual(len({GroupKey(s, u) for s, u in zip(self.non_tensors['data_source'], self.non_tensors['uid'])}), B)

    def test_namespaced_uid_collision(self):
        self.assertEqual(self.groups.keys, (
            GroupKey('nq', 0), GroupKey('nq', 1),
            GroupKey('hotpotqa', 0), GroupKey('hotpotqa', 1),
        ))
        self.assertEqual(self.groups.rows, tuple(tuple(range(i * G, (i + 1) * G)) for i in range(B)))
        self.assertEqual(self.groups.num_trajectories, 16)

    def test_cpu_factories_ignore_default_device(self):
        # A meta context exercises device defaults without accessing any GPU.
        with torch.device('meta'):
            tensors, non_tensors = make_mock_rollouts()
            groups = group_by_uid(non_tensors['uid'], non_tensors['data_source'])
            rows = group_indices_to_trajectory_indices(groups, [0])
        self.assertEqual(rows.device.type, 'cpu')
        for tensor in tensors.values():
            self.assertEqual(tensor.device.type, 'cpu')

    def test_typed_uids_and_numpy_integers(self):
        groups = group_by_uid([1, '1', np.int64(1), 'a:b', 'b'], ['s'] * 3 + ['a', 'a:s'])
        self.assertEqual(groups.rows, ((0, 2), (1,), (3,), (4,)))
        self.assertEqual(type(groups.keys[0].uid), int)
        # Composite keys cannot collide through a string separator.
        groups = group_by_uid(['b:c', 'c'], ['a', 'a:b'])
        self.assertEqual(len(groups.keys), 2)

    def test_source_is_required(self):
        with self.assertRaises(TypeError):
            group_by_uid([0, 0])

    def test_shuffled_membership_and_statistics(self):
        expected_means = {('nq', 0): 0., ('nq', 1): 1., ('hotpotqa', 0): .5, ('hotpotqa', 1): .25}
        expected_variances = {('nq', 0): 0., ('nq', 1): 0., ('hotpotqa', 0): .25, ('hotpotqa', 1): .1875}
        # Multiple independent permutations; expected membership uses original row IDs.
        for seed in range(20):
            with self.subTest(seed=seed):
                order = torch.randperm(16, generator=torch.Generator().manual_seed(seed))
                tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, order)
                groups = group_by_uid(non_tensors['uid'], non_tensors['data_source'], expected_group_size=G)
                stats = compute_group_reward_stats(groups, tensors['token_level_rewards'])
                for i, (key, rows) in enumerate(zip(groups.keys, groups.rows)):
                    original_rows = tensors['row_id'][list(rows)].tolist()
                    original_group = (0 if key.data_source == 'nq' else 2) + key.uid
                    self.assertEqual(set(original_rows), set(range(original_group * G, (original_group + 1) * G)))
                    self.assertEqual(stats.mean[i].item(), expected_means[(key.data_source, key.uid)])
                    self.assertEqual(stats.variance[i].item(), expected_variances[(key.data_source, key.uid)])
                    self.assertEqual(list(rows), sorted(rows))

    def test_first_occurrence_order(self):
        groups = group_by_uid(['z', 'a', 'z', 'b', 'a'], ['s'] * 5)
        self.assertEqual([key.uid for key in groups.keys], ['z', 'a', 'b'])
        self.assertEqual(groups.rows, ((0, 2), (1, 4), (3,)))

    def test_unequal_and_singleton_groups(self):
        groups = group_by_uid(['a', 'b', 'a'], ['s'] * 3)
        self.assertEqual(groups.rows, ((0, 2), (1,)))
        stats = compute_group_reward_stats(groups, torch.tensor([1., 9., 3.]), correction=1)
        torch.testing.assert_close(stats.mean, torch.tensor([2., 9.], dtype=torch.float64))
        torch.testing.assert_close(stats.variance, torch.tensor([2., 0.], dtype=torch.float64))
        torch.testing.assert_close(stats.count, torch.tensor([2, 1]))
        with self.assertRaises(ValueError):
            group_by_uid(['a', 'b', 'a'], ['s'] * 3, expected_group_size=2)

    def test_invalid_grouping_inputs(self):
        bad_pairs = [([0], []), (np.zeros((2, 2)), ['s'] * 2), ([0], np.array([['s']]))]
        for uids, sources in bad_pairs:
            with self.subTest(uids=uids), self.assertRaises(ValueError):
                group_by_uid(uids, sources)
        for uids in ('uid', None, 1, iter([0])):
            with self.subTest(uids=uids), self.assertRaises(TypeError):
                group_by_uid(uids, ['s'])
        for uid in (None, True, np.bool_(False), 1., float('nan'), [], {}):
            with self.subTest(uid=uid), self.assertRaises(TypeError):
                group_by_uid([uid], ['s'])
        for uid in ('', '  '):
            with self.assertRaises(ValueError):
                group_by_uid([uid], ['s'])
        for source in ('', ' ', None, 1):
            with self.subTest(source=source), self.assertRaises(ValueError):
                group_by_uid([0], [source])
        for size in (0, -1):
            with self.assertRaises(ValueError):
                group_by_uid([0], ['s'], expected_group_size=size)
        for size in (True, 1.5):
            with self.assertRaises(TypeError):
                group_by_uid([0], ['s'], expected_group_size=size)

    def test_group_partition_validation(self):
        key = GroupKey('s', 0)
        for keys, rows, n in [((key,), ((0, 0),), 2), ((key,), ((1,),), 1), ((key,), ((),), 0), ((key, key), ((0,), (1,)), 2), ((), (), -1)]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                TrajectoryGroups(keys, rows, n)
        with self.assertRaises(TypeError):
            TrajectoryGroups(('not-a-key',), ((0,),), 1)

    def test_group_index_expansion_order(self):
        actual = group_indices_to_trajectory_indices(self.groups, [3, 1])
        torch.testing.assert_close(actual, torch.tensor([12, 13, 14, 15, 4, 5, 6, 7]))
        self.assertEqual(actual.dtype, torch.long)
        self.assertEqual(actual.device.type, 'cpu')
        groups = group_by_uid(['a', 'b', 'a', 'b'], ['s'] * 4)
        torch.testing.assert_close(group_indices_to_trajectory_indices(groups, [1, 0]), torch.tensor([1, 3, 0, 2]))

    def test_empty_and_all_group_selection(self):
        empty = group_indices_to_trajectory_indices(self.groups, [])
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, torch.long)
        torch.testing.assert_close(group_indices_to_trajectory_indices(self.groups, range(4)), torch.arange(16))

    def test_invalid_indices_for_groups_and_rows(self):
        cases = [([-1], IndexError), ([16], IndexError), ([0, 0], ValueError), ([True], TypeError), ([1.], TypeError), (torch.tensor([False]), TypeError), (np.array([1.]), TypeError), (np.array([], dtype=float), TypeError), ([[0]], TypeError), (torch.tensor([[0]]), ValueError), (np.array([[0]]), ValueError)]
        for indices, error in cases:
            with self.subTest(indices=indices):
                with self.assertRaises(error):
                    group_indices_to_trajectory_indices(self.groups, indices)
                with self.assertRaises(error):
                    select_trajectories(self.tensors, self.non_tensors, indices)

    def test_population_reward_statistics(self):
        stats = compute_group_reward_stats(self.groups, self.tensors['token_level_rewards'])
        expected = {
            'count': [4, 4, 4, 4], 'total': [0, 4, 2, 1], 'mean': [0, 1, .5, .25],
            'variance': [0, 0, .25, .1875], 'minimum': [0, 1, 0, 0], 'maximum': [0, 1, 1, 1],
        }
        for field, values in expected.items():
            actual = getattr(stats, field)
            dtype = torch.long if field == 'count' else torch.float64
            torch.testing.assert_close(actual, torch.tensor(values, dtype=dtype))
        torch.testing.assert_close(stats.std, stats.variance.sqrt())
        scalar = compute_group_reward_stats(self.groups, self.tensors['token_level_rewards'].sum(1))
        torch.testing.assert_close(scalar.mean, stats.mean)
        torch.testing.assert_close(scalar.variance, stats.variance)

    def test_sample_statistics_match_numpy_oracle(self):
        rewards = torch.tensor([-2., 1., 4., -3., 2., 9., 10., -5., 0., 3., 3., 3., 7., 2., 1., -6.], dtype=torch.float64)
        for correction in (0, 1):
            stats = compute_group_reward_stats(self.groups, rewards, correction=correction)
            expected = np.array([np.var(rewards.numpy()[list(rows)], ddof=correction) for rows in self.groups.rows])
            np.testing.assert_allclose(stats.variance.numpy(), expected)

    def test_reward_stats_do_not_modify_or_track_gradients(self):
        rewards = self.tensors['token_level_rewards'].clone().requires_grad_()
        before = rewards.detach().clone()
        stats = compute_group_reward_stats(self.groups, rewards)
        self.assertFalse(stats.mean.requires_grad)
        self.assertIsNone(rewards.grad)
        torch.testing.assert_close(rewards.detach(), before)

    def test_empty_batch_and_zero_token_length(self):
        groups = group_by_uid([], [], expected_group_size=4)
        self.assertEqual(groups.keys, ())
        self.assertEqual(groups.rows, ())
        stats = compute_group_reward_stats(groups, torch.empty((0, 128)))
        for value in vars(stats).values():
            self.assertEqual(value.shape, (0,))
        tensors, non_tensors = select_trajectories({'x': torch.empty((0, 128))}, {'uid': np.empty(0, dtype=object)}, [])
        self.assertEqual(tensors['x'].shape, (0, 128))
        self.assertEqual(non_tensors['uid'].shape, (0,))
        stats = compute_group_reward_stats(self.groups, torch.empty((16, 0)))
        self.assertTrue(torch.equal(stats.mean, torch.zeros(4, dtype=torch.float64)))

    def test_invalid_reward_shapes_and_types(self):
        for rewards in (torch.zeros(15), torch.zeros(16, 1, 1), torch.tensor(1.)):
            with self.assertRaises(ValueError):
                compute_group_reward_stats(self.groups, rewards)
        for rewards in ([0.] * 16, torch.zeros(16, dtype=torch.bool), torch.zeros(16, dtype=torch.complex64)):
            with self.assertRaises(TypeError):
                compute_group_reward_stats(self.groups, rewards)
        for correction in (-1, 2):
            with self.assertRaises(ValueError):
                compute_group_reward_stats(self.groups, torch.zeros(16), correction=correction)
        with self.assertRaises(TypeError):
            compute_group_reward_stats(self.groups, torch.zeros(16), correction=True)

    def test_nonfinite_rewards_and_statistic_overflow(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            rewards = torch.zeros(16)
            rewards[3] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_group_reward_stats(self.groups, rewards)
        for rewards in (torch.full((16, 2), 1e308, dtype=torch.float64), torch.full((16,), 1e308, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                compute_group_reward_stats(self.groups, rewards)

    def test_synchronized_group_selection(self):
        rows = group_indices_to_trajectory_indices(self.groups, [2, 0])
        tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, rows)
        self.assertEqual(tensors['responses'].shape, (8, 128))
        self.assertEqual(set(tensors), set(self.tensors))
        self.assertEqual(set(non_tensors), set(self.non_tensors))
        for name, value in self.tensors.items():
            torch.testing.assert_close(tensors[name], value[rows])
            self.assertEqual(tensors[name].dtype, value.dtype)
        for j, original_row in enumerate(rows.tolist()):
            self.assertEqual(non_tensors['reward_model'][j]['row_id'], original_row)
            self.assertEqual(non_tensors['trajectory_id'][j], f'traj-{original_row}')
            self.assertEqual(non_tensors['uid'][j], self.non_tensors['uid'][original_row])
            self.assertEqual(non_tensors['data_source'][j], self.non_tensors['data_source'][original_row])
        self.assertEqual(non_tensors['uid'].dtype, object)
        selected_groups = group_by_uid(non_tensors['uid'], non_tensors['data_source'], expected_group_size=G)
        self.assertEqual(selected_groups.keys, (GroupKey('hotpotqa', 0), GroupKey('nq', 0)))

    def test_empty_and_all_row_selection(self):
        for rows in ([], list(range(16))):
            tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, rows)
            self.assertEqual(tensors['responses'].shape, (len(rows), 128))
            self.assertEqual(non_tensors['reward_model'].shape, (len(rows),))
            self.assertEqual(len(non_tensors['trajectory_id']), len(rows))
        self.assertEqual(self.tensors['responses'].shape, (16, 128))

    def test_output_mutation_does_not_modify_input(self):
        tensors, non_tensors = select_trajectories(self.tensors, self.non_tensors, [0])
        tensors['responses'][0, 0] = -1
        non_tensors['uid'][0] = 'changed'
        non_tensors['reward_model'][0]['ground_truth']['target'].append('changed')
        non_tensors['trajectory_id'][0] = 'changed'
        self.assertEqual(self.tensors['responses'][0, 0].item(), 1)
        self.assertEqual(self.non_tensors['uid'][0], 0)
        self.assertEqual(self.non_tensors['reward_model'][0]['ground_truth']['target'], ['answer-0'])
        self.assertEqual(self.non_tensors['trajectory_id'][0], 'traj-0')

    def test_non_tensor_container_types_and_trailing_dimensions(self):
        labels = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int32)
        tensors, non_tensors = select_trajectories(
            {'x': torch.arange(18).reshape(3, 2, 3)},
            {'matrix': labels, 'tuple': ({'i': 0}, {'i': 1}, {'i': 2}), 'list': [0, 1, 2]}, [2, 0]
        )
        self.assertEqual(tensors['x'].shape, (2, 2, 3))
        np.testing.assert_array_equal(non_tensors['matrix'], [[4, 5], [0, 1]])
        self.assertEqual(non_tensors['matrix'].dtype, np.int32)
        self.assertIsInstance(non_tensors['tuple'], tuple)
        self.assertIsInstance(non_tensors['list'], list)
        non_tensors['tuple'][0]['i'] = 99
        self.assertEqual(labels[2, 0], 4)

    def test_selection_retains_autograd_linkage(self):
        values = torch.arange(4, dtype=torch.float32, requires_grad=True)
        tensors, _ = select_trajectories({'x': values}, {}, [3, 1])
        tensors['x'].sum().backward()
        torch.testing.assert_close(values.grad, torch.tensor([0., 1., 0., 1.]))

    def test_one_field_collection_may_be_empty(self):
        tensors, non_tensors = select_trajectories({}, {'x': ['a', 'b']}, [1])
        self.assertEqual(tensors, {})
        self.assertEqual(non_tensors['x'], ['b'])
        tensors, non_tensors = select_trajectories({'x': torch.arange(2)}, {}, [1])
        torch.testing.assert_close(tensors['x'], torch.tensor([1]))
        self.assertEqual(non_tensors, {})

    def test_invalid_fields_and_row_alignment(self):
        for tensors, non_tensors, error in [
            ({}, {}, ValueError),
            ({'x': torch.zeros(2)}, {'x': ['one']}, ValueError),
            ({'x': torch.tensor(1)}, {}, ValueError),
            ({'x': [1]}, {}, TypeError),
            ({}, {'x': np.array(1)}, ValueError),
            ({}, {'x': 'abc'}, TypeError),
            ({}, {'x': {'row': 1}}, TypeError),
            ([], {}, TypeError),
        ]:
            with self.subTest(tensors=tensors, non_tensors=non_tensors), self.assertRaises(error):
                select_trajectories(tensors, non_tensors, [])

    def test_no_training_modules_imported(self):
        for module in ('verl', 'ray', 'vllm', 'transformers', 'search_r1'):
            self.assertNotIn(module, sys.modules)


if __name__ == '__main__':
    unittest.main()

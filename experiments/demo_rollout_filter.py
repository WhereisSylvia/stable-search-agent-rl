"""Run from the repository root: python -B -m experiments.demo_rollout_filter."""

from fractions import Fraction

from stable_search.group_utils import compute_group_reward_stats, group_by_uid
from stable_search.rollout_filter import filter_rollouts
from tests.stable_search.mock_rollouts import B, G, L, make_mock_rollouts


def group_name(key):
    return f'{key.data_source}/{key.uid}'


def variance_share(result):
    ratio = result.metrics['variance_retained_ratio']
    return 'N/A' if ratio is None else f'{ratio:.2%}'


def main():
    tensors, metadata = make_mock_rollouts()
    rewards = tensors['token_level_rewards']
    returns = rewards.sum(dim=1).tolist()
    groups = group_by_uid(metadata['uid'], metadata['data_source'], expected_group_size=G)
    stats = compute_group_reward_stats(groups, rewards, correction=1)

    print(f'原始 Rollout（CPU，B={B}, G={G}, L={L}, N={groups.num_trajectories}）')
    for name, tensor in tensors.items():
        print(f'  {name:<20} {tuple(tensor.shape)}')
    print('  UID', metadata['uid'].tolist())
    print('  组标识由 data_source/uid 组成')

    print('\nUID 分组与轨迹回报（样本方差分母 G−1）')
    print(f'  {"组":<14} {"原始行索引":<19} {"回报":<15} 样本方差')
    for key, rows, variance in zip(groups.keys, groups.rows, stats.variance.tolist()):
        scores = ', '.join(f'{returns[row]:g}' for row in rows)
        # The binary-reward fixture has simple rational variances.
        fraction = Fraction(variance).limit_denominator()
        print(f'  {group_name(key):<16} {str(list(rows)):<23} [{scores}]     {fraction}')

    rho, seed = 0.8, 0
    results = {
        strategy: filter_rollouts(
            tensors, metadata, strategy=strategy, rho=rho, seed=seed, expected_group_size=G,
        )
        for strategy in ('none', 'snr', 'nonzero', 'random')
    }
    print(f'\n四种策略（rho={rho}, seed={seed}）')
    print('  策略       保留组数  保留轨迹  方差占比  保留组')
    for strategy, result in results.items():
        metrics = result.metrics
        names = [group_name(result.groups.keys[i]) for i in result.selected_group_indices.tolist()]
        group_count = f"{metrics['groups_after']}/{metrics['groups_before']}"
        row_count = f"{metrics['trajectories_after']}/{metrics['trajectories_before']}"
        print(f'  {strategy:<10} {group_count:<9} {row_count:<9} {variance_share(result):>8}  {", ".join(names)}')

    print('\nSNR 阈值对照')
    print('  rho    保留组数  累计方差占比')
    for threshold in (0.5, 0.8, 0.9, 1.0):
        result = results['snr'] if threshold == rho else filter_rollouts(
            tensors, metadata, strategy='snr', rho=threshold, expected_group_size=G,
        )
        print(f"  {threshold:<5.1f}  {result.metrics['groups_after']:^8}  {variance_share(result):>12}")

    result = results['snr']
    filtered = result.tensor_fields
    filtered_meta = result.non_tensor_fields
    print(f"\nSNR 字段对应（rho={rho}，responses {tuple(tensors['responses'].shape)} → {tuple(filtered['responses'].shape)}）")
    print('  原行 → 新行  首 token（前 → 后）  trajectory_id（前 → 后）  标签 row_id（前 → 后）')
    for new_row, old_row in enumerate(result.trajectory_indices.tolist()):
        token_before = tensors['responses'][old_row, 0].item()
        token_after = filtered['responses'][new_row, 0].item()
        id_before = metadata['trajectory_id'][old_row]
        id_after = filtered_meta['trajectory_id'][new_row]
        label_before = metadata['reward_model'][old_row]['row_id']
        label_after = filtered_meta['reward_model'][new_row]['row_id']
        print(
            f'  {old_row:>4} → {new_row:<4}  {token_before:>5} → {token_after:<8}'
            f'  {id_before:>8} → {id_after:<10}  {label_before:>4} → {label_after}'
        )


if __name__ == '__main__':
    main()

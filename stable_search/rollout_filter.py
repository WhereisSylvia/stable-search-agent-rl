"""Independent CPU rollout filtering by sample reward variance.

Implements the paper's variance-mass top-p rule, not the upstream code's
standard-deviation mass or absolute selection_eps=0.01. See project_docs/reference/l04_snr_filtering.md.
No trainer, model, evidence signal, distributed padding or resampling is used.
"""

import math
import random
import sys
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import torch

from stable_search.group_utils import (
    GroupRewardStats,
    TrajectoryGroups,
    compute_group_reward_stats,
    group_by_uid,
    group_indices_to_trajectory_indices,
    select_trajectories,
)

# Relative roundoff allowance, not a reward-scale-dependent signal threshold.
_MASS_RTOL = 8 * sys.float_info.epsilon


@dataclass(frozen=True)
class FilterResult:
    tensor_fields: dict
    non_tensor_fields: dict
    groups: TrajectoryGroups
    reward_stats: GroupRewardStats
    selected_group_indices: torch.Tensor
    trajectory_indices: torch.Tensor
    metrics: dict


def _canonical_key(key):
    # Stable across row permutations; integer and string UIDs remain distinct.
    return (key.data_source, 0 if isinstance(key.uid, int) else 1, key.uid)


def _snr_groups(variances, canonical_ids, rho):
    positive = [i for i in canonical_ids if variances[i] > 0]
    if not positive:
        return []
    ranked = sorted(positive, key=lambda i: -variances[i])
    if rho == 1.0:
        # Include every positive term, even when small terms round out of a sum.
        return ranked
    scale = variances[ranked[0]]
    weights = [variances[i] / scale for i in ranked]
    threshold = rho * math.fsum(weights)
    cumulative = compensation = 0.0
    for k, weight in enumerate(weights, 1):
        # Compensated summation avoids cumulative error on long prefixes.
        corrected = weight - compensation
        updated = cumulative + corrected
        compensation = (updated - cumulative) - corrected
        cumulative = updated
        if cumulative >= threshold or math.isclose(cumulative, threshold, rel_tol=_MASS_RTOL):
            return ranked[:k]
    return ranked


def filter_rollouts(
    tensor_fields,
    non_tensor_fields,
    *,
    strategy='snr',
    rho=0.8,
    seed=0,
    expected_group_size=None,
    reward_key='token_level_rewards',
):
    """Filter complete (data_source, uid) groups, keeping original row order.

    none: keep all; snr: minimal descending sample-variance mass prefix;
    nonzero: keep strictly positive variance; random: uniformly sample the same
    number of groups as snr from ALL groups with a private, seeded Python RNG.

    rho must be finite and in (0,1], seed an integer in [0,2**63), and every
    existing group must have >=2 rows. expected_group_size optionally checks G.
    All strategies validate all parameters, rewards and aligned CPU fields.
    Rewards may be [N] or [N,L]; the latter are summed without inferring masks.

    All-zero snr/nonzero/random return empty fields. Empty retention fractions
    are 0; zero total variance gives variance_retained_ratio=None, not 0/0.
    No input mutation. meta_info is deliberately outside this interface.
    """
    if not isinstance(strategy, str) or strategy not in {'none', 'snr', 'nonzero', 'random'}:
        raise ValueError("strategy must be none, snr, nonzero or random")
    if isinstance(rho, (bool, np.bool_)) or not isinstance(rho, Real):
        raise TypeError("rho must be a real number, not bool")
    rho = float(rho)
    if not math.isfinite(rho) or not 0 < rho <= 1:
        raise ValueError("rho must be finite and in (0,1]")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer, not bool")
    seed = int(seed)
    if not 0 <= seed < 2**63:
        raise ValueError("seed must lie in [0,2**63)")
    if expected_group_size is not None:
        if isinstance(expected_group_size, (bool, np.bool_)) or not isinstance(expected_group_size, Integral):
            raise TypeError("expected_group_size must be an integer")
        if expected_group_size < 2:
            raise ValueError("sample variance requires expected_group_size >=2")
    if not isinstance(reward_key, str) or not reward_key:
        raise ValueError("reward_key must be a nonempty string")

    # Reuse L03 validation before any selection; this copies only zero rows.
    select_trajectories(tensor_fields, non_tensor_fields, [])
    if any(value.device.type != 'cpu' for value in tensor_fields.values()):
        raise ValueError("this independent module accepts CPU tensors only")
    groups = group_by_uid(
        non_tensor_fields['uid'], non_tensor_fields['data_source'],
        expected_group_size=expected_group_size,
    )
    if any(len(rows) < 2 for rows in groups.rows):
        raise ValueError("sample variance requires >=2 trajectories in every group")
    stats = compute_group_reward_stats(groups, tensor_fields[reward_key], correction=1)
    variances = stats.variance.tolist()
    try:
        variance_before = math.fsum(variances)
    except OverflowError as exc:
        raise ValueError("total variance mass overflowed") from exc
    canonical_ids = sorted(range(len(groups.keys)), key=lambda i: _canonical_key(groups.keys[i]))
    snr_ids = _snr_groups(variances, canonical_ids, rho)
    if strategy == 'none':
        chosen = list(range(len(groups.keys)))
    elif strategy == 'snr':
        chosen = snr_ids
    elif strategy == 'nonzero':
        chosen = [i for i in canonical_ids if variances[i] > 0]
    else:
        chosen = random.Random(seed).sample(canonical_ids, len(snr_ids))

    chosen = sorted(chosen)
    group_indices = torch.tensor(chosen, dtype=torch.long, device='cpu')
    # L03 expansion is group-major; restore input row order, including for none.
    rows = group_indices_to_trajectory_indices(groups, chosen).sort().values
    tensors, non_tensors = select_trajectories(tensor_fields, non_tensor_fields, rows)
    groups_before = len(groups.keys)
    groups_after = len(chosen)
    trajectories_before = groups.num_trajectories
    trajectories_after = rows.numel()
    variance_after = math.fsum(variances[i] for i in chosen)
    metrics = {
        'strategy': strategy,
        'rho': rho,
        'seed': seed,
        'groups_before': groups_before,
        'groups_after': groups_after,
        'trajectories_before': trajectories_before,
        'trajectories_after': trajectories_after,
        'group_retained_ratio': groups_after / groups_before if groups_before else 0.0,
        'trajectory_retained_ratio': trajectories_after / trajectories_before if trajectories_before else 0.0,
        'variance_before': variance_before,
        'variance_after': variance_after,
        'variance_retained_ratio': variance_after / variance_before if variance_before else None,
        'variance_mass_defined': variance_before > 0,
        'zero_variance_groups': sum(v == 0 for v in variances),
        'snr_reference_groups': len(snr_ids),
        'empty_selection': groups_after == 0,
    }
    return FilterResult(tensors, non_tensors, groups, stats, group_indices, rows, metrics)

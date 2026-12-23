"""UID grouping and aligned row selection, independent of veRL and models.

Group identity is (data_source, uid); callers must supply both. Group IDs follow
first occurrence in the current batch, so they may change after row shuffling.
No filtering policy, advantage computation, or distributed padding lives here.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Union

import numpy as np
import torch

UID = Union[str, int]


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, not bool")
    return int(value)


def _vector(values, name):
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
    elif not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence or one-dimensional NumPy array")
    return values


def _indices(values, size, name):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if values.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"{name} must contain integer indices, not masks or floats")
        values = values.detach().cpu().tolist()
    else:
        values = _vector(values, name)
        if isinstance(values, np.ndarray) and values.dtype.kind not in 'iu':
            raise TypeError(f"{name} must contain integer indices")
    result = tuple(_integer(v, name) for v in values)
    if any(v < 0 or v >= size for v in result):
        raise IndexError(f"{name} out of range for size {size}")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


@dataclass(frozen=True)
class GroupKey:
    data_source: str
    uid: UID

    def __post_init__(self):
        if not isinstance(self.data_source, str) or not self.data_source.strip():
            raise ValueError("data_source must be a nonempty string")
        if isinstance(self.uid, str):
            if not self.uid.strip():
                raise ValueError("uid must be nonempty")
        else:
            # Normalize NumPy integers without merging integer 1 with string '1'.
            object.__setattr__(self, 'uid', _integer(self.uid, 'uid'))


@dataclass(frozen=True)
class TrajectoryGroups:
    keys: tuple[GroupKey, ...]
    rows: tuple[tuple[int, ...], ...]
    num_trajectories: int

    def __post_init__(self):
        n = _integer(self.num_trajectories, 'num_trajectories')
        if n < 0:
            raise ValueError("num_trajectories must be nonnegative")
        keys = tuple(self.keys)
        if not all(isinstance(key, GroupKey) for key in keys):
            raise TypeError("keys must contain GroupKey objects")
        rows = tuple(tuple(_integer(i, 'row') for i in group) for group in self.rows)
        if len(keys) != len(rows) or len(set(keys)) != len(keys):
            raise ValueError("group keys must be unique and match rows")
        if any(not group for group in rows):
            raise ValueError("a group must contain at least one trajectory")
        flat = [i for group in rows for i in group]
        if sorted(flat) != list(range(n)):
            raise ValueError("groups must partition all trajectory rows exactly once")
        object.__setattr__(self, 'keys', keys)
        object.__setattr__(self, 'rows', rows)
        object.__setattr__(self, 'num_trajectories', n)


def group_by_uid(uids, data_sources, *, expected_group_size=None):
    """Group rows by namespaced UID in first-seen order.

    UID values are nonempty strings or integers (bool/None/float rejected).
    data_sources is required even for a single source. Distinct questions within
    one source must already have distinct UIDs; this function cannot infer them.
    Unequal group sizes are accepted unless expected_group_size is supplied.
    """
    uids = _vector(uids, 'uids')
    data_sources = _vector(data_sources, 'data_sources')
    if len(uids) != len(data_sources):
        raise ValueError("uids and data_sources must have the same length")
    if expected_group_size is not None:
        expected_group_size = _integer(expected_group_size, 'expected_group_size')
        if expected_group_size <= 0:
            raise ValueError("expected_group_size must be positive")
    groups = {}
    for row, (source, uid) in enumerate(zip(data_sources, uids)):
        key = GroupKey(source, uid)
        groups.setdefault(key, []).append(row)
    if expected_group_size is not None and any(
        len(rows) != expected_group_size for rows in groups.values()
    ):
        raise ValueError("group size does not match expected_group_size")
    return TrajectoryGroups(
        tuple(groups), tuple(tuple(rows) for rows in groups.values()), len(uids)
    )


def group_indices_to_trajectory_indices(groups, group_indices):
    """Expand selected group IDs to a CPU long vector of current row indices.

    Output follows requested group order, then row occurrence order within each
    group. Empty selection is allowed; repeated/out-of-range IDs are rejected.
    Group IDs belong to this grouping instance, not to another shuffled batch.
    """
    selected = _indices(group_indices, len(groups.keys), 'group_indices')
    return torch.tensor(
        [row for group_id in selected for row in groups.rows[group_id]],
        dtype=torch.long, device='cpu'
    )


@dataclass(frozen=True)
class GroupRewardStats:
    """Each tensor has one entry per group, in TrajectoryGroups.keys order."""

    count: torch.Tensor
    total: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    std: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor


@torch.no_grad()
def compute_group_reward_stats(groups, rewards, *, correction=0):
    """Summarize finite real rewards [N] or token rewards [N,L] (summed over L).

    Statistics use float64 on the input device, detached from autograd.
    correction=0 is population variance; correction=1 is sample variance.
    A singleton has variance/std 0 by explicit convention in both modes.
    No token mask is inferred: callers must mask token rewards before calling.
    """
    correction = _integer(correction, 'correction')
    if correction not in (0, 1):
        raise ValueError("correction must be 0 or 1")
    if not isinstance(rewards, torch.Tensor):
        raise TypeError("rewards must be a torch.Tensor")
    if rewards.ndim not in (1, 2) or rewards.shape[0] != groups.num_trajectories:
        raise ValueError("rewards must have shape [N] or [N,L] matching groups")
    if rewards.dtype == torch.bool or rewards.is_complex():
        raise TypeError("rewards must be real numeric values, not bool or complex")
    if not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    scores = rewards.to(dtype=torch.float64)
    if scores.ndim == 2:
        scores = scores.sum(dim=1)
    if not torch.isfinite(scores).all():
        raise ValueError("summed rewards must be finite")
    totals, means, variances, minima, maxima = [], [], [], [], []
    for rows in groups.rows:
        values = scores[list(rows)]
        totals.append(values.sum())
        means.append(values.mean())
        variances.append(values.var(correction=correction) if len(rows) > 1 else values.new_zeros(()))
        minima.append(values.min())
        maxima.append(values.max())

    def pack(values):
        return torch.stack(values) if values else scores.new_empty((0,))

    total, mean, variance = pack(totals), pack(means), pack(variances)
    if not all(torch.isfinite(v).all() for v in (total, mean, variance)):
        raise ValueError("group statistics overflowed")
    return GroupRewardStats(
        torch.tensor([len(rows) for rows in groups.rows], dtype=torch.long, device=rewards.device),
        total, mean, variance, variance.sqrt(), pack(minima), pack(maxima)
    )


def select_trajectories(tensor_fields, non_tensor_fields, trajectory_indices):
    """Return two new dictionaries with every field selected along dimension 0.

    Non-tensor fields must be NumPy arrays, lists or tuples with a row dimension;
    nested selected objects are deep-copied. Tensor dtype/device/trailing shape
    and autograd linkage are preserved, with independent output storage.
    At least one field is required to establish N. No input is mutated.

    This is explicit row selection, not a filtering policy or DataProto adapter.
    It does not accept meta_info. Before future training integration, move row
    metadata into aligned fields and rebuild derived metadata such as token counts.
    """
    if not isinstance(tensor_fields, Mapping) or not isinstance(non_tensor_fields, Mapping):
        raise TypeError("field collections must be mappings")
    sizes = []
    for name, value in tensor_fields.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"tensor field {name!r} must be a torch.Tensor")
        if value.ndim == 0:
            raise ValueError(f"tensor field {name!r} needs a row dimension")
        sizes.append(value.shape[0])
    for name, value in non_tensor_fields.items():
        if not isinstance(value, (np.ndarray, list, tuple)):
            raise TypeError(f"non-tensor field {name!r} must be an array, list or tuple")
        if isinstance(value, np.ndarray) and value.ndim == 0:
            raise ValueError(f"non-tensor field {name!r} needs a row dimension")
        sizes.append(len(value))
    if not sizes or len(set(sizes)) != 1:
        raise ValueError("all fields must have the same first dimension; at least one is required")
    rows = _indices(trajectory_indices, sizes[0], 'trajectory_indices')
    selected_tensors = {
        name: value.index_select(0, torch.tensor(rows, dtype=torch.long, device=value.device))
        for name, value in tensor_fields.items()
    }
    selected_non_tensors = {}
    for name, value in non_tensor_fields.items():
        if isinstance(value, np.ndarray):
            selected = value[np.array(rows, dtype=np.int64)]
        elif isinstance(value, tuple):
            selected = tuple(value[i] for i in rows)
        else:
            selected = [value[i] for i in rows]
        selected_non_tensors[name] = deepcopy(selected)
    return selected_tensors, selected_non_tensors

"""CPU group eligibility and trajectory-level evidence credit assignment."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
import torch

from stable_search.evidence_reward import DocumentIds, EvidenceRewards, _document_set
from stable_search.group_utils import (
    TrajectoryGroups,
    _integer,
    _vector,
    compute_group_reward_stats,
    group_by_uid,
)


@dataclass(frozen=True)
class EvidenceCredit:
    groups: TrajectoryGroups
    recoverable_group_mask: torch.Tensor
    recoverable_trajectory_mask: torch.Tensor
    answer_reward_variance: torch.Tensor
    evidence_reward_variance: torch.Tensor
    evidence_advantage: torch.Tensor
    evidence_rewards: EvidenceRewards
    metrics: dict[str, int | float | None]


def _check_tensor(value: torch.Tensor, name: str, shape: tuple[int, ...]) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.device.type != "cpu" or value.shape != shape:
        raise ValueError(f"{name} must be a CPU tensor with shape {shape}")


def _reward_scores(value: torch.Tensor, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    _check_tensor(value, name, shape)
    if value.dtype == torch.bool or value.is_complex():
        raise TypeError(f"{name} must contain real numeric rewards")
    scores = value.to(dtype=torch.float64)
    if not (torch.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError(f"{name} must contain finite rewards in [0, 1]")
    return scores


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@torch.no_grad()
def compute_evidence_advantage(
    uids: Sequence[str | int] | np.ndarray,
    data_sources: Sequence[str] | np.ndarray,
    answer_rewards: torch.Tensor,
    evidence_rewards: EvidenceRewards,
    gold_docs: Sequence[DocumentIds | None] | np.ndarray,
    *,
    expected_group_size: int,
    variance_threshold: float = 1e-8,
    eps: float = 1e-6,
) -> EvidenceCredit:
    """Compute sample variances and standardize final evidence rewards in eligible groups.

    Group outputs follow the first-seen (data_source, uid) order. Trajectory
    outputs follow the incoming row order. Incomplete and singleton groups
    remain in the diagnostics and receive zero auxiliary credit.
    """
    expected_group_size = _integer(expected_group_size, "expected_group_size")
    if expected_group_size < 1:
        raise ValueError("expected_group_size must be positive")
    for value, name in ((variance_threshold, "variance_threshold"), (eps, "eps")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if variance_threshold < 0 or eps <= 0:
        raise ValueError("variance_threshold must be nonnegative and eps must be positive")

    groups = group_by_uid(uids, data_sources)
    n = groups.num_trajectories
    answers = _reward_scores(answer_rewards, "answer_rewards", (n,))
    if not ((answers == 0) | (answers == 1)).all():
        raise ValueError("answer_rewards must contain only binary EM rewards (0 or 1)")
    if not isinstance(evidence_rewards, EvidenceRewards):
        raise TypeError("evidence_rewards must be an EvidenceRewards result")
    final = _reward_scores(evidence_rewards.final_rewards, "final_rewards", (n,))
    search_valid = evidence_rewards.search_valid
    if not isinstance(search_valid, torch.Tensor) or search_valid.ndim != 2:
        raise ValueError("search_valid must be a two-dimensional CPU tensor")
    round_shape = (n, search_valid.shape[1])
    for mask, name, shape in (
        (evidence_rewards.evidence_valid, "evidence_valid", (n,)),
        (search_valid, "search_valid", round_shape),
    ):
        _check_tensor(mask, name, shape)
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must contain boolean values")
    _reward_scores(evidence_rewards.cumulative_recall, "cumulative_recall", round_shape)
    _reward_scores(evidence_rewards.step_rewards, "step_rewards", round_shape)

    gold_docs = _vector(gold_docs, "gold_docs")
    if len(gold_docs) != n:
        raise ValueError("gold_docs must have one entry per trajectory")
    labels = [_document_set(docs) if docs is not None else set() for docs in gold_docs]
    evidence_valid = evidence_rewards.evidence_valid.tolist()

    answer_stats = compute_group_reward_stats(groups, answers, correction=1)
    evidence_stats = compute_group_reward_stats(groups, final, correction=1)
    all_wrong = answer_stats.maximum == 0
    eligible = all_wrong & (answer_stats.count == expected_group_size) & (answer_stats.count > 1)
    for group_id in eligible.nonzero(as_tuple=True)[0].tolist():
        rows = groups.rows[group_id]
        gold = labels[rows[0]]
        eligible[group_id] = bool(gold) and all(evidence_valid[i] and labels[i] == gold for i in rows)

    recoverable = eligible & (evidence_stats.variance > float(variance_threshold))
    trajectory_mask = torch.zeros(n, dtype=torch.bool, device="cpu")
    advantage = final.new_zeros(n)
    for group_id in recoverable.nonzero(as_tuple=True)[0].tolist():
        rows = list(groups.rows[group_id])
        trajectory_mask[rows] = True
        advantage[rows] = (final[rows] - evidence_stats.mean[group_id]) / (
            evidence_stats.std[group_id] + float(eps)
        )

    group_count = len(groups.keys)
    zero_variance_count = (answer_stats.variance == 0).sum().item()
    all_wrong_count = all_wrong.sum().item()
    eligible_count = eligible.sum().item()
    recoverable_count = recoverable.sum().item()
    return EvidenceCredit(
        groups=groups,
        recoverable_group_mask=recoverable,
        recoverable_trajectory_mask=trajectory_mask,
        answer_reward_variance=answer_stats.variance,
        evidence_reward_variance=evidence_stats.variance,
        evidence_advantage=advantage,
        evidence_rewards=evidence_rewards,
        metrics={
            "groups": group_count,
            "zero_variance_groups": zero_variance_count,
            "all_wrong_groups": all_wrong_count,
            "eligible_all_wrong_groups": eligible_count,
            "recoverable_groups": recoverable_count,
            "zero_variance_ratio": _ratio(zero_variance_count, group_count),
            "all_wrong_ratio": _ratio(all_wrong_count, group_count),
            "recoverable_ratio": _ratio(recoverable_count, group_count),
            "conditional_recoverable_ratio": _ratio(recoverable_count, eligible_count),
        },
    )

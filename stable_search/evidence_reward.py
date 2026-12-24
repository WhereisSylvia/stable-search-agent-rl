"""CPU document-level evidence rewards for row-aligned rollout data."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from stable_search.group_utils import _vector

DocumentId = str | int
DocumentIds = Collection[DocumentId]


@dataclass(frozen=True)
class EvidenceRewards:
    cumulative_recall: torch.Tensor
    step_rewards: torch.Tensor
    final_rewards: torch.Tensor
    evidence_valid: torch.Tensor
    search_valid: torch.Tensor


def _document_set(documents: DocumentIds) -> set[DocumentId]:
    if not isinstance(documents, Collection) or isinstance(documents, (str, bytes, Mapping)):
        raise TypeError("document sets must be collections of document IDs")
    ids = set()
    for document in documents:
        if isinstance(document, str) and document.strip():
            ids.add(document)
        elif isinstance(document, Integral) and not isinstance(document, (bool, np.bool_)):
            ids.add(int(document))
        else:
            raise TypeError("document IDs must be nonblank strings or integers")
    return ids


def compute_evidence_rewards(
    gold_docs: Sequence[DocumentIds | None] | np.ndarray,
    retrieved_docs: Sequence[Sequence[DocumentIds] | np.ndarray] | np.ndarray,
    *,
    max_search_rounds: int,
) -> EvidenceRewards:
    """Score aligned trajectory rows, with one ordered entry per actual search.

    An empty search result is a valid round. Trailing slots beyond the input
    round count carry forward recall, have zero reward, and are masked out.
    Missing or empty gold labels yield masked zero scores, independently of
    whether searches occurred. Output tensors always reside on the CPU.
    """
    if isinstance(max_search_rounds, (bool, np.bool_)) or not isinstance(max_search_rounds, Integral):
        raise TypeError("max_search_rounds must be an integer")
    if max_search_rounds < 0:
        raise ValueError("max_search_rounds must be nonnegative")
    max_search_rounds = int(max_search_rounds)
    gold_docs = _vector(gold_docs, "gold_docs")
    retrieved_docs = _vector(retrieved_docs, "retrieved_docs")
    n = len(gold_docs)
    if n != len(retrieved_docs):
        raise ValueError("gold_docs and retrieved_docs must have the same trajectory count")

    recall_rows, evidence_valid, round_counts = [], [], []
    for row, (labels, rounds) in enumerate(zip(gold_docs, retrieved_docs)):
        rounds = _vector(rounds, f"retrieved_docs[{row}]")
        if len(rounds) > max_search_rounds:
            raise ValueError(f"trajectory {row} exceeds max_search_rounds")
        gold = _document_set(labels) if labels is not None else set()
        evidence_valid.append(bool(gold))
        round_counts.append(len(rounds))

        covered = set()
        recall = 0.0
        recalls = []
        for documents in rounds:
            covered.update(gold.intersection(_document_set(documents)))
            recall = len(covered) / len(gold) if gold else 0.0
            recalls.append(recall)
        recall_rows.append(recalls + [recall] * (max_search_rounds - len(rounds)))

    cumulative_recall = torch.tensor(recall_rows, dtype=torch.float64, device="cpu").reshape(
        n, max_search_rounds
    )
    zero = cumulative_recall.new_zeros(n)
    step_rewards = cumulative_recall.diff(dim=1, prepend=zero.unsqueeze(1))
    final_rewards = cumulative_recall[:, -1].clone() if max_search_rounds else zero
    search_valid = torch.arange(max_search_rounds, device="cpu") < torch.tensor(
        round_counts, dtype=torch.long, device="cpu"
    ).unsqueeze(1)
    return EvidenceRewards(
        cumulative_recall=cumulative_recall,
        step_rewards=step_rewards,
        final_rewards=final_rewards,
        evidence_valid=torch.tensor(evidence_valid, dtype=torch.bool, device="cpu"),
        search_valid=search_valid,
    )

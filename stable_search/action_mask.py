"""Search Query provenance on the final Search-R1 response."""

import re
from dataclasses import dataclass

import torch

from stable_search.evidence_reward import EvidenceRewards

_ROLE_TAG = re.compile(r"<(/?)(think|information|answer|search)>")


def _query_bounds(action: re.Match) -> tuple[int, int] | None:
    """Find the nonempty payload of a top-level search with balanced role boundaries."""
    if action.group(1) != "search":
        return None
    roles = []
    for tag in _ROLE_TAG.finditer(action.string, 0, action.start()):
        closing, role = tag.groups()
        if not closing:
            roles.append(role)
        elif roles and roles.pop() != role:
            return None
    content = action.group(2)
    if roles or not content.strip() or _ROLE_TAG.search(content):
        return None
    start, end = action.span(2)
    return start + len(content) - len(content.lstrip()), end - len(content) + len(content.rstrip())


@dataclass(frozen=True)
class QueryTokenSpans:
    """Per-turn Query token step IDs and final closing-tag token columns."""

    step_ids: torch.Tensor
    closing_columns: torch.Tensor


def align_executed_searches(
    response_ids: torch.Tensor,
    offsets: torch.Tensor,
    actions: list[re.Match | None],
    executed: list[int],
    step_counts: torch.Tensor,
    *,
    pad_token_id: int,
    special_token_ids: list[int],
) -> QueryTokenSpans:
    """Project dispatched character spans using offsets from the response's own tokenization.

    All inputs are aligned to original batch rows. step_counts excludes this turn.
    Only tokens contained in the payload and overlapping the stripped Query
    can be credited. Special IDs and tokens crossing a search tag boundary are excluded.
    """
    n, width = response_ids.shape
    if offsets.shape != (n, width, 2) or step_counts.shape != (n,):
        raise ValueError("response, offset and search count shapes must agree")
    if len(actions) != n or len(executed) != n:
        raise ValueError("actions and execution flags must follow response rows")

    step_ids = response_ids.new_full((n, width), -1, dtype=torch.long)
    closing_columns = step_ids.new_full((n,), -1)
    special = set(special_token_ids) | {pad_token_id}
    for row, was_executed in enumerate(executed):
        action = actions[row]
        if not was_executed or action is None:
            continue
        bounds = _query_bounds(action)
        if bounds is None:
            continue
        body_start, body_end = action.span(2)
        query_start, query_end = bounds
        token_ids = response_ids[row].tolist()
        token_offsets = offsets[row].tolist()
        # A tag must be fully represented by visible tokens, including any
        # token whose offset straddles a tag boundary.
        tag_chars = set(range(action.start(), body_start)) | set(range(body_end, action.end()))
        closing_column = -1
        columns = []
        for col, (token, (start, end)) in enumerate(zip(token_ids, token_offsets)):
            if token == pad_token_id or start >= end:
                continue
            tag_chars.difference_update(range(max(start, action.start()), min(end, action.end())))
            if start < action.end() and body_end < end:
                closing_column = col
            if (
                token not in special
                and body_start <= start < end <= body_end
                and start < query_end
                and query_start < end
            ):
                columns.append(col)
        if not tag_chars and closing_column >= 0 and columns:
            closing_columns[row] = closing_column
            step_ids[row, columns] = step_counts[row].item()
    return QueryTokenSpans(step_ids, closing_columns)


def append_search_step_ids(
    previous: torch.Tensor,
    current: QueryTokenSpans | None,
    *,
    response_width: int,
    sorted_columns: torch.Tensor,
    keep_width: int,
) -> torch.Tensor:
    """Apply the response's exact compact-and-prefix map, dropping partial actions."""
    n, previous_width = previous.shape
    kept_columns = sorted_columns[:, :keep_width]
    if current is None:
        response_steps = previous.new_full((n, response_width), -1)
    else:
        closing = current.closing_columns
        retained = (kept_columns == (previous_width + closing).unsqueeze(1)).any(dim=1)
        response_steps = current.step_ids.masked_fill(~(retained & (closing >= 0)).unsqueeze(1), -1)
    # Observation and padding columns cannot become Query tokens.
    info_width = sorted_columns.shape[1] - previous_width - response_width
    info_steps = previous.new_full((n, info_width), -1)
    return torch.cat((previous, response_steps, info_steps), dim=1).gather(1, kept_columns)


@torch.no_grad()
def map_step_rewards_to_query_tokens(
    search_step_ids: torch.Tensor, evidence_rewards: EvidenceRewards
) -> torch.Tensor:
    """Look up each mapped Query token's L05.1 step reward without reducing or scaling it."""
    rewards = evidence_rewards.step_rewards
    valid = evidence_rewards.search_valid
    if search_step_ids.ndim != 2 or search_step_ids.dtype != torch.long:
        raise ValueError("search_step_ids must be a long tensor with shape [N, R]")
    if rewards.ndim != 2 or rewards.shape != valid.shape or rewards.shape[0] != search_step_ids.shape[0]:
        raise ValueError("evidence step rewards and validity must follow the same trajectory rows")
    if rewards.device != search_step_ids.device or valid.device != rewards.device:
        raise ValueError("search step IDs, rewards and validity must be on the same device")
    if (search_step_ids < -1).any() or (search_step_ids >= rewards.shape[1]).any():
        raise ValueError("search step ID is outside the evidence reward width")
    rows, columns = (search_step_ids >= 0).nonzero(as_tuple=True)
    steps = search_step_ids[rows, columns]
    if not valid[rows, steps].all():
        raise ValueError("search step ID points to an unexecuted evidence round")
    mapped = rewards.new_zeros(search_step_ids.shape)
    mapped[rows, columns] = rewards[rows, steps]
    return mapped

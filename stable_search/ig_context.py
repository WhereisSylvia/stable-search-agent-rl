"""Reconstruct D01 observations and select length-matched IG counterfactuals."""

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass

from stable_search.capture_rollouts import ACTION, format_document, format_observation, format_policy_prompt


ANSWER_PREFIX = "<answer>"


class InvalidTurn(ValueError):
    """An expected per-turn failure with a stable reason code."""


def archive_key(row):
    return row["data_source"], row["uid"], row["trajectory_id"]


def stable_key(key):
    return json.dumps(key, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class Observation:
    source: tuple
    document_ids: tuple
    payload: str
    tokens: int

    def provenance(self):
        source, uid, trajectory, turn = self.source
        return {"data_source": source, "question_id": uid, "trajectory_id": trajectory,
                "search_turn_id": turn, "document_ids": self.document_ids,
                "observation_chars": len(self.payload), "observation_tokens": self.tokens}


@dataclass(frozen=True)
class TurnContext:
    before_observation: str
    generation_start: int
    action: re.Match
    turn: int
    reached_limit: bool

    def with_observation(self, observation):
        return (self.before_observation
                + format_observation(observation.payload, reached_limit=self.reached_limit)
                + ANSWER_PREFIX)


def _payload(search):
    ids, docs = search["document_ids"], search.get("documents")
    if not ids and docs is None:
        return ""
    if docs is None:
        raise InvalidTurn("missing_actor_observation")
    if not isinstance(docs, list) or len(docs) != len(ids):
        raise InvalidTurn("observation_document_mismatch")
    parts = []
    for rank, (doc, doc_id) in enumerate(zip(docs, ids), 1):
        if (not isinstance(doc, dict) or doc.get("id") != doc_id or type(doc.get("id")) is not type(doc_id)
                or type(doc.get("rank", rank)) is not int or doc.get("rank", rank) != rank):
            raise InvalidTurn("observation_document_mismatch")
        if not isinstance(doc.get("model_text"), str):
            raise InvalidTurn("missing_actor_observation")
        parts.append(format_document(rank, doc["model_text"]))
    return "\n".join(parts)


def observation_pool(rows, tokenizer):
    """Index only archived observation text, independent of answers and target selection."""
    observations, failures = {}, {}
    lengths = {"": 0}
    for row in sorted(rows, key=lambda item: stable_key(archive_key(item))):
        for turn, search in enumerate(row["searches"]):
            key = (*archive_key(row), turn)
            try:
                payload = _payload(search)
            except InvalidTurn as exc:
                failures[key] = str(exc)
                continue
            if payload not in lengths:
                lengths[payload] = len(tokenizer(payload, add_special_tokens=False, verbose=False)["input_ids"])
            observations[key] = Observation(key, tuple(search["document_ids"]), payload, lengths[payload])
    return observations, failures


def _archived_action(row, turn):
    search, generated = row["searches"][turn], row.get("generated_turns")
    if not isinstance(generated, list) or turn >= len(generated) or not isinstance(generated[turn], str):
        raise InvalidTurn("missing_generated_search")
    span = search.get("query_span")
    if span is None:
        raise InvalidTurn("missing_query_span")
    if not isinstance(span, dict) or any(type(span.get(key)) is not int for key in
                                         ("generated_turn", "start_char", "end_char")):
        raise InvalidTurn("invalid_query_span")
    action = ACTION.search(generated[turn])
    if action is None or action.group(1) != "search":
        raise InvalidTurn("archived_action_is_not_search")
    body = action.group(2)
    start = action.start(2) + len(body) - len(body.lstrip())
    end = start + len(body.strip())
    if (type(search.get("turn_id", turn)) is not int or search.get("turn_id", turn) != turn
            or (span["generated_turn"], span["start_char"], span["end_char"]) != (turn, start, end)
            or search["query"] != body.strip()):
        raise InvalidTurn("invalid_query_span")
    return action


def turn_contexts(row, question, tokenizer, observations, observation_failures, max_searches):
    """Yield each search prefix in order. The next generation is never read for this turn."""
    history = format_policy_prompt(tokenizer, question)
    prior_failure = False
    for turn, _ in enumerate(row["searches"]):
        if prior_failure:
            yield None, "invalid_search_history"
            continue
        key = (*archive_key(row), turn)
        try:
            action = _archived_action(row, turn)
            if key in observation_failures:
                raise InvalidTurn(observation_failures[key])
        except InvalidTurn as exc:
            prior_failure = True
            yield None, str(exc)
            continue
        before = history + action.string[:action.end()]
        reached_limit = turn + 1 == max_searches
        yield TurnContext(before, len(history), action, turn, reached_limit), None
        history = before + format_observation(observations[key].payload, reached_limit=reached_limit)


def sample_counterfactuals(real, pool, n, *, seed, length_ratio, length_slack):
    """Sample without replacement within a token-length window and no later hop."""
    window = max(length_slack, real.tokens * length_ratio)
    candidates = [
        item for item in pool.values()
        if item.source[:2] != real.source[:2] and item.source[3] <= real.source[3]
        and bool(item.payload) == bool(real.payload) and abs(item.tokens - real.tokens) <= window
    ]
    # Each target has its own seed so group selection and skip decisions
    # never perturb a different target.
    candidates.sort(key=lambda item: stable_key(item.source))
    rng = random.Random(stable_key((seed, *real.source)))
    rng.shuffle(candidates)
    by_question = defaultdict(dict)
    distinct = {}
    for item in candidates:
        # Distinct logged empty returns are genuine draws. Deduplicate nonempty text.
        key = item.payload or item.source
        distinct.setdefault(key, item)
        by_question[item.source[:2]].setdefault(key, item)
    if len(distinct) < n:
        return [], len(distinct)

    matched = {}

    def assign(question, visited):
        for key, item in by_question[question].items():
            if key in visited:
                continue
            visited.add(key)
            current = matched.get(key)
            if current is None or assign(current.source[:2], visited):
                matched[key] = item
                return True
        return False

    # Reassign shared text when another question has no alternative. Stop
    # once N distinct questions can supply mutually distinct observations.
    for question in by_question:
        assign(question, set())
        if len(matched) == n:
            break
    selected = list(matched.values())
    if len(selected) < n:
        selected.extend(item for key, item in distinct.items() if key not in matched)
    selected = selected[:n]
    rng.shuffle(selected)
    return selected, len(distinct)

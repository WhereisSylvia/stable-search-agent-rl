"""Analyze saved pre-training search rollouts on CPU."""

import argparse
import json
import math
from collections import Counter

import torch

from stable_search.credit_assignment import compute_evidence_advantage
from stable_search.evidence_mapping import audit_mapping, jsonl, load_questions, ratio, valid_id
from stable_search.evidence_reward import compute_evidence_rewards
from stable_search.group_utils import compute_group_reward_stats, group_by_uid
from stable_search.rollout_filter import filter_rollouts
from stable_search.visible_evidence import evidence_observations, status_counts


def _integer(value, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _pearson(xs, ys):
    if len(xs) < 2 or min(xs) == max(xs) or min(ys) == max(ys):
        return None
    dx, dy = _center(xs), _center(ys)
    numerator = math.fsum(x * y for x, y in zip(dx, dy))
    denominator = math.sqrt(math.fsum(x * x for x in dx) * math.fsum(y * y for y in dy))
    return max(-1.0, min(1.0, numerator / denominator))


def _center(values):
    offsets = [value - values[0] for value in values]
    mean = math.fsum(offsets) / len(offsets)
    return [value - mean for value in offsets]


def _rollout_shape(path, manifest):
    if manifest.get("type") != "manifest" or manifest.get("schema_version") != 1:
        raise ValueError(f"{path}: expected a version 1 rollout manifest on line 1")
    if manifest.get("kind") not in ("real", "simulated"):
        raise ValueError("manifest kind must be real or simulated")
    groups = _integer(manifest.get("groups"), 0, "groups")
    group_size = _integer(manifest.get("group_size"), 2, "group_size")
    max_rounds = _integer(manifest.get("max_search_rounds"), 0, "max_search_rounds")
    return groups, group_size, max_rounds


def _rollout_key(path, line, row, max_rounds, seen):
    uid, source, trajectory = row.get("uid"), row.get("data_source"), row.get("trajectory_id")
    if not (valid_id(uid) and valid_id(trajectory) and isinstance(source, str) and source.strip()):
        raise ValueError(f"{path}:{line}: invalid uid, data_source or trajectory_id")
    key = (source, uid, trajectory)
    if key in seen:
        raise ValueError(f"{path}:{line}: duplicate trajectory identity {key!r}")
    seen.add(key)
    em = row.get("answer_em")
    if type(em) is not int or em not in (0, 1):
        raise ValueError(f"{path}:{line}: answer_em must be integer 0 or 1")
    if "gold_document_ids" not in row:
        raise ValueError(f"{path}:{line}: gold_document_ids must be present (can be null)")
    gold = row["gold_document_ids"]
    if gold is not None and (not isinstance(gold, list) or not all(map(valid_id, gold))):
        raise ValueError(f"{path}:{line}: invalid gold_document_ids")
    searches = row.get("searches")
    if not isinstance(searches, list) or len(searches) > max_rounds:
        raise ValueError(f"{path}:{line}: invalid searches or max_search_rounds exceeded")
    for search in searches:
        if not isinstance(search, dict):
            raise ValueError(f"{path}:{line}: search must be an object")
        query, docs = search.get("query"), search.get("document_ids")
        if not isinstance(query, str) or not query.strip() or not isinstance(docs, list) or not all(map(valid_id, docs)):
            raise ValueError(f"{path}:{line}: invalid query or document_ids")
    return key


def _parse_rollouts(path):
    records = iter(jsonl(path))
    _, manifest = next(records, (None, {}))
    groups, group_size, max_rounds = _rollout_shape(path, manifest)
    records_out = []
    seen = set()
    for line, row in records:
        _rollout_key(path, line, row, max_rounds, seen)
        records_out.append(row)
    groups_found = group_by_uid(
        [row["uid"] for row in records_out],
        [row["data_source"] for row in records_out],
        expected_group_size=group_size,
    )
    if len(groups_found.keys) != groups:
        raise ValueError(f"expected {groups} groups, found {len(groups_found.keys)}")
    return manifest, records_out


def _search_metrics(rows, steps):
    counts = Counter()
    for row, increments in zip(rows, steps):
        queries, previous_docs = set(), set()
        for search, reward in zip(row["searches"], increments):
            query = " ".join(search["query"].casefold().split())
            docs = set(search["document_ids"])
            repeated_docs = docs & previous_docs
            counts["searches"] += 1
            counts["nonempty_searches"] += bool(docs)
            counts["repeated_queries"] += query in queries
            counts["searches_with_repeated_documents"] += bool(repeated_docs)
            counts["returned_documents"] += len(docs)
            counts["repeated_documents"] += len(repeated_docs)
            if reward is not None:
                counts["evidence_labeled_searches"] += 1
                counts["zero_gain_searches"] += reward == 0
            queries.add(query)
            previous_docs.update(docs)
    return {
        "searches": counts["searches"],
        "trajectories_with_search": sum(bool(row["searches"]) for row in rows),
        "mean_searches": ratio(counts["searches"], len(rows)),
        "nonempty_searches": counts["nonempty_searches"],
        "effective_search_ratio": ratio(counts["nonempty_searches"], counts["searches"]),
        "evidence_labeled_searches": counts["evidence_labeled_searches"],
        "zero_gain_searches": counts["zero_gain_searches"],
        "zero_gain_search_ratio": ratio(counts["zero_gain_searches"], counts["evidence_labeled_searches"]),
        "repeated_queries": counts["repeated_queries"],
        "repeat_query_ratio": ratio(counts["repeated_queries"], counts["searches"]),
        "searches_with_repeated_documents": counts["searches_with_repeated_documents"],
        "repeat_document_search_ratio": ratio(counts["searches_with_repeated_documents"], counts["searches"]),
        "returned_documents": counts["returned_documents"],
        "repeated_documents": counts["repeated_documents"],
        "repeat_document_ratio": ratio(counts["repeated_documents"], counts["returned_documents"]),
    }


def _evidence_metrics(answers, final, valid_rows, group_rows, valid_groups, evidence_variance, answer_max):
    raw_x = [x for x, valid in zip(final, valid_rows) if valid]
    raw_y = [y for y, valid in zip(answers, valid_rows) if valid]
    within_x, within_y = [], []
    variances, all_wrong_variances = [], []
    for i, rows in enumerate(group_rows):
        if not valid_groups[i]:
            continue
        xs, ys = [final[j] for j in rows], [answers[j] for j in rows]
        within_x.extend(_center(xs))
        within_y.extend(_center(ys))
        variances.append(evidence_variance[i])
        if answer_max[i] == 0:
            all_wrong_variances.append(evidence_variance[i])

    buckets = {}
    for name, low, high in (("zero", 0, 0), ("partial", 0, 1), ("full", 1, 1)):
        scores = [y for x, y in zip(raw_x, raw_y) if (x == low if low == high else low < x < high)]
        buckets[name] = {"trajectories": len(scores), "correct": sum(scores), "em": ratio(sum(scores), len(scores))}
    return {
        "valid_trajectories": len(raw_x),
        "invalid_trajectories": len(final) - len(raw_x),
        "valid_consistent_groups": sum(valid_groups),
        "mean_group_sample_variance": ratio(math.fsum(variances), len(variances)),
        "mean_all_wrong_group_sample_variance": ratio(math.fsum(all_wrong_variances), len(all_wrong_variances)),
        "pearson_recall_em": {"trajectories": len(raw_x), "r": _pearson(raw_x, raw_y)},
        "within_group_pearson_recall_em": {"trajectories": len(within_x), "r": _pearson(within_x, within_y)},
        "em_by_recall": buckets,
    }


def analyze_rollouts(path, *, mapping=None, rho=0.8, variance_threshold=1e-8):
    manifest, rows = _parse_rollouts(path)
    return analyze_rollout_rows(manifest, rows, mapping=mapping, rho=rho, variance_threshold=variance_threshold)


def analyze_rollout_rows(manifest, rows, *, rho=0.8, variance_threshold=1e-8, mapping=None, observations=None):
    if observations is None:
        observations = evidence_observations(manifest, rows, mapping)
    if observations is None:
        return _analyze_level(manifest, rows, rho, variance_threshold)
    fact = _analyze_level(manifest, rows, rho, variance_threshold, [item["fact"] for item in observations])
    title = _analyze_level(manifest, rows, rho, variance_threshold, [item["title"] for item in observations])
    fact["evidence_basis"] = "actor_visible_fact"
    fact["evidence_status"] = {level: status_counts(observations, level) for level in ("fact", "title")}
    fact["title_level"] = {key: title[key] for key in ("groups", "evidence", "search", "per_group")}
    return fact


def _analyze_level(manifest, rows, rho, variance_threshold, judgments=None):
    uids = [row["uid"] for row in rows]
    sources = [row["data_source"] for row in rows]
    if judgments is None:
        gold = [row["gold_document_ids"] for row in rows]
        retrieved = [[search["document_ids"] for search in row["searches"]] for row in rows]
    else:
        gold = [item["ids"] if item["status"] == "scored" else None for item in judgments]
        retrieved = [[step["hits"] or [] for step in item["rounds"]] for item in judgments]
    answers = [row["answer_em"] for row in rows]
    em = torch.tensor(answers, dtype=torch.float64, device="cpu")
    size = manifest["group_size"]
    evidence = compute_evidence_rewards(gold, retrieved, max_search_rounds=manifest["max_search_rounds"])
    credit = compute_evidence_advantage(
        uids, sources, em, evidence, gold, expected_group_size=size, variance_threshold=variance_threshold
    )
    stats = compute_group_reward_stats(credit.groups, em, correction=1)
    snr = filter_rollouts(
        {"answer_em": em}, {"uid": uids, "data_source": sources},
        strategy="snr", expected_group_size=size, reward_key="answer_em", rho=rho,
    )
    labels = [set(ids or ()) for ids in gold]
    valid_groups = [bool(labels[g[0]]) and all(labels[i] == labels[g[0]] for i in g) for g in credit.groups.rows]
    evidence_variance = credit.evidence_reward_variance.tolist()
    valid_rows = evidence.evidence_valid.tolist()
    steps = ([values if valid else [None] * len(values)
              for values, valid in zip(evidence.step_rewards.tolist(), valid_rows)] if judgments is None
             else [[step["gain"] for step in item["rounds"]] for item in judgments])
    all_correct = int((stats.minimum == 1).sum().item())
    kept = set(snr.selected_group_indices.tolist())
    recoverable_kept = sum(credit.recoverable_group_mask[i].item() for i in kept)
    snr_metrics = dict(snr.metrics)
    if not rows:
        snr_metrics.update(group_retained_ratio=None, trajectory_retained_ratio=None)
    snr_metrics.update(
        recoverable_groups_retained=recoverable_kept,
        recoverable_group_retained_ratio=ratio(recoverable_kept, credit.metrics["recoverable_groups"]),
    )
    return {
        "manifest": manifest,
        "variance_threshold": variance_threshold,
        "groups": {**credit.metrics, "all_correct_groups": all_correct,
                   "all_correct_ratio": ratio(all_correct, manifest["groups"])},
        "trajectories": len(rows),
        "correct_trajectories": sum(answers),
        "em": ratio(sum(answers), len(rows)),
        "evidence": _evidence_metrics(
            answers, evidence.final_rewards.tolist(), valid_rows, credit.groups.rows, valid_groups,
            evidence_variance, stats.maximum.tolist(),
        ),
        "snr": snr_metrics,
        "search": _search_metrics(rows, steps),
        "per_group": [
            {"data_source": key.data_source, "uid": key.uid, "answer_sample_variance": answer_var,
             "evidence_sample_variance": evidence_var if valid_groups[i] else None,
             "recoverable": credit.recoverable_group_mask[i].item(), "snr_retained": i in kept}
            for i, (key, answer_var, evidence_var) in enumerate(
                zip(credit.groups.keys, credit.answer_reward_variance.tolist(), evidence_variance)
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="run the historical D01.1 title-to-ID audit")
    audit.add_argument("--questions", required=True)
    audit.add_argument("--corpus", required=True)
    audit.add_argument("--corpus-id", help="pinned corpus revision, used by the capture command")
    analyze = commands.add_parser("analyze", help="recompute diagnostics from saved rollout JSONL")
    analyze.add_argument("--rollouts", required=True)
    analyze.add_argument("--mapping", help="D01.2 mapping.json from the full-corpus CPU audit")
    analyze.add_argument("--rho", type=float, default=0.8)
    analyze.add_argument("--variance-threshold", type=float, default=1e-8)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            result = audit_mapping(load_questions(args.questions), args.corpus)
            result["corpus_id"] = args.corpus_id
        else:
            mapping = None
            if args.mapping:
                with open(args.mapping, encoding="utf-8") as stream:
                    mapping = json.load(stream)
            result = analyze_rollouts(args.rollouts, mapping=mapping, rho=args.rho,
                                      variance_threshold=args.variance_threshold)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

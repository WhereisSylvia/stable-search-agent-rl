"""Recompute IG statistics and the N=1 versus N=3 comparison from saved scores."""

import math
from collections import Counter, defaultdict
from statistics import mean, stdev

from stable_search.diagnostic_rollout import _pearson
from stable_search.evidence_mapping import ratio
from stable_search.offline_metrics import _ranks


def information_gain(real, random_scores):
    return real - mean(random_scores), stdev(random_scores) if len(random_scores) > 1 else None


def _quantile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    left, right = math.floor(position), math.ceil(position)
    return sorted_values[left] + (sorted_values[right] - sorted_values[left]) * (position - left)


def _distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return dict(count=0, mean=None, sample_std=None, min=None, p10=None, p50=None, p90=None, max=None)
    return {"count": len(values), "mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None,
            "min": values[0], "p10": _quantile(values, .1), "p50": _quantile(values, .5),
            "p90": _quantile(values, .9), "max": values[-1]}


def _direction(value):
    return (value > 0) - (value < 0)


def _spearman(xs, ys):
    return _pearson(_ranks(xs), _ranks(ys))


def _group_hops(steps):
    aligned = defaultdict(list)
    for step in steps:
        aligned[step["data_source"], step["question_id"], step["search_turn_id"]].append(step)
    return aligned


def _n_comparison(scored):
    comparable = [step for step in scored if len(step["counterfactual_logprobs"]) >= 3]
    if not comparable:
        return {"comparable_steps": 0, "draws": []}
    triples = [(step["real_logprob"], step["counterfactual_logprobs"][:3]) for step in comparable]
    n3 = [information_gain(real, draws)[0] for real, draws in triples]
    aligned_indices = defaultdict(list)
    for i, step in enumerate(comparable):
        aligned_indices[step["data_source"], step["question_id"], step["search_turn_id"]].append(i)
    draws = []
    for draw in range(3):
        n1 = [real - controls[draw] for real, controls in triples]
        matching = sum(_direction(a) == _direction(b) for a, b in zip(n1, n3))
        within_group_hop = [_spearman([n1[i] for i in group], [n3[i] for i in group])
                            for group in aligned_indices.values()]
        draws.append({"donor_index": draw, "direction_matches": matching,
                      "direction_agreement": ratio(matching, len(n3)), "spearman": _spearman(n1, n3),
                      "within_question_hop_spearman": _distribution(within_group_hop)})
    return {"comparable_steps": len(n3), "draws": draws}


def _gold(scored):
    labeled = [step for step in scored if step["gold_evidence_gain"] is not None]
    gains = [step["gold_evidence_gain"] for step in labeled]
    ig = [step["raw_ig"] for step in labeled]
    positive = sum(gain > 0 for gain in gains)
    negative = len(labeled) - positive
    # Mann–Whitney statistic on tied, zero-based average ranks.
    positive_rank = math.fsum(rank for rank, gain in zip(_ranks(ig), gains) if gain > 0)
    auc = ratio(positive_rank - positive * (positive - 1) / 2, positive * negative)
    return {"labeled_steps": len(labeled), "positive_steps": positive, "negative_steps": negative,
            "pearson_ig_gain": _pearson(ig, gains), "auroc": auc,
            "ig_with_new_gold": _distribution(x for x, gain in zip(ig, gains) if gain > 0),
            "ig_without_new_gold": _distribution(x for x, gain in zip(ig, gains) if gain == 0)}


def _cohort_summary(steps):
    scored = [step for step in steps if step["status"] == "scored"]
    igs = [step["raw_ig"] for step in scored]
    failures = Counter(step["reason"] for step in steps if step["status"] != "scored")
    hops = _group_hops(steps)
    group_scores = [[step["raw_ig"] for step in group if step["status"] == "scored"] for group in hops.values()]
    comparable = [values for values in group_scores if len(values) >= 2]
    return {
        "attempted_steps": len(steps), "valid_steps": len(scored), "coverage": ratio(len(scored), len(steps)),
        "failure_counts": dict(failures), "ig": _distribution(igs),
        "ig_signs": {"positive": sum(x > 0 for x in igs), "negative": sum(x < 0 for x in igs),
                     "zero": sum(x == 0 for x in igs)},
        "random_baseline_sample_std": _distribution(step["random_logprob_std"] for step in scored),
        "gold_evidence": _gold(scored),
        "query_alignment": {"aligned_steps": sum(step["query_alignment"] == "aligned" for step in steps),
                            "unaligned_steps": sum(step["query_alignment"] == "not_l05_aligned" for step in steps)},
        "within_question_hop": {
            "observed_pairs": len(hops), "comparable_pairs": len(comparable),
            "sample_std": _distribution(stdev(values) for values in comparable),
            "range": _distribution(max(values) - min(values) for values in comparable),
        },
        "n1_vs_n3": _n_comparison(scored),
    }


def _checked_steps(groups, steps, n):
    expected = set()
    for group in groups:
        if not group["selected"]:
            continue
        for row in group["trajectories"]:
            for turn in range(row["search_count"]):
                key = group["data_source"], group["question_id"], row["trajectory_id"], turn
                expected.add(key)
    valid_steps = []
    for step in steps:
        key = step["data_source"], step["question_id"], step["trajectory_id"], step["search_turn_id"]
        if key not in expected:
            raise ValueError(f"unexpected or duplicate IG search step {key!r}")
        expected.remove(key)
        if step["status"] == "scored":
            real = step["real_logprob"]
            controls = step["counterfactual_logprobs"]
            if len(controls) != n or not all(type(x) in (int, float) and math.isfinite(x) and x <= 0
                                          for x in [real, *controls]):
                raise ValueError(f"invalid IG log probabilities for {key!r}")
            ig, std = information_gain(real, controls)
            step = {**step, "raw_ig": ig, "random_logprob_std": std}
        elif step["status"] != "invalid" or not step["reason"]:
            raise ValueError(f"missing IG failure status for {key!r}")
        valid_steps.append(step)
    if expected:
        raise ValueError(f"IG output is missing {len(expected)} selected search steps")
    return valid_steps


def summarize(groups, steps, config):
    steps = _checked_steps(groups, steps, config["n_counterfactuals"])
    all_types = Counter(row["group_type"] for row in groups)
    selected = [row for row in groups if row["selected"]]
    selected_types = Counter(row["group_type"] for row in selected)
    selected_trajectories = sum(len(row["trajectories"]) for row in selected)
    groups_with_search = sum(any(trajectory["search_count"] for trajectory in group["trajectories"])
                             for group in selected)
    trajectories_with_search = sum(trajectory["search_count"] > 0 for group in selected
                                   for trajectory in group["trajectories"])
    group_types = {(row["data_source"], row["question_id"]): row["group_type"] for row in selected}
    labeled_steps = defaultdict(list)
    for step in steps:
        labeled_steps[group_types[step["data_source"], step["question_id"]]].append(step)
    valid_group_keys = {(step["data_source"], step["question_id"]) for step in steps if step["status"] == "scored"}
    invalid_group_keys = {(step["data_source"], step["question_id"]) for step in steps if step["status"] != "scored"}
    return {
        "n_counterfactuals": config["n_counterfactuals"],
        "archive_groups": len(groups), "archive_group_types": dict(all_types),
        "all_wrong_group_ratio": ratio(all_types["all_wrong"], len(groups)),
        "selected_groups": len(selected), "selected_group_types": dict(selected_types),
        "selected_trajectories": selected_trajectories, "trajectories_with_search": trajectories_with_search,
        "groups_with_search": groups_with_search, "groups_with_valid_scores": len(valid_group_keys),
        "groups_with_all_searches_scored": len(valid_group_keys - invalid_group_keys),
        "overall": _cohort_summary(steps),
        "cohorts": {cohort: _cohort_summary(labeled_steps[cohort]) for cohort in ("all_wrong", "mixed")},
        "per_search_turn": [
            {"search_turn_id": turn, **_cohort_summary([step for step in steps if step["search_turn_id"] == turn]),
             "cohorts": {cohort: _cohort_summary([step for step in labeled_steps[cohort] if step["search_turn_id"] == turn])
                         for cohort in ("all_wrong", "mixed")}}
            for turn in range(config["rollout_manifest"]["max_search_rounds"])
        ],
        "cost": config["cost"],
    }

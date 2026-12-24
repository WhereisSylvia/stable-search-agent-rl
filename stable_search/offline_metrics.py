"""D02.2 diagnostics over saved D01 rows and optional D02.1 scores."""

import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from runpy import run_path

from stable_search.diagnostic_rollout import _center, _pearson, analyze_rollout_rows
from stable_search.evidence_mapping import ratio, valid_id
from stable_search.evidence_reward import compute_evidence_rewards
from stable_search.mapping_audit import SCHEMA_VERSION as EVIDENCE_MAPPING_VERSION
from stable_search.visible_evidence import evidence_observations
# Load the pure Search-R1 helper without initializing the veRL/Ray package.
normalize_answer = run_path(str(Path(__file__).resolve().parents[1] / "verl/utils/reward_score/qa_em.py"))["normalize_answer"]


def trajectory_key(row):
    return row["data_source"], row["uid"], row["trajectory_id"]


def score_index(report, manifest, rows):
    """Check that cached E5 scores refer to the same return positions."""
    if report is None:
        return {}
    if report["rollout_manifest"] != manifest:
        raise ValueError("E5 score manifest does not match the rollouts")
    index = {}
    for row in report["trajectories"]:
        key = trajectory_key(row)
        if key in index:
            raise ValueError("duplicate E5 trajectory identity")
        index[key] = row["searches"]
    if index.keys() != {trajectory_key(row) for row in rows}:
        raise ValueError("E5 trajectory identities do not match the rollouts")
    for row in rows:
        scored = index[trajectory_key(row)]
        if len(scored) != len(row["searches"]):
            raise ValueError("E5 search count does not match the rollouts")
        for actual, saved in zip(row["searches"], scored):
            docs = saved["documents"]
            ids = [doc["document_id"] for doc in docs]
            if not all(map(valid_id, ids)) or saved["query"] != actual["query"] or ids != actual["document_ids"]:
                raise ValueError("E5 return positions do not match the rollouts")
            for doc in docs:
                score = doc["score"]
                if score is not None and (type(score) not in (int, float) or not -1 <= score <= 1):
                    raise ValueError("E5 score must be null or finite in [-1, 1]")
    return index


def _token_f1(prediction, gold):
    pred, target = normalize_answer(prediction), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if pred in special or target in special:
        return float(pred == target)
    tokens, target_tokens = pred.split(), target.split()
    overlap = sum((Counter(tokens) & Counter(target_tokens)).values())
    return 2 * overlap / (len(tokens) + len(target_tokens)) if overlap else 0.0


def _answer_hit(text, answer_tokens):
    if text is None or not answer_tokens:
        return None
    tokens = normalize_answer(text).split()
    size = len(answer_tokens)
    return any(tokens[i:i + size] == answer_tokens for i in range(len(tokens) - size + 1))


def _any_hit(values):
    if any(value is True for value in values):
        return True
    return None if None in values else False


def _summary(values):
    valid = [value for value in values if value is not None]
    return {"count": len(valid), "total": len(values), "mean": ratio(math.fsum(valid), len(valid))}


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            ranks[i] = (start + end - 1) / 2
        start = end
    return ranks


def _ranking(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    counts = Counter(correct=0, incorrect=0, e5_tie=0)
    for (x, y), (u, v) in combinations(pairs, 2):
        if y == v:
            continue
        outcome = "e5_tie" if x == u else "correct" if (x > u) == (y > v) else "incorrect"
        counts[outcome] += 1
    x, y = zip(*pairs) if pairs else ([], [])
    return {"scored_items": len(pairs), "spearman": _pearson(_ranks(x), _ranks(y)), **counts}


def _aggregate_rankings(rankings):
    counts = {key: sum(row[key] for row in rankings) for key in ("correct", "incorrect", "e5_tie")}
    denominator = sum(counts.values())
    return {**counts, "scored_items": sum(row["scored_items"] for row in rankings), "comparable_pairs": denominator,
            "pairwise_accuracy": ratio(counts["correct"] + 0.5 * counts["e5_tie"], denominator),
            "spearman": _summary([row["spearman"] for row in rankings])}


def _trajectory(row, question, corpus, scored, evidence, index, bridge_ids, judgment):
    gold = set(row["gold_document_ids"] or ()) if judgment is None else set()
    covered, seen = set(), set()
    answer = question["answer"]
    answer_tokens = normalize_answer(answer).split()
    prediction = row.get("final_answer")
    f1 = _token_f1(prediction or "", answer) if "final_answer" in row else None
    counts = row.get("generated_token_counts")
    if counts is not None and (not isinstance(counts, list) or len(counts) != len(row.get("generated_turns", []))
                               or any(type(n) is not int or n < 0 for n in counts)):
        raise ValueError("invalid generated_token_counts")
    rounds = []
    bridge_matches = []
    for turn, search in enumerate(row["searches"]):
        archived = search.get("documents", [{} for _ in search["document_ids"]])
        scores = scored[turn]["documents"] if scored is not None else [{} for _ in archived]
        matches = gold.intersection(search["document_ids"])
        documents = []
        for rank, (doc_id, raw, score) in enumerate(zip(search["document_ids"], archived, scores), 1):
            doc = corpus.get(doc_id, {})
            text, visible = doc.get("contents"), raw.get("model_text")
            if judgment is None:
                gold_match = doc_id in gold if gold else None
                title_match = None
            else:
                gold_match = judgment["fact"]["rounds"][turn]["document_matches"][rank - 1]
                title_match = judgment["title"]["rounds"][turn]["document_matches"][rank - 1]
            bridge_match = None
            if bridge_ids:
                bridge_match = (doc_id in bridge_ids if judgment is None
                                else gold_match if doc_id in bridge_ids else False)
                bridge_matches.append(bridge_match)
            documents.append({"document_id": doc_id, "rank": rank, "title": doc.get("title"),
                              "contents": text, "model_text": visible,
                              "gold_match": gold_match, "title_match": title_match,
                              "bridge_match": bridge_match,
                              "repeated": doc_id in seen, "e5_score": score.get("score"),
                              "answer_hit": _answer_hit(text, answer_tokens),
                              "model_answer_hit": _answer_hit(visible, answer_tokens)})
            seen.add(doc_id)
        ids = list(dict.fromkeys(search["document_ids"]))
        valid_scores = [doc["e5_score"] for doc in documents if doc["e5_score"] is not None]
        query = search["query"]
        rounds.append({"turn_id": turn, "query": query, "query_span": search.get("query_span"),
                       "query_chars": len(query), "query_words": len(query.split()),
                       "gold_hit_ids": [doc_id for doc_id in ids if doc_id in matches] if gold else None,
                       "new_gold_ids": [doc_id for doc_id in ids if doc_id in matches - covered] if gold else None,
                       "cumulative_recall": evidence.cumulative_recall[index, turn].item() if gold else None,
                       "evidence_gain": evidence.step_rewards[index, turn].item() if gold else None,
                       "e5_max": max(valid_scores, default=None), "documents": documents,
                       "answer_hit": _any_hit([doc["answer_hit"] for doc in documents]) if answer_tokens else None,
                       "model_answer_hit": _any_hit([doc["model_answer_hit"] for doc in documents]) if answer_tokens else None})
        if judgment is not None:
            title, fact = (judgment[level]["rounds"][turn] for level in ("title", "fact"))
            rounds[-1].update(cumulative_recall=fact["recall"], evidence_gain=fact["gain"],
                              fact_hit_ids=fact["hits"], new_fact_ids=fact["new"],
                              title_hits=title["hits"], new_titles=title["new"],
                              cumulative_title_recall=title["recall"], title_gain=title["gain"])
        covered.update(matches)
    result = {"data_source": row["data_source"], "uid": row["uid"], "trajectory_id": row["trajectory_id"],
            "generated_turns": row.get("generated_turns"), "prediction": prediction, "em": row["answer_em"],
            "f1": f1, "termination": row.get("termination"),
            "anomaly": row["termination"] != "answer" if row.get("termination") is not None else None,
            "generated_tokens": sum(counts) if counts is not None else None,
            "search_count": len(rounds), "gold_recall": evidence.final_rewards[index].item() if gold else None,
            "e5_max": max((step["e5_max"] for step in rounds if step["e5_max"] is not None), default=None),
            "bridge_retrieved": _any_hit(bridge_matches) if bridge_ids else None, "searches": rounds}
    if judgment is not None:
        result.update(gold_recall=judgment["fact"]["recall"], title_recall=judgment["title"]["recall"],
                      fact_status=judgment["fact"]["status"], title_status=judgment["title"]["status"])
    return result


def summarize(manifest, rows, questions, corpus, scores, *, mapping=None, bridges=None, rho=0.8, threshold=1e-8):
    observations = evidence_observations(manifest, rows, mapping)
    baseline = analyze_rollout_rows(manifest, rows, rho=rho, variance_threshold=threshold, observations=observations)
    evidence = None if observations is not None else compute_evidence_rewards(
        [row["gold_document_ids"] for row in rows],
        [[search["document_ids"] for search in row["searches"]] for row in rows],
        max_search_rounds=manifest["max_search_rounds"],
    )
    indexed_scores = score_index(scores, manifest, rows)
    bridges = bridges or {}
    audited_ids = {}
    if mapping is not None and mapping["schema_version"] == EVIDENCE_MAPPING_VERSION:
        audited_ids = {
            item["uid"]: {part["document_id"] for fact in item["facts"] for match in fact["matches"] for part in match}
            for item in mapping["questions"]
        }
    trajectories = []
    by_group = defaultdict(list)
    bridge_pairs, gold_document_rankings = [], []
    all_rounds = []
    step_rankings = []
    for i, row in enumerate(rows):
        uid = row["uid"]
        bridge_ids = bridges.get(uid, set())
        judgment = observations[i] if observations is not None else None
        gold_ids = audited_ids.get(uid, set()) if audited_ids else set(row["gold_document_ids"] or ())
        if bridge_ids and (questions[uid].get("type") != "bridge"
                           or not bridge_ids <= gold_ids):
            raise ValueError(f"bridge labels for {uid!r} must be a subset of mapped Gold IDs for a bridge question")
        if judgment is not None and judgment["fact"]["ids"] is None:
            bridge_ids = set()
        item = _trajectory(row, questions[uid], corpus, indexed_scores.get(trajectory_key(row)),
                           evidence, i, bridge_ids, judgment)
        trajectories.append(item)
        by_group[(row["data_source"], uid)].append(item)
        steps = item["searches"]
        all_rounds.extend(steps)
        step_rankings.append(_ranking([step["e5_max"] for step in steps], [step["evidence_gain"] for step in steps]))
        for step in steps:
            unique = {doc["document_id"]: doc for doc in step["documents"]}.values()
            gold_document_rankings.append(_ranking(
                [doc["e5_score"] for doc in unique], [doc["gold_match"] for doc in unique]
            ))
            if bridge_ids:
                bridge_pairs.append(_ranking([doc["e5_score"] for doc in unique], [doc["bridge_match"] for doc in unique]))

    rankings, wrong_rankings = [], []
    mixed_gold, mixed_em = [], []
    mixed_e5, mixed_e5_em = [], []
    variances = Counter()
    for group in baseline["per_group"]:
        group_rows = by_group[group["data_source"], group["uid"]]
        ems = [row["em"] for row in group_rows]
        gold = [row["gold_recall"] for row in group_rows]
        all_wrong, all_correct = max(ems) == 0, min(ems) == 1
        group.update(all_wrong=all_wrong, all_correct=all_correct)
        variances[round(group["answer_sample_variance"], 12)] += 1
        valid = group["evidence_sample_variance"] is not None
        ranking = _ranking([row["e5_max"] for row in group_rows], gold) if valid else _ranking([], [])
        group["ranking"] = _aggregate_rankings([ranking])
        rankings.append(ranking)
        if all_wrong:
            wrong_rankings.append(ranking)
        if valid and not (all_wrong or all_correct):
            mixed_gold.extend(_center(gold))
            mixed_em.extend(_center(ems))
        if not (all_wrong or all_correct):
            scored_group = [(row["e5_max"], row["em"]) for row in group_rows if row["e5_max"] is not None]
            if scored_group and len({em for _, em in scored_group}) == 2:
                values, outcomes = zip(*scored_group)
                mixed_e5.extend(_center(values))
                mixed_e5_em.extend(_center(outcomes))

    archived_tokens = [row["generated_tokens"] for row in trajectories]
    scored_rows = [row for row in trajectories if row["e5_max"] is not None]
    baseline.update(
        reward_variance_distribution=[{"sample_variance": v, "groups": n} for v, n in sorted(variances.items())],
        mapping_coverage={"captured_groups": len(by_group),
                          "gold_consistent_groups": baseline["evidence"]["valid_consistent_groups"],
                          "gold_consistent_group_ratio": ratio(baseline["evidence"]["valid_consistent_groups"], len(by_group)),
                          "source_audit": mapping["metrics"] if mapping is not None else None},
        mixed_group_recall_em={"trajectories": len(mixed_em), "r": _pearson(mixed_gold, mixed_em)},
        e5_em={"overall": {"trajectories": len(scored_rows), "r": _pearson(
            [row["e5_max"] for row in scored_rows], [row["em"] for row in scored_rows],
        )}, "within_mixed_groups": {"trajectories": len(mixed_e5), "r": _pearson(mixed_e5, mixed_e5_em)}},
        e5_ranking={"within_groups": _aggregate_rankings(rankings),
                    "all_wrong_groups": _aggregate_rankings(wrong_rankings),
                    "within_trajectory_steps": _aggregate_rankings(step_rankings),
                    "within_round_documents": _aggregate_rankings(gold_document_rankings)},
        bridge={"annotated_questions": len(bridges),
                "retrieved": _summary([row["bridge_retrieved"] for row in trajectories]),
                "ranking": _aggregate_rankings(bridge_pairs)},
        per_round=[{"turn_id": t, "new_evidence_count": _summary([
            len(step.get("new_fact_ids", step["new_gold_ids"]))
            if step.get("new_fact_ids", step["new_gold_ids"]) is not None else None
            for step in all_rounds if step["turn_id"] == t
        ])} for t in range(manifest["max_search_rounds"])],
        response_f1=_summary([row["f1"] for row in trajectories]),
        answer_hit={"retrieved_rounds": _summary([step["answer_hit"] for step in all_rounds]),
                    "model_visible_rounds": _summary([step["model_answer_hit"] for step in all_rounds])},
        query_length={"characters": _summary([step["query_chars"] for step in all_rounds]),
                      "whitespace_words": _summary([step["query_words"] for step in all_rounds])},
        budget={"generated_tokens": sum(x for x in archived_tokens if x is not None) if any(
            x is not None for x in archived_tokens) else None,
                "trajectories_with_token_counts": sum(x is not None for x in archived_tokens),
                "token_count_unit": manifest.get("token_count_unit"), "retrieval_calls": len(all_rounds)},
    )
    return trajectories, baseline

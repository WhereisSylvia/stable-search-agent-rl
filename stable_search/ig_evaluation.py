"""Score archived D01 searches with counterfactual information gain."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from stable_search.diagnostic_rollout import _parse_rollouts
from stable_search.evidence_mapping import jsonl, load_questions, question_id, questions_digest
from stable_search.experiment_artifacts import _code_info, _read_json, _sha, _write_json, _write_jsonl
from stable_search.ig_analysis import information_gain, summarize
from stable_search.ig_context import (
    ANSWER_PREFIX, InvalidTurn, archive_key, observation_pool, sample_counterfactuals, stable_key, turn_contexts,
)
from stable_search.ig_scoring import encode_context, load_policy
from stable_search.visible_evidence import assess_trajectory, mapping_index


def _select_groups(rows, seed, all_wrong_groups, mixed_groups):
    grouped = defaultdict(list)
    for row in sorted(rows, key=lambda item: stable_key(archive_key(item))):
        grouped[archive_key(row)[:2]].append(row)
    groups, cohorts = [], defaultdict(list)
    for (source, uid), items in grouped.items():
        answers = {row["answer_em"] for row in items}
        group_type = "all_wrong" if answers == {0} else "all_correct" if answers == {1} else "mixed"
        group = {"data_source": source, "question_id": uid, "group_type": group_type, "selected": False,
                 "trajectories": [{"trajectory_id": row["trajectory_id"], "answer_em": row["answer_em"],
                                   "search_count": len(row["searches"])} for row in items]}
        groups.append(group)
        cohorts[group_type].append(group)
    selected_keys = set()
    for cohort, limit in (("all_wrong", all_wrong_groups), ("mixed", mixed_groups)):
        candidates = cohorts[cohort]
        rng = random.Random(stable_key((seed, cohort)))
        for group in rng.sample(candidates, min(limit, len(candidates))):
            group["selected"] = True
            selected_keys.add((group["data_source"], group["question_id"]))
    return groups, [row for key, items in grouped.items() if key in selected_keys for row in items]


def _gold_steps(row, audited, observation_failures):
    if audited is None:
        return [], "mapping_unavailable"
    if row["uid"] not in audited:
        return [], "not_audited"
    valid_prefix = []
    for turn, search in enumerate(row["searches"]):
        if (*archive_key(row), turn) in observation_failures:
            break
        valid_prefix.append(search)
    # assess_trajectory computes cumulative actor-visible hits using only the
    # observation history through each round. Ignore its final Recall here.
    fact = assess_trajectory({**row, "searches": valid_prefix}, audited[row["uid"]])["fact"]
    return fact["rounds"], "visibility_unknown" if fact["ids"] else "unmapped"


def _step_record(row, turn, n, gold, unavailable):
    gain = gold["gain"] if gold else None
    return {
        "data_source": row["data_source"], "question_id": row["uid"], "trajectory_id": row["trajectory_id"],
        "search_turn_id": turn, "status": "pending", "reason": None, "query_alignment": "not_evaluated",
        "query_token_count": None, "real_logprob": None, "counterfactual_logprobs": [None] * n,
        "raw_ig": None, "random_logprob_std": None, "real_context": None, "counterfactual_contexts": [],
        "eligible_counterfactuals": None, "gold_evidence_gain": gain,
        "gold_new_fact_count": len(gold["new"]) if gain is not None else None,
        "gold_status": "scored" if gain is not None else unavailable,
    }


def _invalid(record, reason):
    record.update(status="invalid", reason=reason)


def _encode_variant(tokenizer, turn, observation, answer, max_tokens, metadata, *, real):
    prefix = turn.with_observation(observation)
    metadata["context_chars"] = len(prefix)
    try:
        encoded = encode_context(tokenizer, prefix, answer, turn, align_query=real)
    except InvalidTurn as exc:
        return None, str(exc)
    metadata.update(context_tokens=encoded.context_tokens, answer_tokens=len(encoded.answer_ids),
                    teacher_forcing_input_tokens=len(encoded.ids) - 1)
    return encoded, "context_too_long" if len(encoded.ids) > max_tokens else None


def _prepare_step(record, turn, real, pool, tokenizer, answer, options):
    record["real_context"] = real.provenance()
    max_tokens = options["max_context_tokens"]
    real_encoding = {}
    encoded, failure = _encode_variant(tokenizer, turn, real, answer, max_tokens, real_encoding, real=True)
    record["real_context"].update(real_encoding)
    if encoded is not None:
        count = encoded.query_token_count
        record.update(query_token_count=count, query_alignment="aligned" if count else "not_l05_aligned")
    if failure:
        record["real_context"]["failure"] = failure
        _invalid(record, "real_" + failure)
        return []
    randoms, eligible = sample_counterfactuals(
        real, pool, options["n_counterfactuals"], seed=options["seed"], length_ratio=options["length_ratio"],
        length_slack=options["length_slack"],
    )
    record["eligible_counterfactuals"] = eligible
    if not randoms:
        _invalid(record, "insufficient_counterfactuals")
        return []
    record["counterfactual_contexts"] = [item.provenance() for item in randoms]
    variants = [encoded]
    errors = []
    encodings = {real.payload: (encoded, None, real_encoding)}
    for item, meta in zip(randoms, record["counterfactual_contexts"]):
        if item.payload not in encodings:
            encoding = {}
            result, variant_error = _encode_variant(tokenizer, turn, item, answer, max_tokens, encoding, real=False)
            encodings[item.payload] = result, variant_error, encoding
        candidate, failure, encoding = encodings[item.payload]
        meta.update(encoding)
        if not failure and candidate.answer_ids != encoded.answer_ids:
            failure = "answer_token_mismatch"
        if not failure and candidate.ids[:candidate.query_end] != encoded.ids[:encoded.query_end]:
            failure = "query_prefix_token_mismatch"
        if failure:
            meta["failure"] = failure
            errors.append(failure)
        variants.append(candidate)
    if errors:
        _invalid(record, "counterfactual_" + errors[0])
        return []
    # An identical canonical context has one model score, even when distinct
    # archived empty observations supply several genuine draws.
    unique = {}
    for slot, variant in enumerate(variants):
        _, slots = unique.setdefault(variant.ids, (variant, []))
        slots.append(slot)
    return list(unique.values())


def _score_batch(scorer, batch):
    scores = scorer.score([encoded for encoded, _, _ in batch])
    if len(scores) != len(batch):
        raise ValueError("policy scorer returned the wrong number of context scores")
    for (_, slots, record), (value, error) in zip(batch, scores):
        for slot in slots:
            if slot == 0:
                record["real_logprob"] = value
                meta = record["real_context"]
            else:
                record["counterfactual_logprobs"][slot - 1] = value
                meta = record["counterfactual_contexts"][slot - 1]
            if error:
                meta["failure"] = error
                _invalid(record, error)


def evaluate(manifest, rows, questions, tokenizer, scorer, options, *, audited=None):
    """Score a bounded stream of encoded variants and keep numeric results only."""
    groups, targets = _select_groups(rows, options["seed"], options["all_wrong_groups"], options["mixed_groups"])
    pool, observation_failures = observation_pool(rows, tokenizer)
    steps, batch = [], []
    for row in targets:
        question = questions[row["uid"]]
        if not row["searches"]:
            continue
        gold, gold_unavailable = _gold_steps(row, audited, observation_failures)
        question_text = question.get("question")
        valid_question = isinstance(question_text, str) and bool(question_text.strip())
        contexts = (turn_contexts(row, question_text, tokenizer, pool, observation_failures,
                                  manifest["max_search_rounds"]) if valid_question
                    else ((None, "missing_question_text") for _ in row["searches"]))
        for turn, (context, failure) in enumerate(contexts):
            record = _step_record(row, turn, options["n_counterfactuals"],
                                  gold[turn] if turn < len(gold) else None, gold_unavailable)
            steps.append(record)
            real = pool.get((*archive_key(row), turn))
            if failure:
                if real is not None:
                    record["real_context"] = real.provenance()
                _invalid(record, failure)
                continue
            prepared = _prepare_step(record, context, real, pool, tokenizer, question.get("answer"), options)
            batch.extend((encoded, slots, record) for encoded, slots in prepared)
            while len(batch) >= options["batch_size"]:
                _score_batch(scorer, batch[:options["batch_size"]])
                del batch[:options["batch_size"]]
    if batch:
        _score_batch(scorer, batch)
    for record in steps:
        if record["status"] == "pending":
            ig, std = information_gain(record["real_logprob"], record["counterfactual_logprobs"])
            record.update(status="scored", raw_ig=ig, random_logprob_std=std)
    return groups, steps


def _load_questions(path, manifest, rows):
    if manifest["kind"] == "real" and any(row["data_source"] != "hotpotqa" for row in rows):
        raise ValueError("real D02 scoring requires a single HotpotQA archive and question split")
    source = load_questions(path)
    digest = questions_digest(source)
    expected = manifest.get("questions_sha256")
    if (expected is not None or manifest["kind"] == "real") and digest != expected:
        raise ValueError("question digest does not match the rollout manifest")
    index = {question_id(row): row for row in source}
    if len(index) != len(source):
        raise ValueError("duplicate question ID")
    if any(row["uid"] not in index for row in rows):
        raise ValueError("question file does not cover the rollout UIDs")
    return index


def _validate_options(options):
    for name in ("n_counterfactuals", "batch_size", "max_context_tokens"):
        if type(options[name]) is not int or options[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("all_wrong_groups", "mixed_groups", "seed", "length_slack"):
        if type(options[name]) is not int or options[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if options["all_wrong_groups"] + options["mixed_groups"] == 0:
        raise ValueError("select at least one all-wrong or mixed group")
    if not math.isfinite(options["length_ratio"]) or not 0 <= options["length_ratio"] <= 1:
        raise ValueError("length_ratio must be in [0, 1]")


def run(*, rollouts, questions, policy_path, policy_revision, output, mapping=None, device="cuda", dtype="float16",
        n_counterfactuals=3, seed=42, all_wrong_groups=24, mixed_groups=0,
        length_ratio=.25, length_slack=16, batch_size=4, max_context_tokens=8192):
    options = {"n_counterfactuals": n_counterfactuals, "seed": seed, "all_wrong_groups": all_wrong_groups,
               "mixed_groups": mixed_groups, "length_ratio": length_ratio, "length_slack": length_slack,
               "batch_size": batch_size, "max_context_tokens": max_context_tokens}
    _validate_options(options)
    output = Path(output)
    output.mkdir(parents=True)
    with (output / "run.log").open("x", encoding="utf-8", buffering=1) as log:
        try:
            started = perf_counter()
            manifest, rows = _parse_rollouts(rollouts)
            if not policy_revision.strip() or manifest.get("model_revision") != policy_revision:
                raise ValueError("policy-revision must match the frozen Rollout Policy revision in the archive")
            question_index = _load_questions(questions, manifest, rows)
            audited = mapping_index(_read_json(mapping), manifest) if mapping is not None else None
            if mapping is not None and audited is None:
                raise ValueError("IG Gold analysis requires a D01.2 cross-version mapping cache")
            if torch.device(device).type == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable for the selected device")
            inputs = {name: {"path": str(Path(path).resolve()), "sha256": _sha(Path(path))}
                      for name, path in (("rollouts", rollouts), ("questions", questions), ("mapping", mapping))
                      if path is not None}
            checkpoint = Path(policy_path).resolve()
            log.write(f"validated {len(rows)} archived trajectories, policy revision {policy_revision}\n")
            model_start = perf_counter()
            tokenizer, scorer = load_policy(checkpoint, device=device, dtype=dtype)
            model_seconds = perf_counter() - model_start
            requested_max = options["max_context_tokens"]
            for limit in (manifest.get("max_context_tokens"), scorer.model_limit, tokenizer.model_max_length):
                if type(limit) is int and limit > 0:
                    options["max_context_tokens"] = min(options["max_context_tokens"], limit)
            config = {"schema_version": 1, **_code_info(), **options, "requested_max_context_tokens": requested_max,
                      "rollout_manifest": manifest, "inputs": inputs, "policy_path": str(checkpoint),
                      "policy_revision": policy_revision, "device": str(scorer.device), "dtype": dtype,
                      "tokenizer": type(tokenizer).__name__, "answer_prefix": ANSWER_PREFIX,
                      "sampler": "length_window_other_questions_up_to_current_hop",
                      "truncation": "skip_comparison_if_any_variant_exceeds_budget"}
            if scorer.device.type == "cuda":
                config.update(cuda_device_name=torch.cuda.get_device_name(scorer.device),
                              cuda_version=torch.version.cuda)
            _write_json(output / "config.json", config)
            scoring_start = perf_counter()
            scorer.reset_metrics()
            groups, steps = evaluate(manifest, rows, question_index, tokenizer, scorer, options, audited=audited)
            cost = {**scorer.metrics(), "input_validation_seconds": model_start - started,
                    "model_load_seconds": model_seconds, "evaluation_seconds": perf_counter() - scoring_start}
            _write_jsonl(output / "groups.jsonl", groups)
            _write_jsonl(output / "steps.jsonl", steps)
            config.update(cost=cost, result_sha256={name: _sha(output / name) for name in ("groups.jsonl", "steps.jsonl")})
            summary = summarize(groups, steps, config)
            _write_json(output / "config.json", config)
            _write_json(output / "summary.json", summary)
            log.write(f"finished IG evaluation: {summary['overall']['valid_steps']} / {len(steps)} steps scored\n")
            return summary
        except Exception as exc:
            log.write(f"failed: {exc}\n")
            raise


def analyze(directory):
    directory = Path(directory)
    config = _read_json(directory / "config.json")
    if config.get("schema_version") != 1:
        raise ValueError("unsupported IG result schema")
    items = []
    for name in ("groups.jsonl", "steps.jsonl"):
        if config.get("result_sha256", {}).get(name) != _sha(directory / name):
            raise ValueError(f"IG artifact checksum failed: {name}")
        items.append([row for _, row in jsonl(directory / name)])
    return summarize(*items, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_cli = commands.add_parser("run", help="score a complete D01 archive with a local frozen policy")
    for option in ("rollouts", "questions", "policy-path", "policy-revision", "output"):
        evaluate_cli.add_argument(f"--{option}", required=True)
    evaluate_cli.add_argument("--mapping", help="optional D01.2 Gold support mapping")
    evaluate_cli.add_argument("--device", default="cuda")
    evaluate_cli.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    for name, default in (("n-counterfactuals", 3), ("seed", 42), ("all-wrong-groups", 24), ("mixed-groups", 0),
                          ("length-slack", 16), ("batch-size", 4), ("max-context-tokens", 8192)):
        evaluate_cli.add_argument(f"--{name}", type=int, default=default)
    evaluate_cli.add_argument("--length-ratio", type=float, default=.25)
    analyze_cli = commands.add_parser("analyze", help="recompute statistics from saved numeric IG results")
    analyze_cli.add_argument("directory")
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        summary = run(**args) if command == "run" else analyze(**args)
    except (OSError, EOFError, ImportError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

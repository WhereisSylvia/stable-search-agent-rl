"""Audit HotpotQA support against a complete local Wiki-18 corpus on CPU."""

import argparse
import gzip
import hashlib
import heapq
import io
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from stable_search.evidence_mapping import (
    _title_key, jsonl, load_questions, question_id, questions_digest, quoted_passage, ratio, valid_id,
)


SCHEMA_VERSION = 2
NORMALIZATION = "nfc-whitespace-case-sensitive-v1"
CANDIDATE_LIMIT = 3
CANDIDATE_CHARS = 500
CANDIDATE_MIN_SCORE = 0.45
AMBIGUOUS = {"ambiguous_context_title", "ambiguous_casefold_title", "conflicting_corpus_title",
             "ambiguous_passage_order", "unverified_split_passage"}
SENTENCE_END = ".!?"
CLOSING_QUOTES = "\"'”’"


def body_key(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def body_digest(normalized):
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _context_index(context):
    if isinstance(context, dict):
        titles, sentences = context.get("title"), context.get("sentences")
        if isinstance(titles, list) and isinstance(sentences, list) and len(titles) == len(sentences):
            context = list(zip(titles, sentences))
    if not isinstance(context, list):
        return {}, "missing_context" if context is None else "malformed_context"
    index = defaultdict(list)
    for entry in context:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not _title_key(entry[0]):
            return {}, "malformed_context"
        index[_title_key(entry[0])].append(entry[1])
    return index, None


def _support(row):
    annotation = row.get("supporting_facts")
    if isinstance(annotation, dict):
        titles, indices = annotation.get("title"), annotation.get("sent_id")
        if isinstance(titles, list) and isinstance(indices, list) and len(titles) == len(indices):
            annotation = list(zip(titles, indices))
    if not isinstance(annotation, list) or not annotation:
        error = "missing_supporting_facts" if annotation is None or annotation == [] else "malformed_supporting_facts"
        return {}, [], error

    context, context_error = _context_index(row.get("context"))
    titles, facts, seen = {}, [], set()
    for item in annotation:
        raw_title, source_id = item if isinstance(item, (list, tuple)) and len(item) == 2 else (None, None)
        title = _title_key(raw_title)
        text = None
        if title:
            titles.setdefault(title, raw_title)
        if not title:
            error = "malformed_supporting_fact"
        elif type(source_id) is not int or source_id < 0:
            error = "invalid_sentence_id"
        elif context_error:
            error = context_error
        elif title not in context:
            error = "missing_context_title"
        else:
            articles = context[title]
            if len(articles) > 1 and any(article != articles[0] for article in articles[1:]):
                error = "ambiguous_context_title"
            elif not isinstance(articles[0], list):
                error = "malformed_context_sentences"
            elif source_id >= len(articles[0]):
                error = "sentence_id_out_of_range"
            else:
                text = articles[0][source_id]
                error = None if isinstance(text, str) and body_key(text) else "empty_or_invalid_support_text"
        # Count each distinct support sentence once per article. Keep failed annotations auditable.
        key = (title, body_key(text)) if error is None else None
        if key in seen:
            continue
        if key is not None:
            seen.add(key)
        facts.append({"fact_id": len(facts), "title": raw_title, "title_key": title,
                      "source_sentence_id": source_id, "text": text, "failure": error})
    return titles, facts, None


def _exact_spans(text, sentence):
    """Require an exact statement at a plausible sentence boundary."""
    terminal = tuple(SENTENCE_END)
    for match in re.finditer(re.escape(sentence), text):
        start, end = match.span()
        if start and (text[start - 1] != " " or not text[:start - 1].rstrip(CLOSING_QUOTES).endswith(terminal)):
            continue
        if end == len(text):
            yield start, end
        elif sentence.rstrip(CLOSING_QUOTES).endswith(terminal):
            if text[end] == " ":
                yield start, end
        elif text[end] in SENTENCE_END:
            # Include the terminator in the visible span, also distinguishing e.g. 4 from 4.5.
            boundary = end + 1
            if boundary == len(text) or text[boundary] == " ":
                yield start, boundary


def _locations(passages, sentence):
    # Only confidently ordered, consecutive, distinct chunks may supply a split sentence.
    positions = defaultdict(dict)
    for passage in passages:
        index = passage["passage_index"]
        if index is not None:
            positions[index].setdefault(passage["body"], passage)
    runs, run, previous = [], [], None
    for index, variants in sorted(positions.items()):
        if run and (index != previous + 1 or len(variants) != 1 or not next(iter(variants))):
            runs.append(run)
            run = []
        if len(variants) == 1 and next(iter(variants)):
            run.append(next(iter(variants.values())))
        previous = index
    if run:
        runs.append(run)

    matches, joined_lines = [], set()
    for run in runs:
        if len(run) < 2:
            continue
        offset, bounds = 0, []
        for passage in run:
            joined_lines.add(passage["line"])
            end = offset + len(passage["body"])
            bounds.append((offset, end, passage))
            offset = end + 1
        joined = " ".join(passage["body"] for passage in run)
        for start, end in _exact_spans(joined, sentence):
            parts = [_part(passage, max(0, start - left), min(right, end) - left)
                     for left, right, passage in bounds if left < end and right > start]
            if len({part["body_sha256"] for part in parts}) == len(parts):
                matches.append(parts)
    for passage in passages:
        if passage["line"] not in joined_lines:
            matches.extend([_part(passage, start, end)] for start, end in _exact_spans(passage["body"], sentence))
    return matches, any(len(variants) > 1 for variants in positions.values())


def _review_split(passages, sentence):
    """Look for an exact two-fragment join for inspection, with no order assumption."""
    for space in (match.start() for match in re.finditer(" ", sentence)):
        left, right = sentence[:space], sentence[space + 1:]
        tails = [p for p in passages if p["body"].endswith(left)]
        heads = [p for p in passages if p["body"].startswith(right)]
        for tail in tails:
            for head in heads:
                if tail["body_sha256"] == head["body_sha256"]:
                    continue
                joined = tail["body"] + " " + head["body"]
                expected_start = len(tail["body"]) - len(left)
                if any(start == expected_start for start, _ in _exact_spans(joined, sentence)):
                    return [tail["line"], head["line"]]
    return None


def _part(passage, start, end):
    return {"line": passage["line"], "document_id": passage["document_id"], "body_sha256": passage["body_sha256"],
            "start": start, "end": end}


def _review_candidates(passages, sentence):
    def scored():
        for passage in passages:
            for segment in re.split(r"(?<=[.!?]) ", passage["body"]):
                excerpt = segment[:CANDIDATE_CHARS]
                similarity = SequenceMatcher(None, sentence[:CANDIDATE_CHARS], excerpt, autojunk=False).ratio()
                if similarity >= CANDIDATE_MIN_SCORE:
                    yield {"line": passage["line"], "document_id": passage["document_id"],
                           "text": excerpt, "similarity": round(similarity, 4)}
    return heapq.nlargest(CANDIDATE_LIMIT, scored(), key=lambda candidate: candidate["similarity"])


def _scan(corpus, targets, save_passage):
    candidates = defaultdict(list)
    folds = defaultdict(set)
    conflicts = defaultdict(list)
    counters = Counter()
    target_id_content = defaultdict(set)
    digest = hashlib.sha256()
    for line, row in jsonl(corpus, digest=digest):
        explicit = _title_key(row.get("title"))
        header, body = quoted_passage(row.get("contents"))
        title = explicit or header
        doc_id, position = row.get("id"), row.get("passage_index")
        counters["corpus_rows"] += 1
        counters["corpus_rows_without_title"] += not title
        counters["corpus_rows_without_valid_id"] += not valid_id(doc_id)
        if explicit and header and explicit != header:
            counters["corpus_rows_with_conflicting_title"] += 1
            matching = [key for key in (explicit, header) if key.casefold() in targets]
            for key in matching:
                conflicts[key].append(line)
            if save_passage is not None and matching:
                save_passage({"line": line, "passage": row})
            continue
        if not title or title.casefold() not in targets:
            continue
        counters["target_passages"] += 1
        if save_passage is not None:
            save_passage({"line": line, "passage": row})
        body = body_key(body)
        body_sha256 = body_digest(body)
        if valid_id(doc_id):
            target_id_content[doc_id].add((title, body_sha256))
        counters["target_passages_with_order"] += type(position) is int and position >= 0
        counters["target_passages_without_body"] += not body
        folds[title.casefold()].add(title)
        candidates[title].append({
            "line": line, "document_id": doc_id if valid_id(doc_id) else None, "body": body,
            "body_sha256": body_sha256,
            "passage_index": position if type(position) is int and position >= 0 else None,
        })

    for title, passages in candidates.items():
        unique = {}
        for passage in passages:
            key = passage["body_sha256"], passage["passage_index"]
            unique.setdefault(key, passage)
        counters["duplicate_target_passages"] += len(passages) - len(unique)
        candidates[title] = list(unique.values())
    counters["conflicting_target_document_ids"] = sum(len(entries) > 1 for entries in target_id_content.values())
    return candidates, folds, conflicts, counters, digest.hexdigest()


def _title_result(title, candidates, folds, conflicts):
    if title in candidates:
        return None
    if title in conflicts:
        return "conflicting_corpus_title"
    variants = folds.get(title.casefold(), ())
    if len(variants) > 1:
        return "ambiguous_casefold_title"
    return "title_case_variant" if variants else "missing_title"


def _measure(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": ratio(numerator, denominator)}


def audit(questions, corpus, *, corpus_id, dataset_id, split, sample_size=None, seed=42, save_passage=None):
    """Map source sentences via a single corpus scan. Keep only target articles in memory."""
    ids = [question_id(row) for row in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate HotpotQA question ID")
    if sample_size is not None and not 0 < sample_size <= len(ids):
        raise ValueError("sample-size must be positive and no larger than the question source")
    selected = questions if sample_size is None else random.Random(seed).sample(questions, sample_size)
    support = [_support(row) for row in selected]
    targets = {title.casefold() for titles, _, _ in support for title in titles}
    candidates, folds, conflicts, counts, corpus_digest = _scan(corpus, targets, save_passage)
    records, title_failures, fact_failures, question_failures = [], Counter(), Counter(), Counter()
    resolved_facts = {}
    for row, (titles, facts, annotation_error) in zip(selected, support):
        uid = question_id(row)
        title_records = []
        for key, title in titles.items():
            failure = _title_result(key, candidates, folds, conflicts)
            passages = candidates.get(key, ())
            variants = folds.get(key.casefold(), ())
            lines = [p["line"] for p in passages] or conflicts.get(key) or [
                p["line"] for variant in sorted(variants) for p in candidates[variant]
            ]
            title_records.append({"title": title, "title_key": key, "passages": len(passages),
                                  "example_lines": lines[:CANDIDATE_LIMIT],
                                  "case_variants": sorted(variants - {key}) if variants else [], "failure": failure})
        by_key = {title["title_key"]: title for title in title_records}
        for fact in facts:
            fact.update(matches=[], review_candidates=[], review_split_lines=None)
            if fact["failure"]:
                continue
            key, sentence = fact["title_key"], body_key(fact["text"])
            if by_key[key]["failure"]:
                fact["failure"] = by_key[key]["failure"]
                continue
            passages = candidates[key]
            if (key, sentence) not in resolved_facts:
                matches, ambiguous = _locations(passages, sentence)
                split_lines = None
                if matches:
                    failure, review = None, []
                else:
                    split_lines = _review_split(passages, sentence)
                    if split_lines and ambiguous:
                        failure = "ambiguous_passage_order"
                    elif split_lines:
                        failure = "unverified_split_passage"
                    elif not any(p["body"] for p in passages):
                        failure = "missing_passage_body"
                    else:
                        failure = "no_exact_fact_in_corpus"
                    review = _review_candidates(passages, sentence)
                resolved_facts[key, sentence] = matches, failure, review, split_lines
            (fact["matches"], fact["failure"], fact["review_candidates"],
             fact["review_split_lines"]) = resolved_facts[key, sentence]

        failures = {item["failure"] for item in [*title_records, *facts] if item["failure"]}
        if annotation_error:
            failures.add(annotation_error)
        question_failures.update(failures)
        title_failures.update(item["failure"] for item in title_records if item["failure"])
        fact_failures.update(fact["failure"] for fact in facts if fact["failure"])
        counts["support_titles"] += len(title_records)
        counts["mapped_titles"] += sum(item["failure"] is None for item in title_records)
        counts["support_facts"] += len(facts)
        counts["mapped_facts"] += sum(fact["failure"] is None for fact in facts)
        counts["fully_mapped_questions"] += not failures
        counts["ambiguous_questions"] += bool(AMBIGUOUS & failures)
        records.append({"uid": uid, "question": row.get("question"), "titles": title_records, "facts": facts,
                        "failures": sorted(failures),
                        "status": "ambiguous" if AMBIGUOUS & failures else "failed" if failures else "mapped"})
    return {
        "schema_version": SCHEMA_VERSION, "corpus_id": corpus_id, "questions_sha256": questions_digest(questions),
        "config": {"dataset_id": dataset_id, "split": split, "corpus_jsonl_sha256": corpus_digest,
                   "source_questions": len(questions), "sample_size": sample_size, "seed": seed,
                   "selected_questions_sha256": questions_digest(selected),
                   "normalization": NORMALIZATION, "unicode_version": unicodedata.unidata_version,
                   "cross_passage_order": "explicit_consecutive_passage_index",
                   "candidate_limit": CANDIDATE_LIMIT, "candidate_chars": CANDIDATE_CHARS,
                   "candidate_min_score": CANDIDATE_MIN_SCORE},
        "metrics": {
            "title_mapping_rate": _measure(counts["mapped_titles"], counts["support_titles"]),
            "fact_mapping_rate": _measure(counts["mapped_facts"], counts["support_facts"]),
            "fully_mapped_question_rate": _measure(counts["fully_mapped_questions"], len(records)),
            "ambiguous_rate": _measure(counts["ambiguous_questions"], len(records)),
            "failure_counts": {"question": dict(question_failures), "title": dict(title_failures),
                               "fact": dict(fact_failures)},
            "corpus_rows": counts["corpus_rows"], "corpus_rows_without_title": counts["corpus_rows_without_title"],
            "corpus_rows_without_valid_id": counts["corpus_rows_without_valid_id"],
            "corpus_rows_with_conflicting_title": counts["corpus_rows_with_conflicting_title"],
            "target_passages": counts["target_passages"], "duplicate_target_passages": counts["duplicate_target_passages"],
            "target_passages_with_order": counts["target_passages_with_order"],
            "target_passages_without_body": counts["target_passages_without_body"],
            "conflicting_target_document_ids": counts["conflicting_target_document_ids"],
        },
        "questions": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "corpus", "dataset-id", "corpus-id", "split", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples-per-status", type=int, default=10)
    args = parser.parse_args()
    if args.examples_per_status < 0 or not 0 <= args.seed < 2**32:
        parser.error("invalid seed or examples-per-status")
    if not all(value.strip() for value in (args.dataset_id, args.corpus_id, args.split)):
        parser.error("provide nonempty dataset-id, corpus-id and split")

    output = Path(args.output)
    try:
        questions = load_questions(args.questions)
        output.mkdir(parents=True)
        with (output / "target_passages.jsonl.gz").open("xb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                    def save_passage(row):
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    result = audit(questions, args.corpus, corpus_id=args.corpus_id, dataset_id=args.dataset_id,
                                   split=args.split, sample_size=args.sample_size, seed=args.seed,
                                   save_passage=save_passage)
        samples = {status: [row for row in result["questions"] if row["status"] == status][:args.examples_per_status]
                   for status in ("mapped", "failed", "ambiguous")}
        report = {key: value for key, value in result.items() if key != "questions"}
        report["config"]["examples_per_status"] = args.examples_per_status
        for name, content in (("mapping.json", result), ("report.json", report), ("samples.json", samples)):
            with (output / name).open("x", encoding="utf-8") as stream:
                json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    except (OSError, EOFError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

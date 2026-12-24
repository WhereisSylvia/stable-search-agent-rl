"""Shared evidence I/O and historical D01.1 title-to-ID mapping."""

import gzip
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def jsonl(path, *, digest=None):
    """Stream (line number, object) from plain or gzip-compressed JSONL."""
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if digest is not None:
                digest.update(line.encode("utf-8"))
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield line_number, record


def load_questions(path):
    suffixes = Path(path).suffixes
    if suffixes[-1:] == [".json"] or suffixes[-2:] == [".json", ".gz"]:
        opener = gzip.open if suffixes[-1] == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            questions = json.load(stream)
        if not isinstance(questions, list) or any(not isinstance(row, dict) for row in questions):
            raise ValueError("HotpotQA JSON must contain a list of objects")
        return questions
    return [row for _, row in jsonl(path)]


def questions_digest(questions):
    canonical = json.dumps(questions, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def question_id(row):
    uid = row.get("_id", row.get("id"))
    if not valid_id(uid):
        raise ValueError("HotpotQA question needs a nonempty _id or id")
    return uid


def valid_id(value):
    return type(value) is int or isinstance(value, str) and bool(value.strip())


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _title_key(title):
    if not isinstance(title, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", title).replace("_", " ").split())


def _support_titles(annotation):
    if annotation is None or annotation == []:
        return None, "missing_supporting_facts"
    if isinstance(annotation, dict):
        titles, sentence_ids = annotation.get("title"), annotation.get("sent_id")
        if not isinstance(titles, list) or not isinstance(sentence_ids, list) or len(titles) != len(sentence_ids):
            return None, "malformed_supporting_facts"
        annotation = list(zip(titles, sentence_ids))
    if not isinstance(annotation, list):
        return None, "malformed_supporting_facts"
    if not annotation:
        return None, "missing_supporting_facts"
    titles = set()
    for fact in annotation:
        if not isinstance(fact, (list, tuple)) or len(fact) != 2:
            return None, "malformed_supporting_facts"
        title, sentence = fact
        key = _title_key(title)
        if not key or type(sentence) is not int or sentence < 0:
            return None, "malformed_supporting_facts"
        titles.add(key)
    return sorted(titles), None


def _corpus_title(row):
    title = row.get("title")
    if isinstance(title, str) and title.strip():
        return _title_key(title)
    # Search-R1 formats wiki-18 contents as a quoted title, newline, then passage.
    return quoted_passage(row.get("contents"))[0]


def quoted_passage(contents):
    """Split the Search-R1 wire format while preserving unheaded body text."""
    if not isinstance(contents, str):
        return "", ""
    header, separator, body = contents.partition("\n")
    header = header.rstrip("\r")
    if separator and len(header) >= 2 and header[0] == header[-1] == '"':
        return _title_key(header[1:-1]), body
    return "", contents


def audit_mapping(questions, corpus):
    """Keep candidate rows only, and reject partial, ambiguous or nonunique labels."""
    targets = {}
    counters = Counter()
    for question in questions:
        uid = question_id(question)
        if uid in targets:
            raise ValueError(f"duplicate HotpotQA question ID: {uid!r}")
        targets[uid] = _support_titles(question.get("supporting_facts"))

    folded_targets = {title.casefold() for titles, _ in targets.values() for title in titles or ()}
    candidates = defaultdict(dict)
    id_counts = Counter()
    for _, row in jsonl(corpus):
        counters["corpus_rows"] += 1
        title, doc_id = _corpus_title(row), row.get("id")
        counters["corpus_rows_without_title"] += not title
        counters["corpus_rows_without_valid_id"] += not valid_id(doc_id)
        if title.casefold() in folded_targets:
            # Only a single matching row can map. Bound memory even for heavily chunked titles.
            variants = candidates[title.casefold()]
            if title in variants:
                variants[title] = (False, None)
            else:
                variants[title] = (True, doc_id if valid_id(doc_id) else None)

    candidate_ids = {doc for variants in candidates.values() for _, doc in variants.values() if doc is not None}
    if candidate_ids:
        for _, row in jsonl(corpus):
            doc = row.get("id")
            if valid_id(doc) and doc in candidate_ids:
                id_counts[doc] += 1

    def resolve(title):
        variants = candidates.get(title.casefold())
        if not variants:
            return None, "missing_title"
        if title in variants:
            single, doc = variants[title]
        elif len(variants) == 1:
            single, doc = next(iter(variants.values()))
        else:
            return None, "ambiguous_casefold_title"
        if not single:
            return None, "ambiguous_title_rows"
        if doc is None:
            return None, "missing_document_id"
        if id_counts[doc] != 1:
            return None, "nonunique_document_id"
        return doc, None

    records = []
    question_failures = Counter()
    title_failures = Counter()
    for uid, (titles, error) in targets.items():
        support = []
        for title in titles or ():
            doc, reason = resolve(title)
            support.append({"title": title, "document_id": doc, "failure": reason})
            if reason:
                title_failures[reason] += 1
        failures = {item["failure"] for item in support if item["failure"]}
        if error:
            failures.add(error)
        question_failures.update(failures)
        if titles is not None:
            counters["questions_with_supporting_facts"] += 1
        counters["support_titles"] += len(support)
        counters["mapped_support_titles"] += sum(item["failure"] is None for item in support)
        gold = None if failures else list(dict.fromkeys(item["document_id"] for item in support))
        records.append({"uid": uid, "gold_document_ids": gold, "support": support, "failures": sorted(failures)})

    mapped = sum(row["gold_document_ids"] is not None for row in records)
    return {
        "schema_version": 1,
        "questions_sha256": questions_digest(questions),
        "metrics": {
            "questions": len(records),
            "questions_with_supporting_facts": counters["questions_with_supporting_facts"],
            "fully_mapped_questions": mapped,
            "question_coverage": ratio(mapped, len(records)),
            "annotated_question_coverage": ratio(mapped, counters["questions_with_supporting_facts"]),
            "support_titles": counters["support_titles"],
            "mapped_support_titles": counters["mapped_support_titles"],
            "title_coverage": ratio(counters["mapped_support_titles"], counters["support_titles"]),
            "question_failures": dict(question_failures),
            "title_failures": dict(title_failures),
            "corpus_rows": counters["corpus_rows"],
            "corpus_rows_without_title": counters["corpus_rows_without_title"],
            "corpus_rows_without_valid_id": counters["corpus_rows_without_valid_id"],
        },
        "questions": records,
    }

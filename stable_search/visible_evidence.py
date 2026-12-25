"""Evaluate mapped support using the exact observation archived by D01."""

from collections import Counter

from stable_search.evidence_mapping import _title_key, quoted_passage, ratio
from stable_search.mapping_audit import NORMALIZATION, SCHEMA_VERSION, body_digest, body_key


def mapping_index(mapping, manifest):
    if mapping is None or mapping.get("schema_version") == 1:
        return None
    if mapping.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported evidence mapping schema")
    config = mapping["config"]
    if (config["normalization"] != NORMALIZATION
            or mapping["questions_sha256"] != manifest.get("questions_sha256")
            or mapping["corpus_id"] != manifest.get("corpus_id")
            or manifest.get("dataset_split") not in (None, config["split"])):
        raise ValueError("mapping does not match the rollout questions, split, corpus or normalization")
    index = {question["uid"]: question for question in mapping["questions"]}
    if len(index) != len(mapping["questions"]):
        raise ValueError("duplicate question ID in evidence mapping")
    return index


def _visible(document):
    text = document.get("model_text")
    if not isinstance(text, str):
        return None, None, {}
    title, body = quoted_passage(text)
    contents = document.get("contents")
    full_title, full_body = quoted_passage(contents)
    if not isinstance(contents, str) or not contents.startswith(text):
        return title, None, {}
    provenance_title = full_title or _title_key(document.get("title"))
    full = body_key(full_body)
    key = (provenance_title, body_digest(full)) if provenance_title else None
    returned = {key: len(full)} if key is not None else {}
    if full_title and not title:
        # Even a complete header without its newline exposes no body.
        return (full_title if contents.startswith(text + "\n") else ""), {}, returned
    visible = body_key(body)
    # Only use the full archived body to identify a corpus witness. Require the
    # witness to fit in the visible prefix, including any needed terminator.
    if not full.startswith(visible):
        return title, None, {}
    return title, {key: len(visible)} if key is not None else {}, returned


def _fact_hits(facts, coverage, *, partial=False):
    hits = set()
    for fact in facts:
        if fact["failure"]:
            continue
        for witness in fact["matches"]:
            visible_parts = [coverage.get((fact["title_key"], part["body_sha256"]), 0) >= part["end"]
                             for part in witness]
            if (any(visible_parts) if partial else all(visible_parts)):
                hits.add(fact["fact_id"])
                break
    return hits


def _level(ids, records, *, missing_status):
    seen, rounds = set(), []
    previous, unknown = 0.0, False
    for hits, unobserved, docs in records:
        new = hits - seen
        seen.update(hits)
        unknown |= unobserved
        recall = ratio(len(seen), len(ids)) if ids and (not unknown or seen == ids) else None
        gain = recall - previous if recall is not None and previous is not None else None
        rounds.append({"hits": sorted(hits) if ids else None, "new": sorted(new) if gain is not None else None,
                       "recall": recall, "gain": gain, "document_matches": docs})
        previous = recall
    final = previous if ids else None
    status = missing_status if not ids else "visibility_unknown" if final is None else "scored"
    return {"ids": sorted(ids) if ids else None, "status": status, "recall": final, "rounds": rounds}


def assess_trajectory(row, question, *, missing_status="not_audited"):
    """Use unique support units. Record unknown visibility independently of corpus mapping."""
    titles = question["titles"] if question else []
    facts = question["facts"] if question else []
    title_ids = {item["title_key"] for item in titles if not item["failure"]}
    # A malformed fact without a title leaves the title denominator incomplete.
    title_mapped = bool(title_ids) and len(title_ids) == len(titles) and all(fact["title_key"] for fact in facts)
    fact_mapped = bool(facts) and all(not fact["failure"] for fact in facts)
    fact_ids = {fact["fact_id"] for fact in facts} if fact_mapped else set()
    if not title_mapped:
        title_ids.clear()

    coverage, returned_coverage, previous_facts = {}, {}, set()
    title_rounds, fact_rounds, retrieval_rounds = [], [], []
    for search in row["searches"]:
        docs = search.get("documents")
        if docs is None:
            docs = [{} for _ in search["document_ids"]]
        elif (not isinstance(docs, list) or len(docs) != len(search["document_ids"])
              or any(not isinstance(doc, dict) or doc.get("id") != doc_id
                     or type(doc.get("id")) is not type(doc_id)
                     for doc, doc_id in zip(docs, search["document_ids"]))):
            raise ValueError("archived documents must match returned IDs in order")
        title_hits, title_matches, fact_matches = set(), [], []
        round_coverage = {}
        unknown_title = unknown_fact = False
        for doc in docs:
            title, prefix, full_prefix = _visible(doc)
            unknown_title |= title is None
            unknown_fact |= prefix is None
            if title in title_ids:
                title_hits.add(title)
            title_matches.append(None if not title_mapped or title is None else title in title_ids)

            matches = None
            if fact_mapped and prefix is not None:
                matches = bool(_fact_hits(facts, prefix))
                if not matches and _fact_hits(facts, prefix, partial=True):
                    matches = None
            fact_matches.append(matches)
            for body, length in (prefix or {}).items():
                round_coverage[body] = max(length, round_coverage.get(body, 0))
                coverage[body] = max(length, coverage.get(body, 0))
            for body, length in full_prefix.items():
                returned_coverage[body] = max(length, returned_coverage.get(body, 0))
        covered_facts = _fact_hits(facts, coverage) if fact_mapped else set()
        round_facts = _fact_hits(facts, round_coverage) if fact_mapped else set()
        title_rounds.append((title_hits, unknown_title, title_matches))
        fact_rounds.append((round_facts | (covered_facts - previous_facts), unknown_fact, fact_matches))
        retrieval_rounds.append({
            "returned_documents": len(search["document_ids"]),
            "truncated_fact_ids": sorted(_fact_hits(facts, returned_coverage) - covered_facts)
            if fact_mapped else None,
        })
        previous_facts = covered_facts

    failure = "unmapped" if question else missing_status
    fact_level = _level(fact_ids, fact_rounds, missing_status=failure)
    for item, retrieval in zip(fact_level["rounds"], retrieval_rounds):
        item.update(retrieval)
    return {"title": _level(title_ids, title_rounds, missing_status=failure), "fact": fact_level}


def evidence_observations(manifest, rows, mapping=None):
    index = mapping_index(mapping, manifest)
    if index is None and manifest["kind"] == "simulated" and manifest.get("evidence_mapping_version") != SCHEMA_VERSION:
        return None
    missing = "not_audited" if index is not None else "mapping_unavailable"
    return [assess_trajectory(row, (index or {}).get(row["uid"]) if row["data_source"] == "hotpotqa" else None,
                              missing_status=missing) for row in rows]


def status_counts(observations, level):
    return dict(Counter(item[level]["status"] for item in observations))

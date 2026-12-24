"""Create, check, export and replay portable D01/D02 offline run directories."""

import argparse
import gzip
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import shutil
import subprocess
import sys
from collections import Counter
from time import perf_counter
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from stable_search.diagnostic_rollout import _parse_rollouts, _rollout_key, _rollout_shape
from stable_search.evidence_mapping import (
    _corpus_title, jsonl, load_questions, question_id, questions_digest, valid_id,
)
from stable_search.e5_relevance import E5Encoder, evaluate_rollouts
from stable_search.offline_metrics import summarize
from stable_search.visible_evidence import mapping_index

REQUIRED = {
    "config.json", "questions.json", "rollouts.jsonl", "documents.jsonl",
    "trajectory_scores.jsonl", "groups.jsonl", "summary.json", "run.log",
}
OPTIONAL = {"mapping.json", "bridge_labels.json", "e5_scores.json", "capture.log"}
INVENTORY = "integrity.json"


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inspect_rollouts(path):
    """Report group completeness of the readable prefix without scoring partial data."""
    records = iter(jsonl(path))
    _, manifest = next(records, (None, {}))
    expected, size, max_rounds = _rollout_shape(path, manifest)
    seen, counts, error = set(), Counter(), None
    try:
        for line, row in records:
            key = _rollout_key(path, line, row, max_rounds, seen)
            counts[key[:2]] += 1
    except (OSError, EOFError, ValueError) as exc:
        error = str(exc)
    groups = [{"data_source": key[0], "uid": key[1], "trajectories": n, "complete": n == size}
              for key, n in counts.items()]
    complete = sum(group["complete"] for group in groups)
    return {"expected_groups": expected, "group_size": size, "complete_groups": complete,
            "incomplete_groups": len(groups) - complete, "unseen_groups": max(0, expected - len(groups)),
            "readable_trajectories": sum(counts.values()), "fully_complete": error is None and complete == expected
            and len(groups) == expected, "read_error": error, "groups": groups}


def _archived_documents(rows, corpus_path):
    needed, documents = set(), {}
    for row in rows:
        turns = row.get("generated_turns")
        if turns is not None and (not isinstance(turns, list) or not all(isinstance(turn, str) for turn in turns)):
            raise ValueError("generated_turns must contain decoded strings")
        for turn, search in enumerate(row["searches"]):
            ids = search["document_ids"]
            needed.update(ids)
            if search.get("turn_id", turn) != turn:
                raise ValueError("search turn IDs must match chronological position")
            span = search.get("query_span")
            if span is not None:
                generation, start, end = (span[key] for key in ("generated_turn", "start_char", "end_char"))
                if (not all(type(value) is int for value in (generation, start, end)) or turns is None
                        or not 0 <= generation < len(turns) or not 0 <= start < end <= len(turns[generation])
                        or turns[generation][start:end] != search["query"]):
                    raise ValueError("query span does not match the archived generated response")
            if "documents" not in search:
                continue
            archived = search["documents"]
            if (not isinstance(archived, list) or any(not isinstance(doc, dict) or not valid_id(doc.get("id"))
                                                      for doc in archived)
                    or [doc["id"] for doc in archived] != ids):
                raise ValueError("archived documents must match returned IDs in order")
            for rank, doc in enumerate(archived, 1):
                if (doc.get("rank", rank) != rank or not isinstance(doc["contents"], str)
                        or (doc.get("model_text") is not None and not isinstance(doc["model_text"], str))):
                    raise ValueError("invalid archived document rank, contents or model_text")
                entry = {"id": doc["id"], "contents": doc["contents"],
                         "title": doc.get("title") or _corpus_title(doc) or None}
                previous = documents.setdefault(doc["id"], entry)
                if previous != entry:
                    raise ValueError(f"conflicting archived contents for {doc['id']!r}")
    missing = needed - documents.keys()
    if missing and corpus_path is not None:
        for _, doc in jsonl(corpus_path):
            doc_id = doc.get("id")
            if not valid_id(doc_id) or doc_id not in missing:
                continue
            if doc_id in documents:
                raise ValueError(f"ambiguous corpus ID {doc_id!r}")
            contents = doc.get("contents")
            if not isinstance(contents, str):
                contents = None
            documents[doc_id] = {"id": doc_id, "contents": contents, "title": _corpus_title(doc) or None}
    return documents


def _inputs(manifest, rows, path, mapping):
    source = load_questions(path)
    digest = questions_digest(source)
    expected = manifest.get("questions_sha256")
    if (expected is not None or manifest["kind"] == "real") and digest != expected:
        raise ValueError("question digest does not match the rollout manifest")
    if len({row["data_source"] for row in rows}) > 1:
        raise ValueError("HotpotQA artifacts require a single data source")
    selected = {row["uid"] for row in rows}
    questions = {}
    for row in source:
        uid = question_id(row)
        if uid in selected:
            if uid in questions:
                raise ValueError(f"duplicate question ID {uid!r}")
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("question", "answer")):
                raise ValueError(f"question {uid!r} is missing question text or gold answer")
            questions[uid] = row
    if questions.keys() != selected:
        raise ValueError("question source does not include every rollout UID")
    if mapping is not None and mapping_index(mapping, manifest) is None:
        if (mapping.get("schema_version") != 1 or mapping["questions_sha256"] != digest
                or mapping.get("corpus_id") != manifest.get("corpus_id")):
            raise ValueError("mapping does not match the rollout questions and corpus")
        labels = {row["uid"]: row["gold_document_ids"] for row in mapping["questions"]}
        if any(row["uid"] not in labels or set(labels[row["uid"]] or ()) != set(row["gold_document_ids"] or ())
               for row in rows):
            raise ValueError("mapping Gold IDs do not match the rollouts")
    return source, questions


def _bridge_ids(raw, questions):
    labels = {}
    for row in raw:
        uid, ids = row["uid"], row["bridge_document_ids"]
        if uid in labels or not isinstance(ids, list) or not ids or not all(map(valid_id, ids)):
            raise ValueError("bridge labels require unique UIDs and nonempty document ID lists")
        labels[uid] = set(ids)
    return {uid: ids for uid, ids in labels.items() if uid in questions}


def _sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_info():
    root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    sources = sorted((root / "stable_search").glob("*.py")) + [root / "verl/utils/reward_score/qa_em.py"]
    files = {str(path.relative_to(root)): _sha(path) for path in sources}
    libraries = {}
    for name in ("torch", "transformers"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return {"commit": head, "offline_source_sha256": files,
            "runtime": {"python": sys.version.split()[0], **libraries}}


def run(output, rollouts, questions, *, corpus=None, mapping=None, bridge_labels=None, saved_scores=None,
        encoder=None, encoder_path=None, encoder_revision=None, batch_size=32, rho=0.8, threshold=1e-8, capture_log=None,
        encoder_config=None):
    """Create an independent run; failures leave raw inputs and an inspectable log."""
    if sum(value is not None for value in (encoder, encoder_path, saved_scores)) > 1:
        raise ValueError("supply either an E5 encoder or saved scores")
    if encoder_path is not None:
        if not encoder_revision:
            raise ValueError("local E5 scoring needs --encoder-revision")
        encoder_config = {"device": "cpu", "max_length": 512, "load_source": str(Path(encoder_path).resolve())}
    output = Path(output)
    output.mkdir(parents=True)
    started = perf_counter()
    with (output / "run.log").open("x", encoding="utf-8", buffering=1) as log:
        log.write("started offline evaluation\n")
        try:
            # Keep the input bytes (decompressed if needed), even if the capture was interrupted.
            opener = gzip.open if Path(rollouts).suffix == ".gz" else open
            with opener(rollouts, "rb") as src, (output / "rollouts.jsonl").open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if capture_log is not None:
                shutil.copyfile(capture_log, output / "capture.log")
            raw_path = output / "rollouts.jsonl"
            manifest, rows = _parse_rollouts(raw_path)
            code = _code_info()
            config = {**code, "rollout_manifest": manifest, "e5_revision": encoder_revision,
                      "e5_mode": "saved_scores" if saved_scores else "encode" if encoder is not None or encoder_path else None,
                      "e5_config": encoder_config, "batch_size": batch_size, "rho": rho,
                      "gold_variance_threshold": threshold}
            _write_json(output / "config.json", config)

            mapping_data = _read_json(mapping) if mapping is not None else None
            source, questions_by_uid = _inputs(manifest, rows, questions, mapping_data)
            if mapping_data is not None:
                _write_json(output / "mapping.json", mapping_data)
            _write_json(output / "questions.json", source)
            documents = _archived_documents(rows, corpus)
            _write_jsonl(output / "documents.jsonl", documents.values())
            bridges = {}
            if bridge_labels is not None:
                raw_bridges = _read_json(bridge_labels)
                bridges = _bridge_ids(raw_bridges, questions_by_uid)
                _write_json(output / "bridge_labels.json", raw_bridges)
            log.write(f"validated {len(rows)} trajectories and archived {len(documents)} unique documents\n")

            scores, e5_seconds, load_seconds = None, None, None
            if saved_scores is not None:
                scores = _read_json(saved_scores)
            if encoder_path is not None:
                load_start = perf_counter()
                encoder = E5Encoder(encoder_path, max_length=encoder_config["max_length"])
                load_seconds = perf_counter() - load_start
            if encoder is not None:
                score_start = perf_counter()
                scores = evaluate_rollouts(raw_path, output / "questions.json", output / "documents.jsonl",
                                           encoder, batch_size=batch_size)
                e5_seconds = perf_counter() - score_start
            if scores is not None:
                _write_json(output / "e5_scores.json", scores)
            eval_start = perf_counter()
            trajectories, summary = summarize(manifest, rows, questions_by_uid, documents, scores,
                                              mapping=mapping_data, bridges=bridges, rho=rho, threshold=threshold)
            summary["timing_seconds"] = {"offline_preparation": eval_start - started - (e5_seconds or 0.0)
                                         - (load_seconds or 0.0), "e5_model_load": load_seconds,
                                         "e5_evaluation": e5_seconds, "statistics": perf_counter() - eval_start}
            _write_jsonl(output / "trajectory_scores.jsonl", trajectories)
            _write_jsonl(output / "groups.jsonl", summary.pop("per_group"))
            _write_json(output / "summary.json", summary)
            log.write("finished offline evaluation\n")
        except Exception as exc:
            log.write(f"failed: {exc}\n")
            raise
    files = {p.name: {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in output.iterdir()}
    _write_json(output / INVENTORY, {"schema_version": 1, "files": files})
    return summary


def verify(directory):
    directory = Path(directory)
    inventory_path = directory / INVENTORY
    if inventory_path.is_symlink() or not inventory_path.is_file():
        raise ValueError("missing or invalid integrity inventory")
    inventory = _read_json(inventory_path)
    files = inventory["files"]
    if (inventory["schema_version"] != 1 or not REQUIRED <= files.keys() <= REQUIRED | OPTIONAL
            or {path.name for path in directory.iterdir()} != files.keys() | {INVENTORY}):
        raise ValueError("invalid artifact inventory")
    for name, info in files.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != info["bytes"] or _sha(path) != info["sha256"]:
            raise ValueError(f"artifact checksum mismatch: {name}")
    manifest, rows = _parse_rollouts(directory / "rollouts.jsonl")
    return {"files": len(files), "groups": manifest["groups"], "trajectories": len(rows)}


def pack(directory, archive):
    directory = Path(directory)
    if Path(archive).resolve().parent == directory.resolve():
        raise ValueError("archive must be outside the run directory")
    verify(directory)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(directory.iterdir()):
            bundle.write(path, arcname=path.name)


def unpack(archive, directory):
    directory = Path(directory)
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if (not REQUIRED | {INVENTORY} <= set(names) <= REQUIRED | OPTIONAL | {INVENTORY}
                or len(names) != len(set(names))):
            raise ValueError("unexpected, duplicate, or missing archive members")
        directory.mkdir(parents=True)
        for name in names:
            with bundle.open(name) as src, (directory / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return verify(directory)


def replay(directory, output):
    verify(directory)
    base = Path(directory)
    optional = {arg: base / name for arg, name in {
        "mapping": "mapping.json", "bridge_labels": "bridge_labels.json", "saved_scores": "e5_scores.json",
        "capture_log": "capture.log",
    }.items() if (base / name).exists()}
    config = _read_json(base / "config.json")
    return run(output, base / "rollouts.jsonl", base / "questions.json", corpus=base / "documents.jsonl",
               rho=config["rho"], threshold=config["gold_variance_threshold"], batch_size=config["batch_size"],
               encoder_revision=config["e5_revision"], encoder_config=config["e5_config"], **optional)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("run")
    for arg in ("output", "rollouts", "questions"):
        evaluate.add_argument(f"--{arg}", required=True)
    for arg in ("corpus", "mapping", "bridge-labels", "saved-scores", "encoder-path", "encoder-revision", "capture-log"):
        evaluate.add_argument(f"--{arg}")
    evaluate.add_argument("--batch-size", type=int, default=32)
    evaluate.add_argument("--rho", type=float, default=0.8)
    evaluate.add_argument("--threshold", type=float, default=1e-8)
    for name, positional in (("inspect", ["rollouts"]), ("verify", ["directory"]),
                             ("pack", ["directory", "archive"]), ("unpack", ["archive", "directory"]),
                             ("replay", ["directory", "output"])):
        command = commands.add_parser(name)
        for arg in positional:
            command.add_argument(arg)
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "run":
            result = run(**args)
        else:
            action = {"inspect": inspect_rollouts, "verify": verify, "pack": pack, "unpack": unpack, "replay": replay}
            result = action[command](**({"path": args["rollouts"]} if command == "inspect" else args))
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

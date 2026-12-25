"""CPU fixtures for cross-version mapping and Actor-visible Gold diagnostics."""

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stable_search import capture_rollouts
from stable_search.diagnostic_rollout import analyze_rollouts
from stable_search.evidence_mapping import jsonl, questions_digest
from stable_search.experiment_artifacts import replay, run
from stable_search.mapping_audit import audit
from stable_search.visible_evidence import assess_trajectory
from tests.stable_search.test_diagnostic_rollout import _write_lines


def _document(doc_id, title, body, position=None):
    doc = {"id": doc_id, "contents": f'"{title}"\n{body}'}
    if position is not None:
        doc["passage_index"] = position
    return doc


def _question(uid, title, sentence):
    return {"_id": uid, "question": "What happened?", "answer": "yes",
            "context": [[title, ["An unrelated source sentence.", sentence]]],
            "supporting_facts": [[title, 1]]}


def _search(*docs):
    return {"query": "search", "document_ids": [doc["id"] for doc in docs], "documents": list(docs)}


def _visible(doc, text=None):
    return {**doc, "model_text": doc["contents"] if text is None else text}


class MappingAuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.corpus = self.root / "wiki.jsonl"
        self.source = self.root / "hotpot.json"
        self.first = _document("part-first", "Café (band)", "Other sentence. The band formed", 7)
        self.last = _document("part-last", "Café (band)", "in 1994. It toured France.", 8)
        self.duplicate = {**self.last, "id": "part-copy"}
        self.noise = _document("same-title", "Café (band)", "A concert is planned.")
        self.question = _question("band", "Cafe\u0301_(band)", "The band formed in 1994.")

    def _audit(self, questions, passages):
        _write_lines(self.corpus, passages)
        return audit(questions, self.corpus, dataset_id="hotpot-v1", corpus_id="wiki-test", split="dev")

    def test_resegmented_article_and_duplicate_passages_count_support_units(self):
        question = {**self.question}
        question["context"] = {"title": ["Café (band)"], "sentences": [
            ["The band formed in 1994.", "It toured France."]
        ]}
        question["supporting_facts"] = {"title": ["Café (band)"] * 3, "sent_id": [0, 1, 1]}
        result = self._audit([question], [self.last, self.noise, self.first, self.duplicate])
        metrics = result["metrics"]
        self.assertEqual(metrics["duplicate_target_passages"], 1)
        self.assertEqual(metrics["title_mapping_rate"], {"numerator": 1, "denominator": 1, "rate": 1})
        self.assertEqual(metrics["fact_mapping_rate"], {"numerator": 2, "denominator": 2, "rate": 1})
        self.assertEqual(metrics["fully_mapped_question_rate"]["rate"], 1)
        one, two = result["questions"][0]["facts"]
        self.assertEqual(one["source_sentence_id"], 0)
        self.assertEqual([p["document_id"] for p in one["matches"][0]], ["part-first", "part-last"])
        self.assertEqual([p["document_id"] for p in two["matches"][0]], ["part-last"])

    def test_changed_or_missing_body_is_never_accepted_by_similarity(self):
        questions = [
            _question("year", "Year", "It opened in 1994."),
            _question("negation", "Claim", "The witness was not in Oslo."),
            _question("nested", "Report", "The witness was in Oslo."),
            _question("number", "Count", "It then held 4"),
            _question("absent", "Missing", "Some evidence."),
            _question("no-body", "No body", "Some evidence."),
        ]
        passages = [
            _document(0, "Year", "It opened in 1995."),
            _document(1, "Claim", "The witness was in Oslo."),
            _document(2, "Report", "He denied that the witness was in Oslo."),
            _document(3, "Count", "It then held 4.5 units."),
            {"id": 4, "contents": "Some evidence."},
            {"id": 5, "title": "No body"},
        ]
        result = self._audit(questions, passages)
        self.assertEqual(result["metrics"]["title_mapping_rate"]["rate"], 5/6)
        self.assertEqual(result["metrics"]["fact_mapping_rate"]["rate"], 0)
        self.assertEqual(result["metrics"]["corpus_rows_without_title"], 1)
        self.assertEqual(result["metrics"]["failure_counts"]["fact"], {
            "no_exact_fact_in_corpus": 4, "missing_title": 1, "missing_passage_body": 1,
        })
        fact = result["questions"][0]["facts"][0]
        self.assertEqual(fact["review_candidates"][0]["text"], "It opened in 1995.")
        self.assertEqual(fact["matches"], [])

    def test_ambiguous_title_order_and_support_annotations_are_visible_in_audit(self):
        bad = {**_question("bad", "Café (band)", " It toured France."), "supporting_facts": [
            ["Café (band)", -1], ["Café (band)", True], ["Café (band)", 10], ["broken"],
        ]}
        dual = _question("dual", "Café (band)", "It toured France.")
        dual["context"].append(["Café (band)", ["Different sentences."]])
        other = _question("case", "alpha", "It toured France.")
        conflict = _question("conflict", "Actual", "It toured France.")
        unordered = _question("unordered", "Unordered", "The band formed in 1994.")
        corpus = [
            self.last, _document(101, "Alpha", "It toured France."), _document(102, "ALPHA", "It toured France."),
            {**_document(103, "Actual", "It toured France."), "title": "Disputed"},
            _document(104, "Unordered", "The band formed"), _document(105, "Unordered", "in 1994."),
        ]
        result = self._audit([bad, dual, other, conflict, unordered], corpus)
        self.assertEqual(result["metrics"]["ambiguous_rate"], {"numerator": 4, "denominator": 5, "rate": .8})
        rows = {item["uid"]: item for item in result["questions"]}
        self.assertEqual([fact["failure"] for fact in rows["bad"]["facts"]], [
            "invalid_sentence_id", "invalid_sentence_id", "sentence_id_out_of_range", "malformed_supporting_fact",
        ])
        self.assertEqual(rows["dual"]["failures"], ["ambiguous_context_title"])
        self.assertEqual(rows["case"]["titles"][0]["case_variants"], ["ALPHA", "Alpha"])
        self.assertEqual(rows["conflict"]["failures"], ["conflicting_corpus_title"])
        self.assertEqual(rows["unordered"]["facts"][0]["review_split_lines"], [5, 6])
        self.assertEqual(rows["unordered"]["facts"][0]["failure"], "unverified_split_passage")
        self.assertFalse(rows["unordered"]["facts"][0]["matches"])

    def test_conflicting_chunk_positions_and_mid_sentence_start_are_conservative(self):
        other_first = _document("other-first", "Café (band)", "They said", 7)
        q = _question("mid", "Café (band)", "in 1994.")
        ambiguous = self._audit([self.question], [self.first, self.last, other_first])
        self.assertEqual(ambiguous["questions"][0]["failures"], ["ambiguous_passage_order"])
        strict = self._audit([q], [self.first, self.last])
        self.assertEqual(strict["questions"][0]["failures"], ["no_exact_fact_in_corpus"])

    def test_actor_visible_truncation_cross_round_matching_and_no_id_shortcut(self):
        question = self._audit([self.question], [self.first, self.last, self.noise, self.duplicate])["questions"][0]
        short = _visible(self.last, '"Café (band)"\nin 199')
        substituted = _document(self.first["id"], "Café (band)", "The band formed in 1995.")
        row = {"searches": [
            _search(_visible(substituted), short),
            _search(_visible(self.first)),
            _search(_visible(self.duplicate, '"Café (band)"\nin 1994.')),
            _search(_visible(self.last)),
        ]}
        scores = assess_trajectory(row, question)
        self.assertEqual([step["recall"] for step in scores["title"]["rounds"]], [1, 1, 1, 1])
        self.assertEqual([step["recall"] for step in scores["fact"]["rounds"]], [0, 0, 1, 1])
        self.assertEqual([step["new"] for step in scores["fact"]["rounds"]], [[], [], [0], []])
        self.assertEqual([step["truncated_fact_ids"] for step in scores["fact"]["rounds"]], [[], [0], [], []])
        self.assertIsNone(scores["fact"]["rounds"][1]["document_matches"][0])
        self.assertFalse(scores["fact"]["rounds"][0]["document_matches"][0])

    def test_missing_visibility_and_unmapped_are_distinct_from_zero(self):
        result = self._audit([self.question, _question("absent", "Missing", "Some evidence.")],
                             [self.first, self.last, self.noise])
        mapped, missing = result["questions"]
        absent = {"searches": [_search(_visible(self.noise))]}
        legacy = {"searches": [{"query": "search", "document_ids": [self.first["id"]]}]}
        self.assertEqual(assess_trajectory(absent, mapped)["fact"]["recall"], 0)
        unknown = assess_trajectory(legacy, mapped)["fact"]
        self.assertEqual(unknown["status"], "visibility_unknown")
        self.assertIsNone(unknown["recall"])
        self.assertEqual(assess_trajectory(absent, missing)["fact"]["status"], "unmapped")
        self.assertIsNone(assess_trajectory(absent, missing)["fact"]["recall"])
        recovered = {"searches": [*legacy["searches"], _search(_visible(self.last), _visible(self.first))]}
        score = assess_trajectory(recovered, mapped)["fact"]
        self.assertEqual(score["recall"], 1)
        self.assertIsNone(score["rounds"][1]["gain"])

    def test_visible_body_and_visible_title_are_independent(self):
        question = _question("unheaded", "An article", "A long sentence.")
        unheaded = {"id": "p", "title": "An article", "contents": "A long sentence. It ends here."}
        audited = self._audit([question], [unheaded])["questions"][0]
        score = assess_trajectory({"searches": [_search(_visible(unheaded))]}, audited)
        self.assertEqual(score["fact"]["recall"], 1)
        self.assertEqual(score["title"]["recall"], 0)
        headed = _document("p", "An article", "A long sentence. It ends here.")
        audited = self._audit([question], [headed])["questions"][0]
        score = assess_trajectory({"searches": [_search(_visible(headed, '"An article"'))]}, audited)
        self.assertEqual(score["fact"]["recall"], 0)
        self.assertEqual(score["title"]["recall"], 1)
        self.assertEqual(score["fact"]["rounds"][0]["truncated_fact_ids"], [0])

    def test_cli_is_reproducible_with_gzip_and_without_site_packages(self):
        questions = [self.question, _question("fail", "Café (band)", "It toured Spain."),
                     _question("ambiguous", "my title", "Some evidence.")]
        self.source.write_text(json.dumps(questions), encoding="utf-8")
        raw = "".join(json.dumps(doc) + "\n" for doc in [
            self.first, self.last, self.noise, _document(1, "My title", "Some evidence."),
            _document(2, "MY TITLE", "Some evidence."), _document(3, "Outside", "Ignore."),
        ])
        corpus = self.root / "wiki.jsonl.gz"
        with gzip.open(corpus, "wt", encoding="utf-8") as stream:
            stream.write(raw)
        command = [sys.executable, "-B", "-S", "-m", "stable_search.mapping_audit",
                   "--questions", str(self.source), "--corpus", str(corpus), "--dataset-id", "fixture",
                   "--corpus-id", "wiki-test", "--split", "dev", "--sample-size", "3", "--output"]
        outputs = [self.root / "audit-1", self.root / "audit-2"]
        for output in outputs:
            completed = subprocess.run([*command, str(output)], check=True, capture_output=True, text=True,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(json.loads(completed.stdout)["corpus_rows"], 6)
        for item in outputs[0].iterdir():
            self.assertEqual(item.read_bytes(), (outputs[1] / item.name).read_bytes())
        report = json.loads((outputs[0] / "report.json").read_text())
        self.assertEqual(report["config"]["corpus_jsonl_sha256"], hashlib.sha256(raw.encode()).hexdigest())
        self.assertEqual(report["questions_sha256"], questions_digest(questions))
        targets = [row["passage"]["id"] for _, row in jsonl(outputs[0] / "target_passages.jsonl.gz")]
        self.assertEqual(targets, ["part-first", "part-last", "same-title", 1, 2])
        samples = json.loads((outputs[0] / "samples.json").read_text())
        self.assertEqual({status: rows[0]["uid"] for status, rows in samples.items()},
                         {"mapped": "band", "failed": "fail", "ambiguous": "ambiguous"})

    def test_d01_and_artifact_replay_exclude_unmapped_and_unknown_from_recovery(self):
        questions = [self.question, _question("unmapped", "Absent", "Fact."), {**self.question, "_id": "legacy"}]
        mapping = self._audit(questions, [self.first, self.last, self.noise])
        self.source.write_text(json.dumps(questions), encoding="utf-8")
        mapping_file = self.root / "mapping.json"
        mapping_file.write_text(json.dumps(mapping), encoding="utf-8")
        manifest = {"type": "manifest", "schema_version": 1, "kind": "real", "groups": 3, "group_size": 2,
                    "max_search_rounds": 1, "questions_sha256": questions_digest(questions), "dataset_split": "dev",
                    "corpus_id": "wiki-test", "evidence_mapping_version": 2}
        rows = []
        for question in questions:
            uid = question["_id"]
            for i in range(2):
                search = (_search(_visible(self.noise)) if not i
                          else _search(_visible(self.first), _visible(self.last)))
                if uid == "legacy" and i:
                    del search["documents"]
                rows.append({"data_source": "hotpotqa", "uid": uid, "trajectory_id": i, "answer_em": 0,
                             "gold_document_ids": [self.noise["id"]], "searches": [search]})
        rollouts = self.root / "rollouts.jsonl"
        _write_lines(rollouts, [manifest, *rows])
        diagnostics = analyze_rollouts(rollouts, mapping=mapping)
        self.assertEqual(diagnostics["groups"]["eligible_all_wrong_groups"], 1)
        self.assertEqual(diagnostics["groups"]["recoverable_groups"], 1)
        self.assertEqual(diagnostics["title_level"]["groups"]["recoverable_groups"], 0)
        self.assertEqual(diagnostics["evidence_status"]["fact"], {"scored": 3, "unmapped": 2, "visibility_unknown": 1})
        self.assertEqual(analyze_rollouts(rollouts)["evidence"]["valid_trajectories"], 0)
        with self.assertRaisesRegex(ValueError, "does not match"):
            analyze_rollouts(rollouts, mapping={**mapping, "corpus_id": "other-corpus"})

        output = self.root / "artifact"
        summary = run(output, rollouts, self.source, mapping=mapping_file)
        values = [row for _, row in jsonl(output / "trajectory_scores.jsonl")]
        self.assertEqual([row["gold_recall"] for row in values], [0, 1, None, None, 0, None])
        self.assertEqual(values[1]["searches"][0]["new_fact_ids"], [0])
        self.assertEqual(values[0]["searches"][0]["title_hits"], ["Café (band)"])
        self.assertIsNone(values[2]["searches"][0]["documents"][0]["gold_match"])
        replayed = replay(output, self.root / "replayed")
        self.assertEqual(summary["groups"], replayed["groups"])
        self.assertEqual(summary["evidence_status"], replayed["evidence_status"])

    def test_capture_accepts_v2_cache_without_exposing_gold_to_actor(self):
        questions = [{**self.question, "_id": f"q-{i}"} for i in range(8)]
        self.source.write_text(json.dumps(questions), encoding="utf-8")
        mapping = self._audit(questions, [self.first, self.last])
        mapping_file = self.root / "mapping.json"
        mapping_file.write_text(json.dumps(mapping), encoding="utf-8")
        rollouts = self.root / "captured.jsonl"
        arguments = [
            "capture_rollouts", "--profile", "local", "--questions", str(self.source), "--split", "dev",
            "--mapping", str(mapping_file), "--model-path", str(self.root), "--model-revision", "fixture",
            "--corpus-id", "wiki-test", "--index-id", "fixture", "--retriever-id", "fixture",
            "--retriever-url", "http://fixture/retrieve", "--output", str(rollouts),
        ]

        def generate(prompts):
            responses = []
            for prompt in prompts:
                self.assertNotIn("formed in 1994", prompt)
                if "\n<information>" in prompt:
                    self.assertIn("A concert is planned.", prompt)
                    responses.append(("<answer>yes</answer>", 4))
                else:
                    responses.append(("<search>band</search>", 4))
            return responses

        doc = _visible(self.noise)
        fake_reward = SimpleNamespace(em_check=lambda response, answer: int(response == answer))
        with (patch.object(sys, "argv", arguments),
              patch.dict(sys.modules, {"verl.utils.reward_score.qa_em": fake_reward}),
              patch.object(capture_rollouts, "_generator", return_value=(generate, capture_rollouts._prompt)),
              patch.object(capture_rollouts, "_retrieve",
                           return_value=[([doc["id"]], doc["model_text"], [doc])])):
            capture_rollouts.main()
        _, manifest = next(jsonl(rollouts))
        self.assertEqual(manifest["evidence_mapping_version"], 2)
        self.assertEqual(analyze_rollouts(rollouts, mapping=mapping)["evidence_status"]["fact"], {"scored": 32})


if __name__ == "__main__":
    unittest.main()

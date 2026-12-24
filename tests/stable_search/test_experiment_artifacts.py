"""CPU end-to-end tests for portable experiment runs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch

from stable_search.capture_rollouts import _retrieve, capture_batch
from stable_search.evidence_mapping import audit_mapping, jsonl, questions_digest
from stable_search.experiment_artifacts import inspect_rollouts, pack, replay, run, unpack, verify
from stable_search.offline_metrics import normalize_answer


class MockEncoder:
    def encode(self, texts):
        vectors = {"passage: City link": [0.8, 0.6], "passage: Said Alice": [1, 0],
                   "passage: Alice distractor": [0.6, 0.8]}
        return torch.tensor([vectors.get(text, [1, 0]) for text in texts], dtype=torch.float32)


def _fixture(root):
    docs = [{"id": "bridge", "title": "City", "contents": "City link"},
            {"id": "answer", "title": "Other", "contents": "Said Alice"},
            {"id": 7, "title": "Distractor", "contents": "Alice distractor"}]
    questions = [{"_id": uid, "question": f"Question {uid}?", "answer": "Alice",
                  "type": "bridge", "supporting_facts": [["City", 0], ["Other", 0]]}
                 for uid in ("wrong", "mixed", "correct")]
    questions_path = root / "questions.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    corpus_path = root / "corpus.jsonl"
    corpus_path.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    mapping = audit_mapping(questions, corpus_path)
    mapping["corpus_id"] = "test-corpus"
    mapping_path = root / "mapping.json"
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    labels = root / "bridges.json"
    labels.write_text(json.dumps([{"uid": "wrong", "bridge_document_ids": ["bridge"]}]), encoding="utf-8")

    def capture(uid, seed, outputs, hits):
        identity = {"uid": uid, "data_source": "hotpotqa", "trajectory_id": seed,
                    "gold_document_ids": ["bridge", "answer"]}
        batches = []
        for batch in hits:
            rows = [{**docs[i], "rank": rank, "model_text": docs[i]["contents"].split()[0]}
                    for rank, i in enumerate(batch, 1)]
            batches.append([([item["id"] for item in rows], " ".join(item["model_text"] for item in rows), rows)])
        return capture_batch(
            [("Prompt", identity, "Alice")],
            Mock(side_effect=[[(response, 2)] for response in outputs]),
            Mock(side_effect=batches), lambda x, y: int(normalize_answer(x) == normalize_answer(y)), archive=True,
        )[0]

    rows = [
        capture("wrong", 0, ["<search> q1 </search>", "<search>q2</search>", "<answer>Bob</answer>"],
                [[2], [0, 2]]),
        capture("wrong", 1, ["<search>q1</search>", "<answer>Bob</answer>"], [[2]]),
        capture("mixed", 0, ["<search>q3</search>", "<answer>Alice</answer>"], [[0, 1]]),
        capture("mixed", 1, ["<search>q1</search>", "<answer>Bob</answer>"], [[]]),
        capture("correct", 0, ["<answer>Alice</answer>"], []),
        capture("correct", 1, ["<answer>Alice</answer>"], []),
    ]
    manifest = {
        "type": "manifest", "schema_version": 1, "kind": "simulated", "seed": 42, "dataset_split": "fixture",
        "groups": 3, "group_size": 2, "max_search_rounds": 3, "questions_sha256": questions_digest(questions),
        "corpus_id": "test-corpus", "index_id": "test-index", "token_count_unit": "non_special_generated_token",
    }
    rollout_path = root / "capture.jsonl"
    rollout_path.write_text("".join(json.dumps(row) + "\n" for row in [manifest, *rows]), encoding="utf-8")
    return rollout_path, questions_path, mapping_path, labels


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rollouts, self.questions, self.mapping, self.labels = _fixture(self.root)

    def test_capture_score_export_and_replay_without_corpus(self):
        out = self.root / "run"
        stats = run(out, self.rollouts, self.questions, mapping=self.mapping, bridge_labels=self.labels,
                    encoder=MockEncoder(), encoder_revision="mock-v1", batch_size=2)
        self.assertEqual(stats["groups"]["all_wrong_ratio"], 1/3)
        self.assertEqual(stats["groups"]["all_correct_ratio"], 1/3)
        self.assertEqual(stats["groups"]["zero_variance_ratio"], 2/3)
        self.assertEqual(stats["reward_variance_distribution"], [
            {"sample_variance": 0.0, "groups": 2}, {"sample_variance": 0.5, "groups": 1},
        ])
        self.assertEqual(stats["mapping_coverage"]["source_audit"]["title_coverage"], 1)
        self.assertAlmostEqual(stats["mixed_group_recall_em"]["r"], 1)
        self.assertEqual(stats["e5_ranking"]["all_wrong_groups"]["pairwise_accuracy"], 1)
        self.assertEqual(stats["e5_ranking"]["all_wrong_groups"]["comparable_pairs"], 1)
        self.assertEqual(stats["e5_ranking"]["within_round_documents"]["pairwise_accuracy"], 1)
        self.assertEqual(stats["bridge"]["retrieved"]["mean"], 0.5)
        self.assertEqual(stats["bridge"]["ranking"]["pairwise_accuracy"], 1)
        self.assertEqual(stats["budget"]["generated_tokens"], 22)
        self.assertEqual(stats["budget"]["retrieval_calls"], 5)
        self.assertEqual(stats["search"]["repeated_documents"], 1)

        first = next(jsonl(out / "trajectory_scores.jsonl"))[1]
        initial, later = first["searches"]
        self.assertEqual(initial["query_span"], {"generated_turn": 0, "start_char": 9, "end_char": 11})
        self.assertEqual(later["new_gold_ids"], ["bridge"])
        self.assertEqual(later["evidence_gain"], 0.5)
        self.assertEqual(later["model_answer_hit"], True)
        self.assertEqual(later["documents"][1]["repeated"], True)
        self.assertEqual(verify(out)["trajectories"], 6)
        with self.assertRaisesRegex(ValueError, "outside"):
            pack(out, out / "bad.zip")
        archive = self.root / "transfer.zip"
        pack(out, archive)
        downloaded = self.root / "downloaded"
        unpack(archive, downloaded)
        restored = replay(downloaded, self.root / "replayed")
        self.assertIsNone(restored["timing_seconds"]["e5_evaluation"])
        self.assertEqual({k: v for k, v in restored.items() if k != "timing_seconds"},
                         {k: v for k, v in stats.items() if k != "timing_seconds"})

    def test_partial_and_tampered_artifacts_are_reported(self):
        lines = self.rollouts.read_text().splitlines(keepends=True)
        self.rollouts.write_text("".join(lines[:4]) + '{"uid":', encoding="utf-8")
        status = inspect_rollouts(self.rollouts)
        self.assertEqual((status["complete_groups"], status["incomplete_groups"]), (1, 1))
        self.assertEqual(status["readable_trajectories"], 3)
        self.assertFalse(status["fully_complete"])
        self.assertIsNotNone(status["read_error"])
        output = self.root / "partial"
        with self.assertRaises(ValueError):
            run(output, self.rollouts, self.questions)
        self.assertFalse((output / "integrity.json").exists())
        self.assertIn("failed:", (output / "run.log").read_text())
        self.rollouts.write_text("".join(lines), encoding="utf-8")
        output = self.root / "final"
        run(output, self.rollouts, self.questions)
        (output / "groups.jsonl").write_text("modified", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(output)

    def test_missing_legacy_metadata_and_alignment_validation(self):
        manifest, *rows = [row for _, row in jsonl(self.rollouts)]
        for row in rows:
            row.pop("generated_token_counts")
            for search in row["searches"]:
                search.pop("documents")
        self.rollouts.write_text("".join(json.dumps(row) + "\n" for row in [manifest, *rows]), encoding="utf-8")
        stats = run(self.root / "legacy", self.rollouts, self.questions)
        self.assertIsNone(stats["budget"]["generated_tokens"])
        self.assertIsNone(stats["mapping_coverage"]["source_audit"])
        self.assertEqual(stats["answer_hit"]["retrieved_rounds"], {"count": 1, "total": 5, "mean": 0.0})
        fallback = run(self.root / "legacy-with-corpus", self.rollouts, self.questions,
                       corpus=self.root / "corpus.jsonl")
        self.assertEqual(fallback["answer_hit"]["retrieved_rounds"]["count"], 5)
        self.assertEqual(fallback["answer_hit"]["model_visible_rounds"]["count"], 1)
        self.assertIsNone(stats["e5_ranking"]["all_wrong_groups"]["pairwise_accuracy"])
        rows[0]["searches"][0]["query_span"]["start_char"] = 0
        self.rollouts.write_text("".join(json.dumps(row) + "\n" for row in [manifest, *rows]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "query span"):
            run(self.root / "broken", self.rollouts, self.questions)

    def test_e5_misalignment_and_unsafe_zip_are_rejected(self):
        out = self.root / "run"
        run(out, self.rollouts, self.questions, encoder=MockEncoder(), encoder_revision="mock-v1")
        scores = json.loads((out / "e5_scores.json").read_text())
        scores["trajectories"][0]["searches"][0]["documents"][0]["document_id"] = "wrong position"
        misaligned = self.root / "misaligned.json"
        misaligned.write_text(json.dumps(scores), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "return positions"):
            run(self.root / "bad-score", self.rollouts, self.questions, saved_scores=misaligned)
        archive = self.root / "bad.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("../outside", "bad")
        with self.assertRaisesRegex(ValueError, "archive members"):
            unpack(archive, self.root / "extracted")
        self.assertFalse((self.root / "outside").exists())

    def test_retrieval_archives_full_and_clipped_text(self):
        text = "x" * 2000
        with patch("stable_search.capture_rollouts.urlopen") as urlopen:
            content = urlopen.return_value.__enter__.return_value
            content.read.return_value = json.dumps({"result": [[{"document": {"id": "doc", "contents": text}}]]})
            ids, formatted, docs = _retrieve("http://localhost/retrieve", ["query"], archive=True)[0]
        self.assertEqual(ids, ["doc"])
        self.assertEqual(docs[0]["contents"], text)
        self.assertEqual(formatted, "Doc 1: " + docs[0]["model_text"])
        self.assertEqual(len(docs[0]["model_text"]), 1600)

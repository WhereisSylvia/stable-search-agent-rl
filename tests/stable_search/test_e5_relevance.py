"""CPU checks for the offline E5 scorer and its local encoder adapter."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from stable_search.e5_relevance import E5Encoder, evaluate_rollouts
from stable_search.evidence_mapping import questions_digest


QUERY = "query: Question: Who is there? Answer: Alice"


class MockEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = {
            QUERY: [3.0, 4.0],
            "passage: exact": [6.0, 8.0],
            "passage: opposite": [-3.0, -4.0],
            "passage: nearby": [4.0, 0.0],
        }
        return torch.tensor([vectors[text] for text in texts])


class RelevanceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.rollouts = root / "rollouts.jsonl.gz"
        self.questions = root / "questions.json"
        self.corpus = root / "corpus.jsonl"
        self.question_rows = [{"_id": "q", "question": "Who is there?", "answer": "Alice"}]
        self.questions.write_text(json.dumps(self.question_rows), encoding="utf-8")
        self.write_corpus([
            {"id": 1, "contents": "exact"},
            {"id": "1", "contents": "opposite"},
            {"id": "same-text", "contents": "exact"},
            {"id": "near", "contents": "nearby"},
            {"id": "blank", "contents": " \n "},
        ])

    def write_corpus(self, rows):
        self.corpus.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def write_rollouts(self, trajectory_searches):
        manifest = {
            "type": "manifest", "schema_version": 1, "kind": "real",
            "groups": 1, "group_size": 2, "max_search_rounds": 3,
            "questions_sha256": questions_digest(self.question_rows),
        }
        with gzip.open(self.rollouts, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest) + "\n")
            for trajectory_id, searches in enumerate(trajectory_searches):
                row = {
                    "data_source": "hotpotqa", "uid": "q", "trajectory_id": trajectory_id,
                    "answer_em": 0, "gold_document_ids": None,
                    "searches": [{"query": "executed query", "document_ids": docs} for docs in searches],
                }
                stream.write(json.dumps(row) + "\n")

    def evaluate(self, encoder, **kwargs):
        return evaluate_rollouts(self.rollouts, self.questions, self.corpus, encoder, **kwargs)

    def test_cosine_batching_and_duplicate_positions(self):
        self.write_rollouts([[[1, "1", 1], ["near", "same-text"]], [["1", "near"]]])
        encoder = MockEncoder()
        result = self.evaluate(encoder, batch_size=2)
        self.assertEqual(encoder.calls, [[QUERY, "passage: exact"], ["passage: opposite", "passage: nearby"]])
        first, second = result["trajectories"]
        self.assertEqual([first["trajectory_id"], second["trajectory_id"]], [0, 1])
        self.assertEqual(first["searches"][0]["query"], "executed query")
        self.assertEqual([row["document_id"] for row in first["searches"][0]["documents"]], [1, "1", 1])
        for row, expected in zip(first["searches"][0]["documents"], [1, -1, 1]):
            self.assertAlmostEqual(row["score"], expected, places=6)
        self.assertAlmostEqual(first["searches"][1]["max_score"], 1, places=6)
        self.assertAlmostEqual(second["searches"][0]["max_score"], 0.6, places=6)
        self.assertEqual(result["document_counts"], {"scored": 7, "missing_document": 0, "invalid_document_text": 0})

    def test_empty_and_invalid_document_text_keep_missing_scores(self):
        self.write_rollouts([[[], ["missing", "blank"], ["1", "missing"]], []])
        result = self.evaluate(MockEncoder())
        first, second = result["trajectories"]
        self.assertEqual(first["searches"][0], {"query": "executed query", "documents": [], "max_score": None})
        self.assertIsNone(first["searches"][1]["max_score"])
        self.assertEqual(first["searches"][1]["documents"], [
            {"document_id": "missing", "score": None, "status": "missing_document"},
            {"document_id": "blank", "score": None, "status": "invalid_document_text"},
        ])
        self.assertAlmostEqual(first["searches"][2]["max_score"], -1, places=6)
        self.assertEqual(second["searches"], [])

    def test_skips_encoder_if_no_documents_can_be_scored(self):
        self.write_rollouts([[["missing"]], [[]]])
        encoder = MockEncoder()
        self.evaluate(encoder)
        self.assertEqual(encoder.calls, [])

    def test_rejects_wrong_question_snapshot_and_missing_question(self):
        self.write_rollouts([[[1]], []])
        self.questions.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "questions_sha256"):
            self.evaluate(MockEncoder())
        self.question_rows.clear()
        self.write_rollouts([[[1]], []])
        with self.assertRaisesRegex(ValueError, "missing .* question ID"):
            self.evaluate(MockEncoder())

    def test_rejects_blank_gold_answer_and_ambiguous_corpus_id(self):
        self.write_rollouts([[[1]], []])
        self.write_corpus([{"id": 1, "contents": "exact"}, {"id": 1, "contents": "opposite"}])
        with self.assertRaisesRegex(ValueError, "ambiguous corpus document ID"):
            self.evaluate(MockEncoder())
        self.question_rows[0]["answer"] = " "
        self.questions.write_text(json.dumps(self.question_rows), encoding="utf-8")
        self.write_rollouts([[[1]], []])
        with self.assertRaisesRegex(ValueError, "nonempty question and gold answer"):
            self.evaluate(MockEncoder())

    def test_rejects_bad_batches_and_invalid_encoder_output(self):
        self.write_rollouts([[[1]], []])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.evaluate(MockEncoder(), batch_size=True)
        for bad_output in (
            [[0.0, 0.0], [1.0, 0.0]], [[float("nan"), 1.0], [1.0, 0.0]],
            [[float("inf"), 1.0], [1.0, 0.0]], [[1.0, 0.0]], [[1, 0], [0, 1]], [1.0, 1.0],
        ):
            with self.subTest(output=bad_output), self.assertRaises(ValueError):
                self.evaluate(Mock(encode=Mock(return_value=bad_output)))
        encoder = Mock(encode=Mock(side_effect=[[[1.0, 0.0]], [[1.0, 0.0, 0.0]]]))
        with self.assertRaisesRegex(ValueError, "dimension changed"):
            self.evaluate(encoder, batch_size=1)


class EncoderTest(unittest.TestCase):
    def test_local_encoder_freezes_and_pools_unpadded_tokens(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1) * self.weight)

        tokenizer = Mock(return_value={
            "input_ids": torch.tensor([[2, 4, 100], [8, 99, 100]]),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
        })
        model = TinyModel()
        load_tokenizer = Mock(return_value=tokenizer)
        load_model = Mock(return_value=model)
        transformers = SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
            AutoModel=SimpleNamespace(from_pretrained=load_model),
        )
        with tempfile.TemporaryDirectory() as local, patch.dict("sys.modules", {"transformers": transformers}):
            encoder = E5Encoder(local, max_length=4)
            result = encoder.encode([QUERY, "passage: exact"])
            load_tokenizer.assert_called_once_with(local, local_files_only=True)
            load_model.assert_called_once_with(local, local_files_only=True)

        tokenizer.assert_called_once_with(
            [QUERY, "passage: exact"], padding=True, truncation=True, max_length=4, return_tensors="pt"
        )
        torch.testing.assert_close(result, torch.tensor([[3.0], [8.0]]))
        self.assertFalse(model.training)
        self.assertFalse(model.weight.requires_grad)
        self.assertFalse(result.requires_grad)

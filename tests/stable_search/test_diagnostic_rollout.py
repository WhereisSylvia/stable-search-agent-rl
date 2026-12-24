"""CPU checks for title mapping, persisted rollout metrics and capture contracts."""

import gzip
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from stable_search.capture_rollouts import MAX_SEARCHES, _retrieve, capture_batch
from stable_search.diagnostic_rollout import analyze_rollouts
from stable_search.evidence_mapping import audit_mapping, load_questions


def _row(uid, trajectory_id, em, gold, *searches):
    return {
        "data_source": "hotpotqa", "uid": uid, "trajectory_id": trajectory_id,
        "answer_em": em, "gold_document_ids": gold,
        "searches": [{"query": query, "document_ids": docs} for query, docs in searches],
    }


def simulated_rows():
    gold = ["a", "b"]
    return [
        _row("recoverable", 0, 0, gold, ("x", []), (" X ", ["noise"])),
        _row("recoverable", 1, 0, gold, ("a", ["a"]), ("b", ["a", "b", "b"]), ("c", ["b"])),
        _row("flat", 0, 0, gold, ("a", ["a"])),
        _row("flat", 1, 0, gold[::-1], ("a", ["a"])),
        _row("correct", 0, 1, gold, ("ab", ["a", "b"])),
        _row("correct", 1, 1, gold, ("ab", ["a", "b"])),
        _row("mixed", 0, 0, gold),
        _row("mixed", 1, 1, gold, ("a", ["a"])),
        _row("unlabeled", 0, 0, None, ("q", ["q"])),
        _row("unlabeled", 1, 0, []),
        _row("inconsistent", 0, 0, ["a"], ("a", ["a"])),
        _row("inconsistent", 1, 1, ["b"], ("a", ["a"])),
    ]


def _write_lines(path, rows):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def write_simulation(path, rows=None, group_count=6, search_rounds=3):
    manifest = {
        "type": "manifest", "schema_version": 1, "kind": "simulated", "groups": group_count,
        "group_size": 2, "max_search_rounds": search_rounds,
    }
    _write_lines(path, [manifest, *(simulated_rows() if rows is None else rows)])


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "rollouts.jsonl"

    def test_hand_calculated_metrics(self):
        write_simulation(self.path)
        result = analyze_rollouts(self.path)
        self.assertEqual(result["groups"], {
            "groups": 6, "zero_variance_groups": 4, "all_wrong_groups": 3,
            "all_correct_groups": 1, "eligible_all_wrong_groups": 2, "recoverable_groups": 1,
            "zero_variance_ratio": 4/6, "all_wrong_ratio": 3/6, "all_correct_ratio": 1/6,
            "recoverable_ratio": 1/6, "conditional_recoverable_ratio": 1/2,
        })
        self.assertEqual(result["em"], 4/12)
        evidence = result["evidence"]
        self.assertEqual(evidence["valid_trajectories"], 10)
        self.assertEqual(evidence["invalid_trajectories"], 2)
        self.assertEqual(evidence["valid_consistent_groups"], 4)
        self.assertEqual(evidence["mean_group_sample_variance"], 0.625/4)
        self.assertEqual(evidence["mean_all_wrong_group_sample_variance"], 0.5/2)
        self.assertEqual(evidence["pearson_recall_em"]["trajectories"], 10)
        self.assertAlmostEqual(evidence["pearson_recall_em"]["r"], 0.3/math.sqrt(4.14))
        self.assertEqual(evidence["within_group_pearson_recall_em"]["trajectories"], 8)
        self.assertAlmostEqual(evidence["within_group_pearson_recall_em"]["r"], 0.25/math.sqrt(0.625*0.5))
        self.assertEqual(evidence["em_by_recall"], {
            "zero": {"trajectories": 3, "correct": 1, "em": 1/3},
            "partial": {"trajectories": 3, "correct": 1, "em": 1/3},
            "full": {"trajectories": 4, "correct": 2, "em": 1/2},
        })
        self.assertEqual(result["search"], {
            "searches": 13, "trajectories_with_search": 10, "mean_searches": 13/12,
            "nonempty_searches": 12, "effective_search_ratio": 12/13,
            "evidence_labeled_searches": 12, "zero_gain_searches": 4, "zero_gain_search_ratio": 4/12,
            "repeated_queries": 1, "repeat_query_ratio": 1/13, "searches_with_repeated_documents": 2,
            "repeat_document_search_ratio": 2/13, "returned_documents": 15, "repeated_documents": 2,
            "repeat_document_ratio": 2/15,
        })
        snr = result["snr"]
        self.assertEqual(snr["groups_after"], 2)
        self.assertEqual(snr["trajectories_after"], 4)
        self.assertEqual(snr["group_retained_ratio"], 2/6)
        self.assertEqual(snr["trajectory_retained_ratio"], 4/12)
        self.assertEqual(snr["variance_retained_ratio"], 1)
        self.assertEqual(snr["recoverable_group_retained_ratio"], 0)
        by_uid = {row["uid"]: row for row in result["per_group"]}
        self.assertEqual(by_uid["recoverable"]["evidence_sample_variance"], 0.5)
        self.assertIsNone(by_uid["inconsistent"]["evidence_sample_variance"])

    def test_same_file_can_be_reanalyzed_with_other_threshold_and_rho(self):
        write_simulation(self.path)
        before = self.path.read_bytes()
        result = analyze_rollouts(self.path, rho=0.5, variance_threshold=0.5)
        self.assertEqual(result["groups"]["recoverable_groups"], 0)
        self.assertEqual(result["snr"]["groups_after"], 1)
        self.assertEqual(result["snr"]["variance_retained_ratio"], 0.5)
        self.assertIsNone(result["snr"]["recoverable_group_retained_ratio"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_namespaced_shuffled_trajectories(self):
        rows = simulated_rows()
        for row in rows:
            if row["uid"] == "mixed":
                row.update(data_source="another_source", uid="recoverable")
        random.Random(23).shuffle(rows)
        write_simulation(self.path, rows)
        result = analyze_rollouts(self.path)
        self.assertEqual(result["groups"]["recoverable_groups"], 1)
        self.assertEqual(result["search"]["zero_gain_searches"], 4)
        self.assertEqual({(row["data_source"], row["uid"]) for row in result["per_group"]
                          if row["snr_retained"]}, {("hotpotqa", "inconsistent"), ("another_source", "recoverable")})

    def test_empty_and_unannotated_denominators(self):
        write_simulation(self.path, [], group_count=0, search_rounds=0)
        result = analyze_rollouts(self.path)
        self.assertIsNone(result["groups"]["zero_variance_ratio"])
        self.assertIsNone(result["snr"]["group_retained_ratio"])
        self.assertIsNone(result["snr"]["trajectory_retained_ratio"])
        self.assertIsNone(result["search"]["mean_searches"])
        self.assertIsNone(result["search"]["effective_search_ratio"])
        self.assertIsNone(result["search"]["repeat_query_ratio"])
        self.assertIsNone(result["search"]["repeat_document_ratio"])
        self.assertIsNone(result["search"]["repeat_document_search_ratio"])
        self.assertIsNone(result["evidence"]["mean_group_sample_variance"])
        self.assertIsNone(result["evidence"]["mean_all_wrong_group_sample_variance"])
        self.assertIsNone(result["evidence"]["em_by_recall"]["zero"]["em"])
        rows = [_row("a", 0, 0, None, ("x", ["u"])), _row("a", 1, 0, [])]
        write_simulation(self.path, rows, group_count=1)
        result = analyze_rollouts(self.path)
        self.assertEqual(result["search"]["effective_search_ratio"], 1)
        self.assertIsNone(result["search"]["zero_gain_search_ratio"])
        self.assertIsNone(result["groups"]["conditional_recoverable_ratio"])
        self.assertEqual(result["snr"]["group_retained_ratio"], 0)
        self.assertIsNone(result["snr"]["variance_retained_ratio"])

    def test_undefined_correlations_for_constant_recall_or_em(self):
        for rows in [
            [_row("a", 0, 0, ["x"]), _row("a", 1, 1, ["x"])],
            [_row("a", 0, 0, ["x"]), _row("a", 1, 0, ["x"], ("x", ["x"]))],
            [_row("a", 0, 0, ["x"]), _row("a", 1, 1, None, ("x", ["x"]))],
        ]:
            with self.subTest(rows=rows):
                write_simulation(self.path, rows, group_count=1)
                evidence = analyze_rollouts(self.path)["evidence"]
                self.assertIsNone(evidence["pearson_recall_em"]["r"])
                self.assertIsNone(evidence["within_group_pearson_recall_em"]["r"])

    def test_invalid_or_incomplete_artifacts_are_rejected(self):
        cases = [
            (simulated_rows()[1:], "group size"),
            (simulated_rows()[2:], "expected 6 groups"),
            (simulated_rows() + simulated_rows()[:1], "duplicate trajectory"),
            ([{**simulated_rows()[0], "answer_em": True}, *simulated_rows()[1:]], "answer_em"),
            ([{**simulated_rows()[0], "searches": [{"query": "x"}]}, *simulated_rows()[1:]], "document_ids"),
        ]
        for rows, error in cases:
            with self.subTest(error=error):
                write_simulation(self.path, rows)
                with self.assertRaisesRegex(ValueError, error):
                    analyze_rollouts(self.path)


class MappingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_fixture_coverage_and_failure_reasons(self):
        corpus = self.root / "corpus.jsonl.gz"
        rows = [
            {"id": "p-17", "contents": '"New York"\nfirst passage'},
            {"id": 320, "title": "Café"},
            {"id": "c-1", "title": "Chunks"}, {"id": "c-2", "title": "Chunks"},
            {"id": "m-1", "title": "Mixed"}, {"id": "m-2", "title": "MIXED"},
            {"title": "No ID"}, {"id": "else"}, {"title": "Dup ID", "id": "same"},
            {"title": "Unrelated", "id": "same"},
        ]
        with gzip.open(corpus, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        questions = [
            {"_id": "full", "supporting_facts": [[" new_york ", 0], ["new york", 1], ["Cafe\u0301", 1]]},
            {"id": "partial", "supporting_facts": {"title": ["New York", "Missing"], "sent_id": [0, 1]}},
            {"id": "chunks", "supporting_facts": [["Chunks", 0]]},
            {"id": "case", "supporting_facts": [["mixed", 0]]},
            {"id": "missing_id", "supporting_facts": [["No ID", 0]]},
            {"id": "duplicate_id", "supporting_facts": [["Dup ID", 0]]},
            {"id": "bad_sentence", "supporting_facts": [["Café", -1]]},
            {"id": "missing_annotation"},
        ]
        source = self.root / "questions.json"
        source.write_text(json.dumps(questions))
        audit = audit_mapping(load_questions(source), corpus)
        metrics = audit["metrics"]
        self.assertEqual(metrics["question_coverage"], 1/8)
        self.assertEqual(metrics["annotated_question_coverage"], 1/6)
        self.assertEqual(metrics["title_coverage"], 3/8)
        self.assertEqual(metrics["corpus_rows"], 10)
        self.assertEqual(metrics["corpus_rows_without_title"], 1)
        self.assertEqual(metrics["corpus_rows_without_valid_id"], 1)
        self.assertEqual(metrics["question_failures"], dict.fromkeys(
            ("missing_title", "ambiguous_title_rows", "ambiguous_casefold_title", "missing_document_id",
             "nonunique_document_id", "malformed_supporting_facts", "missing_supporting_facts"), 1
        ))
        self.assertEqual(audit["questions"][0]["gold_document_ids"], [320, "p-17"])
        self.assertIsNone(audit["questions"][1]["gold_document_ids"])

    def test_actual_repository_example_has_document_ids(self):
        root = Path(__file__).resolve().parents[2]
        audit = audit_mapping([
            {"id": "example_yes", "supporting_facts": [["Evan Morris", 0], ["Horatio Hale", 1]]},
            {"id": "example_partial", "supporting_facts": [["Evan Morris", 0], ["D01 fixture absent title", 1]]},
        ], root / "example/corpus.jsonl")
        self.assertEqual(audit["questions"][0]["gold_document_ids"], ["0", "1"])
        self.assertEqual(audit["metrics"]["question_coverage"], 1/2)
        self.assertEqual(audit["metrics"]["title_coverage"], 3/4)

    def test_empty_mapping_has_undefined_coverage(self):
        path = self.root / "corpus.jsonl"
        path.touch()
        metrics = audit_mapping([], path)["metrics"]
        self.assertIsNone(metrics["question_coverage"])
        self.assertIsNone(metrics["annotated_question_coverage"])
        self.assertIsNone(metrics["title_coverage"])


class CaptureTest(unittest.TestCase):
    def test_capture_keeps_executed_actions_and_does_not_parse_observation_as_answer(self):
        specs = [("question", {"uid": i}, "correct") for i in range(3)]
        generate = MagicMock(side_effect=[
            ["<search>x</search>", "<answer>correct</answer>", "incomplete <answer>"],
            ["<search>y</search>"], ["<search>z</search>"], ["<search>unexecuted</search>"],
        ])
        retrieve = MagicMock(side_effect=[
            [(["id-1"], "<answer>correct</answer>")], [([], "")], [([4], "passage")]
        ])
        result = capture_batch(specs, generate, retrieve, lambda x, y: int(x == y))
        self.assertEqual([row["answer_em"] for row in result], [0, 1, 0])
        self.assertEqual([row["termination"] for row in result], ["search_limit", "answer", "invalid_or_truncated_action"])
        self.assertEqual(result[0]["searches"], [
            {"query": "x", "document_ids": ["id-1"]}, {"query": "y", "document_ids": []},
            {"query": "z", "document_ids": [4]},
        ])
        self.assertEqual(len(result[0]["generated_turns"]), MAX_SEARCHES + 1)
        self.assertEqual(retrieve.call_count, MAX_SEARCHES)
        self.assertIn("<information><answer>correct</answer></information>", generate.call_args_list[1].args[0][0])

    def test_retriever_ids_are_preserved_and_missing_ids_fail(self):
        results = [[{"document": {"id": "008", "contents": "passage"}, "score": 0.5}], []]
        with patch("stable_search.capture_rollouts.urlopen") as urlopen:
            response = urlopen.return_value.__enter__.return_value
            response.read.return_value = json.dumps({"result": results})
            self.assertEqual(_retrieve("http://localhost/retrieve", ["x", "y"]), [(["008"], "Doc 1: passage"), ([], "")])
            self.assertEqual(json.loads(urlopen.call_args.args[0].data)["queries"], ["x", "y"])
            del results[0][0]["document"]["id"]
            response.read.return_value = json.dumps({"result": results})
            with self.assertRaisesRegex(ValueError, "document.id"):
                _retrieve("http://localhost/retrieve", ["x", "y"])


if __name__ == "__main__":
    unittest.main()

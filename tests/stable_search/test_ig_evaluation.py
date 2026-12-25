"""CPU-only teacher forcing, counterfactual, and offline artifact tests."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from stable_search.capture_rollouts import capture_batch, format_policy_prompt
from stable_search.evidence_mapping import jsonl, questions_digest
from stable_search.ig_analysis import information_gain, summarize
from stable_search.ig_context import (
    Observation, archive_key, observation_pool, sample_counterfactuals, turn_contexts,
)
from stable_search.ig_evaluation import analyze, evaluate, run
from stable_search.ig_scoring import EncodedContext, PolicyScorer, encode_context
from stable_search.mapping_audit import audit
from tests.stable_search.test_diagnostic_rollout import _write_lines


class CharTokenizer:
    pad_token_id = 0
    all_special_ids = [0]
    model_max_length = 2048

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "User: " + messages[0]["content"] + "\nAssistant: "

    def __call__(self, text, *, add_special_tokens, verbose, return_offsets_mapping=False):
        assert not add_special_tokens
        output = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            output["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return output


class MergingTokenizer(CharTokenizer):
    def __call__(self, text, **options):
        output = super().__call__(text, **options)
        if text.endswith("<answer>Z"):
            output["input_ids"][-2:] = [777]
            if "offset_mapping" in output:
                output["offset_mapping"][-2:] = [(len(text) - 2, len(text))]
        return output


class CausalBackbone(torch.nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(scale, dtype=torch.float32))
        self.inputs = []

    def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
        assert torch.is_inference_mode_enabled() and not self.training and not self.scale.requires_grad
        assert not use_cache and return_dict
        self.inputs.append((input_ids.tolist(), attention_mask.tolist()))
        return SimpleNamespace(last_hidden_state=(input_ids * attention_mask).float().cumsum(dim=1)[..., None]
                               * self.scale)


class SmallHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def forward(self, hidden):
        self.shapes.append(tuple(hidden.shape))
        base = torch.zeros_like(hidden)
        return torch.cat((base, hidden, -hidden, base + 1, base), dim=-1)


class EvidenceBackbone(torch.nn.Module):
    def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
        assert torch.is_inference_mode_enabled() and not self.training
        signal = ((input_ids == ord("X")).int() - (input_ids == ord("Y")).int()) * attention_mask
        return SimpleNamespace(last_hidden_state=signal.cumsum(dim=1).float()[..., None])


class AnswerHead(torch.nn.Module):
    def forward(self, hidden):
        logits = hidden.new_zeros((len(hidden), 256))
        logits[:, ord("o")] = hidden[:, 0]
        logits[:, ord("k")] = hidden[:, 0]
        return logits


def _doc(doc_id, text, *, title="Other"):
    return {"id": doc_id, "model_text": f'"{title}"\n{text}',
            "contents": f'"{title}"\n{text}', "rank": 1}


def _row(uid, tid, em, *documents):
    turns = [f"<think>reason {i}</think><search> query-{i} </search>ignored suffix"
             for i in range(len(documents))]
    searches = []
    for i, docs in enumerate(documents):
        query = f"query-{i}"
        start = turns[i].index(query)
        searches.append({"turn_id": i, "query": query, "document_ids": [doc["id"] for doc in docs],
                         "documents": docs, "query_span": {"generated_turn": i, "start_char": start,
                                                            "end_char": start + len(query)}})
    return {"data_source": "hotpotqa", "uid": uid, "trajectory_id": tid, "answer_em": em, "gold_document_ids": None,
            "searches": searches, "generated_turns": [*turns, "<answer>future-leak</answer>"],
            "final_answer": "future-leak"}


def _observation(uid, tid, turn, text, tokens=None):
    return Observation(("hotpotqa", uid, tid, turn), (), text, len(text) if tokens is None else tokens)


def _answers_score(states, targets):
    def lp(state, target):
        logits = [0, state, -state, 1, 0]
        return logits[target] - math.log(sum(math.exp(value) for value in logits))
    return sum(lp(a, b) for a, b in zip(states, targets)) / len(states)


class IGScoringTests(unittest.TestCase):
    def test_teacher_forcing_shift_multitoken_padding_and_selective_head(self):
        backbone = CausalBackbone()
        head = SmallHead()
        scorer = PolicyScorer(backbone, head, pad_token_id=4, device="cpu")
        contexts = [EncodedContext((1, 2, 1), 1, 0, None), EncodedContext((1, 2, 3, 2), 3, 0, None)]
        results = scorer.score(contexts)
        self.assertAlmostEqual(results[0][0], _answers_score([1, 3], [2, 1]), places=6)
        self.assertAlmostEqual(results[1][0], _answers_score([6], [2]), places=6)
        self.assertEqual(backbone.inputs, [([[1, 2, 4], [1, 2, 3]], [[1, 1, 0], [1, 1, 1]])])
        self.assertEqual(head.shapes, [(3, 1)])
        self.assertEqual(scorer.metrics()["forward_input_tokens"], 5)
        self.assertEqual(scorer.metrics()["forward_padded_input_tokens"], 6)
        self.assertEqual(scorer.metrics()["answer_tokens_scored"], 3)
        self.assertIsNone(scorer.metrics()["cuda_peak_allocated_bytes"])

    def test_hand_calculated_positive_negative_and_identical_ig(self):
        scorer = PolicyScorer(CausalBackbone(), SmallHead(), pad_token_id=4, device="cpu")
        contexts = [EncodedContext((i, 1, 1), 1, 0, None) for i in (3, 0, 1, 2)]
        scores = [value for value, failure in scorer.score(contexts)]
        expected = [_answers_score([i, i + 1], [1, 1]) for i in (3, 0, 1, 2)]
        ig, noise = information_gain(scores[0], scores[1:])
        self.assertAlmostEqual(ig, expected[0] - sum(expected[1:]) / 3, places=6)
        self.assertGreater(ig, 0)
        self.assertGreater(noise, 0)
        self.assertLess(information_gain(scores[1], [scores[0], scores[2], scores[3]])[0], 0)
        self.assertEqual(information_gain(scores[0], [scores[0]] * 3), (0, 0))
        self.assertEqual(information_gain(scores[0], [scores[0]]), (0, None))

    def test_answer_boundary_and_empty_targets_are_explicit(self):
        tokenized = encode_context(CharTokenizer(), "prefix<answer>", " x y ")
        self.assertEqual(tokenized.answer_ids, (ord("x"), ord(" "), ord("y")))
        with self.assertRaisesRegex(ValueError, "answer_token_boundary"):
            encode_context(MergingTokenizer(), "prefix<answer>", "Z")
        with self.assertRaisesRegex(ValueError, "missing_gold_answer"):
            encode_context(CharTokenizer(), "prefix", "  ")
        with self.assertRaisesRegex(ValueError, "invalid_gold_answer_tokens"):
            encode_context(CharTokenizer(), "prefix", "\0")

    def test_tiny_qwen2_backbone_head_agrees_with_causal_lm_forward(self):
        command = ("from tests.stable_search.test_ig_evaluation import check_tiny_qwen2_alignment\n"
                   "check_tiny_qwen2_alignment()")
        result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def check_tiny_qwen2_alignment():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(17)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=11, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, pad_token_id=0,
    )).eval()
    contexts = [EncodedContext((4, 5, 6, 7), 2, 0, None), EncodedContext((8, 9, 2), 2, 0, None)]
    scorer = PolicyScorer(model.model, model.get_output_embeddings(), pad_token_id=0, device="cpu")
    scores = scorer.score(contexts)
    with torch.inference_mode():
        for context, (value, _) in zip(contexts, scores):
            ids = torch.tensor([context.ids])
            logprobs = model(ids, use_cache=False).logits[0, context.context_tokens - 1:-1].log_softmax(-1)
            expected = logprobs.gather(1, torch.tensor(context.answer_ids)[:, None]).mean().item()
            assert math.isclose(value, expected, abs_tol=1e-6), (value, expected)


class IGContextTests(unittest.TestCase):
    def test_round_reconstruction_matches_capture_and_drops_future_text(self):
        tokenizer = CharTokenizer()
        prompt = format_policy_prompt(tokenizer, "Question?")
        snapshots = []
        outputs = iter([
            "<think>history</think><search> one </search>tail-0",
            "<search>two</search>tail-1", "<search>three</search>", "<answer>future-leak</answer>",
        ])
        docs = [_doc(i, f"visible-{i}") for i in range(3)]

        def generate(prompts):
            snapshots.append(prompts[0])
            return [(next(outputs), 1)]

        def retrieve(queries):
            i = len(snapshots) - 1
            doc = docs[i]
            visible = doc["model_text"]
            return [([doc["id"]], "Doc 1: " + visible, [{**doc, "contents": visible + " hidden tail"}])]

        row = capture_batch([(prompt, {"uid": "q", "data_source": "hotpotqa", "trajectory_id": 0}, "gold")],
                            generate, retrieve, lambda *_: 0, archive=True)[0]
        pool, failures = observation_pool([row], tokenizer)
        for index, (turn, error) in enumerate(turn_contexts(row, "Question?", tokenizer, pool, failures, 3)):
            real = turn.with_observation(pool[(*archive_key(row), index)])
            self.assertIsNone(error)
            self.assertEqual(real, snapshots[index + 1] + "<answer>")
            control = turn.with_observation(_observation("donor", 0, 0, "unrelated"))
            self.assertNotIn(f"visible-{index}", control)
            self.assertNotIn("future-leak", control)
            self.assertNotIn("hidden tail", real)
            self.assertNotIn("tail-", control)
            if index:
                self.assertIn("visible-0", control)
            if index == 0:
                aligned = encode_context(tokenizer, real, "right answer", turn, align_query=True)
                self.assertEqual(aligned.query_token_count, len("one"))
        self.assertIn("Search limit reached.", real)

    def test_sampler_reproducible_no_same_question_future_or_duplicate_fill(self):
        real = _observation("q", 0, 1, "abcd")
        pool = [real, _observation("q", 1, 1, "same"),
                _observation("later", 0, 2, "last"), _observation("long", 0, 0, "too long"),
                _observation("a", 0, 0, "aaaa"), _observation("a", 1, 1, "bbbb"),
                _observation("b", 0, 1, "cccc"), _observation("c", 0, 1, "dddd"),
                _observation("c", 1, 1, "cccc")]
        options = dict(seed=172, length_ratio=0, length_slack=0)
        selected, available = sample_counterfactuals(real, {p.source: p for p in pool}, 3, **options)
        repeated, _ = sample_counterfactuals(real, {p.source: p for p in reversed(pool)}, 3, **options)
        self.assertEqual(selected, repeated)
        self.assertEqual({obs.source[1] for obs in selected}, {"a", "b", "c"})
        self.assertEqual(available, 4)
        insufficient, available = sample_counterfactuals(real, {p.source: p for p in pool}, 5, **options)
        self.assertEqual((insufficient, available), ([], 4))

    def test_missing_visibility_and_query_span_invalidate_only_current_and_later_turns(self):
        row = _row("q", 0, 0, [_doc(1, "seen")], [_doc(2, "later")], [])
        row["searches"][1]["documents"][0]["model_text"] = None
        tokenizer = CharTokenizer()
        pool, errors = observation_pool([row], tokenizer)
        contexts = list(turn_contexts(row, "Question?", tokenizer, pool, errors, 3))
        self.assertIsNotNone(contexts[0][0])
        self.assertEqual(contexts[1:], [(None, "missing_actor_observation"), (None, "invalid_search_history")])
        row["searches"][0]["query_span"]["start_char"] += 1
        contexts = list(turn_contexts(row, "Question?", tokenizer, pool, errors, 3))
        self.assertEqual(contexts[0], (None, "invalid_query_span"))

    def test_sampler_namespaces_question_ids(self):
        real = _observation("q", 0, 0, "same")
        donor = Observation(("another-dataset", "q", 0, 0), (), "diff", 4)
        selected, count = sample_counterfactuals(
            real, {item.source: item for item in (real, donor)}, 1, seed=3, length_ratio=0, length_slack=0,
        )
        self.assertEqual((selected, count), ([donor], 1))


class IGEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tokenizer = CharTokenizer()
        self.scorer = PolicyScorer(EvidenceBackbone(), AnswerHead(), pad_token_id=0, device="cpu")
        self.manifest = {"type": "manifest", "schema_version": 1, "kind": "real", "model_revision": "fixture",
                         "max_search_rounds": 2, "group_size": 2, "groups": 5, "corpus_id": "wiki"}
        self.options = {"n_counterfactuals": 3, "all_wrong_groups": 1, "mixed_groups": 0, "seed": 42,
                        "length_ratio": .25, "length_slack": 16, "max_context_tokens": 2048, "batch_size": 4}

    def test_empty_observation_uses_genuine_donors_and_ig_is_zero(self):
        rows = [_row(f"q-{i}", 0, int(i > 0), []) for i in range(4)]
        questions = {row["uid"]: {"question": "What?", "answer": "ok"} for row in rows}
        _, steps = evaluate(self.manifest, rows, questions, self.tokenizer, self.scorer, self.options)
        step = steps[0]
        self.assertEqual((step["status"], step["raw_ig"], step["random_logprob_std"]), ("scored", 0, 0))
        self.assertEqual(len(set(item["question_id"] for item in step["counterfactual_contexts"])), 3)
        self.assertEqual(self.scorer.metrics()["forward_contexts"], 1)
        _, steps = evaluate(self.manifest, rows[:-1], questions, self.tokenizer, self.scorer, self.options)
        self.assertEqual(steps[0]["reason"], "insufficient_counterfactuals")
        self.assertEqual(steps[0]["counterfactual_logprobs"], [None] * 3)
        _, steps = evaluate(self.manifest, rows, questions, self.tokenizer, self.scorer,
                            {**self.options, "n_counterfactuals": 1})
        self.assertEqual(len(steps[0]["counterfactual_logprobs"]), 1)
        self.assertIsNone(steps[0]["random_logprob_std"])

    def test_overlong_comparisons_and_token_boundaries_fail_without_forward(self):
        target = _row("q-0", 0, 0, [_doc(0, "query evidence")])
        donors = [_row(f"q-{i}", 0, 1, [_doc(i, "long " + "context" * 16 + str(i))]) for i in range(1, 4)]
        source = {row["uid"]: {"question": "What?", "answer": "ok"} for row in [target, *donors]}
        pool, errors = observation_pool([target], self.tokenizer)
        turn, _ = next(turn_contexts(target, "What?", self.tokenizer, pool, errors, 2))
        real_length = len(turn.with_observation(pool[(*archive_key(target), 0)]) + "ok")
        options = {**self.options, "length_slack": 200, "max_context_tokens": real_length + 10}
        _, steps = evaluate(self.manifest, [target, *donors], source, self.tokenizer, self.scorer, options)
        self.assertEqual(steps[0]["reason"], "counterfactual_context_too_long")
        self.assertEqual(len(steps[0]["counterfactual_contexts"]), 3)
        self.assertIsNone(steps[0]["real_logprob"])
        self.assertEqual(self.scorer.metrics()["forward_batches"], 0)
        _, steps = evaluate(self.manifest, [target, *donors], source, self.tokenizer, self.scorer,
                            {**options, "max_context_tokens": real_length - 1})
        self.assertEqual(steps[0]["reason"], "real_context_too_long")
        source["q-0"]["answer"] = "Z"
        _, steps = evaluate(self.manifest, [target, *donors], source, MergingTokenizer(), self.scorer, self.options)
        self.assertEqual(steps[0]["reason"], "real_answer_token_boundary")

    def test_complete_d01_artifact_run_gold_and_model_free_analysis(self):
        passages = [_doc("real-good", "X happened.", title="Evidence"), _doc("real-bad", "Y happened.")]
        questions = [{"id": f"q-{i}", "question": f"What happened {i}?", "answer": "ok",
                      "context": [["Evidence", ["X happened."]]], "supporting_facts": [["Evidence", 0]]}
                     for i in range(5)]
        rows = [_row("q-0", i, 0, [doc]) for i, doc in enumerate(passages)]
        for i in range(1, 5):
            for tid in range(2):
                doc = _doc(f"{i}-{tid}", f"Noise {i}-{tid}.")
                passages.append(doc)
                rows.append(_row(f"q-{i}", tid, int(i != 1 or tid == 1), [doc]))

        corpus = self.root / "wiki.jsonl"
        _write_lines(corpus, passages)
        mapping = audit(questions, corpus, corpus_id="wiki", dataset_id="fixture", split="dev")
        rollout_path = self.root / "rollouts.jsonl"
        _write_lines(rollout_path, [{**self.manifest, "questions_sha256": questions_digest(questions)}, *rows])
        questions_path, mapping_path = self.root / "questions.json", self.root / "mapping.json"
        questions_path.write_text(json.dumps(questions), encoding="utf-8")
        mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
        output = self.root / "ig"
        options = dict(rollouts=str(rollout_path), questions=str(questions_path), mapping=str(mapping_path),
                       policy_path=str(self.root), output=str(output), device="cpu", policy_revision="fixture",
                       all_wrong_groups=1, mixed_groups=1)
        with patch("stable_search.ig_evaluation.load_policy", return_value=(self.tokenizer, self.scorer)):
            result = run(**options)
        self.assertEqual(result["all_wrong_group_ratio"], 1/5)
        self.assertEqual(result["selected_group_types"], {"all_wrong": 1, "mixed": 1})
        self.assertEqual(result["overall"]["valid_steps"], 4)
        self.assertEqual(result["cohorts"]["all_wrong"]["gold_evidence"]["auroc"], 1)
        self.assertEqual(result["per_search_turn"][0]["valid_steps"], 4)
        self.assertEqual(result["per_search_turn"][1]["valid_steps"], 0)
        self.assertEqual(result["overall"]["n1_vs_n3"]["comparable_steps"], 4)
        self.assertEqual(len(result["overall"]["n1_vs_n3"]["draws"]), 3)
        with patch("stable_search.ig_evaluation.load_policy", side_effect=AssertionError("unexpected model load")):
            self.assertEqual(analyze(output), result)
        self.assertEqual({path.name for path in output.iterdir()},
                         {"config.json", "groups.jsonl", "steps.jsonl", "summary.json", "run.log"})
        saved = [row for _, row in jsonl(output / "steps.jsonl")]
        self.assertGreater(saved[0]["raw_ig"], 0)
        self.assertLess(saved[1]["raw_ig"], 0)
        self.assertEqual(saved[0]["gold_new_fact_count"], 1)
        self.assertEqual(saved[0]["query_alignment"], "aligned")
        self.assertEqual(len(saved[0]["counterfactual_logprobs"]), 3)
        self.assertNotIn("future-leak", (output / "steps.jsonl").read_text())
        self.assertNotIn("Noise", (output / "steps.jsonl").read_text())
        config = json.loads((output / "config.json").read_text())
        self.assertEqual(config["policy_revision"], "fixture")
        self.assertEqual(config["cost"]["forward_contexts"], 16)
        with (output / "steps.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            analyze(output)
        with self.assertRaisesRegex(ValueError, "policy-revision"):
            run(**{**options, "output": self.root / "wrong-policy", "policy_revision": "different"})

    def test_offline_n1_vs_n3_direction_and_rank_from_preexisting_scores(self):
        groups = [{"data_source": "hotpotqa", "question_id": "q", "group_type": "all_wrong", "selected": True,
                   "trajectories": [{"trajectory_id": i, "search_count": 1} for i in range(2)]}]
        steps = [
            {"data_source": "hotpotqa", "question_id": "q", "trajectory_id": i, "search_turn_id": 0,
             "status": "scored", "real_logprob": -2, "counterfactual_logprobs": controls,
             "gold_evidence_gain": float(i == 0), "query_alignment": "aligned"}
            for i, controls in enumerate(([-1, -4, -4], [-3, -1, -1]))
        ]
        result = summarize(groups, steps, {"n_counterfactuals": 3, "rollout_manifest": {"max_search_rounds": 1},
                                          "cost": {}})
        comparison = result["overall"]["n1_vs_n3"]
        self.assertEqual(comparison["draws"][0]["direction_agreement"], 0)
        self.assertEqual(comparison["draws"][0]["spearman"], -1)
        self.assertEqual(comparison["draws"][1]["direction_agreement"], 1)
        self.assertEqual(result["overall"]["gold_evidence"]["auroc"], 1)


if __name__ == "__main__":
    unittest.main()

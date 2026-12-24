"""Score existing D01 retrieval results with a frozen answer-aware E5 encoder."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from stable_search.diagnostic_rollout import _parse_rollouts
from stable_search.evidence_mapping import jsonl, load_questions, question_id, questions_digest, valid_id


class E5Encoder:
    """Encode already prefixed texts using an existing local E5 snapshot."""

    def __init__(self, model_path, *, device="cpu", max_length=512):
        if type(max_length) is not int or not 1 <= max_length <= 512:
            raise ValueError("max_length must be an integer in [1, 512]")
        if not Path(model_path).is_dir():
            raise ValueError("model_path must point to a preexisting local E5 directory")

        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).to(self.device)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, texts):
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        hidden = self.model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].bool()
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0)
        return hidden.sum(dim=1) / mask.sum(dim=1, keepdim=True)


def _question_inputs(path, manifest, requested):
    questions = load_questions(path)
    expected_digest = manifest.get("questions_sha256")
    if (expected_digest is not None or manifest["kind"] == "real") and questions_digest(questions) != expected_digest:
        raise ValueError("question file does not match the rollout manifest's questions_sha256")
    queries = {}
    for row in questions:
        uid = question_id(row)
        if uid not in requested:
            continue
        if uid in queries:
            raise ValueError(f"duplicate question ID {uid!r}")
        question, answer = row.get("question"), row.get("answer")
        if not all(isinstance(value, str) and value.strip() for value in (question, answer)):
            raise ValueError(f"question {uid!r} requires a nonempty question and gold answer")
        queries[uid] = f"query: Question: {question.strip()} Answer: {answer.strip()}"
    if requested - queries.keys():
        raise ValueError(f"question file is missing {len(requested - queries.keys())} rollout question ID(s)")
    return queries


def _document_inputs(path, requested):
    documents = {}
    for _, row in jsonl(path):
        doc_id = row.get("id")
        if not valid_id(doc_id) or doc_id not in requested:
            continue
        if doc_id in documents:
            raise ValueError(f"ambiguous corpus document ID {doc_id!r}")
        contents = row.get("contents")
        documents[doc_id] = f"passage: {contents}" if isinstance(contents, str) and contents.strip() else None
    return documents


@torch.inference_mode()
def _encode_unique(encoder, texts, batch_size):
    vectors = {}
    dimension = None
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset + batch_size]
        result = torch.as_tensor(encoder.encode(batch))
        if result.ndim != 2 or result.shape[0] != len(batch) or not result.shape[1]:
            raise ValueError("encoder must return a [batch, embedding_dim] array")
        if not result.is_floating_point():
            raise ValueError("encoder must return real floating-point embeddings")
        if dimension is not None and result.shape[1] != dimension:
            raise ValueError("encoder embedding dimension changed between batches")
        dimension = result.shape[1]
        result = result.to(device="cpu", dtype=torch.float32)
        norm = torch.linalg.vector_norm(result, dim=1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm == 0).any():
            raise ValueError("encoder embeddings must have finite, nonzero norms")
        vectors.update(zip(batch, result / norm))
    return vectors


def evaluate_rollouts(rollout_path, questions_path, corpus_path, encoder, *, batch_size=32):
    """Join D01 v1 IDs to question/answer and corpus inputs, then score offline.

    The injected encoder accepts a list of E5-prefixed strings and returns float
    embeddings shaped [batch, embedding_dim]. Corpus IDs must refer to the frozen
    corpus used at capture time. Document positions and ID types are preserved.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    manifest, trajectories = _parse_rollouts(rollout_path)
    if len({row["data_source"] for row in trajectories}) > 1:
        raise ValueError("a question file can be joined to only one data source")
    query_texts = _question_inputs(questions_path, manifest, {row["uid"] for row in trajectories}) if trajectories else {}
    requested_docs = {doc_id for row in trajectories for search in row["searches"] for doc_id in search["document_ids"]}
    document_texts = _document_inputs(corpus_path, requested_docs) if requested_docs else {}

    texts = {}
    for row in trajectories:
        for search in row["searches"]:
            for doc_id in search["document_ids"]:
                passage = document_texts.get(doc_id)
                if passage is not None:
                    texts[query_texts[row["uid"]]] = None
                    texts[passage] = None
    vectors = _encode_unique(encoder, list(texts), batch_size)

    results = []
    counts = Counter(scored=0, missing_document=0, invalid_document_text=0)
    for row in trajectories:
        query_vector = vectors.get(query_texts[row["uid"]])
        rounds = []
        for search in row["searches"]:
            documents = []
            for doc_id in search["document_ids"]:
                text = document_texts.get(doc_id)
                score = None
                if text is not None:
                    score = torch.dot(query_vector, vectors[text]).clamp(-1, 1).item()
                    status = "scored"
                else:
                    status = "invalid_document_text" if doc_id in document_texts else "missing_document"
                counts[status] += 1
                documents.append({"document_id": doc_id, "score": score, "status": status})
            maximum = max((doc["score"] for doc in documents if doc["score"] is not None), default=None)
            rounds.append({"query": search["query"], "documents": documents, "max_score": maximum})
        identity = {key: row[key] for key in ("data_source", "uid", "trajectory_id")}
        results.append({**identity, "searches": rounds})
    return {"rollout_manifest": manifest, "document_counts": dict(counts), "trajectories": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    encoder = E5Encoder(args.model_path, device=args.device, max_length=args.max_length)
    report = evaluate_rollouts(args.rollouts, args.questions, args.corpus, encoder, batch_size=args.batch_size)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

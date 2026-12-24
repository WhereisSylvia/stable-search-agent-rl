"""Capture inference-only HotpotQA rollouts with the Search-R1 retrieval API."""

import argparse
import json
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

from stable_search.evidence_mapping import load_questions, question_id, questions_digest, valid_id


PROFILES = {
    "local": ("Qwen/Qwen2.5-0.5B-Instruct", 8, 8, 4, 1),
    "pilot": ("Qwen/Qwen2.5-3B-Instruct", 64, 64, 8, 4),
    "formal": ("Qwen/Qwen2.5-3B-Instruct", 256, 512, 8, 4),
}
MAX_SEARCHES = 3
TOP_K = 3
MAX_NEW_TOKENS = 256
MAX_CONTEXT_TOKENS = 8192
DOCUMENT_CHARS = 1600
ACTION = re.compile(r"<(search|answer)>((?:(?!</?(?:search|answer)>).)*)</\1>", re.DOTALL)


def _prompt(question):
    return (
        f"Answer the question. Reason inside <think>...</think>. "
        f"You may request up to {MAX_SEARCHES} searches with <search>query</search>. "
        "Search results appear inside <information>...</information>. "
        "Give the final short answer inside <answer>...</answer>.\n"
        f"Question: {question}"
    )


def _retrieve(url, queries):
    body = json.dumps({"queries": queries, "topk": TOP_K, "return_scores": True}).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        payload = json.load(response)
    results = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(results, list) or len(results) != len(queries):
        raise ValueError("retriever must return one result list per query")
    retrieved = []
    for hits in results:
        if not isinstance(hits, list) or len(hits) > TOP_K:
            raise ValueError("retriever must return a list of at most top-k hits for each query")
        ids, passages = [], []
        for rank, hit in enumerate(hits, 1):
            doc = hit.get("document") if isinstance(hit, dict) else None
            if not isinstance(doc, dict) or not valid_id(doc.get("id")) or not isinstance(doc.get("contents"), str):
                raise ValueError("retriever hit must include document.id and document.contents")
            ids.append(doc["id"])
            passages.append(f"Doc {rank}: {doc['contents'][:DOCUMENT_CHARS]}")
        retrieved.append((ids, "\n".join(passages)))
    return retrieved


def capture_batch(specs, generate, retrieve, em_check):
    prompts = [prompt for prompt, _, _ in specs]
    rows = [{**identity, "searches": [], "generated_turns": [], "final_answer": None, "answer_em": 0}
            for _, identity, _ in specs]
    active = list(range(len(rows)))
    for turn in range(MAX_SEARCHES + 1):
        if not active:
            break
        outputs = generate([prompts[i] for i in active])
        if len(outputs) != len(active):
            raise ValueError("generator output count does not match active trajectories")
        pending = []
        for i, response in zip(active, outputs):
            row = rows[i]
            row["generated_turns"].append(response)
            action = ACTION.search(response)
            if action is None or not action[2].strip():
                row["termination"] = "invalid_or_truncated_action"
            elif action[1] == "answer":
                row["final_answer"] = action[2].strip()
                row["answer_em"] = em_check(row["final_answer"], specs[i][2])
                row["termination"] = "answer"
            elif turn < MAX_SEARCHES:
                pending.append((i, action[2].strip(), response[:action.end()]))
            else:
                row["termination"] = "search_limit"

        active = [i for i, _, _ in pending]
        if pending:
            results = retrieve([query for _, query, _ in pending])
            if len(results) != len(pending):
                raise ValueError("retriever output count does not match requested queries")
            for (i, query, generated), (ids, passages) in zip(pending, results):
                rows[i]["searches"].append({"query": query, "document_ids": ids})
                prompts[i] += f"{generated}\n<information>{passages}</information>\n"
                if turn + 1 == MAX_SEARCHES:
                    prompts[i] += "Search limit reached. Give your final answer now.\n"
    return rows


def _generator(model_path, seed):
    # Lazy imports keep artifact creation and CPU tests separate from model loading.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for real rollout capture")
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.float16
    ).to("cuda").eval()

    def generate(prompts):
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        width = inputs.input_ids.shape[1]
        if width + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
            raise ValueError("prompt exceeds the configured context budget")
        with torch.inference_mode():
            tokens = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.8,
                top_p=0.95, top_k=0, stop_strings=["</search>", "</answer>"], tokenizer=tokenizer,
            )
        return tokenizer.batch_decode(tokens[:, width:], skip_special_tokens=True)

    def format_prompt(question):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": _prompt(question)}], tokenize=False, add_generation_prompt=True,
        )

    return generate, format_prompt


def _write_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--index-id", required=True)
    parser.add_argument("--retriever-id", required=True)
    parser.add_argument("--retriever-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, help="total number of questions, not the generation micro-batch")
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, min_batch, max_batch, group_size, micro_batch = PROFILES[args.profile]
    batch_size = min_batch if args.batch_size is None else args.batch_size
    if args.micro_batch_size is not None:
        micro_batch = args.micro_batch_size
    if not min_batch <= batch_size <= max_batch or micro_batch < 1 or not 0 <= args.seed < 2**32:
        parser.error("invalid batch size for profile, micro-batch size or seed")
    if not args.model_path.is_dir():
        parser.error("model-path must point to a preexisting local model directory")
    if args.output.exists():
        parser.error("output already exists")
    questions = load_questions(args.questions)
    digest = questions_digest(questions)
    with open(args.mapping, encoding="utf-8") as stream:
        mapping = json.load(stream)
    if (not args.corpus_id.strip() or mapping.get("schema_version") != 1
            or mapping.get("questions_sha256") != digest or mapping.get("corpus_id") != args.corpus_id):
        parser.error("mapping must have been generated from the same questions and corpus ID")
    gold = {item["uid"]: item["gold_document_ids"] for item in mapping["questions"]}
    if len(questions) < batch_size:
        parser.error(f"profile requires at least {batch_size} questions")
    selected = random.Random(args.seed).sample(questions, batch_size)
    for row in selected:
        if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("question", "answer")):
            parser.error("each selected question must have nonempty question and answer strings")
    # Reuse Search-R1 normalization on the generated answer span, separate from the training wrapper.
    from verl.utils.reward_score.qa_em import em_check

    generate, format_prompt = _generator(args.model_path, args.seed)
    manifest = {
        "type": "manifest", "schema_version": 1, "kind": "real", "profile": args.profile,
        "groups": batch_size, "group_size": group_size, "max_search_rounds": MAX_SEARCHES,
        "model": model, "model_revision": args.model_revision, "questions_sha256": digest,
        "corpus_id": args.corpus_id, "index_id": args.index_id, "retriever_id": args.retriever_id,
        "top_k": TOP_K, "seed": args.seed, "micro_batch_size": micro_batch,
        "temperature": 0.8, "top_p": 0.95, "max_new_tokens": MAX_NEW_TOKENS,
        "max_context_tokens": MAX_CONTEXT_TOKENS, "document_chars": DOCUMENT_CHARS,
    }
    specs = []
    for row in selected:
        uid = question_id(row)
        prompt = format_prompt(row["question"])
        for trajectory_id in range(group_size):
            identity = {"data_source": "hotpotqa", "uid": uid, "trajectory_id": trajectory_id,
                        "gold_document_ids": gold[uid]}
            specs.append((prompt, identity, row["answer"]))
    with args.output.open("x", encoding="utf-8") as stream:
        _write_line(stream, manifest)
        for start in range(0, len(specs), micro_batch):
            captured = capture_batch(
                specs[start:start + micro_batch], generate, lambda queries: _retrieve(args.retriever_url, queries),
                em_check,
            )
            for row in captured:
                _write_line(stream, row)
            stream.flush()


if __name__ == "__main__":
    main()

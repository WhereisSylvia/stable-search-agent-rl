"""Capture inference-only HotpotQA rollouts with the Search-R1 retrieval API."""

import argparse
import json
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

from stable_search.evidence_mapping import _corpus_title, load_questions, question_id, questions_digest, valid_id
from stable_search.mapping_audit import SCHEMA_VERSION as EVIDENCE_MAPPING_VERSION
from stable_search.visible_evidence import mapping_index


PROFILES = {
    "local": ("Qwen/Qwen2.5-0.5B-Instruct", 8, 8, 4, 1),
    "smoke": ("Qwen/Qwen2.5-3B-Instruct", 8, 8, 4, 2),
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


def format_policy_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": _prompt(question)}], tokenize=False, add_generation_prompt=True,
    )


def format_document(rank, visible_text):
    return f"Doc {rank}: {visible_text}"


def format_observation(passages, *, reached_limit):
    text = f"\n<information>{passages}</information>\n"
    if reached_limit:
        text += "Search limit reached. Give your final answer now.\n"
    return text


def _retrieve(url, queries, *, archive=False):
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
        ids, passages, documents = [], [], []
        for rank, hit in enumerate(hits, 1):
            doc = hit.get("document") if isinstance(hit, dict) else None
            if not isinstance(doc, dict) or not valid_id(doc.get("id")) or not isinstance(doc.get("contents"), str):
                raise ValueError("retriever hit must include document.id and document.contents")
            ids.append(doc["id"])
            visible = doc["contents"][:DOCUMENT_CHARS]
            passages.append(format_document(rank, visible))
            if archive:
                documents.append({"id": doc["id"], "rank": rank, "title": doc.get("title") or _corpus_title(doc) or None,
                                  "contents": doc["contents"], "model_text": visible})
        passage = "\n".join(passages)
        retrieved.append((ids, passage, documents) if archive else (ids, passage))
    return retrieved


def capture_batch(specs, generate, retrieve, em_check, *, archive=False):
    prompts = [prompt for prompt, _, _ in specs]
    rows = [{**identity, "searches": [], "generated_turns": [], "final_answer": None, "answer_em": 0}
            for _, identity, _ in specs]
    if archive:
        for row in rows:
            row["generated_token_counts"] = []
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
            if archive:
                response, token_count = response
                row["generated_token_counts"].append(token_count)
            row["generated_turns"].append(response)
            action = ACTION.search(response)
            if action is None or not action[2].strip():
                row["termination"] = "invalid_or_truncated_action"
            elif action[1] == "answer":
                row["final_answer"] = action[2].strip()
                row["answer_em"] = em_check(row["final_answer"], specs[i][2])
                row["termination"] = "answer"
            elif turn < MAX_SEARCHES:
                query = action[2].strip()
                start = action.start(2) + len(action[2]) - len(action[2].lstrip())
                pending.append((i, query, response[:action.end()], start))
            else:
                row["termination"] = "search_limit"

        active = [i for i, _, _, _ in pending]
        if pending:
            results = retrieve([query for _, query, _, _ in pending])
            if len(results) != len(pending):
                raise ValueError("retriever output count does not match requested queries")
            for (i, query, generated, start), result in zip(pending, results):
                ids, passages = result[:2]
                search = {"query": query, "document_ids": ids}
                if archive:
                    search.update(turn_id=len(rows[i]["searches"]), documents=result[2],
                                  query_span={"generated_turn": turn, "start_char": start,
                                              "end_char": start + len(query)})
                rows[i]["searches"].append(search)
                prompts[i] += generated + format_observation(passages, reached_limit=(turn + 1 == MAX_SEARCHES))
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
        generated_ids = tokens[:, width:].tolist()
        special_ids = set(tokenizer.all_special_ids)
        texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return [(text, sum(token not in special_ids for token in ids)) for text, ids in zip(texts, generated_ids)]

    return generate, lambda question: format_policy_prompt(tokenizer, question)


def _write_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--split", help="source dataset split label, for the archive")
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
    mapping_version = mapping.get("schema_version")
    if (not args.corpus_id.strip() or mapping_version not in (1, EVIDENCE_MAPPING_VERSION)
            or mapping.get("questions_sha256") != digest or mapping.get("corpus_id") != args.corpus_id):
        parser.error("mapping must have been generated from the same questions and corpus ID")
    if len(questions) < batch_size:
        parser.error(f"profile requires at least {batch_size} questions")
    selected = random.Random(args.seed).sample(questions, batch_size)
    if mapping_version == EVIDENCE_MAPPING_VERSION:
        try:
            index = mapping_index(mapping, {"questions_sha256": digest, "corpus_id": args.corpus_id,
                                            "dataset_split": args.split})
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        if any(question_id(row) not in index for row in selected):
            parser.error("D01.2 mapping needs to audit every selected UID; match the capture size and seed")
        gold = dict.fromkeys(index)
    else:
        gold = {item["uid"]: item["gold_document_ids"] for item in mapping["questions"]}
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
        "archive_fields": 1, "dataset_split": args.split, "token_count_unit": "non_special_generated_token",
        "evidence_mapping_version": mapping_version,
    }
    specs = []
    for row in selected:
        uid = question_id(row)
        prompt = format_prompt(row["question"])
        for trajectory_id in range(group_size):
            identity = {"data_source": "hotpotqa", "uid": uid, "trajectory_id": trajectory_id,
                        "gold_document_ids": gold[uid],
                        "question_metadata": {key: row.get(key) for key in ("question", "answer", "type", "supporting_facts")}}
            specs.append((prompt, identity, row["answer"]))
    with args.output.open("x", encoding="utf-8") as stream:
        _write_line(stream, manifest)
        for start in range(0, len(specs), micro_batch):
            captured = capture_batch(
                specs[start:start + micro_batch], generate,
                lambda queries: _retrieve(args.retriever_url, queries, archive=True), em_check, archive=True,
            )
            for row in captured:
                _write_line(stream, row)
            stream.flush()


if __name__ == "__main__":
    main()

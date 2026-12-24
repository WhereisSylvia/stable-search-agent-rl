"""Causal teacher forcing over selected answer positions of a frozen Rollout Policy."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch

from stable_search.action_mask import align_executed_searches
from stable_search.ig_context import InvalidTurn


@dataclass(frozen=True)
class EncodedContext:
    ids: tuple
    context_tokens: int
    query_end: int
    query_token_count: int | None

    @property
    def answer_ids(self):
        return self.ids[self.context_tokens:]


def encode_context(tokenizer, prefix, answer, turn=None, *, align_query=False):
    """Encode a canonical continuation with an unambiguous answer boundary."""
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidTurn("missing_gold_answer")
    answer = answer.strip()
    context_ids = tokenizer(prefix, add_special_tokens=False, verbose=False)["input_ids"]
    joint = tokenizer(prefix + answer, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids, offsets = tuple(joint["input_ids"]), joint["offset_mapping"]
    start = len(context_ids)
    boundary = len(prefix)
    if not context_ids:
        raise InvalidTurn("empty_policy_context")
    if (ids[:start] != tuple(context_ids) or any(end > boundary for _, end in offsets[:start])
            or any(left < boundary or left >= end for left, end in offsets[start:])):
        raise InvalidTurn("answer_token_boundary")
    specials = set(tokenizer.all_special_ids)
    if start == len(ids) or any(token in specials for token in ids[start:]):
        raise InvalidTurn("invalid_gold_answer_tokens")

    query_end, query_count = 0, None
    if turn is not None:
        generation = turn.generation_start
        limit = generation + turn.action.end()
        columns = [i for i, (left, right) in enumerate(offsets[:start])
                   if left < limit and right > generation and left < right]
        if not columns:
            raise InvalidTurn("query_token_boundary")
        query_end = columns[-1] + 1
        if align_query:
            aligned = align_executed_searches(
                torch.tensor([[ids[i] for i in columns]]),
                torch.tensor([[(offsets[i][0] - generation, offsets[i][1] - generation) for i in columns]]),
                [turn.action], [1], torch.tensor([turn.turn]),
                pad_token_id=tokenizer.pad_token_id, special_token_ids=tokenizer.all_special_ids,
            )
            query_count = int((aligned.step_ids[0] == turn.turn).sum())
    return EncodedContext(ids, start, query_end, query_count)


class PolicyScorer:
    """Apply the LM head only to hidden states predicting answer tokens."""

    def __init__(self, backbone, output_head, *, pad_token_id, device, model_limit=None):
        if type(pad_token_id) is not int or pad_token_id < 0:
            raise ValueError("the policy tokenizer needs a valid padding token")
        self.backbone = backbone.eval().requires_grad_(False)
        self.output_head = output_head.eval().requires_grad_(False)
        self.pad_token_id = pad_token_id
        self.device = torch.device(device)
        self.model_limit = model_limit
        self.reset_metrics()

    def reset_metrics(self):
        self.measurements = {
            "forward_batches": 0, "forward_contexts": 0, "forward_input_tokens": 0,
            "forward_padded_input_tokens": 0, "answer_tokens_scored": 0, "forward_seconds": 0.0,
            "oom_retries": 0,
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.measurements["cuda_baseline_allocated_bytes"] = torch.cuda.memory_allocated(self.device)

    def metrics(self):
        cuda = self.device.type == "cuda"
        return {**self.measurements,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else None,
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if cuda else None}

    def score(self, contexts):
        if not contexts:
            return []
        try:
            return self._forward(contexts)
        except torch.OutOfMemoryError:
            if self.device.type != "cuda":
                raise
        self.measurements["oom_retries"] += 1
        if len(contexts) == 1:
            return [(None, "forward_out_of_memory")]
        split = len(contexts) // 2
        return self.score(contexts[:split]) + self.score(contexts[split:])

    @torch.inference_mode()
    def _forward(self, contexts):
        started = perf_counter()
        inputs = [context.ids[:-1] for context in contexts]
        width = max(map(len, inputs))
        ids = torch.full((len(inputs), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(ids)
        batch_rows, positions, targets = [], [], []
        for row, (context, tokens) in enumerate(zip(contexts, inputs)):
            if context.context_tokens < 1 or not context.answer_ids:
                raise ValueError("teacher forcing requires nonempty context and target tokens")
            ids[row, :len(tokens)] = torch.tensor(tokens)
            attention_mask[row, :len(tokens)] = 1
            batch_rows.extend([row] * len(context.answer_ids))
            positions.extend(range(context.context_tokens - 1, len(tokens)))
            targets.extend(context.answer_ids)
        rows, columns, target_ids = [
            torch.tensor(values, dtype=torch.long, device=self.device)
            for values in (batch_rows, positions, targets)
        ]
        self.measurements["forward_batches"] += 1
        try:
            output = self.backbone(input_ids=ids.to(self.device), attention_mask=attention_mask.to(self.device),
                                   use_cache=False, return_dict=True)
            logits = self.output_head(output.last_hidden_state[rows, columns]).float()
            # Gather log-softmax targets without retaining a second vocabulary-sized tensor.
            chosen = logits.gather(1, target_ids[:, None]).squeeze(1)
            token_scores = (chosen - torch.logsumexp(logits, dim=1)).tolist()
        finally:
            self.measurements["forward_seconds"] += perf_counter() - started
        self.measurements["forward_contexts"] += len(contexts)
        self.measurements["forward_input_tokens"] += sum(map(len, inputs))
        self.measurements["forward_padded_input_tokens"] += ids.numel()
        self.measurements["answer_tokens_scored"] += len(targets)
        results = []
        offset = 0
        for context in contexts:
            count = len(context.answer_ids)
            scores = token_scores[offset:offset + count]
            offset += count
            results.append((math.fsum(scores) / count, None) if all(map(math.isfinite, scores))
                           else (None, "nonfinite_model_score"))
        return results


def load_policy(path, *, device, dtype):
    """Load the Qwen2/Qwen2.5 D01 architecture from an existing local snapshot."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not path.is_dir():
        raise ValueError("policy-path must be a preexisting local snapshot directory")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "qwen2":
        raise ValueError("the IG scoring adapter supports the D01 Qwen2/Qwen2.5 architecture")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True, padding_side="left")
    if not tokenizer.is_fast:
        raise ValueError("IG needs the Rollout Policy's fast tokenizer for offsets")
    if not tokenizer.chat_template:
        raise ValueError("the policy tokenizer needs the D01 chat template")
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=getattr(torch, dtype))
    model.to(device).eval().requires_grad_(False)
    scorer = PolicyScorer(model.model, model.get_output_embeddings(), pad_token_id=tokenizer.pad_token_id,
                          device=device, model_limit=config.max_position_embeddings)
    return tokenizer, scorer

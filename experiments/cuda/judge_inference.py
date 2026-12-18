"""Run the same two-stage protocol on a CUDA host using only approved diffs and outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow.parquet as pq
from judging import (
    BATCHED,
    analysis_facts,
    analysis_messages,
    combine_stages,
    generate,
    judge_messages,
    judge_prediction,
    load_judge,
    verdict,
)
from startup import CHECKS
from validation_data import file_sha256


def decode_response(tokens, tokenizer, eos_ids, thinking):
    """Trim batch padding and keep only the final answer after Qwen's thinking block."""
    end = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
    if end is not None:
        tokens = tokens[: end + 1]
    response = {
        "finish_reason": "eos" if end is not None else "token_limit",
        "generated_tokens": len(tokens),
        "raw_response": "",
    }
    if thinking:
        close = tokenizer.convert_tokens_to_ids("</think>")
        start = tokenizer.convert_tokens_to_ids("<think>")
        if close not in tokens or not tokens or tokens[0] != start or tokens.index(close) <= 1:
            if end is not None:
                response["finish_reason"] = "missing_reasoning"
            return response
        boundary = tokens.index(close)
        response["reasoning_tokens"] = boundary - 1
        tokens = tokens[boundary + 1 :]
    response["raw_response"] = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return response


def generate_batches(prompts, model, tokenizer, config, contract):
    """Use left-padded Transformers batches, preserving the original order and complete diffs."""
    import torch

    thinking = contract.get("enable_thinking", False)
    tokenizer.padding_side = "left"
    text_config = model.config.get_text_config()
    inputs = []
    answers = [None] * len(prompts)
    for i, messages in enumerate(prompts):
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **({"enable_thinking": True} if thinking else {}),
        )
        if (
            len(ids) > contract["max_prompt_tokens"]
            or len(ids) + config.max_new_tokens > text_config.max_position_embeddings
        ):
            answers[i] = {
                "prompt_tokens": len(ids),
                "generated_tokens": 0,
                "finish_reason": "not_generated",
                "raw_response": "",
            }
        else:
            inputs.append((i, ids))
    # Reserve room for the key and value caches (two BF16 tensors per layer)
    # plus the prompt activations. Avoid padding every short example to the longest diff.
    cache_bytes = (
        4 * text_config.num_hidden_layers * text_config.num_key_value_heads * text_config.head_dim
    )
    available, _ = torch.cuda.mem_get_info()
    available += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    token_budget = int(available * 0.60) // cache_bytes
    eos = config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    inputs.sort(key=lambda x: len(x[1]))
    batch_limit = 32
    while inputs:
        longest = len(inputs[-1][1])
        count = max(
            1, min(batch_limit, 24576 // longest, token_budget // (longest + config.max_new_tokens))
        )
        group = inputs[-count:]
        batch = tokenizer.pad(
            {"input_ids": [ids for _, ids in group]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(model.device)
        print(
            f"Generating {len(group)} responses, {longest} prompt tokens, {len(inputs)} queued.",
            flush=True,
        )
        started = time.monotonic()
        try:
            with torch.inference_mode():
                output = model.generate(**batch, generation_config=config)
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
            # Leave this group queued and retry fewer rows without shortening a diff.
            batch_limit = len(group) // 2
            del batch
            continue
        del inputs[-count:]
        responses = output[:, longest:].tolist()
        elapsed = time.monotonic() - started
        for (i, ids), tokens in zip(group, responses, strict=True):
            answers[i] = decode_response(tokens, tokenizer, eos_ids, thinking) | {
                "prompt_tokens": len(ids),
                "batch_seconds": elapsed,
                "batch_size": len(group),
            }
        del batch, output
    return answers


def judge_batches(rows, complete, analyses=None, *, allow_fence=False):
    if analyses is None:
        analyses = complete([analysis_messages(row["diff"]) for row in rows])
    prompts = {}
    for i, (row, analysis) in enumerate(zip(rows, analyses, strict=True)):
        if facts := analysis_facts(analysis, allow_lines=True, allow_fence=allow_fence):
            prompts[i] = judge_messages(row, facts)
    scores = dict(zip(prompts, complete(list(prompts.values())), strict=True)) if prompts else {}
    return [combine_stages(analysis, scores.get(i)) for i, analysis in enumerate(analyses)]


def main(
    dataset: Path = Path("/datasets") / CHECKS["judge"]["dataset"],
    report: Path = Path("/artifacts") / CHECKS["judge"]["report"],
) -> None:
    report.unlink(missing_ok=True)
    table = pq.read_table(dataset)
    size = table.schema.metadata[b"judge_model"].decode()
    model, tokenizer, config, contract, diagnostic = load_judge(size)

    def complete(messages):
        return generate(messages, model, tokenizer, config)

    rows = table.to_pylist()
    allow_fence = contract.get("allow_json_fence", False)
    if size in BATCHED:
        if "seed" in contract:
            from transformers import set_seed

            set_seed(contract["seed"])
        analyses = None
        if "analysis" in table.column_names:
            analyses = [json.loads(row.pop("analysis")) for row in rows]
        responses = judge_batches(
            rows,
            lambda prompts: generate_batches(prompts, model, tokenizer, config, contract),
            analyses,
            allow_fence=allow_fence,
        )
    else:
        responses = (judge_prediction(row, complete) for row in rows)
    results = []
    for row, response in zip(rows, responses, strict=True):
        results.append({"id": row["id"], **response, **verdict(response, allow_fence=allow_fence)})
        print(f"Judged {len(results)}/{len(table)}", flush=True)
    diagnostic.update(input_sha256=file_sha256(dataset), contract=contract, results=results)
    report.write_text(json.dumps(diagnostic), encoding="utf-8")


if __name__ == "__main__":
    main()

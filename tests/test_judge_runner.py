"""Exercise the actual judge worker through both simulated GPU providers."""

import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from test_colab_runner import cloud as cloud
from test_colab_runner import invoke
from test_evaluation import evaluation
from test_evaluation import run_directory as run_directory
from test_generation import Inputs
from test_judging import FACTS, criterion_response, execute_cell, judging
from test_judging import judge as judge
from test_validation import data
from test_vast_runner import RUNNER_PATH, RunError, invoke_fake, saved_run, valid_model_report

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(RUNNER_PATH.parent))
    import judge_inference


@pytest.mark.parametrize(
    "tokens,reason,answer",
    [
        ([101, 77, 102, 50, 0, 9], "eos", "50"),
        ([101, 77, 77], "token_limit", ""),
        ([101, 102, 50, 0], "missing_reasoning", ""),
        ([50, 0], "missing_reasoning", ""),
    ],
)
def test_thinking_requires_nonempty_block_and_excludes_it_from_scores(tokens, reason, answer):
    class Tokenizer:
        def convert_tokens_to_ids(self, text):
            return {"<think>": 101, "</think>": 102}[text]

        def decode(self, ids, **kwargs):
            return "".join(str(t) for t in ids if t)

    result = judge_inference.decode_response(tokens, Tokenizer(), {0}, True)
    assert (result["finish_reason"], result["raw_response"]) == (reason, answer)
    if answer:
        assert result["generated_tokens"] == 5 and result["reasoning_tokens"] == 1


def test_batch_scoring_joins_each_candidate_to_its_analysis_after_deferrals():
    rows = [{"diff": str(i), "raw_output": f"candidate-{i}"} for i in range(3)]

    def complete(prompts):
        inputs = [json.loads(messages[-1]["content"]) for messages in prompts]
        if "candidate_subject" in inputs[0]:
            assert [item["candidate_subject"] for item in inputs] == ["candidate-0", "candidate-2"]
            assert [item["analysis"]["before"] for item in inputs] == ["0", "2"]
            return [
                {
                    "raw_response": json.dumps(criterion_response(coverage=i == 0)),
                    "finish_reason": "eos",
                }
                for i in range(2)
            ]
        assert inputs == [{"diff": str(i)} for i in range(3)]
        return [
            {
                "raw_response": json.dumps(FACTS | {"before": str(i)}),
                "finish_reason": "token_limit" if i == 1 else "eos",
            }
            for i in range(3)
        ]

    answers = judge_inference.judge_batches(rows, complete)
    assert [judging.verdict(a)["rating"] for a in answers] == ["accurate", "uncertain", "partial"]


@pytest.mark.parametrize("evidence", [[], [""], ["ok", " "], ["ok", 2], {"line": "+x"}])
def test_invalid_evidence_defers_without_scoring(evidence):
    analysis = {"raw_response": json.dumps(FACTS | {"evidence": evidence}), "finish_reason": "eos"}
    answers = judge_inference.judge_batches(
        [{"diff": "change", "raw_output": "subject"}], lambda _: pytest.fail("scored"), [analysis]
    )
    assert judging.verdict(answers[0])["error"] == "analysis_invalid_response"


def test_mistral_accepts_one_fenced_object_per_stage_and_retains_raw_answers():
    def fenced(data):
        return {"raw_response": f"```json\n{json.dumps(data)}\n```", "finish_reason": "eos"}

    analysis, score = fenced(FACTS), fenced(criterion_response())
    assert judging.analysis_facts(analysis) is None
    assert judging.verdict(score)["error"] == "invalid_response"
    replies = iter([[analysis], [score]])
    [answer] = judge_inference.judge_batches(
        [{"diff": "change", "raw_output": "subject"}], lambda _: next(replies), allow_fence=True
    )
    assert answer["raw_response"] == score["raw_response"]
    assert answer["analysis"] == analysis
    assert judging.verdict(answer, allow_fence=True)["rating"] == "accurate"
    for extra in ("More detail", score["raw_response"]):
        mixed = score | {"raw_response": score["raw_response"] + "\n" + extra}
        assert judging.verdict(mixed, allow_fence=True)["error"] == "invalid_response"


@pytest.mark.parametrize("failure", [None, "model", "prompt", "digest", "returned"])
def test_colab_reuses_only_the_matching_first_pass(run_directory, cloud, worker, failure):
    rows, digest = evaluation.approved_predictions(run_directory)
    size = "8b-thinking"
    model, revision = judging.MODELS[size]
    contract = judging.protocol(size) | {
        "model_id": model,
        "model_revision": "wrong" if failure == "model" else revision,
        "gpu": "NVIDIA L4",
        "dtype": "bfloat16",
        "generation_config": judging.generation_settings(size),
    }
    # The original parser deferred analyses with multiple evidence lines.
    contract.pop("allow_evidence_lines")
    if failure == "prompt":
        contract["analysis_prompt"] = "changed"
    document = judging.new_judgments(rows, "wrong" if failure == "digest" else digest, contract)
    analysis = {
        "finish_reason": "eos",
        "raw_response": json.dumps(FACTS | {"evidence": ["-old", "+new"]}),
        "generated_tokens": 20,
        "reasoning_tokens": 4,
    }
    assert judging.analysis_facts(analysis, allow_lines=True)["evidence"] == "-old\n+new"
    for row in rows:
        response = judging.combine_stages(analysis | {"private": "excluded"}, None)
        document["results"].append({"id": row["id"], **response, **judging.verdict(response)})
    path = run_directory / "pilot.json"
    path.write_text(json.dumps(document))

    def score(directory, gpu):
        report = worker(directory, gpu)
        if failure == "returned":
            report["results"][0]["analysis"]["generated_tokens"] += 1
        return report

    cloud.judge = score
    result = invoke(
        "--check",
        "judge",
        "--validation-run",
        str(run_directory),
        "--judge-model",
        size,
        "--reuse-analysis",
        str(path),
    )
    assert result == int(failure is not None)
    if failure in {"model", "prompt", "digest"}:
        assert not cloud.attempts
        return
    uploaded = pq.read_table(io.BytesIO(cloud.upload["judge-input.parquet"]))
    assert uploaded.column_names == ["id", "diff", "raw_output", "analysis"]
    assert [json.loads(s) for s in uploaded["analysis"].to_pylist()] == [analysis] * len(rows)
    state = saved_run(run_directory)
    assert state["cleanup"] == "complete"
    output = run_directory / "runs" / state["run_id"] / "two-stage-judge.json"
    if failure:
        assert not output.exists()
    else:
        scored = json.loads(output.read_text())
        assert scored["contract"]["analysis_source"] == state["analysis_source"]
        assert all(
            r["rating"] == "accurate" and r["analysis"] == analysis for r in scored["results"]
        )


@pytest.mark.parametrize(
    "size,capacity", [("14b-thinking", 2), ("coder-30b", 1), ("8b-thinking", 0)]
)
def test_batches_unpad_generated_answers_and_restore_order_across_context_overflow(
    monkeypatch, size, capacity
):
    cuda = SimpleNamespace(
        mem_get_info=lambda: (10**9, 10**9),
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        OutOfMemoryError=MemoryError,
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=cuda, inference_mode=nullcontext)
    )
    thinking = size.endswith("-thinking")

    class Tokenizer:
        def apply_chat_template(self, prompt, **options):
            assert bool(options.get("enable_thinking")) == thinking
            return prompt

        def pad(self, values, **options):
            rows = values["input_ids"]
            assert self.padding_side == "left"
            return Inputs(
                input_ids=np.array([[0] * (len(rows[-1]) - len(row)) + row for row in rows])
            )

        def convert_tokens_to_ids(self, token):
            return {"<think>": 101, "</think>": 102}[token]

        def decode(self, tokens, **kwargs):
            return str(tokens[0])

    def generate(input_ids, generation_config):
        if len(input_ids) > capacity:
            raise MemoryError("Insufficient GPU memory")
        extra = [101, 77, 102] if thinking else []
        return np.array([list(row) + extra + [row[-1], 0, 0] for row in input_ids])

    text = SimpleNamespace(
        num_hidden_layers=1, num_key_value_heads=1, head_dim=1, max_position_embeddings=8192
    )
    model = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: text), device="cuda", generate=generate
    )
    config = SimpleNamespace(eos_token_id=0, **judging.generation_settings(size))

    def run():
        return judge_inference.generate_batches(
            [[2, 3], [7] * 8500, [5]], model, Tokenizer(), config, judging.protocol(size)
        )

    if not capacity:
        with pytest.raises(MemoryError, match="Insufficient GPU memory"):
            run()
        return
    results = run()
    assert [r["raw_response"] for r in results] == ["3", "", "5"]
    assert results[1]["finish_reason"] == "not_generated"
    assert results[2]["prompt_tokens"] == 1 and results[2]["batch_size"] == capacity


@pytest.fixture
def worker(monkeypatch):
    def run(directory, gpu="NVIDIA RTX 3090"):
        def load(size):
            model, revision = judging.MODELS[size]
            diagnostic = valid_model_report() | {
                "model_id": model,
                "model_revision": revision,
                "model_class": judging.MODEL_CLASSES.get(size, "Qwen3ForCausalLM"),
                "cuda_device_name": gpu,
            }
            contract = judging.protocol(size) | {
                "model_id": model,
                "model_revision": revision,
                "gpu": gpu,
                "torch": diagnostic["torch_version"],
                "transformers": diagnostic["transformers_version"],
                "dtype": diagnostic["parameter_dtype"],
                "chat_template_sha256": "a" * 64,
                "generation_config": judging.generation_settings(size),
            }
            return None, None, None, contract, diagnostic

        def generate(messages, *_):
            inputs = json.loads(messages[-1]["content"])
            response = criterion_response() if "candidate_subject" in inputs else FACTS
            return {"raw_response": json.dumps(response), "finish_reason": "eos"}

        monkeypatch.setattr(judge_inference, "load_judge", load)
        monkeypatch.setattr(judge_inference, "generate", generate)
        monkeypatch.setitem(
            sys.modules, "transformers", SimpleNamespace(set_seed=lambda seed: None)
        )
        monkeypatch.setattr(
            judge_inference,
            "generate_batches",
            lambda prompts, *args: [
                generate(m) | {"generated_tokens": 12, "reasoning_tokens": 5} for m in prompts
            ],
        )
        path = directory / "simulated-report.json"
        judge_inference.main(directory / "judge-input.parquet", path)
        return json.loads(path.read_text())

    return run


@pytest.mark.parametrize(
    "size, gpu",
    [
        ("8b", "L4"),
        ("14b", "A100"),
        ("8b-thinking", "L4"),
        ("14b-thinking", "A100"),
        ("mistral-24b", "G4"),
        ("coder-30b", "G4"),
    ],
)
def test_colab_judges_approved_raw_outputs_and_keeps_labels_local(
    run_directory, cloud, worker, size, gpu, judge
):
    cloud.judge = worker
    (run_directory / judging.REVIEW_FILENAME).write_text("private")
    args = [] if size == "8b" else ["--judge-model", size, "--gpu", gpu]
    assert invoke("--check", "judge", "--validation-run", str(run_directory), *args) == 0
    assert cloud.attempts == [gpu] and cloud.active == {"unrelated": "T4"}
    assert set(cloud.upload) >= {"judge_inference.py", "judging.py", "review.py"}
    assert {name for name in cloud.upload if name.endswith((".json", ".parquet"))} == {
        "judge-input.parquet",
        "config.json",
    }
    uploaded = pq.read_table(io.BytesIO(cloud.upload["judge-input.parquet"]))
    assert uploaded.schema.metadata == {b"judge_model": size.encode()}
    rows, digest = evaluation.approved_predictions(run_directory)
    assert uploaded.to_pylist() == [
        {k: row[k] for k in ("id", "diff", "raw_output")} for row in rows
    ]
    assert rows[0]["valid"] is False
    state = saved_run(run_directory)
    assert state["cleanup"] == "complete"
    path = run_directory / "runs" / state["run_id"] / "two-stage-judge.json"
    document = json.loads(path.read_text())
    judging.validate_judgments(document, rows, digest, complete=True)
    assert document["contract"]["model_id"] == judging.MODELS[size][0]
    if size.endswith("-thinking"):
        assert document["contract"]["enable_thinking"]
        settings = document["contract"]["generation_config"]
        assert settings["do_sample"] and settings["max_new_tokens"] > 512
        assert (settings["temperature"], settings["top_p"], settings["top_k"]) == (0.6, 0.95, 20)
    assert [r["rating"] for r in document["results"]] == ["accurate", "accurate"]
    # Review the remote proposals without loading a local model or overwriting its results.
    (run_directory / judging.REVIEW_FILENAME).write_text(
        json.dumps(judging.empty_reviews(rows, digest))
    )
    judge.SAVED_JUDGE_RUN = path.parent
    execute_cell(judge, "judge-config")
    judge.run_directory = run_directory
    execute_cell(judge, "judge-load")
    execute_cell(judge, "judge-run")
    assert judge.summary["judge_estimated"]["correct"] == 2
    assert (path.parent / judge.SUMMARY_FILENAME).is_file()
    assert not (run_directory / judge.SUMMARY_FILENAME).exists()
    if size.endswith("-thinking"):
        document["results"][0]["analysis"]["reasoning_tokens"] = 0
        with pytest.raises(ValueError, match="completed reasoning"):
            judging.validate_judgments(document, rows, digest, complete=True)
    document["predictions_sha256"] = "other"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="exact predictions"):
        execute_cell(judge, "judge-run")


@pytest.mark.parametrize(
    "failure", [None, "input", "model", "settings", "prompt", "rows", "analysis"]
)
def test_vast_collects_only_matching_two_stage_results_and_always_cleans_up(
    run_directory, worker, failure
):
    def simulate(directory):
        report = worker(directory)
        if failure == "input":
            report["input_sha256"] = "another input"
        elif failure == "model":
            report["model_id"] = judging.MODELS["4b"][0]
        elif failure == "settings":
            report["contract"]["generation_config"]["do_sample"] = True
        elif failure == "prompt":
            report["contract"]["examples"] = []
        elif failure == "rows":
            report["results"].pop()
        elif failure == "analysis":
            del report["results"][0]["analysis"]
        return report

    launch, service = invoke_fake(run_directory, run_directory, check="judge", judge_model="8b")
    service["judge"] = simulate
    if failure:
        with pytest.raises(RunError):
            launch()
        assert not list((run_directory / "runs").glob("*/two-stage-judge.json"))
    else:
        path = launch()
        assert path.name == "two-stage-judge.json"
        assert json.loads(path.read_text())["contract"]["model_id"] == "Qwen/Qwen3-8B"
    assert [row["id"] for row in service["uploaded"]] == ["a", "z"]
    assert all(set(row) == {"id", "diff", "raw_output"} for row in service["uploaded"])
    assert service["rentals"] == 1 and service["resources"] == set()


def test_missing_approvals_fail_before_gpu_allocation(run_directory, cloud):
    data.prepare_validation(run_directory / "source.parquet", run_directory)
    report = json.loads((run_directory / "validation.json").read_text())
    data.save_predictions(report, run_directory, run_id="fixture")
    assert invoke("--check", "judge", "--validation-run", str(run_directory)) == 1
    assert cloud.attempts == []


@pytest.mark.parametrize(
    "args",
    [
        ["--check", "judge"],
        ["--judge-model", "4b"],
        ["--check", "judge", "--validation-run", ".", "--judge-model", "14b"],
        ["--check", "judge", "--validation-run", ".", "--dataset", "train.parquet"],
    ],
)
def test_conflicting_options_do_not_allocate_a_gpu(cloud, args):
    with pytest.raises(SystemExit) as exc:
        invoke(*args)
    assert exc.value.code == 2 and cloud.attempts == []

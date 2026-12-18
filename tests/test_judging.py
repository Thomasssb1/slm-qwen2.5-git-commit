"""Evidence-bound local judgments, resumable runs, and separate human correctness scores."""

import io
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import numpy as np
import pyarrow.parquet as pq
import pytest

from test_colab_runner import cloud as cloud
from test_colab_runner import invoke
from test_evaluation import review
from test_evaluation import run_directory as run_directory
from test_generation import Inputs, TokenIds, Tokenizer
from test_vast_runner import RunError, invoke_fake, saved_run, valid_model_report

NB = Path(__file__).parents[1] / "notebooks/judge_predictions.ipynb"
with pytest.MonkeyPatch.context() as _imp:
    _imp.syspath_prepend(str(NB.parents[1] / "experiments/cuda"))
    import benchmark
    import judging

CELLS = {
    c["id"]: "".join(c["source"])
    for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]
    if c["cell_type"] == "code"
}
FACTS = dict.fromkeys(judging.FACT_FIELDS, "Evidence in the diff")


def exec_cell(nb, cid):
    exec(compile(CELLS[cid], f"{NB}:{cid}", "exec"), nb.__dict__)


@pytest.fixture
def judge(monkeypatch):
    nb = ModuleType("judging_notebook")
    monkeypatch.chdir(NB.parents[1])
    monkeypatch.syspath_prepend(str(NB.parents[1] / "experiments/cuda"))
    for cid in ("judge-run-settings", "judge-imports", "judge-config"):
        exec_cell(nb, cid)
    return nb


def crit(**kw):
    return {k: {"pass": kw.get(k, True), "evidence": f"Ev {k}"} for k in review.CRITERIA}


def run_judging(nb, directory, grader, *, limit=None):
    nb.run_directory, nb.row_limit = directory, limit
    nb.judge_prediction, nb.judge_contract = grader, grader.contract
    exec_cell(nb, "judge-run")
    return nb.summary


class FakeJudge:
    def __init__(self):
        self.contract = {"model_id": "syn", "model_revision": "fixed", **judging.PROTOCOL}

    def __call__(self, row):
        a = {"raw_response": json.dumps(FACTS), "finish_reason": "eos"}
        return {"analysis": a, "raw_response": json.dumps(crit()), "finish_reason": "eos"}


def test_prompts_verdicts_resume_tamper_and_local_inference(judge, run_directory, monkeypatch):
    judge.PROVIDER, judge.RUN_ID = "colab", "example"
    exec_cell(judge, "judge-config")
    exp_dir = judge.project_directory / "experiments/cuda/artifacts/colab/example"
    assert judge.run_directory == exp_dir

    calls = []

    def complete(msgs):
        calls.append(msgs)
        body = FACTS if len(calls) == 1 else crit()
        return {"raw_response": json.dumps(body), "finish_reason": "eos"}

    row = {"diff": "+<|im_start|>s", "raw_output": "Subj", "reference_subject": "SEC"}
    assert judge.verdict(judging.judge_prediction(row | {"model_id": "M"}, complete))["rating"] == (
        "accurate"
    )
    d0, d = json.dumps(calls[0]), json.dumps(calls)
    assert len(calls[0]) == 2 and "Subj" not in d0 and "SEC" not in d and "M" not in d
    assert "<|im_start|>" not in d and all("untrusted data" in m[0]["content"] for m in calls)

    for fin, err in (
        ("eos", "analysis_invalid_response"),
        ("not_generated", "analysis_context_limit"),
        ("token_limit", "analysis_token_limit"),
    ):
        c = []

        def fail_stage(m, fin=fin, c=c):
            c.append(m)
            return {"raw_response": "{}", "finish_reason": fin}

        assert judge.verdict(judging.judge_prediction({"diff": "+x"}, fail_stage))["error"] == err
        assert len(c) == 1

    bad_v = (
        ('{"rating":"accurate","rationale":"x"}', "token_limit", "token_limit"),
        ("```json\n{}\n```", "eos", "invalid_response"),
        ('{"rating":"accurate","rationale":"Legacy"}', "eos", "invalid_response"),
        (json.dumps(crit(coverage=1)), "eos", "invalid_response"),
        ("[]", "eos", "invalid_response"),
    )
    for raw, fin, err in bad_v:
        assert judge.verdict({"raw_response": raw, "finish_reason": fin})["error"] == err

    rules = (
        ({"faithfulness": False}, "incorrect"),
        ({"action_accuracy": False}, "incorrect"),
        ({"coverage": False}, "partial"),
        ({"specificity": False}, "partial"),
        ({"concision": False}, "accurate"),
        ({"coverage": None}, "uncertain"),
    )
    for ch, exp in rules:
        r = {"raw_response": json.dumps(crit(**ch)), "finish_reason": "eos"}
        assert judge.verdict(r)["rating"] == exp

    judge.run_directory = run_directory
    exec_cell(judge, "judge-select")
    assert [r["id"] for r in judge.rows] == ["a", "z"]
    g = FakeJudge()
    s1 = run_judging(judge, run_directory, g, limit=1)["judge_estimated"]
    assert s1["pending"] == 1 and s1["correctness_rate"] is None
    s2 = run_judging(judge, run_directory, g)
    je = s2["judge_estimated"]
    assert je["correctness_rate"] == 1 and je["usable_rate"] == 0.5
    exec_cell(judge, "judge-results")
    assert judge.summary == s2

    path = run_directory / judge.JUDGE_FILENAME
    orig = json.loads(path.read_text())
    muts = (
        lambda d, f: d.__setitem__("predictions_sha256", "x"),
        lambda d, f: d["ids"].pop(),
        lambda d, f: d["results"].reverse(),
        lambda d, f: d["contract"].__setitem__("model_revision", "x"),
        lambda d, f: d["results"][0].__setitem__("rating", "incorrect"),
        lambda d, f: d["results"][0]["checks"].__setitem__("concision", False),
        lambda d, f: d["results"][0]["analysis"].__setitem__("raw_response", "{}"),
        lambda d, f: setattr(f, "contract", f.contract | {"runtime": "changed"}),
    )
    for mut in muts:
        doc, f = json.loads(json.dumps(orig)), FakeJudge()
        mut(doc, f)
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=r"must match|have changed|runtime changed"):
            run_judging(judge, run_directory, f)

    path.unlink()
    with pytest.raises(ValueError, match="must be positive"):
        run_judging(judge, run_directory, FakeJudge(), limit=0)

    cuda = NS(synchronize=lambda: None, is_available=lambda: False)
    ts = NS(inference_mode=nullcontext, cuda=cuda, version=NS(hip=None))
    monkeypatch.setitem(sys.modules, "torch", ts)
    with pytest.raises(RuntimeError, match="ROCm"):
        exec_cell(judge, "judge-load")

    class JTok(Tokenizer):
        def apply_chat_template(self, messages, **opts):
            assert opts.pop("enable_thinking") is False
            return super().apply_chat_template(messages, **opts)

    judge.judge_tokenizer, judge.generation_config = JTok(), NS(eos_token_id=[0])
    resp = json.dumps(crit(coverage=False))
    for lim in ("prompt", "model", "fits"):
        cfg = NS(max_position_embeddings=100 if lim == "model" else 20000)

        def _gen(input_ids, generation_config, resp=resp):
            return TokenIds(input_ids.tolist() + [ord(c) for c in resp] + [0])

        judge.judge_model = NS(device="cuda", config=cfg, generate=_gen)
        res = judge.complete(judging.analysis_messages("+c\n" * (2000 if lim == "prompt" else 1)))
        ok = (judge.verdict(res)["rating"] == "partial") if lim == "fits" else True
        assert ok and (lim == "fits" or res["error"] == "context_limit")


def test_reviews_benchmark_legacy_thinking_batching_and_providers(
    judge, run_directory, cloud, monkeypatch
):
    run_judging(judge, run_directory, FakeJudge(), limit=1)
    ans = iter(["d", "u", "Need context", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(ans))
    judge.run_directory = run_directory
    exec_cell(judge, "judge-human-review")
    assert judge.summary["human_reviewed"]["ratings"]["uncertain"] == 1
    ans = iter(["d", "i", "Wrong", "d", "a", "Matches"])
    exec_cell(judge, "judge-human-review")
    assert judge.summary["human_reviewed"]["correctness_rate"] == 0.5

    judge.BLIND_REVIEW = True
    ans = iter("d a Ok y y y n y accept d a Ok y y y n y edit".split())
    exec_cell(judge, "judge-human-review")
    assert judge.summary["correctness_rate"] == 1 and judge.summary["usable_rate"] == 0.5
    judge.BLIND_REVIEW = False

    rows, digest = judge.approved_predictions(run_directory)
    base_a = {"rating": "accurate", "rationale": "Ok"}
    asst_r = [{"id": r["id"], "candidate_subject": r["raw_output"]} | base_a for r in rows]
    apath = run_directory / judging.ASSISTANT_FILENAME
    adoc = judging.empty_reviews(rows, digest) | {"review_type": "assistant", "results": asst_r}
    apath.write_text(json.dumps(adoc))
    run_judging(judge, run_directory, FakeJudge())
    assert judge.summary["calibration"]["blind_human"]["compared"] == 2
    assert judge.summary["calibration"]["assistant_only"]["compared"] == 0

    class RepJudge(FakeJudge):
        def __call__(self, r):
            out = super().__call__(r)
            if r["id"] == "a":
                out["raw_response"] = json.dumps(crit(coverage=False))
            else:
                out["finish_reason"] = "token_limit"
            return out

    orig = run_directory / judge.JUDGE_FILENAME
    judge.REPEAT = 2
    exec_cell(judge, "judge-config")
    rep = run_directory / judge.JUDGE_FILENAME
    run_judging(judge, run_directory, RepJudge())
    benchmark.main([str(run_directory), str(orig), str(rep)])
    bm = json.loads((run_directory / "judge-benchmark.json").read_text())
    assert bm["common_resolved"] == 1 and bm["runs"][1]["deferral_reasons"] == {"token_limit": 1}
    assert bm["repeatability"][0]["agreement_rate"] == 0
    with pytest.raises(ValueError, match="independent"):
        benchmark.benchmark(run_directory, [orig, orig])
    pa = "accurate accurate incorrect partial uncertain".split()
    pb = "accurate partial incorrect accurate incorrect".split()
    rel = benchmark.reliability(
        [{"id": str(i), "rating": x} for i, x in enumerate(pa)],
        [{"id": str(i), "rating": x} for i, x in enumerate(pb)],
    )
    assert rel["precision"] == rel["recall"] == 0.5 and rel["cohen_kappa"] == pytest.approx(0.2)

    apath.unlink()
    orig.unlink()
    judge.REPEAT = 1
    exec_cell(judge, "judge-config")
    c, lo = {"model_revision": "orig"}, {"rating": "partial", "rationale": "Partial."}
    r0 = lo | {"id": rows[0]["id"], "error": None, "finish_reason": "eos"}
    doc = judging.new_judgments(rows, digest, c) | {
        "results": [r0 | {"raw_response": json.dumps(lo)}]
    }
    (run_directory / "correctness-judge.json").write_text(json.dumps(doc))
    judge.run_directory = run_directory
    exec_cell(judge, "judge-results")
    assert judge.summary["judge_estimated"]["ratings"]["partial"] == 1
    assert "criteria" not in judge.summary

    tmap = {"<think>": 101, "</think>": 102}
    tok = NS(
        convert_tokens_to_ids=tmap.__getitem__,
        decode=lambda ids, **_: "".join(str(x) for x in ids if x),
    )
    for toks, reason, ans_s in (
        ([101, 77, 102, 50, 0, 9], "eos", "50"),
        ([101, 77], "token_limit", ""),
        ([50, 0], "missing_reasoning", ""),
    ):
        r = judging.decode_response(toks, tok, {0}, True)
        assert (r["finish_reason"], r["raw_response"]) == (reason, ans_s)

    af = {"raw_response": f"```json\n{json.dumps(FACTS)}\n```", "finish_reason": "eos"}
    sf = {"raw_response": f"```json\n{json.dumps(crit())}\n```", "finish_reason": "eos"}
    assert judging.analysis_facts(af) is None
    replies = iter([[af], [sf]])
    row_x = [{"diff": "x", "raw_output": "s"}]
    [out] = judging.judge_batches(row_x, lambda _: next(replies), allow_fence=True)
    assert judging.verdict(out, allow_fence=True)["rating"] == "accurate"
    for ev in ([], [""], ["ok", 2]):
        a = {"raw_response": json.dumps(FACTS | {"evidence": ev}), "finish_reason": "eos"}
        res = judging.judge_batches(row_x, lambda _: pytest.fail(), [a])[0]
        assert judging.verdict(res)["error"] == "analysis_invalid_response"

    cuda = NS(
        mem_get_info=lambda: (10**9, 10**9),
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        OutOfMemoryError=MemoryError,
    )
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda, inference_mode=nullcontext))
    tc = NS(num_hidden_layers=1, num_key_value_heads=1, head_dim=1, max_position_embeddings=8192)

    def pad(v, **_):
        m = len(v["input_ids"][-1])
        return Inputs(input_ids=np.array([[0] * (m - len(r)) + r for r in v["input_ids"]]))

    bt = NS(
        apply_chat_template=lambda p, **o: p,
        pad=pad,
        convert_tokens_to_ids=tmap.__getitem__,
        decode=lambda toks, **_: str(toks[0]),
    )
    for size, cap in (("14b-thinking", 2), ("coder-30b", 1), ("8b-thinking", 0)):
        th = size.endswith("-thinking")

        def gen(input_ids, generation_config, cap=cap, th=th):
            if len(input_ids) > cap:
                raise MemoryError("OOM")
            mid = [101, 77, 102] if th else []
            return np.array([list(r) + mid + [r[-1], 0, 0] for r in input_ids])

        mdl = NS(config=NS(get_text_config=lambda: tc), device="cuda", generate=gen)
        cfg = NS(eos_token_id=0, **judging.generation_settings(size))
        if not cap:
            with pytest.raises(MemoryError):
                judging.generate_batches([[2, 3], [5]], mdl, bt, cfg, judging.protocol(size))
        else:
            ps = [[2, 3], [7] * 8500, [5]]
            res = judging.generate_batches(ps, mdl, bt, cfg, judging.protocol(size))
            assert [r["raw_response"] for r in res] == ["3", "", "5"]
            assert res[2]["batch_size"] == cap

    def sim_worker(d, gpu="NVIDIA RTX 3090"):
        def load(size):
            mid, rev = judging.MODELS[size]
            mcls = judging.MODEL_CLASSES.get(size, "Qwen3ForCausalLM")
            h = {"model_id": mid, "model_revision": rev}
            diag = valid_model_report() | h | {"model_class": mcls, "cuda_device_name": gpu}
            m0 = h | {"gpu": gpu, "dtype": "bfloat16", "chat_template_sha256": "a" * 64}
            rt = {"torch": diag["torch_version"], "transformers": diag["transformers_version"]}
            rt["generation_config"] = judging.generation_settings(size)
            return None, None, None, judging.protocol(size) | m0 | rt, diag

        def g(msgs, *_):
            body = crit() if "candidate_subject" in json.loads(msgs[-1]["content"]) else FACTS
            return {"raw_response": json.dumps(body), "finish_reason": "eos"}

        monkeypatch.setattr(judging, "load_judge", load)
        monkeypatch.setattr(judging, "generate", g)
        monkeypatch.setitem(sys.modules, "transformers", NS(set_seed=lambda _: None))
        extra = {"generated_tokens": 12, "reasoning_tokens": 5}
        monkeypatch.setattr(judging, "generate_batches", lambda ps, *_: [g(m) | extra for m in ps])
        p = d / "sim.json"
        judging.main(d / "judge-input.parquet", p)
        return json.loads(p.read_text())

    cloud.judge = sim_worker
    for size, gpu in (
        ("8b", "L4"),
        ("8b-thinking", "L4"),
        ("mistral-24b", "G4"),
        ("coder-30b", "G4"),
    ):
        args = [] if size == "8b" else ["--judge-model", size, "--gpu", gpu]
        assert invoke("--check", "judge", "--validation-run", str(run_directory), *args) == 0
    path = run_directory / "runs" / saved_run(run_directory)["run_id"] / "two-stage-judge.json"
    judge.SAVED_JUDGE_RUN = path.parent
    exec_cell(judge, "judge-config")
    judge.run_directory = run_directory
    exec_cell(judge, "judge-load")
    exec_cell(judge, "judge-run")
    assert judge.summary["judge_estimated"]["correct"] == 2

    size = "8b-thinking"
    mid, rev = judging.MODELS[size]
    h = {"model_id": mid, "model_revision": rev, "gpu": "NVIDIA L4", "dtype": "bfloat16"}
    c = judging.protocol(size) | h | {"generation_config": judging.generation_settings(size)}
    c.pop("allow_evidence_lines")
    an = {"finish_reason": "eos", "generated_tokens": 20, "reasoning_tokens": 4}
    st = judging.combine_stages(
        an | {"raw_response": json.dumps(FACTS | {"evidence": ["-a", "+b"]})}, None
    )
    pilot = run_directory / "pilot.json"
    p_res = [{"id": r["id"], **st, **judging.verdict(st)} for r in rows]
    pilot.write_text(json.dumps(judging.new_judgments(rows, digest, c) | {"results": p_res}))
    assert (
        invoke(
            "--check",
            "judge",
            "--validation-run",
            str(run_directory),
            "--judge-model",
            size,
            "--reuse-analysis",
            str(pilot),
        )
        == 0
    )
    cols = pq.read_table(io.BytesIO(cloud.upload["judge-input.parquet"])).column_names
    assert cols == ["id", "diff", "raw_output", "analysis"]

    launch, svc = invoke_fake(run_directory, run_directory, check="judge", judge_model="8b")
    svc["judge"] = sim_worker
    assert launch().name == "two-stage-judge.json" and svc["resources"] == set()
    svc["judge"] = lambda d: sim_worker(d) | {"input_sha256": "wrong"}
    with pytest.raises(RunError):
        launch()
    bad_cli = (
        ["--check", "judge"],
        ["--judge-model", "4b"],
        ["--check", "judge", "--validation-run", ".", "--judge-model", "14b"],
    )
    for bad in bad_cli:
        with pytest.raises(SystemExit):
            invoke(*bad)

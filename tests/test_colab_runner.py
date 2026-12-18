"""Colab CLI boundary tests. No Google account, local GPU or private data required."""

import hashlib
import io
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest

from test_evaluation import evaluation
from test_validation import data, report_for
from test_validation import split as split
from test_vast_runner import (
    command_tools,
    runner,
    saved_run,
    valid_inference_report,
    valid_model_report,
    valid_report,
)
from test_vast_runner import training_file as training_file

colab = runner.colab


class Colab:
    """Emulate the CLI's remote sessions and files across separate invocations."""

    def __init__(self):
        self.active = {"unrelated": "T4"}
        self.attempts = []
        self.upload = {}
        self.failure = None
        self.rate = "1.94"

    def run(self, directory, arguments, *, timeout=300, **options):
        assert arguments[: len(colab.CLI)] == colab.CLI
        assert timeout > 0
        command, *args = arguments[len(colab.CLI) :]
        output = ""
        if command == "usage":
            output = f"Current balance: 200.00 compute units\nUsage rate: {self.rate}/hr\nActive assignments: {len(self.active)}\n"
        elif command == "sessions":
            output = (
                "\n".join(
                    f"[{name}] endpoint | Hardware: {gpu} | Shape: Standard | Variant: GPU"
                    for name, gpu in self.active.items()
                )
                or "[colab] No active sessions found on server."
            )
        else:
            flag, label, *args = args
            assert flag == "-s" and label == "qwen-cuda-" + directory.name
            if command == "new":
                gpu = args[0].removeprefix("--gpu=")
                self.attempts.append(gpu)
                self.high_mem = "--high-mem" in args
                assert json.loads((directory / "run.json").read_text())["cleanup"] == "pending"
                if gpu == "invalid":
                    raise command_tools.CommandError("invalid GPU", "unsupported value")
                if self.failure == "unavailable":
                    raise command_tools.CommandError("unavailable", "Backend returned HTTP 503")
                if gpu == "H100":
                    raise command_tools.CommandError("refused", "Backend rejected accelerator")
                self.active[label] = "T4" if self.failure == "wrong-gpu" else gpu.upper()
                if self.failure == "lost-response":
                    raise command_tools.CommandError(
                        "new timed out", "Allocation request timed out"
                    )
            elif command == "stop":
                if label not in self.active:
                    raise command_tools.CommandError(
                        "missing", f"[colab] Session '{label}' not found."
                    )
                if self.failure == "stop":
                    raise command_tools.CommandError("failed to stop", "")
                del self.active[label]
            elif command == "upload":
                assert label in self.active and args[1] == "content/worker.zip"
                with ZipFile(directory / args[0]) as archive:
                    self.upload = {name: archive.read(name) for name in archive.namelist()}
            elif command == "exec":
                assert args[:3] == ["--timeout", "0", "-f"]
                assert Path(args[3]).is_file()
                if self.failure == "interrupt":
                    raise KeyboardInterrupt
                if self.failure == "timeout":
                    raise subprocess.TimeoutExpired(arguments, timeout)
                config = json.loads(self.upload["config.json"])
                check = config["check"]
                assert self.upload[runner.CHECKS[check]["script"]]
                if check == "validation":
                    inputs = pq.read_table(io.BytesIO(self.upload[config["sample"]]))
                    report = report_for(directory, inputs.to_pylist())
                elif check == "judge":
                    report = self.judge(directory, "NVIDIA " + self.active[label])
                else:
                    report = {
                        "cuda": valid_report,
                        "model": valid_model_report,
                        "inference": valid_inference_report,
                    }[check]()
                if self.failure == "bad-report":
                    report["cuda_tensor_checksum"] = -1
                self.result = json.dumps(
                    {
                        "run_id": "other" if self.failure == "wrong-run" else config["run_id"],
                        "report": report | {"cuda_device_name": "NVIDIA " + self.active[label]},
                        "outcome": "failed" if self.failure == "worker" else "passed",
                        "log": "worker output",
                    }
                )
            elif command == "download":
                assert args[0] == "content/result.json"
                (directory / args[1]).write_text(self.result, encoding="utf-8")
            else:
                pytest.fail(f"Unexpected Colab operation {command}")
        return subprocess.CompletedProcess(arguments, 0, output, "")


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    service = Colab()
    monkeypatch.setattr(runner, "PROJECT_DIRECTORY", tmp_path)
    for name in ("VAST_API_KEY", "VASTAI_API_KEY", "VAST_IMAGE_LOGIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        colab, "run_colab", partial(colab.run_colab, runs_directory=tmp_path / "runs")
    )
    monkeypatch.setattr(
        command_tools.Commands, "run", lambda self, *a, **kw: service.run(self.directory, *a, **kw)
    )
    return service


def invoke(*args):
    return runner.main(["--provider", "colab", *args])


@pytest.mark.parametrize("corrupt", [False, True])
def test_worker_checks_uploaded_bytes_before_launching_the_selected_script(
    tmp_path, training_file, monkeypatch, corrupt
):
    monkeypatch.syspath_prepend(str(colab.CUDA_DIRECTORY))
    import colab_worker
    import startup

    content = tmp_path / "content"
    content.mkdir()
    state = {"run_id": "example", "check": "cuda"}
    colab.bundle_worker(content, state, training_file)

    def remote_path(name):
        return tmp_path / name.lstrip("/")

    def install(root):
        if corrupt:
            (root / training_file.name).write_bytes(b"corrupt")
        # Exercise the real worker, input checksum, subprocess and report envelope on CPU.
        (root / "smoke_test.py").write_text(
            "from pathlib import Path\n"
            f"assert Path({str(tmp_path / 'datasets/train.parquet')!r}).read_bytes() == "
            f"Path({str(training_file)!r}).read_bytes()\n"
            f"Path({str(tmp_path / 'artifacts/cuda-smoke.json')!r}).write_text('{{\"ok\": true}}')\n"
        )
        return sys.executable

    monkeypatch.setattr(colab_worker, "Path", remote_path)
    monkeypatch.setattr(startup, "Path", remote_path)
    monkeypatch.setattr(colab_worker, "install", install)
    monkeypatch.setattr(colab_worker.os, "environ", colab_worker.os.environ.copy())
    colab_worker.main()
    result = json.loads((content / "result.json").read_text())
    assert result["run_id"] == "example"
    if corrupt:
        assert result["outcome"] == "failed" and "ValueError" in result["log"]
        assert not (tmp_path / "datasets/train.parquet").exists()
    else:
        assert result["outcome"] == "passed" and result["report"] == {"ok": True}


@pytest.mark.parametrize("check", ["cuda", "model", "inference"])
def test_checks_upload_only_the_required_input_and_save_validated_reports(
    tmp_path, cloud, training_file, check
):
    dataset = training_file if check == "cuda" else tmp_path / "does-not-exist"
    assert invoke("--check", check, "--dataset", str(dataset)) == 0
    state = saved_run(tmp_path)
    assert state["backend"] == "colab" and state["gpu"] == "L4"
    assert state["hourly_units"] == 1.94 and state["max_hourly_units"] == 3
    assert state["cleanup"] == "complete" and state["outcome"] == "passed"
    assert cloud.active == {"unrelated": "T4"}
    directory = tmp_path / "runs" / state["run_id"]
    report = json.loads((directory / runner.CHECKS[check]["report"]).read_text())
    assert report["cuda_device_name"] == "NVIDIA L4"
    assert (directory / "smoke.log").read_text() == "worker output"
    inputs = {name for name in cloud.upload if name.endswith(".parquet")}
    if check == "cuda":
        assert inputs == {"train.parquet"}
        sample = cloud.upload["train.parquet"]
        assert pq.read_table(io.BytesIO(sample)).to_pylist() == [
            {"id": "a", "diff": "+first", "subject": "Add fixture"}
        ]
        assert (
            json.loads(cloud.upload["config.json"])["sample_sha256"]
            == hashlib.sha256(sample).hexdigest()
        )
    else:
        assert not inputs


def test_colab_validation_keeps_references_local_and_produces_evaluable_predictions(
    tmp_path, cloud, split
):
    source, reviewed, rows = split
    assert (
        invoke(
            "--check",
            "validation",
            "--dataset",
            str(source),
            "--reviewed-validation",
            str(reviewed),
            "--gpu",
            "H100",
            "--gpu",
            "L4",
        )
        == 0
    )
    assert cloud.attempts == ["H100", "L4"]
    assert {p for p in cloud.upload if p.endswith(".parquet")} == {data.INPUT_FILENAME}
    inputs = pq.read_table(io.BytesIO(cloud.upload[data.INPUT_FILENAME]))
    assert inputs.to_pylist() == [{"id": r["id"], "diff": r["diff"]} for r in rows]
    assert not {"run.json", ".env", "run.py", "Dockerfile"} & cloud.upload.keys()
    assert not any(b"PRIVATE_REFERENCE" in content for content in cloud.upload.values())
    directory = tmp_path / "runs" / saved_run(tmp_path)["run_id"]
    result = evaluation.evaluate(directory)
    assert result["cohorts"]["all_validation"]["rows"] == 2
    assert result["cohorts"]["approved_references"]["rows"] == 1
    assert result["run_id"] == directory.name
    assert cloud.active == {"unrelated": "T4"}


@pytest.mark.parametrize(
    "failure",
    ["lost-response", "wrong-gpu", "timeout", "interrupt", "bad-report", "wrong-run", "worker"],
)
def test_failed_run_stops_its_own_session_and_never_rents_a_second_gpu(tmp_path, cloud, failure):
    cloud.failure = failure
    assert invoke("--check", "model", "--gpu", "L4", "--gpu", "A100") == (
        130 if failure == "interrupt" else 1
    )
    assert cloud.attempts == ["L4"] and cloud.active == {"unrelated": "T4"}
    state = saved_run(tmp_path)
    assert state["outcome"] == "failed" and state["cleanup"] == "complete"
    if failure in ("lost-response", "wrong-gpu"):
        assert not cloud.upload


@pytest.mark.parametrize("rate", ["1.95", "unknown"])
def test_unverified_or_excessive_colab_rate_stops_before_upload(cloud, rate):
    cloud.rate = rate
    assert invoke("--check", "model", "--max-hourly-units", "1.94") == 1
    assert not cloud.upload and cloud.active == {"unrelated": "T4"}


def test_colab_high_ram_and_missing_session_after_503(cloud, tmp_path):
    cloud.rate = "16.00"
    assert (
        invoke("--check", "model", "--gpu", "A100", "--high-mem", "--max-hourly-units", "15") == 1
    )
    assert cloud.high_mem and saved_run(tmp_path)["high_mem"]
    assert not cloud.upload and cloud.active == {"unrelated": "T4"}
    with pytest.raises(SystemExit):
        runner.main(["--provider", "vast", "--high-mem"])
    cloud.rate = "1.00"
    for orphan in (False, True):
        before = set((tmp_path / "runs").glob("*/run.json"))
        cloud.active, cloud.failure = ({"?": "A100"} if orphan else {}), "unavailable"
        assert invoke("--check", "model", "--gpu", "A100") == 1
        [st] = set((tmp_path / "runs").glob("*/run.json")) - before
        data = json.loads(st.read_text())
        assert data["outcome"] == "failed" and data["cleanup"] == (
            "failed" if orphan else "complete"
        )
        assert not cloud.upload


@pytest.mark.parametrize("gpu", ["invalid", "H100"])
def test_definitive_allocation_rejection_does_not_leave_pending_cleanup(tmp_path, cloud, gpu):
    assert invoke("--check", "model", "--gpu", gpu) == 1
    assert saved_run(tmp_path)["cleanup"] == "not-needed"
    assert not cloud.upload


def test_missing_login_explains_setup_and_redacts_the_auth_link(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "PROJECT_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        colab, "run_colab", partial(colab.run_colab, runs_directory=tmp_path / "runs")
    )
    monkeypatch.setattr(
        colab,
        "CLI",
        [
            sys.executable,
            "-c",
            "import sys; print(sys.argv[1], 'https://example.invalid/login?code=private'); sys.exit(1)",
        ],
    )
    assert invoke("--check", "model") == 1
    assert "colab usage" in capsys.readouterr().err
    assert saved_run(tmp_path)["cleanup"] == "not-needed"
    [log] = (tmp_path / "runs").glob("*/*.log")
    assert log.read_text().strip() == "usage https://example.invalid/login?[redacted]"


def test_cleanup_auto_detects_colab_retries_and_preserves_the_report(tmp_path, cloud, capsys):
    cloud.failure = "stop"
    assert invoke("--check", "model") == 1
    state = saved_run(tmp_path)
    assert state["outcome"] == "passed" and state["cleanup"] == "failed"
    assert "--cleanup" in capsys.readouterr().err
    directory = tmp_path / "runs" / state["run_id"]
    before = (directory / "model-load.json").read_bytes()
    cloud.failure = None
    with pytest.raises(SystemExit):
        runner.main(["--provider", "vast", "--cleanup", str(directory)])
    assert state["label"] in cloud.active
    for _ in range(2):
        assert runner.main(["--cleanup", str(directory)]) == 0
    assert cloud.active == {"unrelated": "T4"}
    assert saved_run(tmp_path)["cleanup"] == "complete"
    assert (directory / "model-load.json").read_bytes() == before


@pytest.mark.parametrize(
    "args",
    [
        ["--max-hourly-price", "0.1"],
        ["--aws-region", "x"],
        ["--image-repository", "x"],
        ["--max-hourly-units", "nan"],
        ["--max-hourly-units", "0"],
        ["--timeout-minutes", "121"],
    ],
)
def test_colab_rejects_misapplied_or_invalid_limits_before_creating_a_run(tmp_path, cloud, args):
    with pytest.raises(SystemExit) as error:
        invoke("--check", "model", *args)
    assert error.value.code == 2 and not (tmp_path / "runs").exists()

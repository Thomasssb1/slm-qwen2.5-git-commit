"""Exercise private transfer URLs and the container wrapper without AWS or a GPU."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlparse

import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

CUDA = Path(__file__).parents[1] / "experiments/cuda"
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(CUDA))
    from cuda_runner import RunError, storage

spec = importlib.util.spec_from_file_location("cuda_startup", CUDA / "startup.py")
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


class Clock:
    def __init__(self):
        self.now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "local-fixture")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "local-fixture-secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    return storage.Transfer("eu-west-2")


@pytest.mark.parametrize("filename", ["train.parquet", "validation-input.parquet"])
def test_prepare_uploads_sample_and_signs_only_its_get_and_result_put(tmp_path, transfer, filename):
    sample = tmp_path / filename
    sample.write_bytes(b"one private row")
    with Stubber(transfer.client) as stub:
        stub.add_response(
            "put_object",
            {},
            {
                "Bucket": "test-bucket",
                "Key": filename,
                "Body": sample.read_bytes(),
            },
        )
        run_config = transfer.prepare("test-bucket", sample, "run-id", 3900)
        stub.assert_no_pending_responses()
    assert run_config["sample_sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()
    for key, path in (("sample_url", "/" + filename), ("result_url", "/result.json")):
        url = urlparse(run_config[key])
        query = parse_qs(url.query)
        assert url.scheme == "https"
        assert url.hostname == "test-bucket.s3.eu-west-2.amazonaws.com"
        assert url.path == path
        assert query["X-Amz-Expires"] == ["3900"]
        assert query["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
        assert len(query["X-Amz-Signature"][0]) == 64
    assert parse_qs(urlparse(run_config["result_url"]).query)["X-Amz-SignedHeaders"] == [
        "content-type;host"
    ]
    assert "local-fixture-secret" not in json.dumps(run_config)


def test_missing_aws_credentials_fail_before_provisioning(monkeypatch):
    class Session:
        def get_credentials(self):
            return None

    monkeypatch.setattr(storage.boto3, "Session", lambda **kwargs: Session())
    with pytest.raises(RunError, match="Configure AWS credentials"):
        storage.Transfer(None)


def test_model_transfer_only_signs_result_upload_without_sending_a_sample(transfer):
    # No S3 requests are expected: a model load uses only the public checkpoint.
    with Stubber(transfer.client):
        run_config = transfer.prepare("test-bucket", None, "model-run", 3900)
    assert "sample_url" not in run_config
    assert "sample_sha256" not in run_config
    assert urlparse(run_config["result_url"]).path == "/result.json"
    assert run_config["run_id"] == "model-run"


def test_judge_renews_upload_and_next_read_links_while_waiting(tmp_path, monkeypatch, transfer):
    clock = Clock()
    monkeypatch.setattr(storage, "time", clock)
    issued = []

    def upload(*, Bucket, Key, Body):
        assert (Bucket, Key) == ("test-bucket", "links.json")
        issued.append(json.loads(Body))

    def missing(**kwargs):
        raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")

    monkeypatch.setattr(transfer.client, "put_object", upload)
    monkeypatch.setattr(transfer.client, "get_object", missing)
    config = transfer.prepare("test-bucket", None, "run-id", 400, check="judge")
    with pytest.raises(RunError, match="rental time limit"):
        transfer.collect("test-bucket", tmp_path, "run-id", 100, check="judge")
    assert len(issued) == 3
    for name, path in (("refresh_url", "/links.json"), ("result_url", "/result.json")):
        assert config[name] == issued[0][name]
        assert all(urlparse(item[name]).path == path for item in issued)
        assert [parse_qs(urlparse(item[name]).query)["X-Amz-Expires"][0] for item in issued] == [
            "400",
            "100",
            "40",
        ]


def test_missing_result_polls_until_deadline(tmp_path, transfer, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(storage, "time", clock)
    with Stubber(transfer.client) as stub:
        for _ in range(2):
            stub.add_client_error("get_object", "NoSuchKey", http_status_code=404)
        with pytest.raises(RunError, match="within the rental time limit"):
            transfer.collect("test-bucket", tmp_path, "run-id", 10)
        stub.assert_no_pending_responses()
    assert clock.now == 10
    assert not (tmp_path / "cuda-smoke.json").exists()


def test_access_denied_does_not_wait_until_timeout(tmp_path, transfer):
    with Stubber(transfer.client) as stub:
        stub.add_client_error("get_object", "AccessDenied", http_status_code=403)
        with pytest.raises(ClientError, match="AccessDenied"):
            transfer.collect("test-bucket", tmp_path, "run-id", float("inf"))
        stub.assert_no_pending_responses()


@pytest.mark.parametrize(
    "payload, message, check",
    [
        (b"x" * (2 * 1024 * 1024 + 1), "oversized", "cuda"),
        (b"[]", "does not belong", "cuda"),
        (b'{"run_id":"different"}', "does not belong", "cuda"),
        (b'{"run_id":"run-id","outcome":"passed"}', "does not prove", "cuda"),
        (b"[]", "does not belong", "validation"),
        (b'{"run_id":"different"}', "does not belong", "validation"),
        (b'{"run_id":"run-id","outcome":"passed"}', "does not prove", "validation"),
    ],
    ids=[
        "oversized",
        "wrong-shape",
        "wrong-run",
        "missing-report",
        "validation-wrong-shape",
        "validation-wrong-run",
        "validation-missing-report",
    ],
)
def test_invalid_remote_results_cannot_pass(tmp_path, transfer, payload, message, check):
    with Stubber(transfer.client) as stub:
        stub.add_response("get_object", {"Body": io.BytesIO(payload)})
        with pytest.raises(RunError, match=message):
            transfer.collect("test-bucket", tmp_path, "run-id", float("inf"), check=check)


@pytest.fixture
def http_transfer():
    state = {"sample": b"private sample", "result": None, "put_failures": 0, "get_status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(state["get_status"])
            self.end_headers()
            self.wfile.write(state["sample"])

        def do_PUT(self):
            state["upload_path"] = self.path
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if state["put_failures"]:
                state["put_failures"] -= 1
                self.send_response(503)
            else:
                state["result"] = json.loads(data)
                state["content_type"] = self.headers["Content-Type"]
                self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("tamper", [None, "result_url", "refresh_url"])
def test_worker_renews_signatures_without_redirecting_results(http_transfer, monkeypatch, tamper):
    base = http_transfer["url"]
    original = {"result_url": base + "/out?old", "refresh_url": base + "/links?old"}
    new = {name: url.replace("old", "new") for name, url in original.items()}
    if tamper:
        new[tamper] = base + "/unrelated?new"
    http_transfer["sample"] = json.dumps(new).encode()
    config = original | {"hold_seconds": 0}
    monkeypatch.setattr(remote, "execute", lambda cfg: {"outcome": "passed"})
    assert remote.main(config) == 0
    expected = original if tamper else new
    assert config["refresh_url"] == expected["refresh_url"]
    assert http_transfer["upload_path"] == expected["result_url"].removeprefix(base)


@pytest.mark.parametrize(
    "failure", [None, "cuda", "checksum", "download", "missing-report", "upload"]
)
@pytest.mark.parametrize("check", ["cuda", "validation"])
def test_container_downloads_runs_and_uploads_outcome_then_exits_after_hold(
    tmp_path, http_transfer, monkeypatch, failure, check
):
    sample = tmp_path / "train.parquet"
    report = tmp_path / "report.json"
    marker = tmp_path / "executed"
    script = tmp_path / "smoke.py"
    script.write_text(
        "from pathlib import Path\n"
        f"assert Path({str(sample)!r}).read_bytes() == b'private sample'\n"
        f"Path({str(marker)!r}).touch()\n"
        "print('smoke diagnostics')\n"
        + (
            f"Path({str(report)!r}).write_text('{{\"result\": 123}}')\n"
            if failure != "missing-report"
            else ""
        )
        + ("raise SystemExit(1)\n" if failure == "cuda" else "")
    )
    # A stale report must not turn a run that writes no report into a success.
    report.write_text('{"result": "stale"}')
    if failure == "download":
        http_transfer["get_status"] = 403
    http_transfer["put_failures"] = 3 if failure == "upload" else 1
    run_config = {
        "run_id": "fixture-run",
        "check": check,
        "sample_url": http_transfer["url"] + "/sample?secret=do-not-log",
        "sample_sha256": "wrong"
        if failure == "checksum"
        else hashlib.sha256(b"private sample").hexdigest(),
        "result_url": http_transfer["url"] + "/result?secret=do-not-log",
        "hold_seconds": 65,
    }
    clock = Clock()
    monkeypatch.setattr(remote, "time", clock)
    monkeypatch.setattr(
        remote,
        "execute",
        partial(
            remote.execute, sample=sample, report=report, command=[sys.executable, str(script)]
        ),
    )
    assert remote.main(run_config) == (1 if failure else 0)
    assert clock.now == 65
    assert marker.exists() == (failure not in {"checksum", "download"})
    result = http_transfer["result"]
    if failure == "upload":
        assert result is None
        assert http_transfer["put_failures"] == 0
        return
    assert result["run_id"] == "fixture-run"
    assert result["outcome"] == ("failed" if failure else "passed")
    assert http_transfer["content_type"] == "application/json"
    assert "do-not-log" not in json.dumps(result)
    if failure is None:
        assert result["report"] == {"result": 123}
        assert "smoke diagnostics" in result["log"]


@pytest.mark.parametrize(
    "check, expected_timeout",
    [("cuda", 300), ("model", 1800), ("inference", 1800), ("validation", 1800)],
)
def test_container_reports_subprocess_timeout(
    http_transfer, tmp_path, monkeypatch, check, expected_timeout
):
    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == expected_timeout
        raise subprocess.TimeoutExpired("smoke", expected_timeout)

    monkeypatch.setattr(remote.subprocess, "run", timeout)
    result = remote.execute(
        {
            "run_id": "fixture-run",
            "check": check,
            "sample_url": http_transfer["url"],
            "sample_sha256": hashlib.sha256(http_transfer["sample"]).hexdigest(),
        },
        sample=tmp_path / "sample",
        report=tmp_path / "report",
    )
    assert result["outcome"] == "failed"
    assert "TimeoutExpired" in result["log"]


@pytest.mark.parametrize("failure", [None, "process", "missing-report"])
@pytest.mark.parametrize("check", ["model", "inference"])
def test_model_container_runs_without_sample_urls_and_requires_a_fresh_report(
    tmp_path, failure, check
):
    report = tmp_path / "model-load.json"
    report.write_text('{"stale": true}')
    script = tmp_path / "model.py"
    script.write_text(
        "from pathlib import Path\nprint('model diagnostics')\n"
        + (
            f"Path({str(report)!r}).write_text('{{\"loaded\": true}}')\n"
            if failure != "missing-report"
            else ""
        )
        + ("raise SystemExit(1)\n" if failure == "process" else "")
    )
    result = remote.execute(
        {"run_id": "model-run", "check": check},
        sample=tmp_path / "sample",
        report=report,
        command=[sys.executable, str(script)],
    )
    assert result["outcome"] == ("failed" if failure else "passed")
    assert "model diagnostics" in result["log"]
    assert not (tmp_path / "sample").exists()
    if not failure:
        assert result["report"] == {"loaded": True}


def test_container_rejects_unknown_check_without_starting_a_command(tmp_path):
    marker = tmp_path / "ran"
    result = remote.execute(
        {"run_id": "model-run", "check": "unknown"},
        command=[sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"],
    )
    assert result["outcome"] == "failed"
    assert "ValueError" in result["log"]
    assert not marker.exists()

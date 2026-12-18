"""Container entrypoint for a single smoke test using scoped, expiring transfer URLs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

CHECKS = {
    "cuda": {
        "script": "smoke_test.py",
        "report": "cuda-smoke.json",
        "timeout": 300,
        "dataset": "train.parquet",
    },
    "model": {"script": "model_load.py", "report": "model-load.json", "timeout": 1800},
    "inference": {
        "script": "inference_smoke.py",
        "report": "inference-smoke.json",
        "timeout": 1800,
    },
    "validation": {
        "script": "validation_inference.py",
        "report": "validation.json",
        "timeout": 1800,
        "dataset": "validation.parquet",
    },
    "judge": {
        "script": "judge_inference.py",
        "report": "judge-worker.json",
        "timeout": 3600,
        "dataset": "judge-input.parquet",
    },
}


def execute(
    run_config: dict,
    *,
    sample: Path | None = None,
    report: Path | None = None,
    command: list[str] | None = None,
) -> dict:
    result = {"run_id": run_config["run_id"], "outcome": "failed", "log": ""}
    try:
        check = run_config.get("check", "cuda")
        if check not in CHECKS:
            raise ValueError("Unknown check")
        settings = CHECKS[check]
        if "dataset" in settings:
            sample = sample if sample is not None else Path("/datasets") / settings["dataset"]
            with urllib.request.urlopen(run_config["sample_url"], timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != run_config["sample_sha256"]:
                raise ValueError("Sample checksum mismatch")
            sample.write_bytes(data)
        if report is None:
            report = Path("/artifacts") / settings["report"]
        report.unlink(missing_ok=True)
        process = subprocess.run(
            command or [sys.executable, f"/opt/qwen-commit/{settings['script']}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=settings["timeout"],
            check=False,
        )
        result["log"] = process.stdout[-65536:]
        if process.returncode == 0:
            result["report"] = json.loads(report.read_text(encoding="utf-8"))
            result["outcome"] = "passed"
    except Exception as error:
        # Exceptions from HTTP clients can include the signed URL; never print it.
        result["log"] += f"\nContainer run failed: {type(error).__name__}"
    return result


def refresh_links(config: dict) -> None:
    """Only renew signatures for the two original objects in the run's private bucket."""
    if not config.get("refresh_url"):
        return
    try:
        with urllib.request.urlopen(config["refresh_url"], timeout=10) as response:
            links = json.loads(response.read(65536))
        keys = ("refresh_url", "result_url")
        if isinstance(links, dict) and all(
            isinstance(links.get(key), str)
            and links[key].partition("?")[0] == config[key].partition("?")[0]
            for key in keys
        ):
            config.update({key: links[key] for key in keys})
    except (OSError, ValueError):
        # A transient read failure does not invalidate the last working links.
        print("Could not refresh result links.", flush=True)


def main(run_config: dict) -> int:
    deadline = time.monotonic() + run_config["hold_seconds"]
    if run_config.get("refresh_url"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(execute, run_config.copy())
            while not wait([work], timeout=30).done:
                refresh_links(run_config)
            result = work.result()
    else:
        result = execute(run_config)
    uploaded = False
    for attempt in range(3):
        refresh_links(run_config)
        request = urllib.request.Request(
            run_config["result_url"],
            data=json.dumps(result).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        try:
            with urllib.request.urlopen(request, timeout=30):
                uploaded = True
                break
        except OSError as error:
            print(f"Result upload failed: {type(error).__name__}", flush=True)
            if attempt < 2:
                time.sleep(5)
    print(f"Smoke test {result['outcome']}; waiting for runner teardown.", flush=True)
    # Vast's provider waits for 'running'. A fast exit races that check.
    # Normally Terraform destroys us immediately after collecting the result.
    while time.monotonic() < deadline:
        time.sleep(min(30, max(0, deadline - time.monotonic())))
    return 0 if uploaded and result["outcome"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main(json.loads(sys.argv[1])))

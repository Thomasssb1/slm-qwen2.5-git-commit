"""Provision a named Colab runtime and transfer a single check through the official CLI."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from validation_data import file_sha256

from . import RunError
from .artifacts import CUDA_DIRECTORY, RUNS_DIRECTORY, collect_result, prepare_run, write_json
from .commands import CommandError, Commands, record_cleanup

CLI = ["uvx", "--from", "google-colab-cli==0.8.1", "colab"]
SIGN_IN_COMMAND = " ".join([*CLI, "usage"])


def _redact_urls(output: str) -> str:
    # The CLI can include OAuth links and runtime proxy tokens in HTTP errors.
    return re.sub(r"(https?://[^\s?]+)\?\S+", r"\1?[redacted]", output)


def bundle_worker(directory: Path, state: dict, sample: Path | None) -> None:
    """Use the CUDA build's explicit file allowlist. Never archive the run directory."""
    config = {"run_id": state["run_id"], "check": state["check"]}
    manifest = (CUDA_DIRECTORY / ".dockerignore").read_text(encoding="utf-8")
    with ZipFile(directory / "worker.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for line in manifest.splitlines():
            if not line.startswith("!") or line == "!Dockerfile":
                continue
            name = line[1:]
            if not re.fullmatch(r"[\w-]+\.(?:py|txt|md)", name):
                raise RunError(f"Expected a literal CUDA worker filename, got {name!r}.")
            bundle.write(CUDA_DIRECTORY / name, name)
        if sample is not None:
            config.update(sample=sample.name, sample_sha256=file_sha256(sample))
            bundle.write(sample, sample.name)
        bundle.writestr("config.json", json.dumps(config))


def _usage(output: str) -> float:
    # The pinned CLI prints one account-wide rate, rounded to two decimal places.
    rate = re.search(r"^Usage rate: (\d+\.\d+)/hr$", output, re.MULTILINE)
    if not rate or not re.search(r"^Active assignments: [1-9]\d*$", output, re.MULTILINE):
        raise RunError("Could not verify the active Colab compute unit rate.")
    return float(rate[1])


def cleanup(directory: Path, state: dict, *, commands_type=Commands) -> None:
    """Stop only this run's named session, including after a lost allocation response."""
    if state.get("cleanup") in ("complete", "not-needed"):
        return
    if state.get("cleanup") not in ("pending", "failed"):
        raise RunError("Invalid Colab cleanup status.")
    with record_cleanup(directory, state):
        label = state["label"]
        print(f"Stopping Colab session {label}...", flush=True)
        commands = commands_type(directory)
        try:
            commands.run(
                [*CLI, "stop", "-s", label], best_effort_log=True, filter_output=_redact_urls
            )
        except CommandError as error:
            # A failed allocation may never have created a local session. The
            # name alone can't rule out an orphaned server-side assignment.
            if f"Session '{label}' not found." in error.output:
                sessions = commands.run(
                    [*CLI, "sessions"], best_effort_log=True, filter_output=_redact_urls
                )
                if "[colab] No active sessions found on server." in sessions.stdout.splitlines():
                    return
            raise RunError(
                f"Could not confirm termination of {label}. Check Colab's active sessions. {error}"
            ) from error


def run_colab(
    dataset: Path,
    *,
    gpu_names: list[str],
    max_hourly_units: float,
    timeout_minutes: float,
    check: str = "cuda",
    reviewed_validation: Path | None = None,
    judge_model: str | None = None,
    high_mem: bool = False,
    reuse_analysis: Path | None = None,
    runs_directory: Path = RUNS_DIRECTORY / "colab",
    commands_type=Commands,
) -> Path:
    directory, state, sample = prepare_run(
        runs_directory, "colab", check, dataset, reviewed_validation, judge_model, reuse_analysis
    )
    commands = commands_type(directory)
    label = state["label"]
    deadline = time.monotonic() + timeout_minutes * 60

    def call(*args: str) -> str:
        return commands.run(
            [*CLI, *args], timeout=deadline - time.monotonic(), filter_output=_redact_urls
        ).stdout

    try:
        bundle_worker(directory, state, sample)
        try:
            call("usage")
        except CommandError as error:
            raise RunError(f"Check Colab sign-in with '{SIGN_IN_COMMAND}'. {error}") from error

        for gpu in gpu_names:
            state.update(outcome="running", cleanup="pending", gpu=gpu, high_mem=high_mem)
            write_json(directory / "run.json", state)
            print(f"Requesting a Colab {gpu} session...", flush=True)
            try:
                shape = ["--high-mem"] if high_mem else []
                call("new", "-s", label, f"--gpu={gpu}", *shape)
            except CommandError as error:
                # Only a definitive refusal is safe to retry. Timeouts can leave a live VM.
                if "unsupported value" in error.output:
                    state["cleanup"] = "not-needed"
                    raise RunError(f"Unsupported Colab GPU {gpu!r}. {error}") from error
                if not any(
                    reason in error.output
                    for reason in (
                        "Allocation refused (precondition failed)",
                        "Backend rejected accelerator",
                    )
                ):
                    raise
                state["cleanup"] = "not-needed"
                continue
            break
        else:
            raise RunError("Colab refused all requested GPUs. Check your quota and availability.")

        sessions = call("sessions")
        if not any(
            line.startswith(f"[{label}] ") and f"Hardware: {gpu.upper()}" in line.split(" | ")
            for line in sessions.splitlines()
        ):
            raise RunError(f"Could not confirm a Colab {gpu} assignment for {label}.")
        rate = _usage(call("usage"))
        state.update(hourly_units=rate, max_hourly_units=max_hourly_units)
        write_json(directory / "run.json", state)
        if rate > max_hourly_units:
            raise RunError(
                f"Colab usage of {rate} units/hour exceeds the {max_hourly_units} limit."
            )
        print(f"Colab account usage: {rate} units/hour. Running {check}...", flush=True)
        call("upload", "-s", label, "worker.zip", "content/worker.zip")
        (directory / "worker.zip").unlink()
        call("exec", "-s", label, "--timeout", "0", "-f", str(CUDA_DIRECTORY / "colab_worker.py"))
        call("download", "-s", label, "content/result.json", "download.json")
        with (directory / "download.json").open("rb") as body:
            report = collect_result(body, directory, state["run_id"], check)
        (directory / "download.json").unlink()
        state["outcome"] = "passed"
        return report
    except BaseException:
        state["outcome"] = "failed"
        raise
    finally:
        if state["cleanup"] == "pending":
            cleanup(directory, state, commands_type=commands_type)
        else:
            write_json(directory / "run.json", state)

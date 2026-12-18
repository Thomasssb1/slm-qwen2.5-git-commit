"""Publish, provision, collect, and clean up a CUDA smoke-test run."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from . import RunError
from .artifacts import RUNS_DIRECTORY, prepare_run, write_json
from .commands import Commands
from .image import publish
from .storage import Transfer
from .terraform import apply_or_destroy, cleanup, terraform


def run_smoke(
    dataset: Path,
    *,
    gpu_names: list[str],
    max_hourly_price: float,
    timeout_minutes: float,
    image_repository: str = "ghcr.io/thomasssb1/qwen-commit-cuda",
    aws_region: str | None = None,
    check: str = "cuda",
    reviewed_validation: Path | None = None,
    judge_model: str | None = None,
    runs_directory: Path = RUNS_DIRECTORY / "vast",
    commands_type=Commands,
    transfer_type=Transfer,
) -> Path:
    # Windows uppercases environment keys in Python, but Terraform variable names
    # are case-sensitive. Persist the JSON limits with the other rental inputs.
    offer_limits = json.loads(os.environ.get("TF_VAR_offer_limits", "{}"))
    if not isinstance(offer_limits, dict):
        raise ValueError("TF_VAR_offer_limits must be a JSON object.")
    directory, state, sample = prepare_run(
        runs_directory, "terraform", check, dataset, reviewed_validation, judge_model
    )
    run_id = state["run_id"]
    commands = commands_type(directory)
    transfer = transfer_type(aws_region)
    commands.run(["terraform", "version"])
    commands.run(["docker", "info"])
    infrastructure = directory / "terraform"
    infrastructure.mkdir()
    terraform(commands, "init", "-input=false", "-no-color", "-lockfile=readonly", timeout=600)
    terraform(commands, "validate", "-no-color")
    image = publish(commands, image_repository, run_id)
    state["image"] = image
    variables = {
        "run_label": state["label"],
        "gpu_names": gpu_names,
        "max_hourly_price": max_hourly_price,
        "offer_limits": offer_limits,
        "rental_seconds": timeout_minutes * 60,
        "aws_region": transfer.region,
        "image": image,
        "launch": False,
    }
    write_json(infrastructure / "run.auto.tfvars.json", variables)
    state.update(outcome="running", cleanup="pending")
    write_json(directory / "run.json", state)
    deadline = time.monotonic() + timeout_minutes * 60

    def apply():
        # Reset before each apply: a lost creation response can leave untracked resources.
        state["apply_complete"] = False
        write_json(directory / "run.json", state)
        apply_or_destroy(
            commands,
            "apply",
            timeout=deadline - time.monotonic(),
        )
        state["apply_complete"] = True
        write_json(directory / "run.json", state)

    try:
        print("Creating the temporary S3 bucket...", flush=True)
        apply()
        bucket = terraform(
            commands, "output", "-raw", "bucket", timeout=deadline - time.monotonic()
        ).stdout.strip()
        state["bucket"] = bucket
        write_json(directory / "run.json", state)
        variables["run_config"] = transfer.prepare(
            bucket, sample, run_id, math.ceil(timeout_minutes * 60) + 300, check=check
        )
        variables["run_config"]["check"] = check
        variables["launch"] = True
        write_json(infrastructure / "run.auto.tfvars.json", variables)
        print(
            f"Launching the image on the cheapest matching GPU from {', '.join(gpu_names)}, "
            f"at most ${max_hourly_price:.2f}/hour...",
            flush=True,
        )
        apply()
        instance = json.loads(
            terraform(
                commands, "output", "-json", "instance", timeout=deadline - time.monotonic()
            ).stdout
        )
        if not isinstance(instance, dict):
            raise RunError("Terraform returned an invalid instance output.")
        state["instance"] = instance
        write_json(directory / "run.json", state)
        price = instance.get("hourly_price")
        if (
            not isinstance(price, (int, float))
            or isinstance(price, bool)
            or not 0 <= price <= max_hourly_price
        ):
            raise RunError("The provisioned instance exceeds the requested hourly price limit.")
        print(f"Waiting for the container's {check} result...", flush=True)
        report = transfer.collect(bucket, directory, run_id, deadline, check=check)
        state["outcome"] = "passed"
    except BaseException:
        state["outcome"] = "failed"
        raise
    finally:
        cleanup(commands, state)
    return report

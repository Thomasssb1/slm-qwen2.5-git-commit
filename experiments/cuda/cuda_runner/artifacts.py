"""Training samples, smoke reports, and local run artifacts."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from generation import (
    GENERATION_SETTINGS,
    MAX_DIFF_TOKENS,
    MAX_NEW_TOKENS,
    MAX_SUBJECT_CHARACTERS,
    SYSTEM_PROMPT,
    output_errors,
)
from model_spec import MODEL_ID, MODEL_REVISION, TRANSFORMERS_VERSION
from startup import CHECKS
from validation_data import INPUT_FILENAME, prepare_validation, save_predictions

from . import RunError

CUDA_DIRECTORY = Path(__file__).resolve().parents[1]
PROJECT_DIRECTORY = CUDA_DIRECTORY.parents[1]
RUNS_DIRECTORY = CUDA_DIRECTORY / "artifacts"


def write_json(path: Path, document: dict) -> None:
    """Atomically retain recovery information before starting another operation."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_run(
    runs_directory: Path, backend: str, check: str, dataset: Path, reviewed: Path | None
) -> tuple[Path, dict, Path | None]:
    """Create a run and select the only dataset file allowed to leave the host."""
    if check not in CHECKS:
        raise ValueError("Choose the cuda, model, inference, or validation check.")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    directory = (runs_directory / run_id).resolve()
    directory.mkdir(parents=True, mode=0o700)
    state = {
        "backend": backend,
        "run_id": run_id,
        "label": "qwen-cuda-" + run_id,
        "outcome": "preparing",
        "cleanup": "not-needed",
        "check": check,
    }
    write_json(directory / "run.json", state)
    print(f"Run artifacts: {directory}", flush=True)
    sample = None
    if check == "cuda":
        sample = directory / CHECKS[check]["dataset"]
        training_sample(dataset, sample)
    elif check == "validation":
        state["dataset"] = prepare_validation(dataset, directory, reviewed)
        sample = directory / INPUT_FILENAME
        write_json(directory / "run.json", state)
    return directory, state, sample


def read_state(directory: Path) -> dict:
    """Only recover the session identified by this run's directory and label."""
    state = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if (
        not isinstance(state, dict)
        or not re.fullmatch(r"\d{8}T\d{6}Z-[a-f0-9]{12}", directory.name)
        or state.get("run_id") != directory.name
        or state.get("backend") not in ("terraform", "colab")
        or state.get("label") != "qwen-cuda-" + directory.name
    ):
        raise RunError("This directory is not a CUDA runner state directory.")
    return state


def collect_result(body: BinaryIO, directory: Path, run_id: str, check: str) -> Path:
    """Validate the remote result before joining predictions to private references."""
    if check == "validation":
        result = json.load(body)
    else:
        payload = body.read(2 * 1024 * 1024 + 1)
        if len(payload) > 2 * 1024 * 1024:
            raise RunError("The worker returned an oversized result.")
        result = json.loads(payload)
    if not isinstance(result, dict) or result.get("run_id") != run_id:
        raise RunError("The worker result does not belong to this run.")
    write_json(directory / "result.json", result)
    (directory / "smoke.log").write_text(str(result.get("log", "")), encoding="utf-8")
    if result.get("outcome") != "passed":
        raise RunError(f"The remote check failed; see {directory / 'smoke.log'}")
    report = directory / CHECKS[check]["report"]
    write_json(report, result.get("report"))
    validated = validate_report(report, check=check)
    if check == "validation":
        return save_predictions(validated, directory, run_id=run_id)
    return report


def training_sample(source: Path, destination: Path) -> None:
    """Export one training row, excluding provenance and split-only metadata."""
    parquet = pq.ParquetFile(source)
    columns = ["id", "subject", "diff"]
    if any(column not in parquet.schema_arrow.names for column in columns):
        raise RunError("Training Parquet must contain id, subject, and diff.")
    batch = next(parquet.iter_batches(batch_size=1, columns=columns), None)
    if batch is None or batch.num_rows != 1:
        raise RunError("Training Parquet contains no rows.")
    table = pa.Table.from_batches([batch]).replace_schema_metadata(None)
    for column in columns:
        value = table[column][0].as_py()
        if not isinstance(value, str) or not value.strip():
            raise RunError(f"The first training row has an invalid {column}.")
    pq.write_table(table, destination, compression="zstd")


def validate_report(path: Path, *, check: str = "cuda") -> dict:
    """Require a real, nonempty CUDA result instead of just a zero exit status."""
    report = json.loads(path.read_text(encoding="utf-8"))
    expected_checksum = sum(number * number for number in range(1024))
    try:
        valid = (
            report["cuda_device_count"] >= 1
            and bool(report["cuda_device_name"])
            and report["cuda_device_total_memory_bytes"] > 0
            and str(report["cuda_runtime_version"]).startswith("13.2")
            and str(report["torch_version"]).split("+")[0] == "2.12.1"
            and math.isclose(float(report["cuda_tensor_checksum"]), expected_checksum, rel_tol=1e-6)
        )
        if check in {"model", "inference", "validation"}:
            valid = (
                valid
                and report["model_id"] == MODEL_ID
                and report["model_revision"] == MODEL_REVISION
                and report["model_class"] == "Qwen2ForCausalLM"
                and report["parameter_count"] > 0
                and report["cuda_parameter_count"] == report["parameter_count"]
                and report["parameter_dtype"] == "bfloat16"
                and report["tokenizer_vocab_size"] > 0
                and report["tokenizer_probe_tokens"] > 0
                and report["transformers_version"] == TRANSFORMERS_VERSION
                and 0 <= report["load_seconds"] < float("inf")
                and 0
                < report["cuda_memory_allocated_bytes"]
                <= report["cuda_peak_memory_allocated_bytes"]
            )
            if check == "inference":
                valid = valid and _valid_inference(report)
            elif check == "validation":
                predictions = report["predictions"]
                valid = (
                    valid
                    and isinstance(predictions, list)
                    and type(report["row_count"]) is int
                    and report["row_count"] == len(predictions) > 0
                    and isinstance(report["input_sha256"], str)
                    and re.fullmatch(r"[a-f0-9]{64}", report["input_sha256"]) is not None
                    and all(isinstance(row["id"], str) and row["id"].strip() for row in predictions)
                    and len({row["id"] for row in predictions}) == len(predictions)
                    and all(_valid_generation_result(row) for row in predictions)
                    and all(
                        row["generation_config"] == predictions[0]["generation_config"]
                        for row in predictions
                    )
                )
        else:
            valid = valid and check == "cuda" and report["one_batch_rows"] == 1
    except (AttributeError, KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise RunError(f"The downloaded report does not prove the pinned {check} check passed.")
    return report


def _valid_inference(report: dict) -> bool:
    """A smoke check proves generation ran; invalid model responses remain measurable."""
    examples = report["examples"]
    if set(examples) != {"single_file", "multiple_files", "truncated"}:
        return False
    return (
        all(_valid_generation_result(result) for result in examples.values())
        and examples["truncated"]["diff_truncated"] is True
        and report["repeat_matches"] is True
        and report["repeat_token_ids"] == examples["single_file"]["generated_token_ids"]
    )


def _valid_generation_result(result: dict) -> bool:
    """Share the generation contract between synthetic and validation runs."""
    import hashlib

    config = result["generation_config"]
    errors = output_errors(
        result["raw_output"], hit_token_limit=result["finish_reason"] == "token_limit"
    )
    return (
        result["system_prompt"] == SYSTEM_PROMPT
        and result["system_prompt_sha256"] == hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
        and result["max_diff_tokens"] == MAX_DIFF_TOKENS
        and result["max_subject_characters"] == MAX_SUBJECT_CHARACTERS
        and result["truncation_side"] == "right"
        and all(config[key] == value for key, value in GENERATION_SETTINGS.items())
        and 0 < result["diff_tokens_used"] == min(result["diff_tokens"], MAX_DIFF_TOKENS)
        and result["diff_truncated"] == (result["diff_tokens"] > MAX_DIFF_TOKENS)
        and result["prompt_tokens"] > result["diff_tokens_used"]
        and 0 < result["generated_tokens"] == len(result["generated_token_ids"]) <= MAX_NEW_TOKENS
        and result["finish_reason"] in {"eos", "token_limit"}
        and result["errors"] == errors
        and result["valid"] == (not errors)
        and result["subject"] == (None if errors else result["raw_output"].strip(" \t"))
        and 0 <= result["generation_seconds"] < float("inf")
    )

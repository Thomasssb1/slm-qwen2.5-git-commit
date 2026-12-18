"""Run a CUDA experiment on Vast or Colab, collect results, and release the GPU."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from cuda_runner import RunError, colab
from cuda_runner.artifacts import PROJECT_DIRECTORY, read_state
from cuda_runner.storage import STORAGE_ERRORS
from cuda_runner.terraform import recover
from cuda_runner.vast import run_smoke
from dotenv import load_dotenv
from judging import MODEL_CLASSES, MODELS
from startup import CHECKS

DEFAULT_GPU_NAMES = {"vast": ["RTX 3090", "RTX PRO 4000"], "colab": ["L4"]}


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_DIRECTORY / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=tuple(DEFAULT_GPU_NAMES),
        help="Defaults to vast, or the saved provider for cleanup.",
    )
    parser.add_argument(
        "--check",
        choices=tuple(CHECKS),
        default="cuda",
        help="Check CUDA, load Qwen, generate subjects or judge saved predictions.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Prepared Parquet input; defaults to validation.parquet for validation, else train.parquet.",
    )
    parser.add_argument(
        "--validation-run", type=Path, help="Saved validation run directory for --check judge."
    )
    parser.add_argument(
        "--reuse-analysis",
        type=Path,
        help="Use a matching completed first pass from a Colab judge JSON file.",
    )
    parser.add_argument(
        "--judge-model",
        choices=tuple(MODELS),
        help="Pinned judge (default 8b). Select 8b-thinking or 14b-thinking for native reasoning.",
    )
    parser.add_argument(
        "--reviewed-validation",
        type=Path,
        help="Optional approved validation subset to flag in the local predictions; never uploaded.",
    )
    parser.add_argument(
        "--gpu",
        action="append",
        dest="gpu_names",
        metavar="NAME",
        help="Allowed GPU model; repeat for multiple models. Replaces the default allowlist.",
    )
    parser.add_argument(
        "--max-hourly-price", type=float, help="Vast USD/hour limit (default 0.50)."
    )
    parser.add_argument(
        "--max-hourly-units", type=float, help="Colab account compute units/hour limit (default 3)."
    )
    parser.add_argument("--high-mem", action="store_true", help="Request a high-RAM host on Colab.")
    parser.add_argument("--timeout-minutes", type=float, default=60)
    parser.add_argument(
        "--image-repository",
        help="Vast registry repository to push the image to (without a tag).",
    )
    parser.add_argument("--aws-region", help="Vast transfer bucket region.")
    parser.add_argument(
        "--cleanup", type=Path, help="Retry teardown for an existing run directory."
    )
    arguments = parser.parse_args(argv)
    try:
        return dispatch(parser, arguments)
    except KeyboardInterrupt:
        print("Interrupted. Check run.json for cleanup status.", file=sys.stderr)
        return 130
    except (*STORAGE_ERRORS, RunError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"CUDA run failed: {error}", file=sys.stderr)
        return 1


def dispatch(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> int:
    provider = arguments.provider or "vast"
    if arguments.cleanup:
        directory = arguments.cleanup.resolve()
        state = read_state(directory)
        provider = "colab" if state["backend"] == "colab" else "vast"
        if arguments.provider and arguments.provider != provider:
            parser.error("The provider does not match the saved run.")
    if provider == "colab":
        if any(
            option is not None
            for option in (
                arguments.max_hourly_price,
                arguments.image_repository,
                arguments.aws_region,
            )
        ):
            parser.error(
                "--max-hourly-price, --image-repository and --aws-region are Vast-only. Use --max-hourly-units for Colab."
            )
        limit = arguments.max_hourly_units if arguments.max_hourly_units is not None else 3.0
        if not math.isfinite(limit) or limit <= 0:
            parser.error("Use a positive, finite Colab hourly unit limit.")
    else:
        if arguments.max_hourly_units is not None:
            parser.error("--max-hourly-units requires --provider colab.")
        if arguments.high_mem:
            parser.error("--high-mem requires --provider colab.")
        limit = arguments.max_hourly_price if arguments.max_hourly_price is not None else 0.50
        if not 0 < limit <= 10:
            parser.error("Use a positive hourly limit <= $10.")
    if not 0 < arguments.timeout_minutes <= 120:
        parser.error("Use a positive time limit <= 120 minutes.")
    if arguments.reviewed_validation is not None and arguments.check != "validation":
        parser.error("Use --reviewed-validation only with --check validation.")
    if arguments.reuse_analysis is not None and (arguments.check != "judge" or provider != "colab"):
        parser.error("--reuse-analysis requires --provider colab --check judge.")
    if arguments.check == "judge":
        if not arguments.validation_run or arguments.dataset is not None:
            parser.error("Use --validation-run instead of --dataset with --check judge.")
        if (
            arguments.judge_model in {"14b", "14b-thinking", *MODEL_CLASSES}
            and not arguments.gpu_names
        ):
            parser.error("Choose an explicit --gpu with enough memory for this judge.")
    elif arguments.validation_run is not None or arguments.judge_model is not None:
        parser.error("--validation-run and --judge-model require --check judge.")
    dataset = (
        arguments.validation_run
        or arguments.dataset
        or (
            PROJECT_DIRECTORY
            / "notebooks/prepared"
            / CHECKS[arguments.check].get("dataset", CHECKS["cuda"]["dataset"])
        )
    )
    gpu_names = arguments.gpu_names or DEFAULT_GPU_NAMES[provider]
    if any(not name.strip() for name in gpu_names):
        parser.error("Provide at least one nonblank GPU model name.")
    gpu_names = list(dict.fromkeys(name.strip() for name in gpu_names))
    if provider == "vast" and not (
        os.environ.get("VAST_API_KEY") or os.environ.get("VASTAI_API_KEY")
    ):
        parser.error("Set VAST_API_KEY before running.")
    if arguments.cleanup:
        if provider == "colab":
            colab.cleanup(directory, state)
        else:
            recover(directory, state)
        return 0

    options = dict(
        dataset=dataset.resolve(),
        gpu_names=gpu_names,
        timeout_minutes=arguments.timeout_minutes,
        check=arguments.check,
        reviewed_validation=arguments.reviewed_validation,
    )
    if arguments.check == "judge":
        options["judge_model"] = arguments.judge_model or "8b"
    if provider == "colab":
        report = colab.run_colab(
            **options,
            max_hourly_units=limit,
            high_mem=arguments.high_mem,
            reuse_analysis=arguments.reuse_analysis,
        )
    else:
        report = run_smoke(
            **options,
            max_hourly_price=limit,
            image_repository=arguments.image_repository
            or os.environ.get("VAST_IMAGE_REPOSITORY", "ghcr.io/thomasssb1/qwen-commit-cuda"),
            aws_region=arguments.aws_region or os.environ.get("AWS_REGION"),
        )
    print(f"{arguments.check.capitalize()} check passed. Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# qwen-commit

`qwen-commit` is a fine-tuned SLM ([Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)) to generate concise Git commit subjects from staged diffs.

The pipeline collects a user's local Git history, trains SFT and DPO adapters and serves it locally for a fill-then-review Git hook.

## History scan

The scan reports repositories, shallow clones, total commits, and distinct author-email counts; it
does not store commit messages, diffs, or author identities.

```console
uv run qwen-commit history scan
```

It writes `history-scan.json` in the current directory. Use `--json NAME` to choose a
different report path.

## Candidate dataset

Configure the exact author email identities to include in `qwen-commit.toml`:

```toml
[candidates]
author_emails = ["you@example.com"]
```

Build the candidate dataset from the configured included repositories:

```console
uv run qwen-commit data build-candidates
```

This writes `candidates.parquet` for training and `provenance.parquet` for private source traceability. Only commits whose author email matches the configured allowlist are included. The builder also excludes merge, fixup, binary, generated-only, and empty commits. It assumes the configured local history is suitable for collection. It never puts repository paths, remotes, commit SHAs, or author identities in `candidates.parquet` - which is considered the training dataset.

## Prepare the dataset

Open `notebooks/prepare_dataset.ipynb` after building the candidates. Set its input/output paths and optional timezone-aware `datetime` bounds, then run the cells in order. The notebook filters by date, deduplicates patch groups, creates chronological 80/10/10 train/validation/test splits, and writes:

- `prepared/train.parquet`
- `prepared/validation.parquet`
- `prepared/test.parquet`
- `prepared/manifest.json`

## Review references

`notebooks/review_references.ipynb` runs its temporary Qwen diff summarizer in a separately provisioned GPU kernel. It is intentionally outside this project's `uv` environment: the PyPI Torch build is not the appropriate runtime for every GPU platform.

### AMD ROCm

On Linux, create a dedicated virtual environment and install the PyTorch ROCm wheel that matches the installed ROCm release, plus `transformers`, `ipykernel`, `pyarrow`, and `whats-that-code`. Register it as a Jupyter kernel, confirm `torch.cuda.is_available()` is `True`, then select it before running the notebook.

### NVIDIA CUDA

Create a dedicated virtual environment and install the PyTorch CUDA wheel that matches the NVIDIA driver and CUDA runtime, plus `transformers`, `ipykernel`, `pyarrow`, and `whats-that-code`. Register it as a Jupyter kernel, confirm `torch.cuda.is_available()` is `True`, then select it before running the notebook.

The GPU kernel and its model cache are review-only local tooling; neither is part of this package or lockfile.

## Run CUDA experiments

Use [the CUDA runner](experiments/cuda/README.md) to check the GPU, load Qwen, or generate synthetic and validation predictions on Vast or Google Colab. Vast remains the default. See [Colab setup](experiments/cuda/README.md#set-up-colab) for sign-in instructions.

## Evaluate validation predictions

After a [validation run](experiments/cuda/README.md#run-the-validation-split), [evaluate saved predictions](experiments/cuda/README.md#evaluate-the-baseline) locally for formatting, latency and optional semantic similarity.

On Windows, double-click [Review commits.cmd](Review%20commits.cmd) for [blind review](experiments/cuda/README.md#blind-review). Rate one subject at a time and close whenever you like. The [review notebook](notebooks/judge_predictions.ipynb) also supports detailed human review and a two-stage judge that reads the diff before seeing the proposed subject.

Use Qwen3-4B locally on ROCm or [run a larger judge on Colab or Vast](experiments/cuda/README.md#run-a-judge-on-colab-or-vast). [Benchmark the judges](experiments/cuda/README.md#benchmark-judges) against reviewed examples. Use [blind A/B review](experiments/cuda/README.md#compare-two-runs) to compare two subject generators.

## Output contract

The model must return exactly one Git commit subject:

- at most 72 characters;
- no preamble or explanation;
- no Markdown or surrounding quotation marks;
- no required Conventional Commit prefix.

## Development

The project targets Python 3.12 and uses [`uv`](https://docs.astral.sh/uv/) for environments, locking, and builds.

```console
uv sync --all-groups
uv run qwen-commit --help
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build
```

The package can also be run as a module:

```console
uv run python -m qwen_commit --version
```

## License

Project source code is available under the [Apache License 2.0](LICENSE). Model weights retain
their own upstream license and provenance.

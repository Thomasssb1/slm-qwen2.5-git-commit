# CUDA experiments

Run Qwen baseline inference on Vast or Google Colab and evaluate the saved predictions locally. Run commands from the repository root with `uv` installed. Omit `--provider` to use Vast.

## Set up Colab

Open [Colab](https://colab.research.google.com/) with the Google account that has compute units and accept any first-use terms. Sign in with Google's CLI from your terminal without starting a runtime.

```console
uvx --from google-colab-cli==0.8.1 colab usage
```

Follow the Google sign-in link, review the permissions and enter the one-time code directly in the terminal. The runner uses `uvx` to launch the pinned [Google Colab CLI](https://github.com/googlecolab/google-colab-cli), which stores credentials in the OS keyring. A working keyring is required across commands. Google officially supports Linux and macOS. On Windows, if the CLI or keyring fails, use a Linux environment with a working keyring for both sign-in and runs.

Try the model check first. It requires no dataset and consumes compute units.

```console
uv run python experiments/cuda/run.py --provider colab --check model
```

Colab defaults to an L4. Repeat `--gpu` to specify fallbacks in order. The runner only tries another GPU after an explicit refusal. It checks the assigned GPU and the **account-wide** rate immediately after allocation, before uploading inputs. The default limit is 3 compute units/hour. Other active sessions count toward it. Use `--max-hourly-units` to change it. A short allocation can consume units even if the check stops the run. Rates can change during execution.

The runner uploads the worker and any required input directly to a new Colab runtime. It installs the pinned GPU packages in an isolated Python 3.12 environment, downloads the result and stops that session. No Vast, Docker, registry or AWS setup is needed.

## Set up Vast

- Docker with Linux containers, Terraform >=1.6 and <2.0, a funded Vast account, and AWS credentials with S3 access.
- Copy [`.env.example`](../../.env.example) to `.env` in the main checkout. Set `VAST_API_KEY` and `VAST_IMAGE_LOGIN`.
- Log Docker into GHCR with `docker login ghcr.io`. Use the same token in `VAST_IMAGE_LOGIN`, with `read:packages` and `write:packages` access.

The Vast runner builds and pushes the image, rents a GPU, collects results, then removes the rental and temporary S3 bucket. The registry image is retained. The default GPU choices are RTX 3090 and RTX PRO 4000, with a limit of **$0.50/hour** including storage. Override these with `--gpu` and `--max-hourly-price`.

## Run a check

```console
uv run python experiments/cuda/run.py --provider vast --check model
```

| `--check` | Purpose | Required data |
| --- | --- | --- |
| `cuda` (default) | Test GPU access with one training row | `notebooks/prepared/train.parquet` |
| `model` | Load the pinned Qwen model in BF16 | None |
| `inference` | Generate from synthetic diffs and check repeatability | None |
| `validation` | Generate predictions for the full validation split | See below |
| `judge` | Assess saved predictions against their diffs | [Validation run with approved examples](#run-a-judge-on-colab-or-vast) |

Both providers use the same checks and save reports and logs under the gitignored `experiments/cuda/artifacts/PROVIDER/RUN_ID/` directory. Replace `PROVIDER` with `colab` or `vast` and `RUN_ID` with the ID printed at launch.

The runner defaults to 60 minutes. Use `--timeout-minutes` for up to 120 minutes. Individual checks also have [subprocess timeouts](startup.py). See `uv run python experiments/cuda/run.py --help` for all options.

Both providers use the same [generator](model_spec.py), [judge options](judging.py), [PyTorch build](requirements-torch.txt) and [dependencies](requirements.txt).

## Run the validation split

```console
uv run python experiments/cuda/run.py --provider colab --check validation --reviewed-validation notebooks/prepared/reviewed_validation.parquet
```

Reads `notebooks/prepared/validation.parquet`; use `--dataset PATH` to override it. The optional reviewed file marks approved references without filtering the full split. Only IDs and diffs are uploaded; reference subjects stay local. The test split is not read.

Generation uses the [commit-subject prompt](commit_subject_prompt.md), greedy decoding, the first 4,096 diff tokens, and up to 64 output tokens. Subjects must pass the one-line, 72-character format check; invalid outputs are retained without repair.

Results include `validation-predictions.parquet` with joined predictions, diffs, and references, plus `validation.json` with raw results and generation settings. Keep the run directory intact for evaluation.

## Evaluate the baseline

```console
uv run python experiments/cuda/evaluate.py experiments/cuda/artifacts/colab/RUN_ID --prepare-review
```

`evaluation.json` reports formatting, generation latency, exact matches and mean Levenshtein distance on raw outputs. Add `--semantic` via `uv run --with sentence-transformers==6.3.0 python experiments/cuda/evaluate.py RUN_DIR --semantic` to cache MiniLM cosine similarity in `semantic-similarity.json`.

### Blind review

On Windows, double-click [Review commits.cmd](../../Review%20commits.cmd) or run `uv run python experiments/cuda/blind_review.py VALIDATION_DIR` (`--all` ignores `blind-review-selection.json`). Keys: `1`-`4` rate (accurate/partial/incorrect/uncertain), `S` skips, `Ctrl+Z` undoes, `Ctrl+F` searches, closing saves scroll position in `blind-review-position.json`. Ratings save to `blind-review.parquet`. For detailed 5-criterion review, set `BLIND_REVIEW = True` in [judge_predictions.ipynb](../../notebooks/judge_predictions.ipynb).

### Assisted review

Set `PROVIDER`, `RUN_ID`, and `BLIND_REVIEW = False` in [judge_predictions.ipynb](../../notebooks/judge_predictions.ipynb) on the **Qwen Commit Review (ROCm)** kernel for two-stage `4b` judging (`two-stage-judge.json`, `two-stage-summary.json`), or set `SAVED_JUDGE_RUN` to inspect a remote CUDA run without loading a model.

### Run a judge on Colab or Vast

```console
uv run python experiments/cuda/run.py --provider colab --check judge --validation-run VALIDATION_DIR --judge-model 8b
```

Use `--provider vast` (with optional `TF_VAR_offer_limits` JSON for `gpu_ram_mb`, `disk_gb`, `max_usd_per_gb`; S3 upload links refresh automatically) or `--provider colab` (`--high-mem`, `--reuse-analysis JUDGE_JSON`). Pinned `--judge-model` values: `4b`, `8b`, `8b-thinking`, `14b`, `14b-thinking`, `mistral-24b`, `coder-30b`. Larger models require an explicit `--gpu`.

### Benchmark judges

```console
uv run python experiments/cuda/benchmark.py VALIDATION_DIR VALIDATION_DIR/two-stage-judge.json JUDGE_DIR/two-stage-judge.json
```

Writes `judge-benchmark.json` with matched precision, recall, macro F1, Cohen's kappa, confusion matrices by review source (`blind_human`, `assisted_human`, `assistant_only`), deferral counts, and repeatability across matching contracts (`REPEAT = 2`).

### Compare two runs

```console
uv run python experiments/cuda/compare.py BASELINE_RUN_DIRECTORY CANDIDATE_RUN_DIRECTORY
```

Blinded A/B review on matching approved diffs and decoding settings (`accuracy`, `recognition`, `preference`; `q` pauses). Identical outputs tie automatically; `pairs.parquet` and `comparison.json` are saved under the candidate run.

## Recover interrupted runs

Keep the run directory until cleanup succeeds. The cleanup command reads the provider from `run.json`. Run it from the same machine and account that started the job.

```console
uv run python experiments/cuda/run.py --cleanup experiments/cuda/artifacts/colab/RUN_ID
```

Check `run.json` for cleanup status. If allocation was interrupted, a runtime may exist even if its ID was never saved. Check **Runtime → Manage sessions** in Colab, or check Vast and S3 for resources named `qwen-cuda-...` from that run. The Vast runner retries transient polling failures automatically.

<details>
<summary>Run the CUDA smoke test directly on an NVIDIA machine</summary>

Requires Docker, a compatible NVIDIA driver, NVIDIA Container Toolkit, and `notebooks/prepared/train.parquet`. In PowerShell:

```powershell
$env:QWEN_COMMIT_DATASET_DIR = (Resolve-Path notebooks/prepared).Path
$env:QWEN_COMMIT_ARTIFACT_DIR = (
    New-Item -ItemType Directory -Force experiments/cuda/artifacts
).FullName
docker compose --file experiments/cuda/compose.yaml build
docker compose --file experiments/cuda/compose.yaml run --rm cuda-experiment
```

This checks CUDA and writes `cuda-smoke.json`; it does not load Qwen.

</details>

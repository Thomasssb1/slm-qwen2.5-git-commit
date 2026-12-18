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

`evaluation.json` reports formatting and generation-only latency for the full split and approved subset. It also measures exact matches and mean character-level Levenshtein distance against approved references. All comparisons use raw outputs, including formatting failures.

### Semantic similarity

```console
uv run --with sentence-transformers==6.3.0 python experiments/cuda/evaluate.py experiments/cuda/artifacts/colab/RUN_ID --semantic
```

This optional step downloads pinned MiniLM weights on first use and compares each subject with its approved reference on CPU. `semantic-similarity.json` stores cosine similarity by ID. The evaluator reuses those scores offline and reports the mean and median. A high score can still describe the wrong action.

### Blind review

On Windows, double-click [Review commits.cmd](../../Review%20commits.cmd) in the project root. It opens the only prepared queue or asks for a validation run folder. You can also launch the desktop app with a Python installation that includes Tk.

```console
uv run python experiments/cuda/blind_review.py VALIDATION_DIR
```

Judge the proposed subject against the full diff. The app hides references, model identities and judge results. Use the file list or **Ctrl+F** to navigate large diffs.

- Press **1** for accurate, **2** for partial, **3** for incorrect or **4** for uncertain. Each rating saves immediately and advances. Choose uncertain when the evidence is insufficient.
- Press **S** to leave an item unrated and come back to it later. **Ctrl+Z** undoes the last rating in this session. Use the item list to revise earlier ratings.
- **Pause & close** or the window close button saves your place in the current unrated diff. Reopen the launcher to resume.

If a run has a saved `blind-review-selection.json`, the launcher shows only those items in the saved order. The selection contains only opaque IDs. Ratings still save to the full queue. Run `uv run python experiments/cuda/blind_review.py --all` to open the full queue with its own bookmark.

The app and the evaluator's `--prepare-review` option both create or resume `blind-review.parquet` for the approved subset. The desktop app saves only the overall rating. It keeps the scroll position separately in `blind-review-position.json` beside the queue. Rerun the evaluator to refresh `blind_review` in `evaluation.json`.

For a detailed review, set `PROVIDER`, `RUN_ID` and `BLIND_REVIEW = True` in [judge_predictions.ipynb](../../notebooks/judge_predictions.ipynb). The notebook skips GPU inference and asks for evidence, five quality checks and an accept, edit or reject decision on resolved items. It skips previously resolved ratings and revisits uncertain items. Finish one session before opening the same queue elsewhere.

### Assisted review

In the [review notebook](../../notebooks/judge_predictions.ipynb), set `PROVIDER` and `RUN_ID` to the original validation run and `BLIND_REVIEW = False`. Use the **Qwen Commit Review (ROCm)** kernel for local inference with [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

The first call sees only the diff. It records the scope, behavior before and after, main change and evidence. The second call starts a new conversation with the diff, that analysis and the raw candidate. Three synthetic examples show an incorrect claim, an incomplete description and an accurate subject. Neither call receives the historical subject, previous ratings or the generator's identity.

The local judge uses greedy decoding with an 8,192-token input budget and up to 512 output tokens per call. Oversized inputs and invalid or unfinished responses defer to review. A failed first call skips scoring. The notebook saves each result to `two-stage-judge.json` and resumes automatically. To review saved local proposals on CPU, run through **Calculate correctness and usable output**, then jump to **Review each verdict**. Earlier single-pass results remain readable.

`two-stage-summary.json` keeps model proposals separate from human decisions. An unsupported claim or wrong action makes a subject incorrect. Missing the main change or being too vague makes an otherwise supported subject partial. Concision and formatting are scored separately.

- **Correctness** is the fraction of approved validation examples with an accurate subject.
- **Usable output** is the fraction with a subject that is both accurate and format-valid.

Both rates require a resolved rating for every approved example. To refresh calibration after review, run **Inspect the saved results** in assisted mode. The report compares resolved pairs only and separates blind human, assisted human and assistant-only assessments. Precision measures how often reviewers confirmed a judge's accurate rating. Recall measures how many reviewer-approved subjects the judge identified.

### Run a judge on Colab or Vast

These commands start a paid runtime. Choose one provider and replace `VALIDATION_DIR` with the original validation run directory, such as `experiments/cuda/artifacts/vast/RUN_ID`. The provider receives approved IDs, full diffs, raw outputs (including formatting failures) and the model size. References and review decisions stay local.

```console
uv run python experiments/cuda/run.py --provider colab --check judge --validation-run VALIDATION_DIR --judge-model 8b
uv run python experiments/cuda/run.py --provider vast --check judge --validation-run VALIDATION_DIR --judge-model 8b
```

The default is `8b`. For the larger BF16 models, specify a GPU with enough memory for weights, prompt processing and generation. On Colab, `--high-mem` requests additional host RAM where available. GPU memory still depends on the actual accelerator assignment. The provider's hourly limit applies to each run. Track total usage separately across runs.

On Vast, a GPU model name can cover several memory sizes. Set Terraform's `TF_VAR_offer_limits` for the runner process to filter by GPU RAM, include the model download in the disk allocation and cap transfer prices in both directions. For example, `{"gpu_ram_mb":75000,"disk_gb":105,"max_usd_per_gb":0.004}` requests at least 75,000 MB of GPU RAM and 105 GB of disk, with transfers priced at most $0.004 per GB. The hourly limit includes storage. Transfers are billed separately.

For long Vast judge runs, keep the local runner connected. It refreshes the result upload link every minute through a private object in the run’s temporary S3 bucket. The worker checks for new signatures during inference and accepts only the original bucket and object paths. This lets the local AWS session rotate its temporary credentials without sending AWS keys to the GPU host.

| `--judge-model` | Checkpoint | Mode |
| --- | --- | --- |
| `4b` | Local review checkpoint | Standard |
| `8b`, `8b-thinking` | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Standard or native thinking |
| `14b`, `14b-thinking` | [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | Standard or native thinking |
| `mistral-24b` | [Mistral Small 3.2 24B](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506) | Standard |
| `coder-30b` | [Qwen3-Coder 30B A3B](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) | Standard |

For example, use `--judge-model 8b-thinking --gpu L4` for a native thinking run. Both stages use Qwen's recommended sampling settings (temperature 0.6, top-p 0.95, top-k 20, min-p 0) with seed 42 and up to 3,072 output tokens each. The worker checks for a completed thinking block, records its token count and keeps only the final answer. A missing block defers the judgment. Standard mode uses greedy decoding and 512 output tokens per call. All modes retain the same 8,192-token prompt limit and rubric. Compare modes separately when interpreting model differences.

The thinking, Mistral and Coder runs accept evidence as a string or a list of nonempty strings in the first stage. The worker joins quoted lines with newlines for scoring and preserves the original response. Mistral and Coder can also return one JSON object inside a Markdown code fence. Additional commentary or multiple objects still defer to review. Older runs retain their original parsing rules.

To rerun only the scoring stage on Colab, add `--reuse-analysis JUDGE_DIR/two-stage-judge.json` to the same command. This also uploads the saved first-stage answers, finish reasons and token counts. These answers can include private code. The runner verifies the prediction digest, ordered cohort, pinned model, BF16 precision, prompts and decoding settings before allocation. It records the source and checks the returned analyses against the upload. Previous scores and reviewer decisions stay local.

The runner checks the input digest, model, prompts, decoding settings and ordered results before saving `two-stage-judge.json` in a new judge run directory. To inspect the proposals in the notebook, keep the original validation settings and set `SAVED_JUDGE_RUN` to `"colab/JUDGE_RUN_ID"` or `"vast/JUDGE_RUN_ID"`. This skips local inference and writes the summary beside the downloaded judgments.

### Benchmark judges

Pass the validation directory followed by paths to one or more complete judgment files. This runs locally with the project's development dependencies. For example, compare local and remote judgments on the same saved predictions.

```console
uv run python experiments/cuda/benchmark.py VALIDATION_DIR VALIDATION_DIR/two-stage-judge.json JUDGE_DIR/two-stage-judge.json
```

`judge-benchmark.json` counts each rating, separates uncertain judgments from input limits and generation failures, and reports how many cases all judges resolved. Scores use the same resolved examples for each judge within each review source. Blind human, assisted human and assistant-only results stay separate. Human decisions take precedence where the assistant review file includes a copy. Treat assistant agreement as a diagnostic. Blind review provides the strongest independent check.

- **Precision and recall** measure how reliably the judge identifies accurate subjects. Check false accepts and missed accurate subjects alongside the rates.
- **Rating counts** in `judge_ratings_by_review` show which mistakes the judge makes. For example, the `partial` row shows how many incomplete subjects the judge accepted, marked partial or rejected.
- **Macro F1** gives equal weight to each observed or predicted rating. **Cohen's kappa** measures agreement beyond chance. Undefined scores are null.
- **Repeatability** compares resolved ratings from separate runs with identical model, prompts, settings and runtime. Set `REPEAT = 2` in the notebook for a fresh local run, then pass both `two-stage-judge.json` and `two-stage-judge-2.json` to the benchmark. Each CUDA launch already has its own directory.

### Compare two runs

```console
uv run python experiments/cuda/compare.py BASELINE_RUN_DIRECTORY CANDIDATE_RUN_DIRECTORY
```

Use runs with matching approved diffs, references and decoding settings. Vote on accuracy, ease of finding the change in a Git log and overall preference. Each pair has a stable, shuffled A/B order. Identical outputs count as ties. Use `q` to stop and repeat the command to resume. The candidate's `comparison-*/` directory holds private votes in `pairs.parquet` and reveals totals in `comparison.json` once every pair is complete.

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

"""Execute in a fresh Colab kernel. Keep the pinned workload out of the notebook environment."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile


def install(root: Path) -> str:
    if not shutil.which("uv"):
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
    env = root / ".venv"
    python = str(env / "bin/python")
    subprocess.run(["uv", "venv", "--python", "3.12", str(env)], check=True)
    for requirements in ("requirements-torch.txt", "requirements.txt"):
        subprocess.run(
            ["uv", "pip", "install", "--python", python, "-r", str(root / requirements)],
            check=True,
        )
    return python


def main() -> None:
    root = Path("/opt/qwen-commit")
    with ZipFile(Path("/content/worker.zip")) as bundle:
        bundle.extractall(root)
    Path("/datasets").mkdir(exist_ok=True)
    Path("/artifacts").mkdir(exist_ok=True)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if "sample" in config:
        config["sample_url"] = (root / config.pop("sample")).as_uri()

    python = install(root)
    sys.path.insert(0, str(root))
    from startup import CHECKS, execute

    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRANSFORMERS_NO_ADVISORY_WARNINGS="1",
        WANDB_DISABLED="true",
    )
    script = root / CHECKS[config["check"]]["script"]
    result = execute(config, command=[python, "-E", str(script)])
    Path("/content/result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()

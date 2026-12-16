"""Bounded subprocess execution and per-operation logs."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path

from . import RunError
from .artifacts import write_json


@contextmanager
def record_cleanup(directory: Path, state: dict):
    """Always try teardown, even if recording the outcome fails."""

    def save(status: str) -> None:
        state["cleanup"] = status
        try:
            write_json(directory / "run.json", state)
        except OSError as error:
            print(f"Could not save cleanup status '{status}': {error}", file=sys.stderr)

    save("pending")
    try:
        yield
    except BaseException:
        save("failed")
        print(
            "Cleanup was not confirmed. The GPU may still be running. Retry with:\n"
            f'uv run python experiments/cuda/run.py --cleanup "{directory}"',
            file=sys.stderr,
        )
        raise
    save("complete")


class CommandError(RunError):
    """A nonzero exit with the captured output available for structured diagnostics."""

    def __init__(self, message: str, output: str):
        super().__init__(message)
        self.output = output


class Commands:
    """Run tools with bounded waits and private, per-operation logs."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.sequence = max(
            (int(path.name.split("-", 1)[0]) for path in directory.glob("[0-9]*-*.log")),
            default=0,
        )
        self.environment = os.environ.copy()
        self.api_key = os.environ.get("VAST_API_KEY") or os.environ.get("VASTAI_API_KEY")
        self.image_login = os.environ.get("VAST_IMAGE_LOGIN")
        for name in ("VAST_API_KEY", "VASTAI_API_KEY", "VAST_IMAGE_LOGIN"):
            self.environment.pop(name, None)

    def run(
        self,
        arguments: list[str],
        *,
        timeout: float = 300,
        stdin: str | None = None,
        check: bool = True,
        best_effort_log: bool = False,
        filter_output: Callable[[str], str] | None = None,
    ) -> subprocess.CompletedProcess:
        self.sequence += 1
        log_path = self.directory / f"{self.sequence:02d}-{Path(arguments[0]).stem}.log"
        if timeout <= 0:
            raise RunError("The rental time limit expired.")
        environment = self.environment.copy()
        if Path(arguments[0]).stem == "terraform":
            environment.update(
                TF_IN_AUTOMATION="1",
                TF_INPUT="0",
                TF_DATA_DIR=str(self.directory / "terraform" / ".terraform"),
                TF_WORKSPACE="default",
            )
            if self.api_key:
                environment["VASTAI_API_KEY"] = self.api_key
            if self.image_login:
                environment["TF_VAR_image_login"] = self.image_login
        # Teardown must start even if the artifacts directory cannot accept writes.
        capture = best_effort_log or filter_output is not None
        with nullcontext() if capture else log_path.open("w", encoding="utf-8") as log:
            # Give Terraform a chance to flush state before attempting cleanup.
            process = subprocess.Popen(
                arguments,
                cwd=self.directory,
                env=environment,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE if capture else log,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            try:
                output, _ = process.communicate(input=stdin, timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                try:
                    if os.name == "nt":
                        process.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(process.pid, signal.SIGINT)
                except OSError:
                    # Windows jobs without a console cannot receive console signals.
                    process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        log_saved = True
        if capture:
            if filter_output is not None:
                output = filter_output(output)
            try:
                log_path.write_text(output, encoding="utf-8")
            except OSError as error:
                if not best_effort_log:
                    raise
                log_saved = False
                print(f"Could not save command log {log_path}: {error}", file=sys.stderr)
        else:
            output = log_path.read_text(encoding="utf-8", errors="replace")
        if check and process.returncode:
            detail = f"see {log_path}" if log_saved else "command log could not be saved"
            raise CommandError(f"{Path(arguments[0]).name} failed; {detail}", output)
        return subprocess.CompletedProcess(arguments, process.returncode, output, "")

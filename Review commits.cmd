@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "experiments\cuda\blind_review.py" %*
) else (
    uv run --frozen python experiments/cuda/blind_review.py %*
    if errorlevel 1 pause
)

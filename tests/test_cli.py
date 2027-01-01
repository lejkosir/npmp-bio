"""Smoke tests for the main.py CLI interface."""

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_cli_inspect_external_model() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "main.py"), "inspect", "models/external/BIOMD0000000012.yaml"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Production reactions (6)" in proc.stdout
    assert "PZ --| X" in proc.stdout


def test_cli_test_directory(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "main.py"),
            "test",
            "models/maj3_4gate.yaml",
            "--no-dynamic",
            "-o",
            str(tmp_path),
        ],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PASS" in proc.stdout
    assert (tmp_path / "baseline_maj3_4gate.png").exists()

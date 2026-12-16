"""End-to-end execution tests for PawFund notebooks, including Kaggle input path resolution."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

ANALYSIS_NOTEBOOKS = [
    "01_eda.ipynb",
    "02_pawpularity_model.ipynb",
    "03_adoption_risk_model.ipynb",
    "04_fraud_detection.ipynb",
    "05_fundraising_simulation.ipynb",
]


def _run_notebook(nb_path: Path, cwd: Path, extra_env: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env["PAWFUND_FAST_SMOKE"] = "1"
    if extra_env:
        env.update(extra_env)

    # Run via subprocess so env overrides and cwd isolation apply cleanly to the kernel.
    code = (
        "import nbformat, pathlib\n"
        "from nbconvert.preprocessors import ExecutePreprocessor\n"
        f"nb = nbformat.read(r'{nb_path}', as_version=4)\n"
        "ep = ExecutePreprocessor(timeout=180, kernel_name='python3')\n"
        f"ep.preprocess(nb, {{'metadata': {{'path': r'{cwd}'}}}})\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Notebook {nb_path.name} failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize("nb_name", ANALYSIS_NOTEBOOKS)
def test_analysis_notebooks_execute_cleanly(nb_name: str) -> None:
    nb_path = NOTEBOOKS_DIR / nb_name
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    _run_notebook(nb_path, cwd=REPO_ROOT)


def test_kaggle_notebook_local_and_kaggle_input_paths(tmp_path: Path) -> None:
    nb_path = NOTEBOOKS_DIR / "pawfund_kaggle.ipynb"
    assert nb_path.exists(), f"Missing Kaggle notebook: {nb_path}"

    # 1. Local workspace execution
    local_out = tmp_path / "local_out"
    _run_notebook(
        nb_path,
        cwd=REPO_ROOT,
        extra_env={"PAWFUND_OUTPUT_DIR": str(local_out)},
    )
    local_summary = json.loads((local_out / "kaggle_notebook_summary.json").read_text(encoding="utf-8"))
    assert local_summary["model_a"]["cnn_trained"] is True
    assert local_summary["model_b"]["zero_rescuer_overlap_verified"] is True
    assert local_summary["model_c_synthetic"]["is_synthetic"] is True

    # 2. Standalone Kaggle /kaggle/input/petfinder-ai-fur-good/... layout without src/pawfund in cwd
    kaggle_work = tmp_path / "kaggle_working"
    kaggle_work.mkdir()
    kaggle_input = tmp_path / "kaggle_input" / "petfinder-ai-fur-good"
    adopt_dst = kaggle_input / "petfinder-adoption-prediction" / "train"
    paw_dst = kaggle_input / "petfinder-pawpularity-score"
    adopt_dst.mkdir(parents=True)
    paw_dst.mkdir(parents=True)

    shutil.copy2(
        REPO_ROOT / "petfinder-adoption-prediction" / "train" / "train.csv",
        adopt_dst / "train.csv",
    )
    shutil.copy2(
        REPO_ROOT / "petfinder-pawpularity-score" / "train.csv",
        paw_dst / "train.csv",
    )

    kaggle_out = tmp_path / "kaggle_out"
    _run_notebook(
        nb_path,
        cwd=kaggle_work,
        extra_env={
            "PAWFUND_KAGGLE_INPUT_ROOT": str(tmp_path / "kaggle_input"),
            "PAWFUND_OUTPUT_DIR": str(kaggle_out),
        },
    )
    kaggle_summary = json.loads((kaggle_out / "kaggle_notebook_summary.json").read_text(encoding="utf-8"))
    assert kaggle_summary["model_b"]["zero_rescuer_overlap_verified"] is True
    assert kaggle_summary["model_a"]["baselines"]["mean_rmse"] > 0
    assert set(kaggle_summary["model_d_simulation"].keys()) == {"low", "base", "high"}


def test_notebooks_english_and_honest_claims() -> None:
    forbidden = ("increase donations", "boost donations", "more donations from photo")
    for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        text = "\n".join(cell.source for cell in nb.cells).lower().replace("*", "")
        for phrase in forbidden:
            if phrase in text:
                assert f"not claim" in text or f"never claim" in text, (
                    f"Unqualified claim '{phrase}' in {nb_path.name}"
                )

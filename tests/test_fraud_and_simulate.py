"""Tests for synthetic data determinism, Model C fraud, and Model D simulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_synthetic import generate_synthetic_data

from pawfund.fraud import evaluate_fraud
from pawfund.simulate import run_simulation


def test_make_synthetic_determinism_and_hygiene(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    demo_a = tmp_path / "demo_a.json"
    demo_b = tmp_path / "demo_b.json"

    summary_a = generate_synthetic_data(seed=42, out_dir=dir_a, demo_out=demo_a)
    summary_b = generate_synthetic_data(seed=42, out_dir=dir_b, demo_out=demo_b)
    assert summary_a == summary_b

    for fname in ("shelters.csv", "users.csv", "donations.csv", "events.csv"):
        assert (dir_a / fname).read_text(encoding="utf-8") == (dir_b / fname).read_text(encoding="utf-8")

    assert demo_a.read_text(encoding="utf-8") == demo_b.read_text(encoding="utf-8")
    demo_text = demo_a.read_text(encoding="utf-8").lower()
    assert "petfinder.my" not in demo_text

    demo_obj = json.loads(demo_text)
    assert demo_obj["is_synthetic"] is True
    assert len(demo_obj["campaigns"]) == 12
    for camp in demo_obj["campaigns"]:
        assert camp["image_url"].startswith("/pets/")
        assert camp["image_url"].endswith(".svg")

    events_df = pd.read_csv(dir_a / "events.csv")
    assert len(events_df) >= 1800
    assert events_df["session_id"].nunique() == 400
    bot_session_rate = events_df.groupby("session_id")["is_bot"].max().mean()
    assert 0.12 <= bot_session_rate <= 0.18


def test_fraud_evaluation_bounds(tmp_path: Path) -> None:
    syn_dir = tmp_path / "syn"
    art_dir = tmp_path / "art"
    generate_synthetic_data(seed=42, out_dir=syn_dir, demo_out=tmp_path / "demo.json")
    res = evaluate_fraud(synthetic_dir=syn_dir, seed=42, artifacts_dir=art_dir)

    assert res["is_synthetic"] is True
    assert res["seed"] == 42
    assert (art_dir / "fraud_eval.json").exists()
    assert 0.70 <= res["precision"] <= 1.0
    assert 0.70 <= res["recall"] <= 1.0
    assert 0.0 <= res["fpr"] <= 0.15


def test_simulate_reproducibility_and_ordering(tmp_path: Path) -> None:
    art_a = tmp_path / "sim_a"
    art_b = tmp_path / "sim_b"
    res_a = run_simulation(seed=42, n_sim=2000, mau=1000, artifacts_dir=art_a)
    res_b = run_simulation(seed=42, n_sim=2000, mau=1000, artifacts_dir=art_b)

    assert res_a == res_b
    assert (art_a / "simulate_eval.json").exists()

    low = res_a["scenarios"]["low"]
    base = res_a["scenarios"]["base"]
    high = res_a["scenarios"]["high"]
    assert low["gross_usd_mean"] < base["gross_usd_mean"] < high["gross_usd_mean"]
    assert 0.0 < base["cost_to_funds_ratio"] < 0.05
    assert base["net_shelter_usd_mean"] < base["gross_usd_mean"]

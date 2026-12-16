"""Tests for trained ML models, ONNX exports, parity, metrics.json, and plots."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pawfund.features import ADOPTION_BROWSER_FEATURES, PAWPULARITY_FLAGS
from pawfund.train_pawpularity import train_pawpularity


def _assert_no_nans(obj: object) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nans(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nans(v)
    elif isinstance(obj, float):
        assert not math.isnan(obj) and not math.isinf(obj)


def test_pawpularity_onnx_contract() -> None:
    model_path = Path("web/public/models/pawpularity.onnx")
    assert model_path.exists(), "Run export_onnx before running ONNX tests."
    size_mb = model_path.stat().st_size / (1024 * 1024)
    assert size_mb < 10.0

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert len(inputs) == 1 and inputs[0].name == "image"
    assert [o.name for o in outputs] == ["pawpularity_score", "flag_probs"]

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    paw_score, flag_probs = sess.run(None, {"image": x})
    assert paw_score.shape == (1, 1) and paw_score.dtype == np.float32
    assert flag_probs.shape == (1, 12) and flag_probs.dtype == np.float32
    assert 0.0 <= float(paw_score[0, 0]) <= 1.0
    assert np.all((flag_probs >= 0.0) & (flag_probs <= 1.0))


def test_adoption_onnx_contract_and_python_parity() -> None:
    model_path = Path("web/public/models/adoption.onnx")
    pkl_path = Path("reports/artifacts/adoption_browser_model.pkl")
    assert model_path.exists(), "Run export_onnx before running ONNX tests."
    assert pkl_path.exists(), "Run train_adoption before running ONNX tests."

    size_mb = model_path.stat().st_size / (1024 * 1024)
    assert size_mb < 2.0

    with pkl_path.open("rb") as fh:
        lgb_clf = pickle.load(fh)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert len(inputs) == 1 and inputs[0].name == "input"
    assert [o.name for o in outputs] == ["label", "probabilities"]

    rng = np.random.default_rng(123)
    x_test = np.abs(rng.normal(0.0, 10.0, size=(50, len(ADOPTION_BROWSER_FEATURES)))).astype(
        np.float32
    )
    x_test[:, 0] = rng.choice([1.0, 2.0], size=50).astype(np.float32)
    x_test[:, 19:23] = rng.integers(0, 2, size=(50, 4)).astype(np.float32)
    x_test[:, 25] = rng.integers(1, 20, size=50).astype(np.float32)

    py_probs = lgb_clf.predict_proba(x_test)
    max_diff = 0.0
    for i in range(len(x_test)):
        lbl, ox_probs = sess.run(None, {"input": x_test[i : i + 1]})
        assert lbl.shape == (1,)
        assert ox_probs.shape == (1, 2)
        assert abs(float(ox_probs[0].sum()) - 1.0) < 1e-4
        max_diff = max(max_diff, float(np.max(np.abs(py_probs[i : i + 1] - ox_probs))))

    assert max_diff < 1e-4


def test_model_config_json() -> None:
    cfg_path = Path("web/public/models/model_config.json")
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["adoption_feature_names"] == ADOPTION_BROWSER_FEATURES
    assert cfg["pawpularity_flags"] == PAWPULARITY_FLAGS
    assert len(cfg["imagenet_mean"]) == 3
    assert len(cfg["imagenet_std"]) == 3
    assert len(cfg["breeds"]) > 0
    assert len(cfg["colors"]) == 7
    assert len(cfg["states"]) == 15
    assert cfg["care_cost_formula"]["base_monthly_usd"]["1"] == 45.0
    assert cfg["care_cost_formula"]["base_monthly_usd"]["2"] == 30.0


def test_metrics_json_and_plots() -> None:
    metrics_path = Path("reports/metrics.json")
    assert metrics_path.exists()
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    _assert_no_nans(m)

    for key in (
        "generated_at_utc",
        "seed",
        "pawpularity",
        "adoption_full",
        "adoption_browser",
        "fraud_synthetic",
        "fundraising_simulation",
    ):
        assert key in m

    paw = m["pawpularity"]
    assert 10.0 < paw["baselines"]["mean_rmse"] < 30.0
    assert 10.0 < paw["model"]["rmse"] < 30.0
    assert 0.0 <= paw["model"]["pairwise_acc"] <= 1.0
    assert paw["model"]["onnx_size_mb"] < 10.0

    af = m["adoption_full"]
    assert af["zero_rescuer_overlap_verified"] is True
    assert 0.5 < af["binary_long_stayer"]["roc_auc"] < 1.0
    assert len(af["binary_long_stayer"]["calibration_bins"]) >= 5
    assert af["ordinal"]["qwk"] > 0.0

    ab = m["adoption_browser"]
    assert ab["zero_rescuer_overlap_verified"] is True
    assert ab["num_features"] == 26
    assert 0.5 < ab["roc_auc"] < 1.0
    assert ab["onnx_size_mb"] < 2.0
    assert ab["onnx_max_abs_diff"] < 1e-4

    assert m["fraud_synthetic"]["is_synthetic"] is True
    sc = m["fundraising_simulation"]["scenarios"]
    assert sc["low"]["gross_usd_mean"] < sc["base"]["gross_usd_mean"] < sc["high"]["gross_usd_mean"]

    for fname in (
        "pawpularity_error_analysis.png",
        "adoption_calibration.png",
        "adoption_subgroups.png",
        "fundraising_simulation.png",
    ):
        p = Path("reports") / fname
        assert p.exists() and p.stat().st_size > 5000


def test_train_pawpularity_smoke(tmp_path: Path) -> None:
    res = train_pawpularity(
        data_dir="petfinder-pawpularity-score",
        folds=2,
        epochs=1,
        seed=42,
        artifacts_dir=tmp_path,
        max_samples=40,
    )
    assert res["n_samples"] == 40
    assert (tmp_path / "pawpularity_fold0.pt").exists()
    assert (tmp_path / "pawpularity_oof.npz").exists()
    assert (tmp_path / "pawpularity_eval.json").exists()

"""Export Model A (INT8 ONNX) and Model B Browser (LightGBM ONNX) + model_config.json."""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import onnxmltools
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxmltools.convert.common.data_types import FloatTensorType
from PIL import Image
from torchvision import transforms

from pawfund.data import load_pawpularity
from pawfund.features import ADOPTION_BROWSER_FEATURES, PAWPULARITY_FLAGS
from pawfund.train_pawpularity import IMAGENET_MEAN, IMAGENET_STD, PawpularityNet


class _PawpularityOnnxWrapper(nn.Module):
    def __init__(self, net: PawpularityNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        paw_logit, flag_logits = self.net(image)
        return torch.sigmoid(paw_logit), torch.sigmoid(flag_logits)


def export_all(
    artifacts_dir: Path = Path("reports/artifacts"),
    out_dir: Path = Path("web/public/models"),
) -> dict[str, object]:
    """Export quantized pawpularity.onnx, adoption.onnx, and model_config.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export & INT8-quantize Model A (Pawpularity)
    ckpt_path = artifacts_dir / "pawpularity_fold0.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing fold-0 Pawpularity checkpoint: {ckpt_path}")

    net = PawpularityNet(pretrained=False)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    wrapper = _PawpularityOnnxWrapper(net).eval()

    paw_onnx_path = out_dir / "pawpularity.onnx"
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmp_dir:
        fp32_path = Path(tmp_dir) / "pawpularity_fp32.onnx"
        torch.onnx.export(
            wrapper,
            dummy,
            str(fp32_path),
            input_names=["image"],
            output_names=["pawpularity_score", "flag_probs"],
            opset_version=17,
            dynamo=False,
        )
        # Keep depthwise Conv (group > 1) in FP32; quantizing depthwise channels degrades MobileNetV3 accuracy.
        fp32_proto = onnx.load(str(fp32_path))
        dw_nodes = [
            node.name
            for node in fp32_proto.graph.node
            if node.op_type == "Conv"
            and any(attr.name == "group" and attr.i > 1 for attr in node.attribute)
        ]
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(paw_onnx_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            nodes_to_exclude=dw_nodes,
        )

    paw_size_mb = round(paw_onnx_path.stat().st_size / (1024 * 1024), 4)
    if paw_size_mb >= 10.0:
        raise RuntimeError(f"pawpularity.onnx exceeds 10 MB budget: {paw_size_mb} MB")

    paw_sess = ort.InferenceSession(str(paw_onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    sample_tensors: list[torch.Tensor] = []
    try:
        test_df = load_pawpularity(split="test")
        for p in test_df["image_path"].tolist()[:8]:
            with Image.open(p) as im:
                sample_tensors.append(eval_tf(im.convert("RGB")).unsqueeze(0))
    except FileNotFoundError:
        # Fallback to smooth synthetic gradients when dataset is unavailable.
        grid = np.linspace(0.0, 1.0, 224, dtype=np.float32)
        xx, yy = np.meshgrid(grid, grid)
        mean_arr = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
        std_arr = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
        for k in range(8):
            wave = np.stack([np.sin((k + 1) * xx), np.cos((k + 1) * yy), 0.5 * (xx + yy)])
            rgb = np.clip(0.5 + 0.4 * wave[None, ...], 0.0, 1.0).astype(np.float32)
            sample_tensors.append(torch.from_numpy(((rgb - mean_arr) / std_arr).astype(np.float32)))

    paw_diffs: list[float] = []
    with torch.no_grad():
        for xt in sample_tensors:
            ref_p, ref_f = wrapper(xt)
            ox_p, ox_f = paw_sess.run(None, {"image": xt.numpy()})
            paw_diffs.append(float(np.max(np.abs(ref_p.numpy() - ox_p))))
            paw_diffs.append(float(np.max(np.abs(ref_f.numpy() - ox_f))))
    paw_max_diff = round(float(max(paw_diffs)), 6)

    # 2. Export Model B Browser LightGBM binary classifier
    pkl_path = artifacts_dir / "adoption_browser_model.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing browser LightGBM model: {pkl_path}")
    with pkl_path.open("rb") as fh:
        lgb_clf = pickle.load(fh)

    adopt_onnx_path = out_dir / "adoption.onnx"
    onnx_model = onnxmltools.convert_lightgbm(
        lgb_clf,
        initial_types=[("input", FloatTensorType([None, len(ADOPTION_BROWSER_FEATURES)]))],
        zipmap=False,
        target_opset=12,
    )
    adopt_onnx_path.write_bytes(onnx_model.SerializeToString())

    adopt_size_mb = round(adopt_onnx_path.stat().st_size / (1024 * 1024), 4)
    if adopt_size_mb >= 2.0:
        raise RuntimeError(f"adoption.onnx exceeds 2 MB budget: {adopt_size_mb} MB")

    adopt_sess = ort.InferenceSession(str(adopt_onnx_path), providers=["CPUExecutionProvider"])
    x_test = np.abs(rng.normal(0.0, 10.0, size=(50, len(ADOPTION_BROWSER_FEATURES)))).astype(
        np.float32
    )
    x_test[:, 0] = rng.choice([1.0, 2.0], size=50).astype(np.float32)
    x_test[:, 19:23] = rng.integers(0, 2, size=(50, 4)).astype(np.float32)
    x_test[:, 25] = rng.integers(1, 20, size=50).astype(np.float32)

    py_probs = lgb_clf.predict_proba(x_test)
    adopt_diffs: list[float] = []
    for i in range(len(x_test)):
        _, ox_probs = adopt_sess.run(None, {"input": x_test[i : i + 1]})
        adopt_diffs.append(float(np.max(np.abs(py_probs[i : i + 1] - ox_probs))))
    adopt_max_diff = float(max(adopt_diffs))
    if adopt_max_diff >= 1e-4:
        raise RuntimeError(f"adoption.onnx parity diff {adopt_max_diff} >= 1e-4")

    # 3. Write model_config.json
    adopt_eval_path = artifacts_dir / "adoption_eval.json"
    label_maps: dict[str, object] = {"breeds": [], "colors": [], "states": []}
    if adopt_eval_path.exists():
        with adopt_eval_path.open("r", encoding="utf-8") as fh:
            label_maps = json.load(fh).get("label_maps", label_maps)

    config = {
        "adoption_feature_names": list(ADOPTION_BROWSER_FEATURES),
        "pawpularity_flags": list(PAWPULARITY_FLAGS),
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "breeds": label_maps.get("breeds", []),
        "colors": label_maps.get("colors", []),
        "states": label_maps.get("states", []),
        "care_cost_formula": {
            "base_monthly_usd": {"1": 45.0, "2": 30.0},
            "age_multipliers": {"lt_6m": 1.20, "6_to_84m": 1.00, "gte_84m": 1.35},
            "health_multipliers": {"1": 1.00, "2": 1.35, "3": 1.80},
        },
    }
    with (out_dir / "model_config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    onnx_eval = {
        "pawpularity": {
            "path": str(paw_onnx_path).replace("\\", "/"),
            "onnx_size_mb": paw_size_mb,
            "onnx_max_abs_diff": paw_max_diff,
        },
        "adoption": {
            "path": str(adopt_onnx_path).replace("\\", "/"),
            "onnx_size_mb": adopt_size_mb,
            "onnx_max_abs_diff": round(adopt_max_diff, 8),
        },
    }
    with (artifacts_dir / "onnx_eval.json").open("w", encoding="utf-8") as fh:
        json.dump(onnx_eval, fh, indent=2)

    return onnx_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PawFund ONNX models & model_config.json.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("reports/artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("web/public/models"))
    args = parser.parse_args()

    res = export_all(artifacts_dir=args.artifacts_dir, out_dir=args.out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

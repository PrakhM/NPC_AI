from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from xgboost import Booster, DMatrix

from label import load_data
from train_xgb import build_matrix

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROWS = 500


def export(model_path: Path, data_path: Path, output: Path) -> float:
    data = load_data(data_path)
    matrix = build_matrix(data["features"], data["actions"], len(data["action_names"]))
    feature_count = matrix.shape[1]

    booster = Booster()
    booster.load_model(str(model_path))
    onnx_model = convert_xgboost(
        booster,
        initial_types=[("input", FloatTensorType([None, feature_count]))],
        target_opset=15,
    )
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(output))

    public_dir = ROOT / "public"
    public_dir.mkdir(exist_ok=True)
    onnx.save_model(onnx_model, str(public_dir / output.name))

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    indices = rng.choice(len(matrix), size=min(FIXTURE_ROWS, len(matrix)), replace=False)
    sample = matrix[indices].astype(np.float32)
    expected = booster.predict(DMatrix(sample)).astype(np.float32)
    probabilities = np.asarray(
        session.run(["probabilities"], {"input": sample})[0], dtype=np.float32
    )
    max_error = float(np.max(np.abs(probabilities[:, 1] - expected)))
    if max_error > 0.05:
        raise RuntimeError(f"ONNX output drifted from XGBoost by {max_error:.4f}")

    fixture = {
        "input_width": feature_count,
        "rows": sample.tolist(),
        "probabilities": np.column_stack([1.0 - expected, expected]).tolist(),
    }
    for target in (Path(__file__).with_name("parity_fixture.json"), public_dir / "parity_fixture.json"):
        target.write_text(json.dumps(fixture))

    print(
        f"exported {output} | input width {feature_count} | fixture {len(sample)} rows "
        f"| max abs error {max_error:.2e}"
    )
    return max_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained XGBoost model to ONNX.")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("xgb_model.json"))
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("labeled.npz"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("npc_policy.onnx"))
    args = parser.parse_args()
    export(args.model, args.data, args.output)


if __name__ == "__main__":
    main()

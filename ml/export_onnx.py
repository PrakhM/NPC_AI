from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from xgboost import Booster, DMatrix

from label import load_data


def export(model_path: Path, data_path: Path, output: Path) -> float:
    data = load_data(data_path)
    feature_count = len(data["features"][0]) + len(data["action_names"])

    booster = Booster()
    booster.load_model(str(model_path))
    onnx_model = convert_xgboost(
        booster,
        initial_types=[("input", FloatTensorType([None, feature_count]))],
        target_opset=15,
    )
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(output))

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    sample = np.zeros((4, feature_count), dtype=np.float32)
    sample[:, 4] = np.linspace(0, 1, len(sample))
    predicted = np.asarray(session.run(None, {"input": sample})[0]).reshape(-1)
    expected = booster.predict(DMatrix(sample))
    max_error = float(np.max(np.abs(predicted - expected)))

    if max_error > 0.05:
        raise RuntimeError(f"ONNX output drifted from XGBoost by {max_error:.4f}")
    print(f"exported {output} | input width {feature_count} | max abs error {max_error:.2e}")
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

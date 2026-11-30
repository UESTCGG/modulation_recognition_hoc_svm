"""Standalone NPY inference worker used by the native C API package."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.hierarchical import RML2018_UNIQUE_TYPES
from src.classification.radioml2018 import load_radioml2018_classifier


def load_iq(path: str) -> np.ndarray:
    """Load one IQ sample (2, samples) or a batch (batch, 2, samples)."""
    iq = np.load(path, allow_pickle=False)
    if iq.ndim == 2 and iq.shape[0] == 2:
        iq = iq[np.newaxis, ...]
    elif iq.ndim != 3 or iq.shape[1] != 2:
        raise ValueError(
            "IQ 数据形状必须是 (2, samples) 或 (batch, 2, samples)，"
            f"实际为 {iq.shape}"
        )
    if iq.shape[0] == 0 or iq.shape[2] == 0:
        raise ValueError("IQ 数据不能为空")
    iq = np.asarray(iq, dtype=np.float32)
    if not np.isfinite(iq).all():
        raise ValueError("IQ 数据包含 NaN 或无穷值")
    return iq


def infer_npy(path: str, model_path: Optional[str] = None) -> dict:
    """Run inference for an NPY file and return the public JSON payload."""
    iq = load_iq(path)
    if model_path is None:
        bundle_root = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
        model_path = os.fspath(bundle_root / "models" / "hierarchical_2018_model.joblib")

    classifier = load_radioml2018_classifier(model_path)
    indices = classifier.predict(iq)
    if len(indices) != len(iq):
        raise RuntimeError("分类器返回的预测数量与输入样本数量不一致")
    if np.any(indices < 0) or np.any(indices >= len(RML2018_UNIQUE_TYPES)):
        raise RuntimeError(f"分类器返回了无效类别索引: {indices.tolist()}")

    return {
        "modulations": [RML2018_UNIQUE_TYPES[int(index)] for index in indices],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RadioML 2018 IQ inference worker")
    parser.add_argument("--input", required=True, help="Path to an IQ .npy file")
    parser.add_argument("--model", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        result = infer_npy(args.input, args.model)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"推理失败: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

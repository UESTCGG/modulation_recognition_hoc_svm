# -*- coding: utf-8 -*-
"""用已知符号率的合成数字波形验证发布包符号率估计。

验证口径
--------
- 波形由 ``src.digital80.generator`` 生成，生成器已知的 ``rho`` 只用于
  计算误差和覆盖率，**不进入估计器**；
- 估计器只读取当前 1024 点 IQ 帧和预测类别（类别只用于选择估计器/
  判定模拟调制，不参与数值计算）；
- 同时给出两种路由结果：
  ``true_class`` 隔离估计器本身；``predicted_class`` 走冻结分类器，
  是发布包的真实端到端路径；
- 覆盖率 = 非 null 帧数 / 总帧数；误差统计只使用非 null 帧；
- 失败项包括覆盖率低或误差大的单元、以及被接受但误差 >20% 的帧。

用法
----
    python scripts/validate_symbol_rate.py \
        --out results/digital_dual_domain/symbol_rate/validation.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.digital80 import config as C  # noqa: E402
from src.digital80 import generator as G  # noqa: E402
from src.preprocessing.symbol_rate_estimator import (  # noqa: E402
    GATE_CONFIG,
    estimate_symbol_rate,
)


DEFAULT_RATES = (0.07, 0.10, 0.18, 0.25, 0.32)
DEFAULT_SNRS = (12.0, 18.0, 24.0)
DEFAULT_WINDOWS = 8
MODEL_DIR = ROOT / "models" / "digital_dual_domain"


def _parse_list(text: str, cast) -> List:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def generate_frames(rates: Sequence[float], snrs: Sequence[float],
                    classes: Sequence[str], windows: int,
                    recording_index: int) -> Tuple[np.ndarray, List[Dict]]:
    """生成帧并返回 (n,2,1024) float32 与逐帧元数据。"""
    frames: List[np.ndarray] = []
    meta: List[Dict] = []
    for rho in rates:
        condition = {
            "fs_hz": 4_000_000.0,
            "rs_hz": 4_000_000.0 * float(rho),
            "rho": float(rho),
        }
        condition_id = "SRV_r%04d" % int(round(float(rho) * 10000))
        for cls in classes:
            for snr in snrs:
                recording = G.generate_recording(
                    split="dev",
                    condition_id=condition_id,
                    condition=condition,
                    class_name=cls,
                    snr_db=float(snr),
                    recording_index=int(recording_index),
                )
                x = recording["x"]
                for window in range(int(windows)):
                    start = window * C.FRAME_LEN
                    frame = x[start:start + C.FRAME_LEN]
                    iq = np.stack([frame.real, frame.imag],
                                  axis=0).astype(np.float32)
                    # 与 DLL 的默认 Q15 缩放一致；模型内部再归一化。
                    frames.append(iq * C.Q15_SCALE)
                    meta.append({
                        "rho_true": float(rho),
                        "class_true": cls,
                        "snr_db": float(snr),
                        "recording_index": int(recording_index),
                        "window": int(window),
                        "condition_id": condition_id,
                    })
    return np.stack(frames, axis=0), meta


def classify_frames(frames: np.ndarray) -> List[str]:
    """用冻结双域分类器逐帧预测调制类别。"""
    from deployment.infer_dual_domain import build_classifier
    entry = build_classifier(MODEL_DIR)
    indices = np.asarray(entry.predict(frames), dtype=np.int64)
    names = list(entry.modulation_types)
    if indices.size != frames.shape[0]:
        raise RuntimeError("分类器返回数量与输入帧数不一致")
    if np.any(indices < 0) or np.any(indices >= len(names)):
        raise RuntimeError("分类器返回无效类别索引")
    return [names[int(i)] for i in indices]


def _stats(errors: Sequence[float], total: int,
           reasons: Counter) -> Dict:
    """由相对误差列表计算单元统计。"""
    if not errors:
        return {
            "n": int(total), "accepted": 0, "coverage": 0.0,
            "median_rel_error": None, "p90_abs_error": None,
            "max_abs_error": None, "bad20": 0,
            "null_reasons": dict(reasons),
        }
    arr = np.asarray(errors, dtype=float)
    abs_arr = np.abs(arr)
    return {
        "n": int(total),
        "accepted": int(arr.size),
        "coverage": float(arr.size / total) if total else 0.0,
        "median_rel_error": float(np.median(arr)),
        "p90_abs_error": float(np.percentile(abs_arr, 90)),
        "max_abs_error": float(abs_arr.max()),
        "bad20": int(np.sum(abs_arr > 0.20)),
        "null_reasons": dict(reasons),
    }


def aggregate(records: List[Dict], routing: str,
              rates: Sequence[float], snrs: Sequence[float],
              classes: Sequence[str]) -> Dict:
    """按 类×rho×SNR、类、以及总体三档聚合。"""
    cells: Dict[Tuple[float, str, float], List[Dict]] = {}
    for record in records:
        key = (record["rho_true"], record["class_true"], record["snr_db"])
        cells.setdefault(key, []).append(record)

    def cell_stats(items: List[Dict]) -> Dict:
        errors = []
        reasons: Counter = Counter()
        for item in items:
            estimate = item[routing]
            if estimate["rho"] is None:
                reasons[estimate["reason"]] += 1
            else:
                errors.append(float(estimate["rho"])
                              / item["rho_true"] - 1.0)
        return _stats(errors, len(items), reasons)

    cell_out = {}
    for (rho, cls, snr), items in sorted(cells.items()):
        cell_out["%s|%s|%s" % (cls, rho, snr)] = cell_stats(items)

    class_out = {}
    for cls in classes:
        items = [item for item in records if item["class_true"] == cls]
        class_out[cls] = cell_stats(items)

    overall_errors = []
    overall_reasons: Counter = Counter()
    for item in records:
        estimate = item[routing]
        if estimate["rho"] is None:
            overall_reasons[estimate["reason"]] += 1
        else:
            overall_errors.append(float(estimate["rho"])
                                  / item["rho_true"] - 1.0)
    overall = _stats(overall_errors, len(records), overall_reasons)
    failures = [
        {"cell": key, **value}
        for key, value in cell_out.items()
        if value["coverage"] < 0.80
        or (value["p90_abs_error"] is not None
            and value["p90_abs_error"] > 0.20)
    ]
    bad_frames = []
    for item in records:
        estimate = item[routing]
        if estimate["rho"] is None:
            continue
        error = float(estimate["rho"]) / item["rho_true"] - 1.0
        if abs(error) > 0.20:
            bad_frames.append({
                "class_true": item["class_true"],
                "class_used": item[routing].get("class"),
                "rho_true": item["rho_true"],
                "snr_db": item["snr_db"],
                "window": item["window"],
                "rho_est": float(estimate["rho"]),
                "rel_error": float(error),
                "reason": estimate["reason"],
                "quality": estimate.get("quality"),
            })
    bad_frames.sort(key=lambda item: abs(item["rel_error"]), reverse=True)
    return {
        "cells": cell_out,
        "per_class": class_out,
        "overall": overall,
        "failures": failures,
        "bad_frames": bad_frames[:50],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="已知符号率合成波形验证（估计器不读取真值）")
    parser.add_argument(
        "--rates", default=",".join("%.2f" % r for r in DEFAULT_RATES),
        help="逗号分隔的归一化符号率列表")
    parser.add_argument(
        "--snrs", default=",".join("%.0f" % s for s in DEFAULT_SNRS),
        help="逗号分隔的复样本 SNR（dB）列表")
    parser.add_argument(
        "--windows", type=int, default=DEFAULT_WINDOWS,
        help="每条录波使用的 1024 点窗数（最多 8）")
    parser.add_argument(
        "--recording-index", type=int, default=0,
        help="生成器录波序号（换种子用）")
    parser.add_argument(
        "--no-classifier", action="store_true",
        help="不加载冻结分类器，只用真实类别路由（估计器隔离验证）")
    parser.add_argument(
        "--out", default=str(ROOT / "results" / "digital_dual_domain"
                             / "symbol_rate" / "validation.json"))
    args = parser.parse_args(argv)

    rates = _parse_list(args.rates, float)
    snrs = _parse_list(args.snrs, float)
    classes = list(C.DIGITAL_CLASSES)
    windows = max(1, min(int(args.windows), C.N_WINDOWS_PER_RECORDING))

    started = time.time()
    frames, meta = generate_frames(
        rates, snrs, classes, windows, args.recording_index)
    generation_seconds = time.time() - started

    predictions: Optional[List[str]] = None
    classify_seconds = 0.0
    if not args.no_classifier:
        classify_started = time.time()
        predictions = classify_frames(frames)
        classify_seconds = time.time() - classify_started

    records: List[Dict] = []
    estimator_started = time.time()
    for index, item in enumerate(meta):
        true_class = item["class_true"]
        predicted_class = (true_class if predictions is None
                           else predictions[index])
        records.append({
            **item,
            "class_predicted": predicted_class,
            "true_class": estimate_symbol_rate(frames[index], true_class),
            "predicted_class": estimate_symbol_rate(
                frames[index], predicted_class),
        })
    estimator_seconds = time.time() - estimator_started

    result = {
        "schema": "dual_domain.symbol_rate.validation.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "rates": rates,
            "snrs": snrs,
            "classes": classes,
            "windows": windows,
            "recording_index": int(args.recording_index),
            "frame_len": int(C.FRAME_LEN),
            "q15_scale": float(C.Q15_SCALE),
            "classifier_used": predictions is not None,
            "gate_config": GATE_CONFIG,
            "note": (
                "生成器已知 rho 只用于误差/覆盖率统计；估计器只读取 "
                "当前帧 IQ 和用于选择估计器的类别。true_class 路由隔离"
                "估计器，predicted_class 路由为发布包端到端路径。"),
        },
        "timing_seconds": {
            "generation": generation_seconds,
            "classification": classify_seconds,
            "estimation": estimator_seconds,
        },
        "true_class": aggregate(records, "true_class", rates, snrs, classes),
        "predicted_class": (
            None if predictions is None
            else aggregate(records, "predicted_class", rates, snrs, classes)),
        "routing": {
            "classifier_used": predictions is not None,
            "family_correct": (
                None if predictions is None
                else int(sum(1 for item in records
                             if item["class_predicted"] == item["class_true"]))),
            "n": int(len(records)),
        },
    }
    # 逐帧记录体积较大，但仍可审计；只保留诊断所需字段。
    result["frames"] = [
        {
            "rho_true": item["rho_true"],
            "class_true": item["class_true"],
            "class_predicted": item["class_predicted"],
            "snr_db": item["snr_db"],
            "window": item["window"],
            "true_class_rho": item["true_class"]["rho"],
            "true_class_reason": item["true_class"]["reason"],
            "predicted_class_rho": item["predicted_class"]["rho"],
            "predicted_class_reason": item["predicted_class"]["reason"],
        }
        for item in records
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)

    total = result["true_class"]["overall"]
    print(json.dumps({
        "out": str(out_path),
        "n": total["n"],
        "true_class": {
            "coverage": total["coverage"],
            "median_abs_error": (
                None if total["median_rel_error"] is None
                else abs(total["median_rel_error"])),
            "p90_abs_error": total["p90_abs_error"],
            "bad20": total["bad20"],
        },
        "predicted_class": (
            None if result["predicted_class"] is None else {
                "coverage": result["predicted_class"]["overall"]["coverage"],
                "p90_abs_error": (
                    result["predicted_class"]["overall"]["p90_abs_error"]),
                "bad20": result["predicted_class"]["overall"]["bad20"],
            }),
        "timing_seconds": result["timing_seconds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
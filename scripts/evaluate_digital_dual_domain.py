# -*- coding: utf-8 -*-
"""双域候选的“同入口”验收评估：build_entry + 幅度门控启用。

- 入口固定为 scripts/digital80_candidate_entry.py::build_entry
  （device=cpu、frontend=raw、cache=False、require_manifest）；
- RML val 2860：原 Float32 帧与 Q15 对照帧（每帧 peak>0.9 正比衰减
  到 0.9 + int16 往返；无削顶、无重采样）；数字 2420 同报；
- 合成 val 5304：总体 + 低速率切片（rho≤0.0955）+ QAM 阶分层；
- 输出逐类 / 逐 SNR / 逐速率 CSV 与质量路由统计（root 数字路由率、
  QAM 混合分支 branch/reason 计数、幅度分支成功率，均含分母）；
- 只读既有 train/val 与开发数据；绝不读取 RadioML test、终验向量、
  新终验波形或实采。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

import train_digital_dual_domain as T  # noqa: E402
from src.classification.digital80_multirate import (  # noqa: E402
    CLASS_INDEX, FAMILY_CLASSES, MODEL_CLASSES)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(
        timespec="seconds")


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def rows_csv(path: str, rows) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(y: np.ndarray, pred: np.ndarray, snr: np.ndarray | None,
              rate: np.ndarray | None, digital_idx: set) -> dict:
    n = len(y)
    correct = int(np.sum(pred == y))
    digital = np.isin(y, list(digital_idx))
    analog = ~digital
    out = {
        "n": int(n),
        "correct": correct,
        "accuracy": float(correct / n) if n else None,
        "digital_n": int(digital.sum()),
        "digital_correct": int(np.sum(pred[digital] == y[digital])),
        "digital_accuracy": (float(np.mean(pred[digital] == y[digital]))
                             if digital.any() else None),
        "analog_n": int(analog.sum()),
        "analog_correct": int(np.sum(pred[analog] == y[analog])),
        "analog_accuracy": (float(np.mean(pred[analog] == y[analog]))
                            if analog.any() else None),
        "per_class": {},
        "per_snr": {},
        "per_rate": {},
    }
    for i, name in enumerate(MODEL_CLASSES):
        m = y == i
        if m.any():
            out["per_class"][name] = {
                "n": int(m.sum()),
                "correct": int(np.sum(pred[m] == i)),
                "accuracy": float(np.mean(pred[m] == i)),
            }
    if snr is not None:
        for s in sorted(set(float(v) for v in snr)):
            m = snr == s
            out["per_snr"][f"{s:g}"] = {
                "n": int(m.sum()),
                "correct": int(np.sum(pred[m] == y[m])),
                "accuracy": float(np.mean(pred[m] == y[m])),
            }
    if rate is not None:
        for r_ in sorted(set(float(v) for v in rate)):
            m = np.isclose(rate, r_)
            out["per_rate"][f"{r_:.6f}"] = {
                "n": int(m.sum()),
                "correct": int(np.sum(pred[m] == y[m])),
                "accuracy": float(np.mean(pred[m] == y[m])),
            }
    return out


def routing_stats(trace: dict, n_total: int) -> dict:
    """质量路由统计（含分母）：root 数字率 + QAM 混合轨迹分布。"""
    root_pred = np.asarray(trace["node_child_pred"]["root"])
    stats = {
        "n_total": int(n_total),
        "root_digital_rate": float(np.mean(root_pred == 1)),
        "root_digital_n": int(np.sum(root_pred == 1)),
        "root_analog_n": int(np.sum(root_pred == 0)),
    }
    hybrid = (trace.get("hybrid") or {}).get("digital_qam")
    if hybrid:
        visited = int(np.sum(np.asarray(
            trace["node_visited"]["digital_qam"], dtype=bool)))
        branch = np.asarray(hybrid["branch"], dtype=object)
        reasons = np.asarray(hybrid["reasons"], dtype=object)
        amp_ok = np.asarray(hybrid["amplitude_success"], dtype=bool)
        qam_rows = np.asarray(trace["node_visited"]["digital_qam"],
                              dtype=bool)
        stats["qam_hybrid"] = {
            "denominator_visited": visited,
            "branch_counts": dict(Counter(str(b) for b in branch[qam_rows]
                                          if b != "")),
            "reason_counts": dict(Counter(str(r) for r in
                                          reasons[qam_rows] if r != "")),
            "amplitude_success_n": int(np.sum(amp_ok[qam_rows])),
        }
    return stats


def evaluate_entry(entry, X: np.ndarray, y: np.ndarray, snr=None,
                   rate=None, digital_idx=None, out_csv: str | None = None,
                   name: str = "") -> dict:
    t0 = time.time()
    trace = entry.predict_detailed(X)
    pred = np.asarray(trace["final_pred"], dtype=np.int64)
    summary = summarize(y, pred, snr, rate,
                        digital_idx or set(range(len(MODEL_CLASSES))))
    routing = routing_stats(trace, len(y))
    per_class_csv = []
    for cls, v in summary["per_class"].items():
        per_class_csv.append({"set": name, "class": cls, **v})
    snr_csv, rate_csv = [], []
    for k, v in summary["per_snr"].items():
        snr_csv.append({"set": name, "snr_db": k, "n": v["n"],
                        "correct": v["correct"], "accuracy": v["accuracy"]})
    for k, v in summary["per_rate"].items():
        rate_csv.append({"set": name, "rho": k, "n": v["n"],
                         "correct": v["correct"], "accuracy": v["accuracy"]})
    if out_csv is not None:
        rows_csv(out_csv + f".{name}.per_class.csv", per_class_csv)
        rows_csv(out_csv + f".{name}.per_snr.csv", snr_csv)
        rows_csv(out_csv + f".{name}.per_rate.csv", rate_csv)
    print(f"[{name}] acc={summary['accuracy']:.4f} "
          f"({summary['correct']}/{summary['n']}) "
          f"digital={summary['digital_accuracy']:.4f} "
          f"({summary['digital_correct']}/{summary['digital_n']}) "
          f"analog={summary['analog_accuracy']:.4f} "
          f"({summary['analog_correct']}/{summary['analog_n']}) "
          f"root_dig={routing['root_digital_rate']:.4f} "
          f"({time.time() - t0:.1f}s)", flush=True)
    return {"summary": summary, "routing": routing,
            "elapsed_s": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description="双域同入口验收评估")
    ap.add_argument("--model-dir", default=os.path.join(
        PROJECT_ROOT, "models", "digital_dual_domain"))
    ap.add_argument("--out-dir", default=os.path.join(
        PROJECT_ROOT, "results", "digital_dual_domain", "entry_eval"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    if str(args.device).lower() != "cpu":
        raise RuntimeError("验收入口必须 CPU")

    import torch
    torch.set_num_threads(4)

    from scripts.digital80_candidate_entry import build_entry
    entry = build_entry(model_dir=os.path.abspath(args.model_dir),
                        device="cpu", frontend="raw",
                        require_manifest=True)
    desc = entry.describe()
    os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
    write_json(os.path.join(args.out_dir, "entry_describe.json"), desc)

    digital_names = {i for i, name in enumerate(MODEL_CLASSES)
                     if name not in ("AM-DSB-WC", "FM")}
    result = {
        "schema": "digital_dual_domain.entry_eval.v1",
        "created_at": now_iso(),
        "model_dir": os.path.abspath(args.model_dir),
        "checkpoint_sha256": desc["checkpoint_sha256"],
        "qam_gate_sha256": desc["qam_gate_sha256"],
        "candidate_config_sha256": desc["config_sha256"],
        "manifest_sha256": desc["manifest_sha256"],
        "entry": "scripts/digital80_candidate_entry.build_entry"
                 "(device=cpu, frontend=raw, require_manifest=True)",
        "amplitude_gate_enabled": True,
        "cache_enabled": False,
    }

    # ---- RML val（只读 train/val 行；禁止 test）----
    rml_val = T.load_rml_split(T.RML_DATA_PATH, T.RML_MANIFEST, "val")
    result["rml_float32"] = evaluate_entry(
        entry, rml_val["X"], rml_val["y13"], snr=rml_val["snr"],
        digital_idx=digital_names, out_csv=os.path.join(
            args.out_dir, "rml"), name="rml_float32")
    X_q15 = T.rml_q15_contrast(rml_val["X"])
    result["rml_q15_contrast"] = evaluate_entry(
        entry, X_q15, rml_val["y13"], snr=rml_val["snr"],
        digital_idx=digital_names, out_csv=os.path.join(
            args.out_dir, "rml"), name="rml_q15")
    peak_before = np.max(np.abs(rml_val["X"]), axis=(1, 2))
    result["rml_q15_preprocess"] = {
        "policy": "每帧 peak>0.9 时正比缩放到 0.9，随后 "
                  "int16/32768 往返；无削顶、无重采样（符号率不变）",
        "n_frames": int(len(rml_val["X"])),
        "n_attenuated_frames": int(np.sum(peak_before > 0.9)),
        "peak_before_p50": float(np.median(peak_before)),
        "peak_before_max": float(peak_before.max()),
    }

    # ---- 合成 val ----
    syn_val = T.load_dataset(os.path.join(
        T.SYN_DATA_DIR, "val_frames.npz"))
    rate = np.asarray(syn_val["rate"], dtype=np.float64)
    result["multirate_val"] = evaluate_entry(
        entry, syn_val["frames"].astype(np.float32),
        np.asarray(syn_val["y13"], dtype=np.int64),
        snr=np.asarray(syn_val["snr"], dtype=np.float32),
        rate=rate, digital_idx=digital_names, out_csv=os.path.join(
            args.out_dir, "syn"), name="multirate_val")
    low = rate <= T.LOWRATE_VAL_RHO_MAX
    y = np.asarray(syn_val["y13"], dtype=np.int64)
    # 复用上面 trace：重新推理一次以取低速率切片预测（5304 可接受）
    trace = entry.predict_detailed(syn_val["frames"].astype(np.float32))
    pred_full = np.asarray(trace["final_pred"], dtype=np.int64)
    low_correct = int(np.sum(pred_full[low] == y[low]))
    result["multirate_lowrate_slice"] = {
        "rho_max": T.LOWRATE_VAL_RHO_MAX,
        "n": int(low.sum()), "correct": low_correct,
        "accuracy": float(low_correct / low.sum()) if low.sum() else None,
        "rates_covered": sorted({float(v) for v in rate[low]}),
    }
    print(f"[multirate_lowrate_slice] {low_correct}/{int(low.sum())} = "
          f"{result['multirate_lowrate_slice']['accuracy']:.4f}",
          flush=True)

    write_json(os.path.join(args.out_dir, "entry_eval_summary.json"),
               result)
    print(f"[done] {os.path.join(args.out_dir, 'entry_eval_summary.json')}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

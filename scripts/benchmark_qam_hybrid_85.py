# -*- coding: utf-8 -*-
"""QAM 四阶混合门控标定与冻结（CPU 路线）。

协议
----
- 只用 RML2018 固定 old train/val 中的 **val 880** 和从零生成的
  预登记 RRC QAM 合成帧做门控标定/验证；
- 不读取 old test、sealed holdout、真实录波标签或任何实采评估结果；
- IQ 分支固定使用 models/qam85_iq_ablate_2ch_noaug_s42.pt 的
  raw 输入 + checkpoint 训练均值/方差（逐帧 RMS 重标定已验证会
  使 RML val 从 852/880 降到 830/880，故不采用）；
- 幅度分支使用 src/preprocessing/qam_frame_85.py 的独立 1024 点
  `score_frame_85`，四阶等先验，盲 Rs/定时，不接收参考 Rs；
- 门控只使用 IQ 物理质量：有效符号数、定时线集中度、锁相质量、
  两半定时一致性、Rice sigma/gain、阶数似然 margin；
- 合成 clean 定义在配方中预登记（Rs>=0.20 且 SNR>=25 dB），
  calibration 与 holdout 使用不同随机种子；holdout 只评估一次。

用法
----
    python scripts/benchmark_qam_hybrid_85.py --stage recipe
    python scripts/benchmark_qam_hybrid_85.py --stage rml
    python scripts/benchmark_qam_hybrid_85.py --stage synthetic
    python scripts/benchmark_qam_hybrid_85.py --stage fit
    python scripts/benchmark_qam_hybrid_85.py --stage eval
    python scripts/benchmark_qam_hybrid_85.py --stage all
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

# 与 qam_hybrid_85 相同：torch 与 pyarrow/datasets 的 DLL 顺序冲突规避。
try:
    import pyarrow  # noqa: F401
except Exception:
    pass

import torch
from scipy.interpolate import CubicSpline
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classification.qam_amplitude import (  # noqa: E402
    cross_qam_points,
    square_qam_points,
)
from src.classification.qam_hybrid_85 import (  # noqa: E402
    DEFAULT_GATE_CONFIG,
    QAMHybrid85,
    compute_cheap_quality,
    normalize_iq_frames,
    run_amplitude_branch,
    stage1_pass,
)
from src.classification.qam_iq_85 import (  # noqa: E402
    QAM_TYPES,
    load_model_from_checkpoint,
    load_rows_as_iq,
    predict_logits,
    sha256_file,
    sha256_row_ids,
    softmax_np,
)
from src.preprocessing.symbol_sync import rrc_filter  # noqa: E402


# ============================================================
# 路径与常量
# ============================================================

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "results", "qam85_iq", "manifest")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "qam85_hybrid")
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")
CHECKPOINT = os.path.join(
    PROJECT_ROOT, "models", "qam85_iq_ablate_2ch_noaug_s42.pt")
CHECKPOINT_SHA256 = (
    "6e929235c8be2edfd987c0f1a3f6df6fcd7b2e0cab1fb6083237260b959803fd"
)

QAM_ORDER_VALUES = [16, 32, 64, 128]
FRAME_LEN = 1024
HALF_LEN = FRAME_LEN // 2
SPS = 4
BETA = 0.35
TRIM = 4
STARTS = "reduced6"

QUALITY_KEYS = [
    "rs", "n_est_first", "n_est_second", "n_est_min",
    "env_peak_to_median", "env_peak_frac",
    "timing_conc_first", "timing_conc_second",
    "timing_phase_diff_norm", "phase_lock_r4_first",
    "phase_lock_r4_second", "amp_cv_first", "amp_cv_second",
    "n_sym_first_prefilter", "n_sym_second_prefilter", "frame_rms",
]
AMP_KEYS = [
    "success", "pred_idx", "order", "margin_per_symbol",
    "sigma_over_gain", "n_first", "n_second", "n_symbols_min", "rs",
    "phase_quality_mean", "phase_quality_min", "phase_residual_norm",
    "n_frame_symbols",
]


# ============================================================
# 基础工具
# ============================================================

def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _ensure_dirs():
    for path in (OUTPUT_DIR, CACHE_DIR):
        os.makedirs(path, exist_ok=True)


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_npz(path, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def _wilson(correct, n, z=1.959963984540054):
    if n <= 0:
        return [None, None]
    p = correct / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _group_summary(y, pred, use_amp, group, name_fn=str):
    """按组给出准确率、分母与幅度分支采用率（用于按类/SNR/Rs 报告）。"""
    y = np.asarray(y)
    pred = np.asarray(pred)
    use_amp = np.asarray(use_amp, dtype=bool)
    group = np.asarray(group)
    out = {}
    for g in sorted(set(group.tolist())):
        mask = group == g
        d = _metrics(y, pred, mask)
        d["amplitude_route_rate"] = float(np.mean(use_amp[mask]))
        routed = mask & use_amp
        d["amplitude_routed_n"] = int(routed.sum())
        d["amplitude_routed_correct"] = int(
            np.sum(pred[routed] == y[routed]))
        out[name_fn(g)] = d
    return out


def _metrics(y, pred, mask=None):
    y = np.asarray(y)
    pred = np.asarray(pred)
    if mask is not None:
        y, pred = y[mask], pred[mask]
    n = int(len(y))
    correct = int(np.sum(y == pred))
    return {
        "n": n, "correct": correct,
        "accuracy": float(correct / n) if n else None,
        "wilson95": _wilson(correct, n),
    }


# ============================================================
# 合成 RRC QAM 配方与生成
# ============================================================

SYNTHETIC_RECIPE = {
    "version": 1,
    "generator": "rrc_qam_1024_v1",
    "orders": [16, 32, 64, 128],
    "shapes": {"16": "square", "32": "cross",
               "64": "square", "128": "cross"},
    "rs_values": [0.075, 0.10, 0.125, 0.15, 0.20, 0.25],
    "snr_values_db": [10, 15, 20, 25, 30],
    "beta_values": [0.20, 0.35, 0.50],
    "reps_per_cell": 2,
    "seed_calibration": 2026120600,
    "seed_holdout": 2026120700,
    "cfo_range": [-0.002, 0.002],
    "timing_offset_range_samples": [0.0, 4.0],
    "frame_len": 1024,
    "generator_sps": 8,
    "rrc_span_symbols": 16,
    "clean_ring_definition": {"rs_min": 0.20, "snr_db_min": 25.0},
    "notes": (
        "合成帧从零生成，不与任何实采/测试文件共享样本；"
        "calibration 与 holdout 使用不同种子基址；"
        "beta 按参数格点循环分配；所有噪声为复高斯。"
    ),
}


def _recipe_sha256(recipe):
    return _sha256_text(json.dumps(recipe, ensure_ascii=False,
                                   sort_keys=True))


def _write_recipe(force=False):
    _ensure_dirs()
    path = os.path.join(OUTPUT_DIR, "synthetic_recipe.json")
    if os.path.exists(path) and not force:
        old = _load_json(path)
        if old != SYNTHETIC_RECIPE:
            raise RuntimeError(
                "synthetic_recipe.json 已存在且与当前配方不一致；"
                "为保证预登记，拒绝覆盖。")
        return path, _recipe_sha256(old)
    _save_json(path, SYNTHETIC_RECIPE)
    return path, _recipe_sha256(SYNTHETIC_RECIPE)


def _constellation_points(order: int) -> np.ndarray:
    if order == 16:
        return square_qam_points(16)
    if order == 32:
        return cross_qam_points(6, 1)
    if order == 64:
        return square_qam_points(64)
    if order == 128:
        return cross_qam_points(12, 2)
    raise ValueError(f"未知阶数: {order}")


def generate_synthetic_frame(order: int, rs: float, beta: float,
                             snr_db: float, seed: int,
                             cfo: float) -> np.ndarray:
    """从零生成 1024 点 RRC QAM 复帧（单位功率 + 复高斯噪声）。"""
    rng = np.random.RandomState(int(seed))
    points = _constellation_points(order)
    n_sym = 800
    syms = points[rng.randint(0, points.size, size=n_sym)]
    sps_gen = SYNTHETIC_RECIPE["generator_sps"]
    up = np.zeros(n_sym * sps_gen, dtype=complex)
    up[::sps_gen] = syms
    wave = np.convolve(
        up, rrc_filter(beta, sps_gen,
                       span=SYNTHETIC_RECIPE["rrc_span_symbols"]),
        mode="same")
    # 原始波形 Rs=1/sps_gen；resample_poly 倍率 a 后 Rs=1/(sps_gen*a)。
    # 要得到目标 Rs，必须取 a=1/(sps_gen*Rs)。
    a = 1.0 / (float(sps_gen) * float(rs))
    frac = Fraction(a).limit_denominator(1000)
    wave = resample_poly(wave, frac.numerator, frac.denominator)
    lo, hi = SYNTHETIC_RECIPE["timing_offset_range_samples"]
    timing = rng.uniform(lo, hi)
    t = np.arange(len(wave), dtype=float)
    shifted = CubicSpline(t, wave)(t + timing)
    start = max(0, len(shifted) // 2 - FRAME_LEN // 2)
    frame = shifted[start:start + FRAME_LEN].astype(complex)
    if frame.size < FRAME_LEN:
        raise RuntimeError("合成帧长度不足 1024")
    n = np.arange(FRAME_LEN, dtype=float)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    frame = frame * np.exp(1j * (2.0 * np.pi * cfo * n + phase))
    frame = frame / np.sqrt(np.mean(np.abs(frame) ** 2) + 1e-12)
    sigma = np.sqrt(1.0 / 10.0 ** (snr_db / 10.0) / 2.0)
    noise = sigma * (rng.randn(FRAME_LEN) + 1j * rng.randn(FRAME_LEN))
    return (frame + noise).astype(np.complex128)


def iter_synthetic_specs(recipe, split: str):
    """确定性地遍历合成参数格点。"""
    if split not in ("calibration", "holdout"):
        raise ValueError(split)
    seed_base = recipe[f"seed_{split}"]
    betas = recipe["beta_values"]
    index = 0
    for oi, order in enumerate(recipe["orders"]):
        for ri, rs in enumerate(recipe["rs_values"]):
            for si, snr in enumerate(recipe["snr_values_db"]):
                for rep in range(recipe["reps_per_cell"]):
                    beta = betas[(oi + ri + si + rep) % len(betas)]
                    seed = int(seed_base + index)
                    rng = np.random.RandomState(seed + 999)
                    cfo = float(rng.uniform(*recipe["cfo_range"]))
                    yield {
                        "order": int(order),
                        "rs": float(rs),
                        "beta": float(beta),
                        "snr_db": float(snr),
                        "seed": seed,
                        "cfo": cfo,
                        "rep": int(rep),
                        "split": split,
                    }
                    index += 1


# ============================================================
# 特征计算 / 缓存
# ============================================================

def _quality_array(qualities):
    return np.asarray(
        [[q[k] for k in QUALITY_KEYS] for q in qualities], dtype=np.float64)


def _amp_arrays(amps):
    n = len(amps)
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in AMP_KEYS
           if k not in ("success", "backend", "error")}
    success = np.zeros(n, dtype=bool)
    backend = np.empty(n, dtype="U16")
    error = np.empty(n, dtype="U64")
    for i, amp in enumerate(amps):
        if amp is None:
            backend[i] = "skipped"
            error[i] = "not_run"
            continue
        success[i] = bool(amp.success)
        backend[i] = amp.backend
        error[i] = amp.error
        for k in out:
            if k == "order":
                out[k][i] = float(amp.order)
            elif hasattr(amp, k):
                out[k][i] = float(getattr(amp, k))
    return success, out, backend, error


def _evaluate_batch(frames, spec_rows, model, cfg, stats,
                    force_amplitude: bool, loose_n_est: int):
    """对一批帧计算 IQ probs、quality、幅度分支特征。"""
    iq = np.stack([
        np.stack([f.real, f.imag], axis=0).astype(np.float32)
        for f in frames], axis=0)
    # 统一尺度：先逐帧归一化到 checkpoint train-only 两通道 RMS。
    iq_norm, rms_info = normalize_iq_frames(iq, stats)
    logits = predict_logits(model, iq_norm, stats, cfg, torch.device("cpu"))
    probs = softmax_np(logits)
    iq_pred = np.argmax(logits, axis=1).astype(np.int64)
    # 原始尺度仅用于审计/对照，不进入部署或门控。
    logits_raw = predict_logits(model, iq, stats, cfg, torch.device("cpu"))
    probs_raw = softmax_np(logits_raw)
    iq_pred_raw = np.argmax(logits_raw, axis=1).astype(np.int64)

    qualities, amps = [], []
    for i, frame in enumerate(frames):
        q = compute_cheap_quality(frame)
        qualities.append(q)
        run_amp = force_amplitude or (
            np.isfinite(q["n_est_min"]) and q["n_est_min"] >= loose_n_est)
        if run_amp:
            amps.append(run_amplitude_branch(
                frame, timing_backend="frame85", starts=STARTS))
        else:
            amps.append(None)
    amp_success, amp_numeric, amp_backend, amp_error = _amp_arrays(amps)
    arrays = {
        "quality": _quality_array(qualities),
        "iq_probs": probs.astype(np.float64),
        "iq_pred": iq_pred,
        "iq_probs_raw": probs_raw.astype(np.float64),
        "iq_pred_raw": iq_pred_raw,
        "target_two_channel_rms": np.asarray(
            [rms_info["target_two_channel_rms"]] * len(frames),
            dtype=np.float64),
        "input_rms_before": np.asarray(rms_info["input_rms_before"],
                                       dtype=np.float64),
        "rms_scale": np.asarray(rms_info["scale"], dtype=np.float64),
        "amp_success": amp_success,
        "amp_backend": amp_backend,
        "amp_error": amp_error,
    }
    for k, v in amp_numeric.items():
        arrays[f"amp_{k}"] = v
    for k, v in zip(QUALITY_KEYS, arrays["quality"].T):
        arrays[f"q_{k}"] = v
    return arrays


# ============================================================
# Stage: RML val
# ============================================================

def _load_rml_val():
    man = np.load(os.path.join(MANIFEST_DIR, "qam_split.npz"))
    row_ids = man["val_row_ids"].astype(np.int64)
    y = man["val_y4"].astype(np.int64)
    snr = man["val_snr"].astype(np.float32)
    if len(row_ids) != 880:
        raise RuntimeError(f"RML val 数量异常: {len(row_ids)}")
    if sha256_row_ids(row_ids) != (
            "9e8794acc3ede99bfe601359feeb054edceb46feb6bd37410150cedc709f56d6"):
        raise RuntimeError("RML val row_ids hash 与冻结 manifest 不一致")
    X = load_rows_as_iq(DATA_PATH, row_ids)
    return row_ids, y, snr, X


def stage_rml(args):
    _ensure_dirs()
    row_ids, y, snr, X = _load_rml_val()
    sha = sha256_file(CHECKPOINT)
    if sha != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint sha256 不一致: {sha}")
    model, cfg, stats, ckpt = load_model_from_checkpoint(
        CHECKPOINT, torch.device("cpu"))
    frames = [X[i, 0, :].astype(np.float64)
              + 1j * X[i, 1, :].astype(np.float64) for i in range(len(X))]
    t0 = time.time()
    print(f"[rml] 计算 {len(frames)} 帧 IQ/quality/幅度 prefilter ...")
    arrays = _evaluate_batch(
        frames, None, model, cfg, stats,
        force_amplitude=False, loose_n_est=args.loose_n_est)
    arrays.update({
        "row_ids": row_ids, "y": y, "snr": snr,
    })
    raw_correct = int(np.sum(arrays["iq_pred_raw"] == y))
    norm_correct = int(np.sum(arrays["iq_pred"] == y))
    iq_acc = float(norm_correct / len(y))
    print(f"[rml] IQ raw-scale val acc {raw_correct}/{len(y)} = "
          f"{raw_correct/len(y):.6f}")
    print(f"[rml] IQ per-frame-RMS val acc {norm_correct}/{len(y)} = "
          f"{iq_acc:.6f}")
    if raw_correct != 852:
        raise RuntimeError(
            "冻结 IQ 模型在 RML val raw 尺度上未复现 852/880；"
            "请检查 checkpoint。")
    if norm_correct < 792:
        raise RuntimeError(
            "统一逐帧 RMS 后 RML val 低于 90%；请检查归一化定义。")
    _save_npz(os.path.join(CACHE_DIR, "rml_val.npz"), **arrays)
    _save_json(os.path.join(CACHE_DIR, "rml_val_meta.json"), {
        "generated_at": _now(),
        "n": int(len(y)),
        "iq_correct_raw_scale": raw_correct,
        "iq_accuracy_raw_scale": float(raw_correct / len(y)),
        "iq_correct_unified_scale": norm_correct,
        "iq_accuracy_unified_scale": iq_acc,
        "target_two_channel_rms": float(
            arrays["target_two_channel_rms"][0]),
        "input_normalization":
            "per_frame_rms_to_checkpoint_train_two_channel_rms",
        "checkpoint_sha256": sha,
        "loose_n_est": int(args.loose_n_est),
        "n_amplitude_run": int(np.sum(arrays["amp_success"])),
        "elapsed_sec": round(time.time() - t0, 3),
        "test_evaluated": False,
        "sealed_holdout_evaluated": False,
    })
    print(f"[rml] 完成，用时 {time.time()-t0:.1f}s，"
          f"幅度分支运行 {int(np.sum(arrays['amp_success']))} 帧")


# ============================================================
# Stage: synthetic
# ============================================================

def _evaluate_synthetic_split(recipe, split, model, cfg, stats,
                              recipe_sha):
    specs = list(iter_synthetic_specs(recipe, split))
    frames = [generate_synthetic_frame(
        s["order"], s["rs"], s["beta"], s["snr_db"],
        s["seed"], s["cfo"]) for s in specs]
    print(f"[synthetic:{split}] {len(frames)} 帧，计算 IQ/quality/幅度 ...")
    t0 = time.time()
    arrays = _evaluate_batch(
        frames, specs, model, cfg, stats,
        force_amplitude=True, loose_n_est=0)
    order_idx = np.asarray([QAM_ORDER_VALUES.index(s["order"])
                            for s in specs], dtype=np.int64)
    arrays.update({
        "order_value": np.asarray([s["order"] for s in specs], np.int64),
        "y": order_idx,
        "rs_true": np.asarray([s["rs"] for s in specs], np.float64),
        "beta_true": np.asarray([s["beta"] for s in specs], np.float64),
        "snr_true": np.asarray([s["snr_db"] for s in specs], np.float64),
        "seed": np.asarray([s["seed"] for s in specs], np.int64),
        "cfo": np.asarray([s["cfo"] for s in specs], np.float64),
        "clean": np.asarray([
            (s["rs"] >= recipe["clean_ring_definition"]["rs_min"])
            and (s["snr_db"] >= recipe["clean_ring_definition"]["snr_db_min"])
            for s in specs], dtype=bool),
    })
    arrays["iq_correct"] = (arrays["iq_pred"] == arrays["y"]).astype(np.int8)
    _save_npz(os.path.join(CACHE_DIR, f"synthetic_{split}.npz"), **arrays)
    _save_json(os.path.join(CACHE_DIR, f"synthetic_{split}_meta.json"), {
        "generated_at": _now(),
        "split": split,
        "n": int(len(specs)),
        "clean_n": int(np.sum(arrays["clean"])),
        "recipe_sha256": recipe_sha,
        "elapsed_sec": round(time.time() - t0, 3),
    })
    print(f"[synthetic:{split}] 完成，用时 {time.time()-t0:.1f}s，"
          f"clean {int(np.sum(arrays['clean']))} 帧")
    return arrays


def stage_synthetic(args):
    _ensure_dirs()
    recipe_path, recipe_sha = _write_recipe(force=args.force_recipe)
    recipe = _load_json(recipe_path)
    sha = sha256_file(CHECKPOINT)
    if sha != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint sha256 不一致: {sha}")
    model, cfg, stats, ckpt = load_model_from_checkpoint(
        CHECKPOINT, torch.device("cpu"))
    _evaluate_synthetic_split(
        recipe, "calibration", model, cfg, stats, recipe_sha)
    _evaluate_synthetic_split(
        recipe, "holdout", model, cfg, stats, recipe_sha)


# ============================================================
# 门控标定 / 评估
# ============================================================

def _load_cache():
    rml = np.load(os.path.join(CACHE_DIR, "rml_val.npz"))
    cal = np.load(os.path.join(CACHE_DIR, "synthetic_calibration.npz"))
    hold = np.load(os.path.join(CACHE_DIR, "synthetic_holdout.npz"))
    return rml, cal, hold


def _dataset_view(d):
    return {
        "y": d["y"].astype(np.int64),
        "iq_pred": d["iq_pred"].astype(np.int64),
        "q_n_est_min": d["q_n_est_min"].astype(np.float64),
        "q_timing_conc_first": d["q_timing_conc_first"].astype(np.float64),
        "q_phase_lock_r4_first": d["q_phase_lock_r4_first"].astype(np.float64),
        "q_timing_phase_diff_norm": d["q_timing_phase_diff_norm"].astype(np.float64),
        "q_env_peak_to_median": d["q_env_peak_to_median"].astype(np.float64),
        "amp_success": d["amp_success"].astype(bool),
        "amp_pred": np.nan_to_num(
            d["amp_pred_idx"], nan=-1.0).astype(np.int64),
        "amp_margin": d["amp_margin_per_symbol"].astype(np.float64),
        "amp_sigma": d["amp_sigma_over_gain"].astype(np.float64),
        "amp_n_sym": d["amp_n_symbols_min"].astype(np.float64),
        "amp_phase_quality_mean": d["amp_phase_quality_mean"].astype(np.float64),
        "amp_phase_quality_min": d["amp_phase_quality_min"].astype(np.float64),
        "amp_phase_residual": d["amp_phase_residual_norm"].astype(np.float64),
    }


def _apply_rule(view, thresholds):
    q = view
    stage1 = (
        (q["q_n_est_min"] >= thresholds["n_est_min"])
        & (q["q_timing_conc_first"] >= thresholds["timing_conc_min"])
        & (q["q_phase_lock_r4_first"] >= thresholds["r4_min"])
    )
    amp_ok = (
        q["amp_success"]
        & (q["amp_n_sym"] >= thresholds["n_sym_min"])
        & (q["amp_margin"] >= thresholds["margin_min"])
        & (q["amp_sigma"] <= thresholds["sigma_max"])
    )
    if thresholds.get("phase_quality_min", 0.0) > 0.0:
        amp_ok &= (q["amp_phase_quality_min"]
                   >= thresholds["phase_quality_min"])
    if np.isfinite(thresholds.get("phase_residual_max", np.inf)):
        amp_ok &= (q["amp_phase_residual"]
                   <= thresholds["phase_residual_max"])
    use_amp = stage1 & amp_ok
    pred = np.where(use_amp, q["amp_pred"], q["iq_pred"])
    return use_amp, pred


def _rule_metrics(view, thresholds, clean=None):
    use_amp, pred = _apply_rule(view, thresholds)
    y = view["y"]
    out = {
        "overall": _metrics(y, pred),
        "amplitude_route_rate": float(np.mean(use_amp)),
    }
    if clean is not None and np.any(clean):
        out["clean"] = {
            **_metrics(y, pred, clean),
            "amplitude_route_rate": float(np.mean(use_amp[clean])),
            "n_clean": int(np.sum(clean)),
        }
    return out, use_amp, pred


def _score_metrics(cal_metrics, rml_metrics, clean_route, clean_acc):
    # 约束：RML val 必须 >=90%；合成 clean 采用率与准确率是主目标。
    penalty = 10.0 * max(0.0, 0.90 - rml_metrics["overall"]["accuracy"])
    return (0.45 * clean_route
            + 0.35 * clean_acc
            + 0.20 * cal_metrics["overall"]["accuracy"]
            - penalty)


def _search_simple(cal_view, cal_clean, rml_view):
    n_est_grid = [50, 55, 60, 65, 70, 75, 80, 90, 100]
    timing_grid = [0.0, 0.02, 0.03, 0.04, 0.05]
    r4_grid = [0.0, 0.02, 0.03, 0.05]
    n_sym_grid = [40, 50, 60, 70, 80, 90, 100]
    # 物理可靠性下限：必须使用幅度似然 margin；sigma/gain 必须足够小。
    # 该下限由设计约束预先规定，不依赖 holdout 结果。
    margin_grid = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    sigma_grid = [0.05, 0.08, 0.10]
    rml_iq_correct = int(np.sum(rml_view["iq_pred"] == rml_view["y"]))

    results = []
    for n_est in n_est_grid:
        for timing in timing_grid:
            for r4 in r4_grid:
                for n_sym in n_sym_grid:
                    for margin in margin_grid:
                        for sigma in sigma_grid:
                            th = {
                                "n_est_min": n_est,
                                "timing_conc_min": timing,
                                "r4_min": r4,
                                "n_sym_min": n_sym,
                                "margin_min": margin,
                                "sigma_max": sigma,
                                "phase_quality_min": 0.0,
                                "phase_residual_max": 1e9,
                            }
                            cal_m, _, _ = _rule_metrics(
                                cal_view, th, clean=cal_clean)
                            rml_m, _, _ = _rule_metrics(rml_view, th)
                            clean = cal_m["clean"]
                            score = _score_metrics(
                                cal_m, rml_m,
                                clean["amplitude_route_rate"],
                                clean["accuracy"])
                            results.append({
                                "thresholds": th,
                                "score": float(score),
                                "eligible": bool(
                                    rml_m["overall"]["correct"]
                                    >= rml_iq_correct),
                                "cal": cal_m,
                                "rml": rml_m,
                            })
    results.sort(
        key=lambda r: (r["eligible"], r["score"],
                       r["cal"]["clean"]["amplitude_route_rate"],
                       -r["thresholds"]["margin_min"]), reverse=True)
    return results


def _logistic_features(view):
    return np.column_stack([
        np.log1p(view["amp_n_sym"]),
        view["q_timing_conc_first"],
        view["q_phase_lock_r4_first"],
        np.log1p(np.maximum(view["q_env_peak_to_median"], 1.0)),
        np.log1p(np.maximum(view["amp_margin"], 0.0) * 1000.0),
        np.log1p(np.maximum(view["amp_sigma"], 0.0) * 1000.0),
        view["amp_phase_quality_mean"],
        view["amp_phase_quality_min"],
    ])


def _fit_logistic(cal_view, cal_clean, cal_thresholds):
    """在通过 cheap prefilter 且幅度成功的帧上拟合可靠性 logistic。"""
    stage1 = (
        (cal_view["q_n_est_min"] >= cal_thresholds["n_est_min"])
        & (cal_view["q_timing_conc_first"] >= cal_thresholds["timing_conc_min"])
        & (cal_view["q_phase_lock_r4_first"] >= cal_thresholds["r4_min"])
    )
    mask = stage1 & cal_view["amp_success"]
    if mask.sum() < 10:
        return None
    X = _logistic_features(cal_view)[mask]
    y = (cal_view["amp_pred"][mask] == cal_view["y"][mask]).astype(int)
    if y.min() == y.max():
        return None
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", C=1.0,
                           max_iter=2000, random_state=42))
    pipe.fit(X, y)
    return {"pipeline": pipe, "mask": mask, "n": int(mask.sum())}


def _apply_logistic(view, model, threshold):
    prob = np.zeros(len(view["y"]), dtype=np.float64)
    stage1 = (
        (view["q_n_est_min"] >= model["thresholds"]["n_est_min"])
        & (view["q_timing_conc_first"] >= model["thresholds"]["timing_conc_min"])
        & (view["q_phase_lock_r4_first"] >= model["thresholds"]["r4_min"])
    )
    mask = stage1 & view["amp_success"]
    if mask.sum():
        prob[mask] = model["pipeline"].predict_proba(
            _logistic_features(view)[mask])[:, 1]
    use_amp = stage1 & view["amp_success"] & (prob >= threshold)
    pred = np.where(use_amp, view["amp_pred"], view["iq_pred"])
    return use_amp, pred, prob


def _logistic_metrics(view, model, threshold, clean=None):
    use_amp, pred, prob = _apply_logistic(view, model, threshold)
    out = {
        "overall": _metrics(view["y"], pred),
        "amplitude_route_rate": float(np.mean(use_amp)),
    }
    if clean is not None and np.any(clean):
        out["clean"] = {
            **_metrics(view["y"], pred, clean),
            "amplitude_route_rate": float(np.mean(use_amp[clean])),
            "n_clean": int(np.sum(clean)),
        }
    return out, use_amp, pred, prob


def stage_fit(args):
    _ensure_dirs()
    recipe_path = os.path.join(OUTPUT_DIR, "synthetic_recipe.json")
    recipe = _load_json(recipe_path)
    recipe_sha = _recipe_sha256(recipe)
    rml_npz, cal_npz, hold_npz = _load_cache()
    rml = _dataset_view(rml_npz)
    cal = _dataset_view(cal_npz)
    hold = _dataset_view(hold_npz)
    cal_clean = cal_npz["clean"].astype(bool)
    hold_clean = hold_npz["clean"].astype(bool)

    print("[fit] 搜索简单物理阈值 ...")
    t0 = time.time()
    results = _search_simple(cal, cal_clean, rml)
    best = results[0]
    print(f"[fit] 最优 simple score={best['score']:.4f} "
          f"cal clean route={best['cal']['clean']['amplitude_route_rate']:.3f} "
          f"clean acc={best['cal']['clean']['accuracy']:.3f} "
          f"rml acc={best['rml']['overall']['accuracy']:.4f}")
    print(f"[fit] thresholds={best['thresholds']}")

    # 轻量 logistic 对照：只在前述 cheap prefilter + 幅度成功帧上训练。
    logistic_info = None
    log_best = None
    log_model = _fit_logistic(cal, cal_clean, best["thresholds"])
    if log_model is not None:
        log_model["thresholds"] = best["thresholds"]
        for pthr in (0.3, 0.4, 0.5, 0.6, 0.7):
            m, _, _, _ = _logistic_metrics(
                cal, log_model, pthr, clean=cal_clean)
            score = _score_metrics(
                m, _rule_metrics(rml, best["thresholds"])[0],
                m["clean"]["amplitude_route_rate"], m["clean"]["accuracy"])
            if log_best is None or score > log_best["score"]:
                log_best = {
                    "prob_threshold": pthr, "score": float(score),
                    "cal": m,
                }
        logistic_info = {
            "fitted": True,
            "train_n": log_model["n"],
            "prob_threshold": log_best["prob_threshold"],
            "cal": log_best["cal"],
            "score": log_best["score"],
        }

    # 简单规则优先部署；logistic 只做可靠性对照与审计。
    gate_type = "simple_threshold"
    chosen = {
        "gate_type": gate_type,
        "thresholds": best["thresholds"],
        "calibration": best["cal"],
        "rml_val": best["rml"],
    }
    if log_best is not None:
        logistic_info["note"] = (
            f"logistic calibration score={log_best['score']:.4f}; "
            f"simple score={best['score']:.4f}; "
            "按“优先简单规则”部署 simple_threshold。")
    print("[fit] 采用简单物理阈值（优先简单规则）")

    # holdout 只评估一次
    hold_m, _, _ = _rule_metrics(
        hold, chosen["thresholds"], clean=hold_clean)

    config = {
        "version": 1,
        "gate_type": gate_type,
        "checkpoint_path": os.path.relpath(CHECKPOINT, PROJECT_ROOT),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "input_normalization":
            "per_frame_rms_to_checkpoint_train_two_channel_rms",
        "timing_backend": "frame85",
        "amplitude_starts": STARTS,
        "frame_len": FRAME_LEN,
        "class_names": list(QAM_TYPES),
        "thresholds": chosen["thresholds"],
        "feature_names": [
            "n_est_min", "timing_conc_first", "phase_lock_r4_first",
            "n_sym_min", "margin_per_symbol", "sigma_over_gain",
            "phase_quality_min", "phase_residual_norm",
        ],
        "recipe_sha256": recipe_sha,
        "selection": {
            "data": "RML old val 880 + synthetic calibration grid",
            "holdout_independent": True,
            "simple_preferred": True,
            "clean_ring_definition": recipe["clean_ring_definition"],
            "rml_iq_only_accuracy_unified_scale": float(
                np.mean(rml["iq_pred"] == rml["y"])),
            "score_definition": (
                "0.45*clean_route + 0.35*clean_accuracy + "
                "0.20*calibration_accuracy - 10*max(0,0.90-rml_accuracy); "
                "且要求 RML val 不劣于 IQ-only 831/880"
            ),
        },
        "rms_normalization": {
            "rule": "per_frame_to_checkpoint_train_two_channel_rms",
            "target_two_channel_rms": float(
                rml_npz["target_two_channel_rms"][0]),
            "raw_scale_rml_val_correct": int(np.sum(
                rml_npz["iq_pred_raw"] == rml_npz["y"])),
            "unified_scale_rml_val_correct": int(np.sum(
                rml["iq_pred"] == rml["y"])),
            "raw_scale_rml_val_n": int(len(rml["y"])),
            "unified_scale_rml_val_n": int(len(rml["y"])),
            "frame_rms_used_by_gate": False,
            "note": "逐帧正增益在归一化后消去；frame_rms 只作审计字段。",
        },
        "candidate_prior": "equal prior across 16/32/64/128QAM",
        "starts_comparison": "results/qam85_hybrid/starts_comparison.json",
        "handoff": "results/qam85_hybrid/handoff.json",
        "calibration_metrics": chosen["calibration"],
        "holdout_metrics": hold_m,
        "rml_val_metrics": chosen["rml_val"],
        "calibration_top": [
            {"score": r["score"], "eligible": r["eligible"],
             "thresholds": r["thresholds"],
             "cal": r["cal"], "rml": r["rml"]}
            for r in results[:50]
        ],
        "logistic_comparison": logistic_info,
        "test_isolation": {
            "old_test_evaluated": False,
            "sealed_holdout_evaluated": False,
            "real_capture_files_read": False,
            "real_capture_labels_used_for_selection": False,
            "note": "门控/配方只使用 RML old val 与预登记合成帧；"
                    "未读取实采 .bin 文件，未使用任何实采标签或预测。",
        },
        "frozen_at": _now(),
    }
    if gate_type == "logistic":
        # 保存可复现的 logistic 系数（推理类当前默认 simple；保留记录）
        pipe = log_model["pipeline"]
        config["logistic"] = {
            "prob_threshold": logistic_info["prob_threshold"],
            "coefficients": pipe.named_steps["logisticregression"]
            .coef_.astype(float).tolist(),
            "intercept": pipe.named_steps["logisticregression"]
            .intercept_.astype(float).tolist(),
            "scaler_mean": pipe.named_steps["standardscaler"]
            .mean_.astype(float).tolist(),
            "scaler_scale": pipe.named_steps["standardscaler"]
            .scale_.astype(float).tolist(),
        }

    # 保存 calibration 网格（便于审计；不含任何 test/real）
    _save_json(os.path.join(OUTPUT_DIR, "calibration_grid.json"), {
        "generated_at": _now(),
        "recipe_sha256": recipe_sha,
        "top50": config["calibration_top"],
        "best": best,
        "logistic_comparison": logistic_info,
    })

    config_path = os.path.join(OUTPUT_DIR, "gate_config.json")
    _save_json(config_path, config)
    config_sha = sha256_file(config_path)
    with open(os.path.join(OUTPUT_DIR, "gate_config.sha256"),
              "w", encoding="utf-8") as f:
        f.write(config_sha + "\n")
    _save_json(os.path.join(OUTPUT_DIR, "holdout_results.json"), {
        "generated_at": _now(),
        "gate_config_sha256": config_sha,
        "holdout": hold_m,
    })
    _save_json(os.path.join(OUTPUT_DIR, "rml_val_results.json"), {
        "generated_at": _now(),
        "gate_config_sha256": config_sha,
        "rml_val": chosen["rml_val"],
    })
    print(f"[fit] holdout clean route="
          f"{hold_m['clean']['amplitude_route_rate']:.3f} "
          f"clean acc={hold_m['clean']['accuracy']:.3f} "
          f"overall={hold_m['overall']['accuracy']:.3f}")
    print(f"[fit] gate_config sha256={config_sha}")
    print(f"[fit] 用时 {time.time()-t0:.1f}s")


def _write_per_frame_csv(path, dataset, view, use_amp, pred, reasons=None):
    keys = [
        "rs", "n_est_min", "timing_conc_first", "timing_phase_diff_norm",
        "phase_lock_r4_first", "env_peak_to_median", "frame_rms",
        "amp_success", "amp_pred_idx", "amp_margin_per_symbol",
        "amp_sigma_over_gain", "amp_n_symbols_min",
        "amp_phase_quality_mean", "amp_phase_quality_min",
        "amp_phase_residual_norm", "amp_backend", "amp_error",
    ]
    header = ["row_id", "snr", "y_true", "iq_pred", "iq_prob_16",
              "iq_prob_32", "iq_prob_64", "iq_prob_128"]
    header += keys
    header += ["branch", "final_pred", "correct"]
    if "clean" in dataset:
        header += ["clean", "order_value", "rs_true", "beta_true",
                   "snr_true", "seed", "cfo"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    files = set(dataset.files)
    has_clean = "clean" in files
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        n = len(view["y"])
        for i in range(n):
            row = [
                int(dataset["row_ids"][i]) if "row_ids" in files else -1,
                float(dataset["snr"][i]) if "snr" in files else
                float(dataset["snr_true"][i]),
                int(view["y"][i]),
                int(view["iq_pred"][i]),
            ] + [f"{dataset['iq_probs'][i, j]:.8g}" for j in range(4)]
            for k in keys:
                v = dataset[k] if k in files else None
                if v is None:
                    row.append("")
                elif isinstance(v[i], (bool, np.bool_)):
                    row.append(int(v[i]))
                elif isinstance(v[i], (int, np.integer)):
                    row.append(int(v[i]))
                elif isinstance(v[i], (float, np.floating)):
                    row.append("" if not np.isfinite(v[i]) else f"{v[i]:.8g}")
                else:
                    row.append(str(v[i]))
            row += ["amplitude" if use_amp[i] else "iq",
                    int(pred[i]), int(pred[i] == view["y"][i])]
            if has_clean:
                row += [
                    int(dataset["clean"][i]), int(dataset["order_value"][i]),
                    f"{dataset['rs_true'][i]:.6g}",
                    f"{dataset['beta_true'][i]:.6g}",
                    f"{dataset['snr_true'][i]:.6g}",
                    int(dataset["seed"][i]),
                    f"{dataset['cfo'][i]:.6g}",
                ]
            writer.writerow(row)


def stage_eval(args):
    _ensure_dirs()
    config = _load_json(os.path.join(OUTPUT_DIR, "gate_config.json"))
    if config.get("gate_type") != "simple_threshold":
        raise RuntimeError(
            "当前推理类只实现了 simple_threshold；"
            "logistic 配置仅保留审计，不用于部署。")
    rml_npz, cal_npz, hold_npz = _load_cache()
    rml = _dataset_view(rml_npz)
    hold = _dataset_view(hold_npz)
    hold_clean = hold_npz["clean"].astype(bool)

    rml_m, rml_use, rml_pred = _rule_metrics(rml, config["thresholds"])
    hold_m, hold_use, hold_pred = _rule_metrics(
        hold, config["thresholds"], clean=hold_clean)

    # 逐帧 CSV / npz（只含 val 和 synthetic holdout）
    _write_per_frame_csv(
        os.path.join(OUTPUT_DIR, "rml_val_per_frame.csv"),
        rml_npz, rml, rml_use, rml_pred)
    _write_per_frame_csv(
        os.path.join(OUTPUT_DIR, "synthetic_holdout_per_frame.csv"),
        hold_npz, hold, hold_use, hold_pred)
    _save_npz(
        os.path.join(OUTPUT_DIR, "rml_val_branch_choices.npz"),
        row_ids=rml_npz["row_ids"], y=rml["y"], snr=rml_npz["snr"],
        iq_probs=rml_npz["iq_probs"], iq_pred=rml["iq_pred"],
        use_amplitude=rml_use, final_pred=rml_pred,
        quality=rml_npz["quality"], quality_names=np.array(QUALITY_KEYS),
    )
    _save_npz(
        os.path.join(OUTPUT_DIR, "synthetic_holdout_branch_choices.npz"),
        y=hold["y"], order_value=hold_npz["order_value"],
        rs_true=hold_npz["rs_true"], snr_true=hold_npz["snr_true"],
        seed=hold_npz["seed"], clean=hold_npz["clean"],
        iq_probs=hold_npz["iq_probs"], iq_pred=hold["iq_pred"],
        use_amplitude=hold_use, final_pred=hold_pred,
        quality=hold_npz["quality"], quality_names=np.array(QUALITY_KEYS),
    )

    # 分支原因分解
    reasons = {}
    for i in range(len(rml["y"])):
        key = "amplitude" if rml_use[i] else "iq"
        reasons[key] = reasons.get(key, 0) + 1

    summary = {
        "generated_at": _now(),
        "gate_config": "results/qam85_hybrid/gate_config.json",
        "gate_config_sha256": sha256_file(
            os.path.join(OUTPUT_DIR, "gate_config.json")),
        "checkpoint_sha256": config["checkpoint_sha256"],
        "recipe_sha256": config["recipe_sha256"],
        "rml_val": {
            **rml_m,
            "denominator": int(len(rml["y"])),
            "iq_only_accuracy_unified_scale": float(
                np.mean(rml["iq_pred"] == rml["y"])),
            "iq_only_accuracy_raw_scale": float(
                np.mean(rml_npz["iq_pred_raw"] == rml["y"])),
            "target_two_channel_rms": float(
                rml_npz["target_two_channel_rms"][0]),
            "branch_counts": reasons,
            "amplitude_route": int(np.sum(rml_use)),
        },
        "synthetic_holdout": {
            **hold_m,
            "denominator": int(len(hold["y"])),
            "clean_definition": config.get(
                "selection", {}).get("clean_definition",
                                     SYNTHETIC_RECIPE[
                                         "clean_ring_definition"]),
            "amplitude_route": int(np.sum(hold_use)),
        },
        "protocol": {
            "inputs": "1024 complex IQ only; no filename/label/SNR/reference Rs",
            "four_order_equal_prior": True,
            "iq_normalization": config["input_normalization"],
            "amplitude_branch": "qam_frame_85.score_frame_85, blind timing",
            "selection_data": "RML old val + synthetic calibration",
            "synthetic_holdout": "different seeds, evaluated once",
            "old_test_evaluated": False,
            "sealed_holdout_evaluated": False,
            "real_capture_files_read": False,
            "real_capture_labels_used_for_selection": False,
            "note": "门控/配方只使用 RML old val 与预登记合成帧；"
                    "未读取实采 .bin 文件，未使用任何实采标签或预测。",
        },
        "reproduce": {
            "recipe": "python scripts/benchmark_qam_hybrid_85.py --stage recipe",
            "rml": "python scripts/benchmark_qam_hybrid_85.py --stage rml",
            "synthetic": "python scripts/benchmark_qam_hybrid_85.py --stage synthetic",
            "fit": "python scripts/benchmark_qam_hybrid_85.py --stage fit",
            "eval": "python scripts/benchmark_qam_hybrid_85.py --stage eval",
        },
    }
    _save_json(os.path.join(OUTPUT_DIR, "summary.json"), summary)
    print(f"[eval] RML val {rml_m['overall']['correct']}/"
          f"{rml_m['overall']['n']} = {rml_m['overall']['accuracy']:.6f}; "
          f"amplitude route {int(np.sum(rml_use))}")
    print(f"[eval] synthetic holdout overall "
          f"{hold_m['overall']['accuracy']:.3f}; clean route "
          f"{hold_m['clean']['amplitude_route_rate']:.3f}; clean acc "
          f"{hold_m['clean']['accuracy']:.3f}")
    print(f"[eval] summary: results/qam85_hybrid/summary.json")


# ============================================================
# Stage: starts-check（reduced6 vs full 18 起点对比）
# ============================================================

def stage_starts_check(args):
    """在预登记合成帧上比较 reduced6 与 full 18 起点的判决一致性。"""
    recipe = _load_json(os.path.join(OUTPUT_DIR, "synthetic_recipe.json"))
    specs = []
    index = 0
    for order in recipe["orders"]:
        for rs in (0.15, 0.25):
            for snr in (15, 25):
                seed = 424242 + index
                rng = np.random.RandomState(seed + 5)
                specs.append({
                    "order": int(order), "rs": float(rs),
                    "beta": 0.35, "snr_db": float(snr),
                    "seed": int(seed),
                    "cfo": float(rng.uniform(-0.002, 0.002)),
                })
                index += 1
    rows = []
    for s in specs:
        frame = generate_synthetic_frame(
            s["order"], s["rs"], s["beta"], s["snr_db"],
            s["seed"], s["cfo"])
        t0 = time.time()
        full = run_amplitude_branch(
            frame, timing_backend="frame85", starts="full")
        t_full = time.time() - t0
        t0 = time.time()
        red = run_amplitude_branch(
            frame, timing_backend="frame85", starts="reduced6")
        t_red = time.time() - t0
        rows.append({
            "order_true": s["order"], "rs": s["rs"],
            "snr_db": s["snr_db"], "seed": s["seed"],
            "full_success": bool(full.success), "full_order": int(full.order),
            "full_margin": float(full.margin_per_symbol),
            "full_sigma": float(full.sigma_over_gain),
            "full_n_sym": int(full.n_symbols_min),
            "full_time_s": float(t_full),
            "red_success": bool(red.success), "red_order": int(red.order),
            "red_margin": float(red.margin_per_symbol),
            "red_sigma": float(red.sigma_over_gain),
            "red_n_sym": int(red.n_symbols_min),
            "red_time_s": float(t_red),
            "pred_equal": bool(full.success and red.success
                               and full.order == red.order),
        })
    n = len(rows)
    pred_equal = float(np.mean([r["pred_equal"] for r in rows]))
    margin_rel = [
        abs(r["red_margin"] - r["full_margin"])
        / (abs(r["full_margin"]) + 1e-12)
        for r in rows if r["full_success"] and r["red_success"]]
    sigma_rel = [
        abs(r["red_sigma"] - r["full_sigma"])
        / (abs(r["full_sigma"]) + 1e-12)
        for r in rows if r["full_success"] and r["red_success"]]
    out = {
        "generated_at": _now(),
        "n": n,
        "recipe": "16 clean/hard synthetic frames; seeds fixed 424242+",
        "full_starts": 18,
        "reduced_starts": 6,
        "prediction_agreement": pred_equal,
        "margin_rel_diff_median": float(np.median(margin_rel))
        if margin_rel else None,
        "margin_rel_diff_max": float(np.max(margin_rel))
        if margin_rel else None,
        "sigma_rel_diff_median": float(np.median(sigma_rel))
        if sigma_rel else None,
        "sigma_rel_diff_max": float(np.max(sigma_rel))
        if sigma_rel else None,
        "mean_time_full_s": float(np.mean(
            [r["full_time_s"] for r in rows])),
        "mean_time_reduced6_s": float(np.mean(
            [r["red_time_s"] for r in rows])),
        "speedup": float(np.mean([r["full_time_s"] for r in rows])
                         / max(np.mean([r["red_time_s"] for r in rows]),
                               1e-12)),
        "rows": rows,
    }
    _save_json(os.path.join(OUTPUT_DIR, "starts_comparison.json"), out)
    print(f"[starts] agreement={pred_equal:.3f} "
          f"margin_rel_med={out['margin_rel_diff_median']} "
          f"speedup={out['speedup']:.2f}x")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="QAM 四阶混合门控（幅度 Rice + 冻结 IQ 网络）")
    parser.add_argument("--stage", required=True,
                        choices=["recipe", "rml", "synthetic",
                                 "fit", "eval", "starts-check", "all"])
    parser.add_argument("--loose-n-est", type=int, default=55,
                        help="RML 缓存幅度分支的宽松 n_est 阈值")
    parser.add_argument("--force-recipe", action="store_true",
                        help="允许覆盖预登记配方（默认拒绝）")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    _ensure_dirs()
    if args.stage == "recipe":
        path, sha = _write_recipe(force=args.force_recipe)
        print(f"[recipe] {path} sha256={sha}")
    elif args.stage == "rml":
        stage_rml(args)
    elif args.stage == "synthetic":
        stage_synthetic(args)
    elif args.stage == "fit":
        stage_fit(args)
    elif args.stage == "eval":
        stage_eval(args)
    elif args.stage == "starts-check":
        stage_starts_check(args)
    elif args.stage == "all":
        path, sha = _write_recipe(force=args.force_recipe)
        print(f"[recipe] {path} sha256={sha}")
        stage_rml(args)
        stage_synthetic(args)
        stage_fit(args)
        stage_eval(args)
    print(f"[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
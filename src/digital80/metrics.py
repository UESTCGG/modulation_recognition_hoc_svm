# -*- coding: utf-8 -*-
"""digital80 逐窗计分、分层归因与汇总。

所有函数只消费已经生成的逐窗记录（dict），不重新读 IQ，也不修改
任何阈值/模型。主指标口径见 ``config.SCORING``。
"""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import config as C


# ============================================================
# 统计工具
# ============================================================

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _acc_block(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    lo, hi = wilson_ci(correct, n)
    return {
        "n": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else 0.0,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi),
    }


# ============================================================
# 逐窗归因
# ============================================================

def _child_pred(trace: Dict, node: str, idx: int) -> int:
    arr = trace.get("node_child_pred", {}).get(node)
    if arr is None:
        return -1
    val = int(arr[idx])
    return val


def _visited(trace: Dict, node: str, idx: int) -> bool:
    arr = trace.get("node_visited", {}).get(node)
    return bool(arr[idx]) if arr is not None else False


def _leaf_name(family: str, child_idx: int) -> str:
    names = C.FAMILY_LEAF_CHILDREN.get(family, [])
    if 0 <= child_idx < len(names):
        return names[child_idx]
    return f"child_{child_idx}"


def attribute_digital_window(
    trace: Dict,
    idx: int,
    class_name: str,
    class_index: int,
    pred_index: int,
) -> Dict:
    """从 predict_detailed 的 trace 中提取 root/digital/leaf 归因。"""
    pred_name = (C.MODEL_CLASSES[pred_index]
                 if 0 <= pred_index < len(C.MODEL_CLASSES) else "REJECT")
    correct = bool(pred_index == class_index)

    root_child = _child_pred(trace, "root", idx)
    root_is_digital = bool(root_child == 1)
    digital_child = (_child_pred(trace, "digital", idx)
                     if root_is_digital else -1)
    family_expected = C.FAMILY_CHILD_INDEX[
        C.FAMILY_OF_CLASS[class_name]]
    family_pred = digital_child

    leaf_expected = C.LEAF_CHILD_INDEX[class_name]
    leaf_pred = -1
    leaf_pred_name = ""
    if root_is_digital and family_pred == family_expected:
        family_name = C.FAMILY_OF_CLASS[class_name]
        leaf_pred = _child_pred(trace, family_name, idx)
        leaf_pred_name = _leaf_name(family_name, leaf_pred)
    leaf_correct = bool(leaf_pred == leaf_expected)

    hybrid = trace.get("hybrid", {}).get("digital_qam")
    hy_branch = ""
    hy_reason = ""
    hy_final = ""
    hy_iq = ""
    hy_amp = -1
    if hybrid is not None:
        hy_branch = str(hybrid["branch"][idx])
        hy_reason = str(hybrid["reasons"][idx])
        hy_final = str(hybrid["final_names"][idx])
        hy_iq = str(hybrid["iq_names"][idx])
        hy_amp = int(hybrid["amplitude_pred"][idx])

    if correct:
        first_error = "none"
    elif not root_is_digital:
        first_error = "root"
    elif digital_child != family_expected:
        first_error = "digital"
    elif not leaf_correct:
        first_error = "leaf"
    elif pred_index < 0:
        first_error = "rejection"
    else:
        first_error = "other"

    return {
        "pred_index": int(pred_index),
        "pred_name": pred_name,
        "correct": correct,
        "root_child": int(root_child),
        "root_is_digital": root_is_digital,
        "digital_child": int(digital_child),
        "family_expected": int(family_expected),
        "family_expected_name": C.DIGITAL_CHILDREN[family_expected],
        "family_pred": int(family_pred),
        "family_pred_name": (C.DIGITAL_CHILDREN[family_pred]
                             if 0 <= family_pred < len(C.DIGITAL_CHILDREN)
                             else "none"),
        "family_correct": bool(family_pred == family_expected),
        "leaf_expected": int(leaf_expected),
        "leaf_expected_name": _leaf_name(
            C.FAMILY_OF_CLASS[class_name], leaf_expected),
        "leaf_pred": int(leaf_pred),
        "leaf_pred_name": leaf_pred_name,
        "leaf_correct": leaf_correct,
        "first_error_layer": first_error,
        "hybrid_branch": hy_branch,
        "hybrid_reason": hy_reason,
        "hybrid_final_name": hy_final,
        "hybrid_iq_name": hy_iq,
        "hybrid_amplitude_pred": int(hy_amp),
    }


def attribute_control_window(trace: Dict, idx: int, truth_name: str,
                             truth_index: int, pred_index: int) -> Dict:
    pred_name = (C.MODEL_CLASSES[pred_index]
                 if 0 <= pred_index < len(C.MODEL_CLASSES) else "REJECT")
    root_child = _child_pred(trace, "root", idx)
    false_trigger = bool(0 <= pred_index < len(C.MODEL_CLASSES)
                         and pred_index in C.DIGITAL_INDEX_SET)
    return {
        "truth_name": truth_name,
        "truth_index": int(truth_index),
        "pred_index": int(pred_index),
        "pred_name": pred_name,
        "root_child": int(root_child),
        "false_trigger": false_trigger,
        "analog_correct": bool(pred_index == truth_index),
        "rejected": bool(pred_index < 0),
    }


# ============================================================
# 数字主指标汇总
# ============================================================

def _group(rows: Iterable[Dict], key_fn) -> "OrderedDict":
    out: "OrderedDict" = OrderedDict()
    for r in rows:
        out.setdefault(key_fn(r), []).append(r)
    return out


def _macro_recall(rows: Sequence[Dict]) -> float:
    recalls = []
    by_class = _group(rows, lambda r: r["class_name"])
    for cls in C.DIGITAL_CLASSES:
        sub = by_class.get(cls, [])
        if sub:
            recalls.append(sum(1 for r in sub if r["correct"]) / len(sub))
    return float(np.mean(recalls)) if recalls else 0.0


def summarize_digital(rows: Sequence[Dict], mode: str) -> Dict:
    """汇总一个评分模式的数字主指标与分层结果。"""
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    lo, hi = wilson_ci(correct, n)
    root_digital = sum(1 for r in rows if r["root_is_digital"])
    cond_correct = sum(1 for r in rows
                       if r["root_is_digital"] and r["correct"])
    cond_lo, cond_hi = wilson_ci(cond_correct, root_digital)
    rejected = sum(1 for r in rows if r["pred_index"] < 0)

    # 诊断拆分：9 个 RRC 线性类 vs 2 个 CPM/偏移类；不替代主指标。
    linear9 = [r for r in rows
               if r["class_name"] in C.DIGITAL_CLASSES
               and r["class_name"] not in ("GMSK", "OQPSK")]
    cpm2 = [r for r in rows
            if r["class_name"] in ("GMSK", "OQPSK")]
    family_blocks = OrderedDict()
    for fam in C.DIGITAL_CHILDREN:
        sub = [r for r in rows
               if C.FAMILY_OF_CLASS[r["class_name"]] == fam]
        if sub:
            family_blocks[fam] = _acc_block(sub)

    per_class = OrderedDict()
    for cls in C.DIGITAL_CLASSES:
        block = _acc_block([r for r in rows if r["class_name"] == cls])
        block["class_name"] = cls
        per_class[cls] = block

    per_condition = OrderedDict()
    for cond in [k for k in C.RATE_CONDITIONS
                 if C.RATE_CONDITIONS[k]["split"] == "dev"]:
        sub = [r for r in rows if r["condition_id"] == cond]
        if sub:
            block = _acc_block(sub)
            block["condition_id"] = cond
            block["rho"] = float(C.RATE_CONDITIONS[cond]["rho"])
            per_condition[cond] = block

    per_snr = OrderedDict()
    for snr in sorted({float(r["snr_db"]) for r in rows}):
        block = _acc_block([r for r in rows if float(r["snr_db"]) == snr])
        block["snr_db"] = snr
        per_snr[f"{snr:g}"] = block

    # 类别 x 速率
    per_class_condition = []
    for cond in per_condition:
        for cls in C.DIGITAL_CLASSES:
            sub = [r for r in rows
                   if r["condition_id"] == cond and r["class_name"] == cls]
            if not sub:
                continue
            block = _acc_block(sub)
            block.update({
                "condition_id": cond,
                "rho": float(C.RATE_CONDITIONS[cond]["rho"]),
                "class_name": cls,
            })
            per_class_condition.append(block)

    # 类别 x 速率 x SNR
    per_class_condition_snr = []
    for cond in per_condition:
        for cls in C.DIGITAL_CLASSES:
            for snr in sorted({float(r["snr_db"]) for r in rows}):
                sub = [r for r in rows
                       if r["condition_id"] == cond
                       and r["class_name"] == cls
                       and float(r["snr_db"]) == snr]
                if not sub:
                    continue
                block = _acc_block(sub)
                block.update({
                    "condition_id": cond,
                    "rho": float(C.RATE_CONDITIONS[cond]["rho"]),
                    "class_name": cls,
                    "snr_db": snr,
                })
                per_class_condition_snr.append(block)

    # 混淆矩阵：行=真值 11 类，列=模型 13 类 + REJECT
    col_names = list(C.MODEL_CLASSES) + ["REJECT"]
    conf = np.zeros((len(C.DIGITAL_CLASSES), len(col_names)), dtype=np.int64)
    for r in rows:
        ri = C.DIGITAL_CLASSES.index(r["class_name"])
        ci = (r["pred_index"] if 0 <= r["pred_index"] < len(C.MODEL_CLASSES)
              else len(C.MODEL_CLASSES))
        conf[ri, ci] += 1

    # 家族级混淆（真值家族 vs 预测家族）
    family_conf = np.zeros((len(C.DIGITAL_CHILDREN),
                            len(C.DIGITAL_CHILDREN)), dtype=np.int64)
    for r in rows:
        fi = C.FAMILY_CHILD_INDEX[C.FAMILY_OF_CLASS[r["class_name"]]]
        pi = r["family_pred"]
        if 0 <= pi < len(C.DIGITAL_CHILDREN):
            family_conf[fi, pi] += 1

    # 首次错误层
    first_error = Counter(r["first_error_layer"] for r in rows)
    root_errors = [r for r in rows if r["first_error_layer"] == "root"]
    digital_errors = [r for r in rows if r["first_error_layer"] == "digital"]
    leaf_errors = [r for r in rows if r["first_error_layer"] == "leaf"]

    root_error_by_truth = Counter(r["class_name"] for r in root_errors)
    digital_error_by_truth = Counter(r["class_name"] for r in digital_errors)
    leaf_error_by_truth = Counter(r["class_name"] for r in leaf_errors)
    digital_family_confusion = Counter(
        (r["family_expected_name"], r["family_pred_name"])
        for r in digital_errors)

    # 完成正确家族路由后的叶内混淆
    leaf_confusion_by_family: Dict[str, Counter] = {}
    for r in rows:
        if not (r["root_is_digital"] and r["family_correct"]):
            continue
        fam = r["family_expected_name"]
        leaf_confusion_by_family.setdefault(fam, Counter())[
            (r["class_name"], r["leaf_pred_name"])] += 1

    # QAM 混合节点细节
    qam_rows = [r for r in rows
                if r["class_name"] in ("16QAM", "32QAM", "64QAM", "128QAM")
                and r["root_is_digital"]
                and r["family_pred"] == C.FAMILY_CHILD_INDEX["digital_qam"]]
    hybrid = {
        "qam_rows": int(len(qam_rows)),
        "branch_counts": dict(Counter(r["hybrid_branch"] for r in qam_rows)),
        "reason_counts": dict(Counter(r["hybrid_reason"] for r in qam_rows)),
        "final_correct": int(sum(1 for r in qam_rows if r["correct"])),
        "final_accuracy": (
            float(sum(1 for r in qam_rows if r["correct"]) / len(qam_rows))
            if qam_rows else 0.0),
        "iq_only_accuracy": _acc_subset(
            qam_rows, lambda r: r["hybrid_branch"] == "iq"),
        "amplitude_only_accuracy": _acc_subset(
            qam_rows, lambda r: r["hybrid_branch"] == "amplitude"),
        "confusion": _confusion_counter(
            qam_rows, "class_name", "hybrid_final_name"),
    }

    return {
        "mode": mode,
        "denominator": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else 0.0,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi),
        "macro_recall": _macro_recall(rows),
        "root_routed_digital": int(root_digital),
        "root_routed_digital_rate": (
            float(root_digital / n) if n else 0.0),
        "conditional_accuracy_given_digital": (
            float(cond_correct / root_digital) if root_digital else 0.0),
        "conditional_wilson95_low": float(cond_lo),
        "conditional_wilson95_high": float(cond_hi),
        "rejected": int(rejected),
        "accuracy_9_linear": _acc_block(linear9),
        "accuracy_2_gmsk_oqpsk": _acc_block(cpm2),
        "accuracy_by_family": family_blocks,
        "first_error_layer_counts": dict(first_error),
        "root_error_by_truth": dict(root_error_by_truth),
        "digital_error_by_truth": dict(digital_error_by_truth),
        "leaf_error_by_truth": dict(leaf_error_by_truth),
        "digital_family_confusion": {
            f"{a}->{b}": int(v)
            for (a, b), v in digital_family_confusion.items()},
        "leaf_confusion_by_family": {
            fam: {f"{a}->{b}": int(v) for (a, b), v in cnt.items()}
            for fam, cnt in leaf_confusion_by_family.items()},
        "per_class": per_class,
        "per_condition": per_condition,
        "per_snr": per_snr,
        "per_class_condition": per_class_condition,
        "per_class_condition_snr": per_class_condition_snr,
        "confusion_row_truth_11_col_pred_13_plus_reject": {
            "row_names": list(C.DIGITAL_CLASSES),
            "col_names": col_names,
            "matrix": conf.tolist(),
        },
        "confusion_family_5x5": {
            "row_names": list(C.DIGITAL_CHILDREN),
            "col_names": list(C.DIGITAL_CHILDREN),
            "matrix": family_conf.tolist(),
        },
        "qam_hybrid": hybrid,
    }


def _acc_subset(rows: Sequence[Dict], pred) -> Dict:
    sub = [r for r in rows if pred(r)]
    n = len(sub)
    correct = sum(1 for r in sub if r["correct"])
    return {
        "n": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else 0.0,
    }


def _confusion_counter(rows: Sequence[Dict], truth_key: str,
                       pred_key: str) -> Dict[str, int]:
    cnt = Counter((str(r[truth_key]), str(r[pred_key])) for r in rows)
    return {f"{a}->{b}": int(v) for (a, b), v in cnt.items()}


# ============================================================
# 对照汇总
# ============================================================

def summarize_controls(rows: Sequence[Dict], mode: str) -> Dict:
    n = len(rows)
    false_trigger = sum(1 for r in rows if r["false_trigger"])
    rejected = sum(1 for r in rows if r["rejected"])
    correct_analog = sum(1 for r in rows if r["analog_correct"])
    lo, hi = wilson_ci(false_trigger, n)

    per_class = {}
    for cls in C.CONTROL_CLASSES:
        sub = [r for r in rows if r["truth_name"] == cls]
        ft = sum(1 for r in sub if r["false_trigger"])
        per_class[cls] = {
            "n": int(len(sub)),
            "false_trigger": int(ft),
            "false_trigger_rate": (
                float(ft / len(sub)) if sub else 0.0),
            "analog_correct": int(sum(1 for r in sub
                                      if r["analog_correct"])),
            "rejected": int(sum(1 for r in sub if r["rejected"])),
            "pred_distribution": dict(Counter(r["pred_name"] for r in sub)),
        }

    per_condition = {}
    for cond in [k for k in C.RATE_CONDITIONS
                 if C.RATE_CONDITIONS[k]["split"] == "dev"]:
        sub = [r for r in rows if r["condition_id"] == cond]
        if not sub:
            continue
        ft = sum(1 for r in sub if r["false_trigger"])
        per_condition[cond] = {
            "n": int(len(sub)),
            "false_trigger": int(ft),
            "false_trigger_rate": float(ft / len(sub)),
            "analog_correct": int(sum(1 for r in sub
                                      if r["analog_correct"])),
        }

    return {
        "mode": mode,
        "denominator": int(n),
        "false_trigger": int(false_trigger),
        "false_trigger_rate": float(false_trigger / n) if n else 0.0,
        "false_trigger_wilson95_low": float(lo),
        "false_trigger_wilson95_high": float(hi),
        "analog_correct": int(correct_analog),
        "analog_correct_rate": (
            float(correct_analog / n) if n else 0.0),
        "rejected": int(rejected),
        "per_class": per_class,
        "per_condition": per_condition,
        "pred_distribution": dict(Counter(r["pred_name"] for r in rows)),
        "note": (
            "control windows never enter the digital denominator; "
            "false_trigger = predicted as any of the 11 digital leaves"),
    }


# ============================================================
# 快速核心分数
# ============================================================

def core_scores(digital_summaries: Dict[str, Dict],
                control_summaries: Dict[str, Dict]) -> Dict:
    core = OrderedDict()
    for mode, s in digital_summaries.items():
        core[mode] = {
            "denominator": s["denominator"],
            "correct": s["correct"],
            "accuracy": s["accuracy"],
            "wilson95": [s["wilson95_low"], s["wilson95_high"]],
            "macro_recall": s["macro_recall"],
            "conditional_accuracy_given_digital":
                s["conditional_accuracy_given_digital"],
            "root_routed_digital_rate": s["root_routed_digital_rate"],
            "rejected": s["rejected"],
            "accuracy_9_linear": s["accuracy_9_linear"],
            "accuracy_2_gmsk_oqpsk": s["accuracy_2_gmsk_oqpsk"],
            "accuracy_by_family": s["accuracy_by_family"],
            "first_error_layer_counts": s["first_error_layer_counts"],
        }
    controls = OrderedDict()
    for mode, s in control_summaries.items():
        controls[mode] = {
            "denominator": s["denominator"],
            "false_trigger": s["false_trigger"],
            "false_trigger_rate": s["false_trigger_rate"],
            "analog_correct_rate": s["analog_correct_rate"],
        }
    return {
        "main_mode": C.MAIN_MODE,
        "digital": core,
        "controls": controls,
        "main_metric_definition": C.SCORING["main_metric"],
    }
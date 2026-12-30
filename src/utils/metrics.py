"""Vectorized TSAD evaluation metrics for EXP-001 (ported from repro_2026_Ozer_STREAMVAE/metrics_eval.py)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def _prepare_inputs(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = (np.asarray(y_true, dtype=np.float64).reshape(-1) > 0).astype(np.int64)
    s_arr = np.nan_to_num(
        np.asarray(scores, dtype=np.float64).reshape(-1),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    if len(y_arr) != len(s_arr):
        raise ValueError(f"y_true (len={len(y_arr)}) and scores (len={len(s_arr)}) must match.")
    return y_arr, s_arr


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.5
    return float(roc_auc_score(y_arr, s_arr))


def compute_auc_pr(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    if len(y_arr) == 0 or np.sum(y_arr) == 0:
        return 0.0
    return float(average_precision_score(y_arr, s_arr))


def compute_best_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    if len(y_arr) == 0 or np.sum(y_arr) == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y_arr, s_arr)
    denom = precision + recall
    f1s = np.where(denom > 0, 2.0 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    return float(np.max(f1s))


def compute_pa_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact optimal Point-Adjusted F1 (higher score = more anomalous). Diagnostic only."""
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    total_pos = int(np.sum(y_arr))
    if len(y_arr) == 0 or total_pos == 0:
        return 0.0
    if total_pos == len(y_arr):
        return 1.0

    padded = np.concatenate(([0], y_arr, [0]))
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    seg_max = np.array([float(np.max(s_arr[s:e])) for s, e in zip(starts, ends)], dtype=np.float64)
    seg_len = (ends - starts).astype(np.float64)

    order = np.argsort(-seg_max, kind="mergesort")
    sorted_max = seg_max[order]
    cum_tp = np.cumsum(seg_len[order])

    unique_mask = np.r_[np.diff(sorted_max) != 0, True]
    cand_thresholds = sorted_max[unique_mask]
    tp_vals = cum_tp[unique_mask]

    neg_scores = np.sort(s_arr[y_arr == 0])
    n_neg = len(neg_scores)
    fp_vals = (n_neg - np.searchsorted(neg_scores, cand_thresholds, side="left")).astype(np.float64)

    f1_vals = (2.0 * tp_vals) / np.maximum(float(total_pos) + tp_vals + fp_vals, 1e-12)
    return float(np.max(f1_vals))


def _apply_slope_buffer(y_true: np.ndarray, buffer_len: int) -> np.ndarray:
    y = y_true.astype(np.float64)
    if buffer_len <= 0:
        return y.copy()
    out = y.copy()
    for b in range(1, buffer_len + 1):
        val = 1.0 - b / (buffer_len + 1.0)
        near = np.zeros_like(y)
        near[:-b] = np.maximum(near[:-b], y[b:])
        near[b:] = np.maximum(near[b:], y[:-b])
        out = np.maximum(out, val * near)
    return out


def compute_vus_pr(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = 10) -> float:
    """Exact vectorized VUS-PR (higher score = more anomalous)."""
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    if len(y_arr) == 0 or np.sum(y_arr) == 0:
        return 0.0

    order = np.argsort(-s_arr, kind="mergesort")
    sorted_scores = s_arr[order]
    n = len(s_arr)
    distinct_mask = np.r_[np.diff(sorted_scores) != 0, True]
    thresh_idx = np.flatnonzero(distinct_mask)
    pred_counts = thresh_idx + 1.0

    pr_aucs = []
    for buf in range(0, max_buffer + 1):
        y_soft = _apply_slope_buffer(y_arr, buf)
        pos_mass = float(np.sum(y_soft))
        if pos_mass <= 0.0:
            pr_aucs.append(0.0)
            continue
        if len(thresh_idx) == 1:
            pr_aucs.append(float(pos_mass / n))
            continue

        y_sorted_cum = np.cumsum(y_soft[order])
        tp_soft = y_sorted_cum[thresh_idx]
        p_first = float(tp_soft[0] / pred_counts[0])
        precisions = np.concatenate(([p_first], tp_soft / pred_counts, [pos_mass / n]))
        recalls = np.concatenate(([0.0], tp_soft / pos_mass, [1.0]))
        rec_order = np.argsort(recalls, kind="mergesort")
        pr_aucs.append(float(auc(recalls[rec_order], precisions[rec_order])))

    return float(np.mean(pr_aucs))


def compute_vus_roc(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = 10) -> float:
    """Exact vectorized VUS-ROC (higher score = more anomalous)."""
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.5

    order = np.argsort(-s_arr, kind="mergesort")
    sorted_scores = s_arr[order]
    n = len(s_arr)
    distinct_mask = np.r_[np.diff(sorted_scores) != 0, True]
    thresh_idx = np.flatnonzero(distinct_mask)

    roc_aucs = []
    for buf in range(0, max_buffer + 1):
        y_soft = _apply_slope_buffer(y_arr, buf)
        pos_mass = float(np.sum(y_soft))
        neg_mass = float(n - pos_mass)
        if pos_mass <= 0.0 or neg_mass <= 0.0 or len(thresh_idx) == 1:
            roc_aucs.append(0.5)
            continue

        y_sorted = y_soft[order]
        tp_soft = np.cumsum(y_sorted)[thresh_idx]
        fp_soft = np.cumsum(1.0 - y_sorted)[thresh_idx]
        tpr = np.concatenate(([0.0], np.clip(tp_soft / pos_mass, 0.0, 1.0), [1.0]))
        fpr = np.concatenate(([0.0], np.clip(fp_soft / neg_mass, 0.0, 1.0), [1.0]))
        roc_aucs.append(float(auc(fpr, tpr)))

    return float(np.mean(roc_aucs))


def log_channel_scores(err: np.ndarray, channel_scale: np.ndarray) -> np.ndarray:
    """Anomaly score s[t] = mean_d ln(1 + err[t, d] / channel_scale[d]) for per-channel errors [T, D]."""
    return np.log1p(np.asarray(err, dtype=np.float64) / channel_scale).mean(axis=-1).astype(np.float32)


def channel_error_scale(val_err: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Normal error level of each channel: mean validation error [N, D] -> [D]. Uses no test data and no labels."""
    return np.asarray(val_err, dtype=np.float64).mean(axis=0) + eps


def resolve_score_mode(value: str) -> str:
    """'log' (primary score = log_channel_scores) or 'mean' (primary score = plain channel average)."""
    if value not in {"log", "mean"}:
        raise ValueError(f"score_mode must be 'log' or 'mean', got {value!r}.")
    return value


def evaluate_all(y_true: np.ndarray, scores: np.ndarray, max_buffer: int = 10) -> dict[str, float]:
    """Compute threshold-independent metrics + Best-F1 (no PA) + diagnostic PA-F1-best."""
    y_arr, s_arr = _prepare_inputs(y_true, scores)
    return {
        "VUS-PR": compute_vus_pr(y_arr, s_arr, max_buffer=max_buffer),
        "VUS-ROC": compute_vus_roc(y_arr, s_arr, max_buffer=max_buffer),
        "AUPRC": compute_auc_pr(y_arr, s_arr),
        "AUROC": compute_auroc(y_arr, s_arr),
        "Best-F1": compute_best_f1(y_arr, s_arr),
        "PA-F1-best": compute_pa_f1(y_arr, s_arr),
    }

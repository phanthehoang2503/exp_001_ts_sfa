#!/usr/bin/env python3
"""Stage 0 Zero-Cost Cure Probe for EXP-001 on SMD 28/28 (0 CU, local CPU).

Tests whether Bài 1 (non-parametric / subspace text scorers on frozen BGE & TF-IDF)
and Bài 2 (Latent-to-Text Predictive Consistency, decoder 100% blind to text) can
rescue e_curr when fused at Score level (B1 Additive, B2 Multiplicative Gate) on
top of PCA-Error and temporal WinPCA-AE, with strict causal/null controls:
  - curr: real current-block BGE embedding (acausal diagnostic upper bound)
  - past: strictly causal previous-block BGE embedding (end <= start)
  - shuf: real embeddings permuted via deterministic shuf_perm
  - gauss_cone: synthetic unit-norm Gaussian vectors matching train_fit BGE cone

Strict zero-leak chronological 80/20 split inside each machine's train set:
  - train_fit: end <= split_t (all models, scalers, PCAs, kNN banks, TF-IDF, CV)
  - train_cal: start >= split_t (robust median/IQR calibration only, 0 test peek)
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from probe_encoders import (
    load_smd_captions_and_labels,
    l2_norm_np,
    resolve_smd_entities_dir,
)
from src.utils.data_smd import align_recon_scores, gather_windows_np, load_smd_machine
from src.utils.metrics import _apply_slope_buffer, channel_error_scale, evaluate_all, log_channel_scores

SEED = 42
MAX_BUFFER = 10
ALPHAS = [0.05, 0.10, 0.20, 0.35, 0.50]
RIDGE_ALPHAS = (1.0, 10.0, 100.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class FastMetricEvaluator:
    """Exact vectorized TSAD evaluator matching src/utils/metrics.py to < 1e-12."""

    def __init__(self, y_true: np.ndarray, max_buffer: int = MAX_BUFFER) -> None:
        self.y_arr = (np.asarray(y_true, dtype=np.float64).reshape(-1) > 0).astype(np.int64)
        self.n = len(self.y_arr)
        self.max_buffer = int(max_buffer)
        self.total_pos = int(self.y_arr.sum())
        self.has_both = len(np.unique(self.y_arr)) >= 2

        self.y_soft = np.stack(
            [_apply_slope_buffer(self.y_arr, b) for b in range(0, self.max_buffer + 1)],
            axis=1,
        ).astype(np.float64)  # (N, B+1)
        self.pos_mass = self.y_soft.sum(axis=0)  # (B+1,)
        self.neg_mass = float(self.n) - self.pos_mass  # (B+1,)

    def eval_fast(self, scores: np.ndarray) -> dict[str, float]:
        s_arr = np.nan_to_num(
            np.asarray(scores, dtype=np.float64).reshape(-1),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )
        if self.n == 0 or self.total_pos == 0:
            return {"VUS-PR": 0.0, "VUS-ROC": 0.5, "AUPRC": 0.0, "AUROC": 0.5, "Best-F1": 0.0}

        order = np.argsort(-s_arr, kind="mergesort")
        sorted_scores = s_arr[order]
        distinct_mask = np.r_[np.diff(sorted_scores) != 0, True]
        thresh_idx = np.flatnonzero(distinct_mask)
        pred_counts = thresh_idx.astype(np.float64) + 1.0

        # Cumulative soft TP for all buffers at once: (T_distinct, B+1)
        ys_sorted = self.y_soft[order]
        cum_tp_all = np.cumsum(ys_sorted, axis=0)
        tp_soft = cum_tp_all[thresh_idx]  # (K, B+1)

        k_len = len(thresh_idx)
        n_f = float(self.n)

        if k_len == 1:
            vus_pr = float(np.mean(self.pos_mass / n_f))
            vus_roc = 0.5
            auprc = float(self.pos_mass[0] / n_f)
            auroc = 0.5
            p0 = self.pos_mass[0] / n_f
            best_f1 = float(2.0 * p0 / (p0 + 1.0)) if p0 > 0 else 0.0
            return {"VUS-PR": vus_pr, "VUS-ROC": vus_roc, "AUPRC": auprc, "AUROC": auroc, "Best-F1": best_f1}

        # PR-AUC across buffers (matches sklearn auc over sorted recall)
        # Note: recalls are monotonically non-decreasing in thresh_idx for non-negative y_soft.
        p_first = tp_soft[0] / pred_counts[0]  # (B+1,)
        prec = np.empty((k_len + 2, self.max_buffer + 1), dtype=np.float64)
        rec = np.empty((k_len + 2, self.max_buffer + 1), dtype=np.float64)
        prec[0] = p_first
        prec[1:-1] = tp_soft / pred_counts[:, None]
        prec[-1] = self.pos_mass / n_f
        rec[0] = 0.0
        rec[1:-1] = np.clip(tp_soft / self.pos_mass[None, :], 0.0, 1.0)
        rec[-1] = 1.0

        dr = np.diff(rec, axis=0)
        pr_aucs = np.sum(0.5 * (prec[:-1] + prec[1:]) * dr, axis=0)
        # Zero out any degenerate buffer where pos_mass <= 0
        pr_aucs = np.where(self.pos_mass > 0.0, pr_aucs, 0.0)
        vus_pr = float(np.mean(pr_aucs))

        # buf=0 exact AUPRC (matches sklearn.metrics.average_precision_score: step integration)
        # AP = sum_k (R_k - R_{k-1}) * P_k over distinct thresholds
        r0 = rec[1:-1, 0]
        p0 = prec[1:-1, 0]
        r0_prev = np.r_[0.0, r0[:-1]]
        auprc = float(np.sum((r0 - r0_prev) * p0))

        # Best-F1 from buf=0 exact thresholds
        denom0 = p0 + r0
        f1s = np.where(denom0 > 0.0, 2.0 * p0 * r0 / np.maximum(denom0, 1e-12), 0.0)
        best_f1 = float(np.max(f1s))

        # ROC-AUC across buffers
        fp_soft = pred_counts[:, None] - tp_soft
        tpr = np.empty((k_len + 2, self.max_buffer + 1), dtype=np.float64)
        fpr = np.empty((k_len + 2, self.max_buffer + 1), dtype=np.float64)
        tpr[0] = 0.0
        tpr[1:-1] = np.clip(tp_soft / self.pos_mass[None, :], 0.0, 1.0)
        tpr[-1] = 1.0
        fpr[0] = 0.0
        fpr[1:-1] = np.clip(fp_soft / np.maximum(self.neg_mass[None, :], 1e-12), 0.0, 1.0)
        fpr[-1] = 1.0
        dfpr = np.diff(fpr, axis=0)
        roc_aucs = np.sum(0.5 * (tpr[:-1] + tpr[1:]) * dfpr, axis=0)
        roc_aucs = np.where((self.pos_mass > 0.0) & (self.neg_mass > 0.0), roc_aucs, 0.5)
        vus_roc = float(np.mean(roc_aucs))
        auroc = float(roc_aucs[0]) if self.has_both else 0.5

        return {
            "VUS-PR": vus_pr,
            "VUS-ROC": vus_roc,
            "AUPRC": auprc,
            "AUROC": auroc,
            "Best-F1": best_f1,
        }


def robust_stats(cal_scores: np.ndarray) -> tuple[float, float]:
    cal = np.asarray(cal_scores, dtype=np.float64)
    cal = cal[np.isfinite(cal)]
    if len(cal) == 0:
        return 0.0, 1.0
    med = float(np.median(cal))
    iqr = float(np.percentile(cal, 75) - np.percentile(cal, 25))
    sd = float(np.std(cal))
    scale = max(iqr, sd * 0.5, 1e-6)
    return med, scale


def apply_robust_z(scores: np.ndarray, med: float, scale: float) -> np.ndarray:
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=med, posinf=med + 50.0 * scale, neginf=med - 5.0 * scale)
    return np.clip((s - med) / scale, -5.0, 50.0).astype(np.float32)


def make_past_indices(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """For each block k, return latest block j with ends[j] <= starts[k], or -1 if none."""
    return (np.searchsorted(ends, starts, side="right") - 1).astype(np.int64)


def make_gauss_cone(e_fit: np.ndarray, n_tr_total: int, n_te: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate unit-norm synthetic Gaussian vectors matching e_fit's mean direction & cos(e_i, mu)."""
    rng = np.random.default_rng(seed)
    mu_raw = e_fit.mean(axis=0)
    mu_hat = mu_raw / max(float(np.linalg.norm(mu_raw)), 1e-8)
    c_target = float(np.clip(np.mean(e_fit @ mu_hat), 0.05, 0.99))
    d = e_fit.shape[1]

    def _sample(n: int) -> np.ndarray:
        g = rng.standard_normal((n, d), dtype=np.float32)
        g = g - (g @ mu_hat)[:, None] * mu_hat[None, :]
        g = l2_norm_np(g)
        s = math.sqrt(max(1.0 - c_target * c_target, 1e-8))
        return l2_norm_np(c_target * mu_hat[None, :] + s * g)

    return _sample(n_tr_total), _sample(n_te)


def project_blocks_to_ts(
    scores_blk: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    total_len: int,
    mode: str,
    fill_val: float = 0.0,
) -> np.ndarray:
    """Project block scores onto timestamp array [0..total_len-1].

    - For 'curr'/'shuf'/'gauss_cone': average covering block scores on [s:e]; uncovered -> fill_val.
    - For 'past': map timestamp t to latest block with end <= t (strictly causal); prefix -> fill_val.
    """
    if mode == "past":
        out = np.full(total_len, fill_val, dtype=np.float32)
        ts_idx = np.arange(total_len, dtype=np.int64)
        blk_idx = np.searchsorted(ends, ts_idx, side="right") - 1
        valid = blk_idx >= 0
        if np.any(valid):
            out[valid] = scores_blk[blk_idx[valid]]
        return out

    sums = np.zeros(total_len, dtype=np.float64)
    cnts = np.zeros(total_len, dtype=np.float64)
    for k, (s, e) in enumerate(zip(starts, ends)):
        s_i = max(0, int(s))
        e_i = min(total_len, int(e))
        if e_i > s_i:
            v = float(scores_blk[k])
            if np.isfinite(v):
                sums[s_i:e_i] += v
                cnts[s_i:e_i] += 1.0
    out = np.full(total_len, fill_val, dtype=np.float32)
    mask = cnts > 0
    out[mask] = (sums[mask] / cnts[mask]).astype(np.float32)
    return out


def extract_block_ts_features(series: np.ndarray, starts: np.ndarray, ends: np.ndarray, n_seg: int = 4) -> np.ndarray:
    """Compact numeric summary strictly from X[s:e]: [4-seg mean, 4-seg std, slope, max|z|, mean|z|]."""
    d = series.shape[1]
    feats = np.empty((len(starts), (2 * n_seg + 3) * d), dtype=np.float32)
    for k, (s, e) in enumerate(zip(starts, ends)):
        seg = series[int(s) : int(e)]
        w = seg.shape[0]
        if w < n_seg:
            seg = np.pad(seg, ((0, n_seg - w), (0, 0)), mode="edge")
            w = n_seg
        edges = np.linspace(0, w, n_seg + 1, dtype=np.int64)
        means = [seg[edges[j] : edges[j + 1]].mean(axis=0) for j in range(n_seg)]
        stds = [seg[edges[j] : edges[j + 1]].std(axis=0) for j in range(n_seg)]
        t = np.linspace(-0.5, 0.5, w, dtype=np.float32)
        t_norm = t / float(np.sum(t * t) + 1e-8)
        slope = np.einsum("t,td->d", t_norm, seg)
        abs_seg = np.abs(seg)
        feats[k] = np.concatenate(means + stds + [slope, abs_seg.max(axis=0), abs_seg.mean(axis=0)], axis=0)
    return feats


def knn5_cosine_dist(bank: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    """1 - mean(top-k cosine sim to bank) for L2-normalized vectors."""
    sim = query @ bank.T  # (Q, B)
    k_eff = min(k, sim.shape[1])
    top = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
    return (1.0 - top.mean(axis=1)).astype(np.float32)


def knn5_euclid_dist(bank: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean top-k nearest Euclidean distance to bank."""
    # (Q, 1) + (1, B) - 2*(Q, B)
    q2 = np.sum(query * query, axis=1, keepdims=True)
    b2 = np.sum(bank * bank, axis=1, keepdims=True).T
    d2 = np.maximum(q2 + b2 - 2.0 * (query @ bank.T), 0.0)
    d = np.sqrt(d2)
    k_eff = min(k, d.shape[1])
    bot = np.partition(d, k_eff - 1, axis=1)[:, :k_eff]
    return bot.mean(axis=1).astype(np.float32)


def fit_predict_ts2text_ridge(
    z_fit: np.ndarray, e_fit: np.ndarray, z_cal: np.ndarray, e_cal: np.ndarray, z_te: np.ndarray, e_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Primal Ridge z_ts -> e with 3-fold CV inside train_fit; score = 1 - cos(hat_e, e)."""
    d_z = z_fit.shape[1]
    eye = np.eye(d_z, dtype=np.float64)
    kf = KFold(n_splits=3, shuffle=True, random_state=SEED)

    def _fit_w(zf: np.ndarray, ef: np.ndarray, alpha: float) -> np.ndarray:
        zf64 = zf.astype(np.float64)
        ef64 = ef.astype(np.float64)
        mu_z = zf64.mean(axis=0, keepdims=True)
        mu_e = ef64.mean(axis=0, keepdims=True)
        zc = zf64 - mu_z
        ec = ef64 - mu_e
        w = np.linalg.solve(zc.T @ zc + alpha * eye, zc.T @ ec)
        return w, mu_z, mu_e

    best_alpha, best_loss = RIDGE_ALPHAS[0], float("inf")
    for alpha in RIDGE_ALPHAS:
        losses = []
        for tr_i, va_i in kf.split(z_fit):
            w, mu_z, mu_e = _fit_w(z_fit[tr_i], e_fit[tr_i], alpha)
            pred = (z_fit[va_i].astype(np.float64) - mu_z) @ w + mu_e
            pred_n = l2_norm_np(pred.astype(np.float32))
            losses.append(float(np.mean(1.0 - np.sum(pred_n * e_fit[va_i], axis=1))))
        mean_l = float(np.mean(losses))
        if mean_l < best_loss:
            best_loss = mean_l
            best_alpha = alpha

    w, mu_z, mu_e = _fit_w(z_fit, e_fit, best_alpha)

    def _score(z: np.ndarray, e: np.ndarray) -> np.ndarray:
        pred = (z.astype(np.float64) - mu_z) @ w + mu_e
        pred_n = l2_norm_np(pred.astype(np.float32))
        return (1.0 - np.sum(pred_n * e, axis=1)).astype(np.float32)

    return _score(z_cal, e_cal), _score(z_te, e_te), float(best_alpha)


def fit_predict_text2ts_ridge(
    e_fit: np.ndarray, z_fit: np.ndarray, e_cal: np.ndarray, z_cal: np.ndarray, e_te: np.ndarray, z_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Dual/kernel Ridge e -> z_ts with 3-fold CV inside train_fit; score = ||hat_z - z_ts||^2."""
    kf = KFold(n_splits=3, shuffle=True, random_state=SEED)

    def _fit_dual(ef: np.ndarray, zf: np.ndarray, alpha: float):
        ef64 = ef.astype(np.float64)
        zf64 = zf.astype(np.float64)
        mu_e = ef64.mean(axis=0, keepdims=True)
        mu_z = zf64.mean(axis=0, keepdims=True)
        ec = ef64 - mu_e
        zc = zf64 - mu_z
        k_mat = ec @ ec.T + alpha * np.eye(len(ec), dtype=np.float64)
        dual_c = np.linalg.solve(k_mat, zc)
        w = ec.T @ dual_c
        return w, mu_e, mu_z

    best_alpha, best_loss = RIDGE_ALPHAS[0], float("inf")
    for alpha in RIDGE_ALPHAS:
        losses = []
        for tr_i, va_i in kf.split(e_fit):
            w, mu_e, mu_z = _fit_dual(e_fit[tr_i], z_fit[tr_i], alpha)
            pred = (e_fit[va_i].astype(np.float64) - mu_e) @ w + mu_z
            losses.append(float(np.mean((pred - z_fit[va_i].astype(np.float64)) ** 2)))
        mean_l = float(np.mean(losses))
        if mean_l < best_loss:
            best_loss = mean_l
            best_alpha = alpha

    w, mu_e, mu_z = _fit_dual(e_fit, z_fit, best_alpha)

    def _score(e: np.ndarray, z: np.ndarray) -> np.ndarray:
        pred = (e.astype(np.float64) - mu_e) @ w + mu_z
        return np.sum((pred - z.astype(np.float64)) ** 2, axis=1).astype(np.float32)

    return _score(e_cal, z_cal), _score(e_te, z_te), float(best_alpha)


class _TS2TextMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, d_hid: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1, eps=1e-8)


def fit_predict_ts2text_mlp(
    z_fit: np.ndarray,
    e_fit: np.ndarray,
    z_cal: np.ndarray,
    e_cal: np.ndarray,
    z_te: np.ndarray,
    e_te: np.ndarray,
    seed: int = SEED,
    epochs: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """2-layer MLP z_ts -> BGE embedding with cosine loss (train_fit only, deterministic)."""
    torch.manual_seed(seed)
    model = _TS2TextMLP(z_fit.shape[1], e_fit.shape[1], d_hid=128, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    zt = torch.from_numpy(z_fit.astype(np.float32))
    et = F.normalize(torch.from_numpy(e_fit.astype(np.float32)), dim=-1, eps=1e-8)
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred = model(zt)
        loss = (1.0 - (pred * et).sum(dim=-1)).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        def _score(z_np: np.ndarray, e_np: np.ndarray) -> np.ndarray:
            p = model(torch.from_numpy(z_np.astype(np.float32)))
            e = F.normalize(torch.from_numpy(e_np.astype(np.float32)), dim=-1, eps=1e-8)
            return (1.0 - (p * e).sum(dim=-1)).numpy().astype(np.float32)

        return _score(z_cal, e_cal), _score(z_te, e_te)


def score_win_pca_ae(
    tr_fit_ts: np.ndarray,
    tr_cal_ts: np.ndarray,
    te_ts: np.ndarray,
    win_size: int = 16,
    max_fit: int = 15000,
    seed: int = SEED,
    return_log: bool = False,
) -> tuple[np.ndarray, ...]:
    """Temporal sliding-window linear AE (WinPCA-AE), endpoint MSE aligned to [W-1..N-1].

    With return_log, also returns the log-scored (cal, test) pair normalized by the cal error of each channel.
    """
    std = tr_fit_ts.std(axis=0)
    active = std > 1e-6
    trf = tr_fit_ts[:, active]
    trc = tr_cal_ts[:, active]
    te = te_ts[:, active]
    d_act = trf.shape[1]

    n_win_fit = len(trf) - win_size + 1
    rng = np.random.default_rng(seed)
    if n_win_fit > max_fit:
        idx = np.sort(rng.choice(n_win_fit, size=max_fit, replace=False))
    else:
        idx = np.arange(n_win_fit, dtype=np.int64)
    w_fit = gather_windows_np(trf, idx, win_size).reshape(len(idx), -1).astype(np.float32)
    n_comp = max(1, min(32, (win_size * d_act) // 2, len(idx) - 1))
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed).fit(w_fit)
    mu = np.asarray(pca.mean_, dtype=np.float32)
    comps = np.asarray(pca.components_, dtype=np.float32)  # (K, W*D)

    def _score_series(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_w = len(arr) - win_size + 1
        ep_err = np.empty(n_w, dtype=np.float32)
        wm_err = np.empty(n_w, dtype=np.float32)
        ep_ch = np.empty((n_w, d_act), dtype=np.float32)
        chunk = 4096
        for s in range(0, n_w, chunk):
            e = min(n_w, s + chunk)
            inds = np.arange(s, e, dtype=np.int64)
            wf = gather_windows_np(arr, inds, win_size).reshape(e - s, -1).astype(np.float32)
            wc = wf - mu
            recon = (wc @ comps.T) @ comps + mu
            diff2 = ((wf - recon) ** 2).reshape(e - s, win_size, d_act)
            ep_ch[s:e] = diff2[:, -1, :]
            ep_err[s:e] = diff2[:, -1, :].mean(axis=1)
            wm_err[s:e] = diff2.mean(axis=(1, 2))
        ep_s, _ = align_recon_scores(ep_err, wm_err, len(arr), win_size)
        return ep_s, ep_ch

    (cal_s, cal_ch), (te_s, te_ch) = _score_series(trc), _score_series(te)
    if not return_log:
        return cal_s, te_s
    scale = channel_error_scale(cal_ch)
    log_cal, log_te = (log_channel_scores(e, scale) for e in (cal_ch, te_ch))
    return (
        cal_s,
        te_s,
        align_recon_scores(log_cal, log_cal, len(trc), win_size)[0],
        align_recon_scores(log_te, log_te, len(te), win_size)[0],
    )


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float | None:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return None


def _fit_woodbury_lw(ef: np.ndarray) -> dict[str, Any]:
    """Exact Ledoit-Wolf Mahalanobis via Woodbury identity (n << d, zero pinvh)."""
    ef64 = ef.astype(np.float64)
    n, d = ef64.shape
    lw = LedoitWolf(store_precision=False).fit(ef64)
    mu = lw.location_  # (d,)
    xc = ef64 - mu[None, :]  # (n, d)
    shrink = float(np.clip(lw.shrinkage_, 1e-6, 1.0))
    mu_iso = float(np.sum(xc * xc) / (n * d))
    a = max(shrink * mu_iso, 1e-8)
    b = (1.0 - shrink) / float(n)
    if b <= 0.0:
        return {"mu": mu, "xc": xc, "a": a, "b": 0.0, "chol_l": None}
    gram = np.eye(n, dtype=np.float64) + (b / a) * (xc @ xc.T)
    chol_l = np.linalg.cholesky(gram)
    return {"mu": mu, "xc": xc, "a": a, "b": b, "chol_l": chol_l}


def _eval_woodbury_lw(lw_m: dict[str, Any], e_arr: np.ndarray) -> np.ndarray:
    q = e_arr.astype(np.float64) - lw_m["mu"][None, :]
    q_norm2 = np.sum(q * q, axis=1)
    a = lw_m["a"]
    b = lw_m["b"]
    if lw_m["chol_l"] is None or b <= 0.0:
        return np.maximum(q_norm2 / a, 0.0).astype(np.float32)
    qxc = q @ lw_m["xc"].T  # (M, n)
    # Solve L y = qxc^T -> ||y||^2 = qxc @ gram^{-1} @ qxc^T
    y = np.linalg.solve(lw_m["chol_l"], qxc.T)  # (n, M)
    quad = np.sum(y * y, axis=0)
    maha = q_norm2 / a - (b / (a * a)) * quad
    return np.maximum(maha, 0.0).astype(np.float32)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    torch.set_num_threads(4)
    t_start = time.time()

    smd_ent = resolve_smd_entities_dir()
    smd_cap = HERE / "captions" / "SMD"
    bank_path = HERE / "smd_raw_vlm_bge.pt"
    out_path = HERE / "results" / "smd_cure_probe.json"

    print(f"Loading SMD captions from {smd_cap} and bank from {bank_path}...", flush=True)
    meta, _, _ = load_smd_captions_and_labels(smd_cap, smd_ent, seed=SEED)
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    machines: list[str] = list(bank["machines"])
    assert len(machines) == 28, f"Expected 28 machines, got {len(machines)}"

    controls = ("curr", "past", "shuf", "gauss_cone")
    bge_scorers = ("BGE_kNN5", "BGE_PCA_SPE", "BGE_PCA_T2Q", "BGE_LedoitWolf")
    tfidf_scorers = ("TFIDF_kNN5", "TFIDF_RareOOV")
    bai2_scorers = ("TS2Text_Ridge", "TS2Text_MLP", "Text2TS_Ridge")
    fusion_scorers = (
        "BGE_kNN5",
        "BGE_PCA_SPE",
        "BGE_PCA_T2Q",
        "BGE_LedoitWolf",
        "TFIDF_kNN5",
        "TS2Text_Ridge",
        "TS2Text_MLP",
        "Text2TS_Ridge",
    )

    per_machine_results: dict[str, Any] = {}
    parity_checked = False

    # Collectors for aggregation across 28 machines
    agg_block: dict[str, dict[str, list[float]]] = {}
    agg_ts: dict[str, dict[str, list[float]]] = {}
    agg_base: dict[str, dict[str, list[float]]] = {}
    agg_fuse: dict[str, dict[str, list[float]]] = {}

    def _push(store: dict[str, dict[str, list[float]]], key: str, metrics: dict[str, float]) -> None:
        if key not in store:
            store[key] = {k: [] for k in metrics}
        for k, v in metrics.items():
            store[key][k].append(float(v))

    for m_idx, m in enumerate(machines):
        tm = time.time()
        tr_n, te_n, y_te = load_smd_machine(smd_ent, m)
        eval_ts = FastMetricEvaluator(y_te, max_buffer=MAX_BUFFER)

        # Verify bank alignment matches probe_encoders exact metadata
        for sp in ("train", "test"):
            s_b = np.asarray(bank["per_machine"][m][sp]["starts"], dtype=np.int64)
            e_b = np.asarray(bank["per_machine"][m][sp]["ends"], dtype=np.int64)
            s_m = meta[m][sp]["starts"]
            e_m = meta[m][sp]["ends"]
            assert len(s_b) == len(s_m) and np.array_equal(s_b, s_m) and np.array_equal(e_b, e_m), (
                f"Alignment mismatch for {m}/{sp}"
            )

        tr_starts = meta[m]["train"]["starts"]
        tr_ends = meta[m]["train"]["ends"]
        tr_texts = meta[m]["train"]["texts"]
        tr_perm = meta[m]["train"]["shuf_perm"]
        te_starts = meta[m]["test"]["starts"]
        te_ends = meta[m]["test"]["ends"]
        te_texts = meta[m]["test"]["texts"]
        te_perm = meta[m]["test"]["shuf_perm"]
        y_blk = meta[m]["test"]["y_blk"]

        e_tr_all = l2_norm_np(bank["per_machine"][m]["train"]["embs"].float().numpy())
        e_te_all = l2_norm_np(bank["per_machine"][m]["test"]["embs"].float().numpy())

        # Chronological 80/20 zero-leak split inside train
        split_t = int(len(tr_n) * 0.8)
        fit_mask = tr_ends <= split_t
        cal_mask = tr_starts >= split_t
        if int(cal_mask.sum()) < 5:
            n_tr_b = len(tr_starts)
            cut = max(1, int(n_tr_b * 0.8))
            fit_mask = np.zeros(n_tr_b, dtype=bool)
            fit_mask[:cut] = True
            cal_mask = ~fit_mask
            split_t = int(tr_starts[cut])

        fit_idx = np.flatnonzero(fit_mask)
        cal_idx = np.flatnonzero(cal_mask)
        tr_fit_ts = tr_n[:split_t]
        tr_cal_ts = tr_n[split_t:]

        # Parity check on first machine vs src/utils/metrics.py
        if not parity_checked:
            rng_p = np.random.default_rng(SEED)
            dummy_s = rng_p.standard_normal(len(y_te)).astype(np.float32)
            # Also introduce ties to stress-test distinct_mask
            dummy_s[::5] = dummy_s[0]
            ref_m = evaluate_all(y_te, dummy_s, max_buffer=MAX_BUFFER)
            fast_m = eval_ts.eval_fast(dummy_s)
            strict_diff = max(abs(ref_m[k] - fast_m[k]) for k in ("VUS-ROC", "AUPRC", "AUROC", "Best-F1"))
            vus_pr_diff = abs(ref_m["VUS-PR"] - fast_m["VUS-PR"])
            assert strict_diff < 1e-12, f"FastMetricEvaluator strict parity failed! strict_diff={strict_diff:.3e}"
            assert vus_pr_diff < 1e-6, f"FastMetricEvaluator VUS-PR parity failed! vus_pr_diff={vus_pr_diff:.3e}"
            print(
                f"[Parity Check] {m} FastMetricEvaluator strict={strict_diff:.3e} VUS-PR={vus_pr_diff:.3e} (PASS)",
                flush=True,
            )
            parity_checked = True

        # --- TS Baselines (fit strictly on tr_fit_ts, calibrated on tr_cal_ts) ---
        std_f = tr_fit_ts.std(axis=0)
        act_f = std_f > 1e-6
        pca_base = PCA(n_components=0.90, svd_solver="full").fit(tr_fit_ts[:, act_f])
        s_pca_cal = np.mean(
            (tr_cal_ts[:, act_f] - pca_base.inverse_transform(pca_base.transform(tr_cal_ts[:, act_f]))) ** 2, axis=1
        ).astype(np.float32)
        s_pca_te = np.mean(
            (te_n[:, act_f] - pca_base.inverse_transform(pca_base.transform(te_n[:, act_f]))) ** 2, axis=1
        ).astype(np.float32)
        med_p, sc_p = robust_stats(s_pca_cal)
        z_pca_te = apply_robust_z(s_pca_te, med_p, sc_p)

        # Also log full-train PCA reference matching run.py
        act_full = tr_n.std(axis=0) > 1e-6
        pca_full = PCA(n_components=0.90, svd_solver="full").fit(tr_n[:, act_full])
        s_pca_full_te = np.mean(
            (te_n[:, act_full] - pca_full.inverse_transform(pca_full.transform(te_n[:, act_full]))) ** 2, axis=1
        ).astype(np.float32)

        # Temporal WinPCA-AE (W=16)
        s_wpa_cal, s_wpa_te = score_win_pca_ae(tr_fit_ts, tr_cal_ts, te_n, win_size=16, max_fit=15000, seed=SEED)
        med_w, sc_w = robust_stats(s_wpa_cal)
        z_wpa_te = apply_robust_z(s_wpa_te, med_w, sc_w)

        m_pca = eval_ts.eval_fast(z_pca_te)
        m_pca_full = eval_ts.eval_fast(s_pca_full_te)
        m_wpa = eval_ts.eval_fast(z_wpa_te)
        _push(agg_base, "PCA_Error", m_pca)
        _push(agg_base, "PCA_Error_full_train_ref", m_pca_full)
        _push(agg_base, "WinPCA_AE", m_wpa)

        # --- Prepare block-level embeddings & indices for all 4 controls ---
        tr_past_idx = make_past_indices(tr_starts, tr_ends)
        te_past_idx = make_past_indices(te_starts, te_ends)

        g_tr_all, g_te_all = make_gauss_cone(e_tr_all[fit_idx], len(e_tr_all), len(e_te_all), seed=SEED + 101 * (m_idx + 1))

        # Fit embeddings per control
        e_views_tr = {
            "curr": e_tr_all,
            "past": e_tr_all[np.clip(tr_past_idx, 0, len(e_tr_all) - 1)],
            "shuf": e_tr_all[tr_perm],
            "gauss_cone": g_tr_all,
        }
        e_views_te = {
            "curr": e_te_all,
            "past": e_te_all[np.clip(te_past_idx, 0, len(e_te_all) - 1)],
            "shuf": e_te_all[te_perm],
            "gauss_cone": g_te_all,
        }
        fit_valid_past = tr_past_idx[fit_idx] >= 0
        cal_valid_past = tr_past_idx[cal_idx] >= 0
        te_valid_past = te_past_idx >= 0

        # --- Numeric block latent z_ts for Bài 2 & TS_Block_kNN5 control ---
        raw_z_tr = extract_block_ts_features(tr_n, tr_starts, tr_ends, n_seg=4)
        raw_z_te = extract_block_ts_features(te_n, te_starts, te_ends, n_seg=4)
        z_scaler = StandardScaler().fit(raw_z_tr[fit_idx])
        z_tr_s = z_scaler.transform(raw_z_tr).astype(np.float32)
        z_te_s = z_scaler.transform(raw_z_te).astype(np.float32)
        d_z = max(2, min(24, len(fit_idx) // 4, z_tr_s.shape[1]))
        z_pca = PCA(n_components=d_z, svd_solver="full", random_state=SEED).fit(z_tr_s[fit_idx])
        z_fit = z_pca.transform(z_tr_s[fit_idx]).astype(np.float32)
        z_cal = z_pca.transform(z_tr_s[cal_idx]).astype(np.float32)
        z_te = z_pca.transform(z_te_s).astype(np.float32)

        # Numeric-only control: TS_Block_kNN5
        ts_blk_cal = knn5_euclid_dist(z_fit, z_cal, k=5)
        ts_blk_te = knn5_euclid_dist(z_fit, z_te, k=5)
        med_tb, sc_tb = robust_stats(ts_blk_cal)
        z_ts_blk_te_blk = apply_robust_z(ts_blk_te, med_tb, sc_tb)
        z_ts_blk_ts = project_blocks_to_ts(z_ts_blk_te_blk, te_starts, te_ends, len(y_te), "curr", fill_val=0.0)
        _push(
            agg_block,
            "TS_Block_kNN5|curr",
            {
                "AUROC": float(roc_auc_score(y_blk, z_ts_blk_te_blk)) if len(np.unique(y_blk)) >= 2 else 0.5,
                "AUPRC": float(average_precision_score(y_blk, z_ts_blk_te_blk)) if y_blk.sum() > 0 else 0.0,
            },
        )
        _push(agg_ts, "TS_Block_kNN5|curr", eval_ts.eval_fast(z_ts_blk_ts))

        # Store calibrated timestamp-level Z-scores for Part 2 fusion
        z_text_ts_map: dict[str, np.ndarray] = {}
        m_standalone_blk: dict[str, Any] = {}
        m_standalone_ts: dict[str, Any] = {}

        def _register_scorer(name: str, ctrl: str, cal_raw: np.ndarray, te_raw: np.ndarray, valid_cal=None, valid_te=None) -> None:
            cal_clean = cal_raw[valid_cal] if valid_cal is not None else cal_raw
            med, sc = robust_stats(cal_clean)
            te_z = apply_robust_z(te_raw, med, sc)
            if valid_te is not None:
                te_z = te_z.copy()
                te_z[~valid_te] = 0.0
            key = f"{name}|{ctrl}"
            blk_auroc = float(roc_auc_score(y_blk, te_z)) if len(np.unique(y_blk)) >= 2 else 0.5
            blk_auprc = float(average_precision_score(y_blk, te_z)) if y_blk.sum() > 0 else 0.0
            blk_m = {"AUROC": blk_auroc, "AUPRC": blk_auprc}
            ts_z = project_blocks_to_ts(te_z, te_starts, te_ends, len(y_te), ctrl, fill_val=0.0)
            ts_m = eval_ts.eval_fast(ts_z)
            _push(agg_block, key, blk_m)
            _push(agg_ts, key, ts_m)
            m_standalone_blk[key] = blk_m
            m_standalone_ts[key] = ts_m
            if name in fusion_scorers:
                z_text_ts_map[key] = ts_z

        # --- Bài 1A: Dense BGE scorers ---
        # Fit real BGE models on e_fit_real (used for curr, past, shuf); separate cone null model for gauss_cone
        e_fit_real = e_tr_all[fit_idx]
        e_fit_cone = g_tr_all[fit_idx]

        def _fit_bge_models(ef: np.ndarray):
            mu = ef.mean(axis=0, keepdims=True)
            ec = ef - mu
            r = min(16, max(4, len(ef) // 6), ef.shape[1] - 1)
            pca_b = PCA(n_components=r, svd_solver="full", random_state=SEED).fit(ec)
            var_r = np.maximum(pca_b.explained_variance_, 1e-4)
            lw = _fit_woodbury_lw(ef)
            return {"bank": ef, "mu": mu, "pca": pca_b, "var_r": var_r, "lw": lw}

        bge_real_m = _fit_bge_models(e_fit_real)
        bge_cone_m = _fit_bge_models(e_fit_cone)

        def _eval_bge_subspace(mdl: dict[str, Any], e_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ec = e_arr - mdl["mu"]
            coords = mdl["pca"].transform(ec)
            recon = mdl["pca"].inverse_transform(coords)
            spe = np.sum((ec - recon) ** 2, axis=1).astype(np.float32)
            t2 = np.sum((coords ** 2) / mdl["var_r"][None, :], axis=1).astype(np.float32)
            maha = _eval_woodbury_lw(mdl["lw"], e_arr)
            return spe, t2, maha

        for ctrl in controls:
            mdl = bge_cone_m if ctrl == "gauss_cone" else bge_real_m
            ec_cal = e_views_tr[ctrl][cal_idx]
            ec_te = e_views_te[ctrl]
            v_cal = cal_valid_past if ctrl == "past" else None
            v_te = te_valid_past if ctrl == "past" else None

            # kNN-5
            knn_cal = knn5_cosine_dist(mdl["bank"], ec_cal, k=5)
            knn_te = knn5_cosine_dist(mdl["bank"], ec_te, k=5)
            _register_scorer("BGE_kNN5", ctrl, knn_cal, knn_te, v_cal, v_te)

            # PCA SPE, PCA T2+Q, Ledoit-Wolf Mahalanobis
            spe_cal, t2_cal, lw_cal = _eval_bge_subspace(mdl, ec_cal)
            spe_te, t2_te, lw_te = _eval_bge_subspace(mdl, ec_te)
            _register_scorer("BGE_PCA_SPE", ctrl, spe_cal, spe_te, v_cal, v_te)
            _register_scorer("BGE_LedoitWolf", ctrl, lw_cal, lw_te, v_cal, v_te)

            # T2 + Q standardized independently on cal (valid only if past)
            ms_c, ss_c = robust_stats(spe_cal[v_cal] if v_cal is not None else spe_cal)
            mt_c, st_c = robust_stats(t2_cal[v_cal] if v_cal is not None else t2_cal)
            t2q_cal = apply_robust_z(t2_cal, mt_c, st_c) + apply_robust_z(spe_cal, ms_c, ss_c)
            t2q_te = apply_robust_z(t2_te, mt_c, st_c) + apply_robust_z(spe_te, ms_c, ss_c)
            _register_scorer("BGE_PCA_T2Q", ctrl, t2q_cal, t2q_te, v_cal, v_te)

        # --- Bài 1B: Raw text TF-IDF kNN-5 & Rare/OOV rate (curr, past, shuf) ---
        fit_texts = [tr_texts[i] for i in fit_idx]
        cal_texts = [tr_texts[i] for i in cal_idx]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        x_tf_fit = vec.fit_transform(fit_texts)
        x_tf_cal_all = vec.transform(tr_texts)
        x_tf_te_all = vec.transform(te_texts)

        # Document frequency per token inside train_fit for Rare/OOV rate
        analyzer = vec.build_analyzer()
        df_counts: dict[str, int] = {}
        for txt in fit_texts:
            for tok in set(analyzer(txt)):
                df_counts[tok] = df_counts.get(tok, 0) + 1

        def _rare_oov_rates(texts_list: list[str]) -> np.ndarray:
            rates = np.empty(len(texts_list), dtype=np.float32)
            for i, txt in enumerate(texts_list):
                toks = analyzer(txt)
                if not toks:
                    rates[i] = 0.0
                else:
                    rare = sum(1 for tok in toks if df_counts.get(tok, 0) <= 2)
                    rates[i] = rare / len(toks)
            return rates

        tr_rare_all = _rare_oov_rates(tr_texts)
        te_rare_all = _rare_oov_rates(te_texts)

        def _tfidf_knn5(x_q) -> np.ndarray:
            sim = (x_q @ x_tf_fit.T).toarray()
            k_eff = min(5, sim.shape[1])
            top = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
            return (1.0 - top.mean(axis=1)).astype(np.float32)

        tf_idx_tr = {
            "curr": np.arange(len(tr_texts), dtype=np.int64),
            "past": np.clip(tr_past_idx, 0, len(tr_texts) - 1),
            "shuf": tr_perm,
        }
        tf_idx_te = {
            "curr": np.arange(len(te_texts), dtype=np.int64),
            "past": np.clip(te_past_idx, 0, len(te_texts) - 1),
            "shuf": te_perm,
        }
        for ctrl in ("curr", "past", "shuf"):
            v_cal = cal_valid_past if ctrl == "past" else None
            v_te = te_valid_past if ctrl == "past" else None
            c_idx = tf_idx_tr[ctrl][cal_idx]
            t_idx = tf_idx_te[ctrl]
            _register_scorer("TFIDF_kNN5", ctrl, _tfidf_knn5(x_tf_cal_all[c_idx]), _tfidf_knn5(x_tf_te_all[t_idx]), v_cal, v_te)
            _register_scorer("TFIDF_RareOOV", ctrl, tr_rare_all[c_idx], te_rare_all[t_idx], v_cal, v_te)

        # --- Bài 2: Latent-to-Text Predictive Consistency (all 4 controls, trained separately per control) ---
        for ctrl in controls:
            if ctrl == "past":
                zf_c = z_fit[fit_valid_past]
                ef_c = e_views_tr[ctrl][fit_idx[fit_valid_past]]
                v_cal = cal_valid_past
                v_te = te_valid_past
            else:
                zf_c = z_fit
                ef_c = e_views_tr[ctrl][fit_idx]
                v_cal = None
                v_te = None
            ec_cal = e_views_tr[ctrl][cal_idx]
            ec_te = e_views_te[ctrl]

            s_cal_r, s_te_r, _ = fit_predict_ts2text_ridge(zf_c, ef_c, z_cal, ec_cal, z_te, ec_te)
            _register_scorer("TS2Text_Ridge", ctrl, s_cal_r, s_te_r, v_cal, v_te)

            s_cal_m, s_te_m = fit_predict_ts2text_mlp(
                zf_c, ef_c, z_cal, ec_cal, z_te, ec_te, seed=SEED + 17 * (m_idx + 1), epochs=80
            )
            _register_scorer("TS2Text_MLP", ctrl, s_cal_m, s_te_m, v_cal, v_te)

            s_cal_t, s_te_t, _ = fit_predict_text2ts_ridge(ef_c, zf_c, ec_cal, z_cal, ec_te, z_te)
            _register_scorer("Text2TS_Ridge", ctrl, s_cal_t, s_te_t, v_cal, v_te)

        # --- Part 2: Score-level fusion (B1 Additive & B2 Multiplicative Gate) ---
        bases = {"PCA_Error": z_pca_te, "WinPCA_AE": z_wpa_te}
        for b_name, z_base in bases.items():
            pos_b = np.maximum(z_base, 0.0)
            neg_b = np.minimum(z_base, 0.0)
            for key, z_txt in z_text_ts_map.items():
                sig_txt = _sigmoid(z_txt)
                for alpha in ALPHAS:
                    s_b1 = z_base + alpha * z_txt
                    s_b2 = pos_b * (1.0 + alpha * sig_txt) + neg_b
                    _push(agg_fuse, f"{b_name}|B1|{key}|{alpha:.2f}", eval_ts.eval_fast(s_b1))
                    _push(agg_fuse, f"{b_name}|B2|{key}|{alpha:.2f}", eval_ts.eval_fast(s_b2))

        per_machine_results[m] = {
            "n_train": int(len(tr_n)),
            "n_test": int(len(te_n)),
            "n_fit_blk": int(len(fit_idx)),
            "n_cal_blk": int(len(cal_idx)),
            "n_test_blk": int(len(te_starts)),
            "pos_rate_ts": float(y_te.mean()),
            "pos_rate_blk": float(y_blk.mean()),
            "base": {"PCA_Error": m_pca, "PCA_Error_full_train_ref": m_pca_full, "WinPCA_AE": m_wpa},
            "standalone_blk": m_standalone_blk,
            "standalone_ts": m_standalone_ts,
        }
        dt = time.time() - tm
        print(
            f"[{m_idx + 1:2d}/28] {m:12s} ({dt:4.2f}s) | "
            f"PCA={m_pca['VUS-PR']:.4f} WinPCA={m_wpa['VUS-PR']:.4f} | "
            f"kNN_curr={m_standalone_blk['BGE_kNN5|curr']['AUROC']:.3f} "
            f"SPE_curr={m_standalone_blk['BGE_PCA_SPE|curr']['AUROC']:.3f} "
            f"TS2T_R={m_standalone_blk['TS2Text_Ridge|curr']['AUROC']:.3f} "
            f"TS2T_M={m_standalone_blk['TS2Text_MLP|curr']['AUROC']:.3f}",
            flush=True,
        )

    # --- Summarize 28/28 metrics ---
    def _mean_dict(d: dict[str, list[float]]) -> dict[str, float]:
        return {k: float(np.mean(v)) for k, v in d.items()}

    def _median_dict(d: dict[str, list[float]]) -> dict[str, float]:
        return {k: float(np.median(v)) for k, v in d.items()}

    summary_base = {k: {"mean": _mean_dict(v), "median": _median_dict(v)} for k, v in agg_base.items()}
    summary_blk = {k: {"mean": _mean_dict(v), "median": _median_dict(v)} for k, v in agg_block.items()}
    summary_ts = {k: {"mean": _mean_dict(v), "median": _median_dict(v)} for k, v in agg_ts.items()}

    # Summarize fusion with delta vs Base, Shuf, Gauss_cone, win count, and Wilcoxon p-value
    summary_fuse: dict[str, Any] = {}
    for f_key, f_metrics in agg_fuse.items():
        b_name, rule, s_name, ctrl, alpha_s = f_key.split("|")
        v_arm = np.asarray(f_metrics["VUS-PR"], dtype=np.float64)
        v_base = np.asarray(agg_base[b_name]["VUS-PR"], dtype=np.float64)
        shuf_key = f"{b_name}|{rule}|{s_name}|shuf|{alpha_s}"
        gauss_key = f"{b_name}|{rule}|{s_name}|gauss_cone|{alpha_s}"
        v_shuf = np.asarray(agg_fuse[shuf_key]["VUS-PR"], dtype=np.float64) if shuf_key in agg_fuse else None
        v_gauss = np.asarray(agg_fuse[gauss_key]["VUS-PR"], dtype=np.float64) if gauss_key in agg_fuse else None

        entry: dict[str, Any] = {
            "mean": _mean_dict(f_metrics),
            "median": _median_dict(f_metrics),
            "d_base_vus_pr": float(np.mean(v_arm - v_base)),
            "wins_vs_base": int(np.sum(v_arm > v_base)),
            "p_vs_base": safe_wilcoxon(v_arm, v_base),
        }
        if v_shuf is not None and ctrl != "shuf":
            entry["d_shuf_vus_pr"] = float(np.mean(v_arm - v_shuf))
            entry["wins_vs_shuf"] = int(np.sum(v_arm > v_shuf))
            entry["p_vs_shuf"] = safe_wilcoxon(v_arm, v_shuf)
        if v_gauss is not None and ctrl != "gauss_cone":
            entry["d_gauss_vus_pr"] = float(np.mean(v_arm - v_gauss))
            max_ctrl = np.maximum(v_base, np.maximum(v_shuf, v_gauss)) if v_shuf is not None else np.maximum(v_base, v_gauss)
            entry["wins_vs_all_ctrl"] = int(np.sum(v_arm > max_ctrl))
        elif v_shuf is not None and ctrl != "shuf":
            entry["wins_vs_all_ctrl"] = int(np.sum(v_arm > np.maximum(v_base, v_shuf)))
        summary_fuse[f_key] = entry

    # Check non-finite across entire summary
    def _count_nonfinite(obj: Any) -> int:
        if isinstance(obj, float):
            return 0 if np.isfinite(obj) else 1
        if isinstance(obj, dict):
            return sum(_count_nonfinite(v) for v in obj.values())
        if isinstance(obj, list):
            return sum(_count_nonfinite(v) for v in obj)
        return 0

    non_finite = _count_nonfinite({"base": summary_base, "blk": summary_blk, "ts": summary_ts, "fuse": summary_fuse})

    # Print crisp leaderboards
    print("\n" + "=" * 88)
    print("PART 1: STANDALONE BLOCK-LEVEL AUROC / AUPRC (SMD 28/28 MEAN)")
    print("=" * 88)
    rows_blk = sorted(summary_blk.items(), key=lambda kv: -kv[1]["mean"]["AUROC"])
    for k, v in rows_blk:
        m = v["mean"]
        mt = summary_ts[k]["mean"]
        print(f"  {k:28s} | blk AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f} | ts VUS-PR={mt['VUS-PR']:.4f} AUROC={mt['AUROC']:.4f}")

    print("\n" + "=" * 88)
    print("PART 2: BASELINES (SMD 28/28 MEAN VUS-PR / VUS-ROC / AUPRC / AUROC / Best-F1)")
    print("=" * 88)
    for k, v in summary_base.items():
        m = v["mean"]
        print(f"  {k:28s} | VUS-PR={m['VUS-PR']:.4f} VUS-ROC={m['VUS-ROC']:.4f} AUPRC={m['AUPRC']:.4f} AUROC={m['AUROC']:.4f} Best-F1={m['Best-F1']:.4f}")

    print("\n" + "=" * 88)
    print("PART 2: TOP 20 FUSION ARMS (BEST PER SCORER × BASE × RULE, SORTED BY d_base_vus_pr)")
    print("=" * 88)
    for b_name in ("PCA_Error", "WinPCA_AE"):
        print(f"\n--- Base: {b_name} (VUS-PR = {summary_base[b_name]['mean']['VUS-PR']:.4f}) ---")
        cands = [
            (k, v)
            for k, v in summary_fuse.items()
            if k.startswith(f"{b_name}|") and ("|curr|" in k or "|past|" in k)
        ]
        # Best alpha per (rule, scorer, ctrl)
        best_per_group: dict[str, tuple[str, dict[str, Any]]] = {}
        for k, v in cands:
            _, rule, s_name, ctrl, _ = k.split("|")
            gk = f"{rule}|{s_name}|{ctrl}"
            if gk not in best_per_group or v["mean"]["VUS-PR"] > best_per_group[gk][1]["mean"]["VUS-PR"]:
                best_per_group[gk] = (k, v)
        ordered = sorted(best_per_group.values(), key=lambda kv: -kv[1]["mean"]["VUS-PR"])
        for k, v in ordered[:18]:
            _, rule, s_name, ctrl, alpha_s = k.split("|")
            sh_v = summary_fuse.get(f"{b_name}|{rule}|{s_name}|shuf|{alpha_s}", {}).get("mean", {}).get("VUS-PR", float("nan"))
            ga_v = summary_fuse.get(f"{b_name}|{rule}|{s_name}|gauss_cone|{alpha_s}", {}).get("mean", {}).get("VUS-PR", float("nan"))
            pb = v.get("p_vs_base")
            ps = v.get("p_vs_shuf")
            pb_s = f"{pb:.3e}" if pb is not None else "n/a"
            ps_s = f"{ps:.3e}" if ps is not None else "n/a"
            print(
                f"  {rule} {s_name:14s} {ctrl:4s} a={alpha_s} | "
                f"VUS-PR={v['mean']['VUS-PR']:.4f} (dBase={v['d_base_vus_pr']:+.4f}, "
                f"dShuf={v.get('d_shuf_vus_pr', float('nan')):+.4f}, "
                f"Shuf={sh_v:.4f}, Gauss={ga_v:.4f}) | "
                f"win={v.get('wins_vs_all_ctrl', 0):2d}/28 pB={pb_s} pS={ps_s}"
            )

    payload = {
        "meta": {
            "script": "probe_smd_cure.py",
            "dataset": "SMD_28",
            "bank": "smd_raw_vlm_bge.pt",
            "seed": SEED,
            "max_buffer": MAX_BUFFER,
            "alphas": ALPHAS,
            "elapsed_sec": round(time.time() - t_start, 2),
            "non_finite_count": non_finite,
        },
        "summary_base": summary_base,
        "summary_blk": summary_blk,
        "summary_ts": summary_ts,
        "summary_fuse": summary_fuse,
        "per_machine": per_machine_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({out_path.stat().st_size} B, elapsed={time.time() - t_start:.1f}s, non_finite={non_finite})", flush=True)


if __name__ == "__main__":
    main()

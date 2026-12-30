#!/usr/bin/env python3
"""Blind-backbone (50-80 epochs) + post-decoder Dual B2 Multiplicative Gate eval.

Evaluates 6 text-blind backbones (PCA_Error, WinPCA_AE, ConvTSAE_recon, STREAM-VAE,
MSCAD, CrossAD) on BOTH PSM and SMD 28/28 with strict chronological 80/20 zero-leak splits,
UNCLIPPED Z_base calibration, and 14 pre-registered gate arms comparing:
  - raw (no gate)
  - B2(TS_Block_kNN5) (pure numeric 200-step block control, 0 text/VLM)
  - B2(BGE_kNN5|curr) (acausal diagnostic, alpha in {0.2, 0.5, 1.0})
  - B2(BGE_kNN5|past / shuf / gauss_cone)
  - Dual B2(TS_Block_kNN5, BGE_kNN5|curr) (alpha_ts=0.5, alpha_txt in {0.2, 0.5, 1.0})
  - Dual B2(TS_Block_kNN5, past / shuf / gauss_cone)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.distributions import Normal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from probe_encoders import l2_norm_np, resolve_smd_entities_dir
from probe_smd_cure import (
    FastMetricEvaluator,
    extract_block_ts_features,
    knn5_cosine_dist,
    knn5_euclid_dist,
    make_gauss_cone,
    make_past_indices,
    project_blocks_to_ts,
    robust_stats,
    safe_wilcoxon,
    score_win_pca_ae,
)
from run_multidataset import _resolve_data_root, load_psm
from src.backbones.conv_ae import ConvTSAE
from src.backbones.crossad_sfa import CrossADSFA
from src.backbones.mscad_sfa import MSCADSFA
from src.backbones.streamvae_sfa import (
    StreamVAESFA,
    streamvae_loss,
    update_controlvae_beta,
)
from src.utils.data_smd import align_recon_scores, load_smd_machine
from src.utils.metrics import channel_error_scale, log_channel_scores

METRICS = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "Best-F1")
GATE_ARMS = (
    "raw",
    "b2_ts_0.5",
    "b2_bge_curr_0.2",
    "b2_bge_curr_0.5",
    "b2_bge_curr_1.0",
    "b2_bge_past_0.5",
    "b2_shuf_0.5",
    "b2_gauss_0.5",
    "dual_ts_bge_0.5_0.2",
    "dual_ts_bge_0.5_0.5",
    "dual_ts_bge_0.5_1.0",
    "dual_ts_past_0.5_0.5",
    "dual_ts_shuf_0.5_0.5",
    "dual_ts_gauss_0.5_0.5",
)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _sync_file(src: Path, sync_dir: Path | None) -> None:
    if sync_dir is None:
        return
    try:
        sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, sync_dir / src.name)
    except Exception as exc:
        _log(f"WARNING: Drive sync failed for {src.name}: {exc}")


def _build_gate_signals(
    train_n: np.ndarray,
    test_n: np.ndarray,
    bank_entry: dict[str, dict[str, Any]],
    split_t: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Compute zero-leak timestamp-level gate Z-scores strictly fit on ends <= split_t."""
    tr_s = np.asarray(bank_entry["train"]["starts"], dtype=np.int64)
    tr_e = np.asarray(bank_entry["train"]["ends"], dtype=np.int64)
    tr_p = np.asarray(bank_entry["train"]["shuf_perm"], dtype=np.int64)
    e_tr = l2_norm_np(bank_entry["train"]["embs"].float().numpy())

    te_s = np.asarray(bank_entry["test"]["starts"], dtype=np.int64)
    te_e = np.asarray(bank_entry["test"]["ends"], dtype=np.int64)
    te_p = np.asarray(bank_entry["test"]["shuf_perm"], dtype=np.int64)
    e_te = l2_norm_np(bank_entry["test"]["embs"].float().numpy())

    fit_m = tr_e <= split_t
    cal_m = tr_s >= split_t
    if int(cal_m.sum()) < 5:
        cut = max(1, int(len(tr_s) * 0.8))
        fit_m = np.zeros(len(tr_s), dtype=bool)
        fit_m[:cut] = True
        cal_m = ~fit_m

    tr_pi = make_past_indices(tr_s, tr_e)
    te_pi = make_past_indices(te_s, te_e)
    g_tr, g_te = make_gauss_cone(e_tr[fit_m], len(e_tr), len(e_te), seed=seed)

    def _cal_z(cal_d: np.ndarray, te_d: np.ndarray, vc=None, vt=None) -> np.ndarray:
        med, sc = robust_stats(cal_d[vc] if vc is not None else cal_d)
        z = np.clip((te_d - med) / sc, -5.0, 50.0).astype(np.float32)
        if vt is not None:
            z[~vt] = 0.0
        return z

    out: dict[str, np.ndarray] = {}
    te_len = len(test_n)

    # BGE controls
    for ctrl in ("curr", "past", "shuf", "gauss"):
        if ctrl == "gauss":
            bank_vec, q_c, q_t, vc, vt = g_tr[fit_m], g_tr[cal_m], g_te, None, None
        else:
            bank_vec = e_tr[fit_m]
            if ctrl == "curr":
                q_c, q_t, vc, vt = e_tr[cal_m], e_te, None, None
            elif ctrl == "past":
                q_c = e_tr[np.clip(tr_pi[cal_m], 0, len(e_tr) - 1)]
                q_t = e_te[np.clip(te_pi, 0, len(e_te) - 1)]
                vc, vt = tr_pi[cal_m] >= 0, te_pi >= 0
            else:
                q_c, q_t, vc, vt = e_tr[tr_p[cal_m]], e_te[te_p], None, None
        dc = knn5_cosine_dist(bank_vec, q_c, k=5)
        dt_s = knn5_cosine_dist(bank_vec, q_t, k=5)
        z_blk = _cal_z(dc, dt_s, vc, vt)
        out[ctrl] = project_blocks_to_ts(z_blk, te_s, te_e, te_len, "past" if ctrl == "past" else "curr", 0.0)

    # Pure numeric 200-step block control: TS_Block_kNN5 (0 text, 0 VLM)
    rz_tr = extract_block_ts_features(train_n, tr_s, tr_e, n_seg=4)
    rz_te = extract_block_ts_features(test_n, te_s, te_e, n_seg=4)
    scaler = StandardScaler().fit(rz_tr[fit_m])
    rz_tr_s = scaler.transform(rz_tr).astype(np.float32)
    rz_te_s = scaler.transform(rz_te).astype(np.float32)
    d_z = max(2, min(24, int(fit_m.sum()) // 4, rz_tr_s.shape[1]))
    z_pca = PCA(n_components=d_z, svd_solver="full", random_state=seed).fit(rz_tr_s[fit_m])
    zf = z_pca.transform(rz_tr_s[fit_m]).astype(np.float32)
    zc = z_pca.transform(rz_tr_s[cal_m]).astype(np.float32)
    zt = z_pca.transform(rz_te_s).astype(np.float32)
    dc_ts = knn5_euclid_dist(zf, zc, k=5)
    dt_ts = knn5_euclid_dist(zf, zt, k=5)
    z_ts_blk = _cal_z(dc_ts, dt_ts)
    out["ts"] = project_blocks_to_ts(z_ts_blk, te_s, te_e, te_len, "curr", 0.0)
    return out


def _apply_gate_arms(
    ev: FastMetricEvaluator,
    s_cal: np.ndarray,
    s_test: np.ndarray,
    gates: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute UNCLIPPED Z_base and evaluate all 14 pre-registered gate arms."""
    med_b, sc_b = robust_stats(s_cal)
    z_base = np.nan_to_num((s_test.astype(np.float64) - med_b) / sc_b, nan=0.0, posinf=1e6, neginf=-1e6)
    pos = np.maximum(z_base, 0.0)
    neg = np.minimum(z_base, 0.0)

    s_ts = _sigmoid(gates["ts"])
    s_curr = _sigmoid(gates["curr"])
    s_past = _sigmoid(gates["past"])
    s_shuf = _sigmoid(gates["shuf"])
    s_gauss = _sigmoid(gates["gauss"])

    scored: dict[str, np.ndarray] = {
        "raw": z_base,
        "b2_ts_0.5": pos * (1.0 + 0.5 * s_ts) + neg,
        "b2_bge_curr_0.2": pos * (1.0 + 0.2 * s_curr) + neg,
        "b2_bge_curr_0.5": pos * (1.0 + 0.5 * s_curr) + neg,
        "b2_bge_curr_1.0": pos * (1.0 + 1.0 * s_curr) + neg,
        "b2_bge_past_0.5": pos * (1.0 + 0.5 * s_past) + neg,
        "b2_shuf_0.5": pos * (1.0 + 0.5 * s_shuf) + neg,
        "b2_gauss_0.5": pos * (1.0 + 0.5 * s_gauss) + neg,
        "dual_ts_bge_0.5_0.2": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.2 * s_curr) + neg,
        "dual_ts_bge_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_curr) + neg,
        "dual_ts_bge_0.5_1.0": pos * (1.0 + 0.5 * s_ts) * (1.0 + 1.0 * s_curr) + neg,
        "dual_ts_past_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_past) + neg,
        "dual_ts_shuf_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_shuf) + neg,
        "dual_ts_gauss_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_gauss) + neg,
    }
    return {arm: ev.eval_fast(scored[arm]) for arm in GATE_ARMS}


def _log_pair(err_cal: np.ndarray, err_te: np.ndarray, n_cal: int, n_te: int, win_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Log-scored (cal, test) series from per-channel window errors [N, D], scaled by the cal error of each channel."""
    scale = channel_error_scale(err_cal)
    s_cal, s_te = log_channel_scores(err_cal, scale), log_channel_scores(err_te, scale)
    return align_recon_scores(s_cal, s_cal, n_cal, win_size)[0], align_recon_scores(s_te, s_te, n_te, win_size)[0]


def _score_pca(tr_fit: np.ndarray, tr_cal: np.ndarray, te_n: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    act = tr_fit.std(axis=0) > 1e-6
    pca = PCA(n_components=0.90, svd_solver="full").fit(tr_fit[:, act])
    err_cal = (tr_cal[:, act] - pca.inverse_transform(pca.transform(tr_cal[:, act]))) ** 2
    err_te = (te_n[:, act] - pca.inverse_transform(pca.transform(te_n[:, act]))) ** 2
    sc_cal = np.mean(err_cal, axis=1).astype(np.float32)
    sc_te = np.mean(err_te, axis=1).astype(np.float32)
    return {
        "primary": (sc_cal, sc_te),
        "log": _log_pair(err_cal, err_te, len(tr_cal), len(te_n), 1),
        "log_name": "pointwise_log",
        "primary_name": "pointwise_mse",
        "secondary": None,
        "secondary_name": None,
        "best_epoch": 0,
        "best_val": float(np.mean(sc_cal)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _score_winpca(tr_fit: np.ndarray, tr_cal: np.ndarray, te_n: np.ndarray, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    sc_cal, sc_te, log_cal, log_te = score_win_pca_ae(tr_fit, tr_cal, te_n, win_size=16, max_fit=15000, seed=seed, return_log=True)
    return {
        "primary": (sc_cal, sc_te),
        "log": (log_cal, log_te),
        "log_name": "endpoint_log",
        "primary_name": "endpoint_mse",
        "secondary": None,
        "secondary_name": None,
        "best_epoch": 0,
        "best_val": float(np.mean(sc_cal)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _train_conv(
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    win_size: int = 100,
    train_stride: int = 4,
) -> dict[str, Any]:
    _set_seed(seed)
    t0 = time.perf_counter()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    batch_size = 512 if device.type == "cuda" else 128

    d = tr_fit.shape[1]
    tr_s = torch.from_numpy(np.ascontiguousarray(tr_fit, dtype=np.float32)).to(device)
    ca_s = torch.from_numpy(np.ascontiguousarray(tr_cal, dtype=np.float32)).to(device)
    te_s = torch.from_numpy(np.ascontiguousarray(te_n, dtype=np.float32)).to(device)

    tr_ws = torch.arange(0, len(tr_fit) - win_size + 1, train_stride, device=device)
    ca_ws_tr = torch.arange(0, len(tr_cal) - win_size + 1, train_stride, device=device)
    ca_ws_ev = torch.arange(0, len(tr_cal) - win_size + 1, 1, device=device)
    te_ws_ev = torch.arange(0, len(te_n) - win_size + 1, 1, device=device)
    w_offs = torch.arange(win_size, device=device)

    model = ConvTSAE(
        in_channels=d,
        win_size=win_size,
        task="reconstruction",
        latent_channels=128,
        cond_dim=None,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    gen = torch.Generator(device=device).manual_seed(seed)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_ws), generator=gen, device=device)
        for st in range(0, len(perm), batch_size):
            ws = tr_ws[perm[st : st + batch_size]]
            xb = tr_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(xb)["pred"]
                loss = F.mse_loss(pred, xb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        va_sum = torch.zeros(1, device=device)
        va_n = 0
        with torch.inference_mode():
            for st in range(0, len(ca_ws_tr), batch_size * 2):
                ws = ca_ws_tr[st : st + batch_size * 2]
                xb = ca_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    vloss = F.mse_loss(model(xb)["pred"], xb)
                va_sum += vloss.float() * len(ws)
                va_n += len(ws)
        val_loss = float((va_sum / max(va_n, 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[ConvTSAE] Non-finite val_loss at ep {ep}")
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score(series_t: torch.Tensor, ws_all: torch.Tensor, total_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ep_c, wm_c, ch_c = [], [], []
        bs_ev = batch_size * 4
        with torch.inference_mode():
            for st in range(0, len(ws_all), bs_ev):
                ws = ws_all[st : st + bs_ev]
                xb = series_t[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = model(xb)["pred"]
                sq_ch = (pred.float() - xb.float()).pow(2)
                sq = sq_ch.mean(dim=-1)
                ch_c.append(sq_ch[:, -1].cpu().numpy())
                ep_c.append(sq[:, -1].cpu().numpy())
                wm_c.append(sq.mean(dim=-1).cpu().numpy())
        return (*align_recon_scores(np.concatenate(ep_c), np.concatenate(wm_c), total_len, win_size), np.concatenate(ch_c))

    ep_cal, wm_cal, ch_cal = _score(ca_s, ca_ws_ev, len(tr_cal))
    ep_te, wm_te, ch_te = _score(te_s, te_ws_ev, len(te_n))
    return {
        "primary": (ep_cal, ep_te),
        "log": _log_pair(ch_cal, ch_te, len(tr_cal), len(te_n), win_size),
        "log_name": "endpoint_log",
        "primary_name": "endpoint_mse",
        "secondary": (wm_cal, wm_te),
        "secondary_name": "win_mean_end",
        "best_epoch": best_ep,
        "best_val": best_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _train_streamvae(
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    win_size: int = 100,
    train_stride: int = 10,
) -> dict[str, Any]:
    _set_seed(seed)
    t0 = time.perf_counter()
    batch_size = 256 if device.type == "cuda" else 128
    d = tr_fit.shape[1]

    tr_s = torch.from_numpy(np.ascontiguousarray(tr_fit, dtype=np.float32)).to(device)
    ca_s = torch.from_numpy(np.ascontiguousarray(tr_cal, dtype=np.float32)).to(device)
    te_s = torch.from_numpy(np.ascontiguousarray(te_n, dtype=np.float32)).to(device)

    tr_ws = torch.arange(0, len(tr_fit) - win_size + 1, train_stride, device=device)
    ca_ws_tr = torch.arange(0, len(tr_cal) - win_size + 1, train_stride, device=device)
    ca_ws_ev = torch.arange(0, len(tr_cal) - win_size + 1, 1, device=device)
    te_ws_ev = torch.arange(0, len(te_n) - win_size + 1, 1, device=device)
    w_offs = torch.arange(win_size, device=device)

    model = StreamVAESFA(feats=d, win_size=win_size, latent_dim=64, hidden_dim=256, cond_dim=None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    gen = torch.Generator(device=device).manual_seed(seed)

    kl_ema: float | None = None
    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_ws), generator=gen, device=device)
        kl_sum = torch.zeros(1, device=device)
        n_b = 0
        for st in range(0, len(perm), batch_size):
            ws = tr_ws[perm[st : st + batch_size]]
            xb = tr_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss, _, kl = streamvae_loss(out, xb, beta=model.beta, event_l1_weight=1e-3)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            kl_sum += kl.detach()
            n_b += 1
        kl_ema = update_controlvae_beta(model, float((kl_sum / max(n_b, 1)).item()), kl_ema, target_kl=100.0)

        model.eval()
        va_nll_sum = torch.zeros(1, device=device)
        va_n = 0
        with torch.inference_mode():
            for st in range(0, len(ca_ws_tr), batch_size * 2):
                ws = ca_ws_tr[st : st + batch_size * 2]
                xb = ca_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                out = model(xb)
                _, vnll, _ = streamvae_loss(out, xb, beta=model.beta, event_l1_weight=1e-3)
                va_nll_sum += vnll * len(ws)
                va_n += len(ws)
        val_nll = float((va_nll_sum / max(va_n, 1)).item())
        if not math.isfinite(val_nll):
            raise RuntimeError(f"[STREAM-VAE] Non-finite val_nll at ep {ep}")
        if val_nll < best_val - 1e-6:
            best_val = val_nll
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score(series_t: torch.Tensor, ws_all: torch.Tensor, total_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ep_c, wm_c, ch_c = [], [], []
        bs_ev = batch_size * 4
        with torch.inference_mode():
            for st in range(0, len(ws_all), bs_ev):
                ws = ws_all[st : st + bs_ev]
                xb = series_t[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                out = model(xb)
                nll_pt = -Normal(out["rec_mu"], out["rec_std"]).log_prob(xb).mean(dim=-1)
                ch_c.append((out["rec_mu"] - xb).pow(2)[:, -1].cpu().numpy())
                ep_c.append(nll_pt[:, -1].cpu().numpy())
                wm_c.append(nll_pt.mean(dim=-1).cpu().numpy())
        return (*align_recon_scores(np.concatenate(ep_c), np.concatenate(wm_c), total_len, win_size), np.concatenate(ch_c))

    ep_cal, wm_cal, ch_cal = _score(ca_s, ca_ws_ev, len(tr_cal))
    ep_te, wm_te, ch_te = _score(te_s, te_ws_ev, len(te_n))
    return {
        "primary": (ep_cal, ep_te),
        "log": _log_pair(ch_cal, ch_te, len(tr_cal), len(te_n), win_size),
        "log_name": "endpoint_log",
        "primary_name": "endpoint_nll",
        "secondary": (wm_cal, wm_te),
        "secondary_name": "win_mean_end",
        "best_epoch": best_ep,
        "best_val": best_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _train_mscad(
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    train_stride: int,
    eval_stride: int = 2,
    win_size: int = 128,
) -> dict[str, Any]:
    _set_seed(seed)
    t0 = time.perf_counter()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    batch_size = 1024 if device.type == "cuda" else 64
    eval_bs = 2048 if device.type == "cuda" else 128
    n_ch = tr_fit.shape[1]

    tr_s = torch.from_numpy(np.ascontiguousarray(tr_fit, dtype=np.float32)).to(device)
    ca_s = torch.from_numpy(np.ascontiguousarray(tr_cal, dtype=np.float32)).to(device)
    te_s = torch.from_numpy(np.ascontiguousarray(te_n, dtype=np.float32)).to(device)

    n_tr_w = max(1, (len(tr_fit) - win_size) // train_stride + 1)
    n_ca_w_tr = max(1, (len(tr_cal) - win_size) // train_stride + 1)
    tr_ws_t = torch.arange(n_tr_w, device=device) * train_stride
    ca_ws_tr = torch.arange(n_ca_w_tr, device=device) * train_stride
    w_offs = torch.arange(win_size, device=device)

    model = MSCADSFA(
        win_size=win_size,
        patch_sizes=(4, 16, 64),
        d_model=256,
        n_heads=4,
        n_layers_per_scale=2,
        bridge_depth=2,
        dropout=0.1,
        cond_dim=None,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    tot_tr = n_tr_w * n_ch
    tot_va = n_ca_w_tr * n_ch
    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(tot_tr, device=device)
        for st in range(0, tot_tr, batch_size):
            sel = order[st : st + batch_size]
            ch_idx = sel // n_tr_w
            w_idx = sel % n_tr_w
            t_idx = tr_ws_t[w_idx].unsqueeze(1) + w_offs.unsqueeze(0)
            xb = tr_s[t_idx, ch_idx.unsqueeze(1)].unsqueeze(-1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, sc = model(xb)
                loss = sc.mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_sum = torch.zeros(1, device=device)
        with torch.inference_mode():
            for st in range(0, tot_va, eval_bs):
                sel = torch.arange(st, min(st + eval_bs, tot_va), device=device)
                ch_idx = sel // n_ca_w_tr
                w_idx = sel % n_ca_w_tr
                t_idx = ca_ws_tr[w_idx].unsqueeze(1) + w_offs.unsqueeze(0)
                xb = ca_s[t_idx, ch_idx.unsqueeze(1)].unsqueeze(-1)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, sc = model(xb)
                va_sum += sc.float().sum()
        val_loss = float((va_sum / max(tot_va, 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[MSCAD] Non-finite val_loss at ep {ep}")
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _score_windows(series_t: torch.Tensor, total_len: int) -> np.ndarray:
        n_w = max(1, (total_len - win_size) // eval_stride + 1)
        ws_np = np.arange(n_w, dtype=np.int64) * eval_stride
        ws_t = torch.from_numpy(ws_np).to(device)
        w_scores = np.zeros((n_w, n_ch), dtype=np.float32)
        wpb = max(1, eval_bs // n_ch)
        with torch.inference_mode():
            for w0 in range(0, n_w, wpb):
                w1 = min(n_w, w0 + wpb)
                bw = w1 - w0
                t_idx = ws_t[w0:w1].unsqueeze(1) + w_offs.unsqueeze(0)
                xw = series_t[t_idx, :].permute(0, 2, 1).reshape(bw * n_ch, win_size, 1)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, sc = model(xw)
                w_scores[w0:w1] = sc.float().view(bw, n_ch).cpu().numpy()
        return w_scores

    def _to_series(w_scores: np.ndarray, total_len: int) -> tuple[np.ndarray, np.ndarray]:
        ws_np = np.arange(len(w_scores), dtype=np.int64) * eval_stride
        sum_c = np.zeros(total_len, dtype=np.float64)
        cnt_c = np.zeros(total_len, dtype=np.float64)
        end_s = np.full(total_len, np.nan, dtype=np.float64)
        for i, s_pos in enumerate(ws_np):
            v = float(w_scores[i])
            sum_c[s_pos : s_pos + win_size] += v
            cnt_c[s_pos : s_pos + win_size] += 1.0
            ep_p = s_pos + win_size - 1
            if ep_p < total_len:
                end_s[ep_p] = v
        valid_e = ~np.isnan(end_s)
        idxs = np.arange(total_len)
        ep_arr = np.interp(idxs, idxs[valid_e], end_s[valid_e]).astype(np.float32) if np.any(valid_e) else np.zeros(total_len, dtype=np.float32)
        avg_arr = np.zeros(total_len, dtype=np.float32)
        valid_c = cnt_c > 0
        avg_arr[valid_c] = (sum_c[valid_c] / cnt_c[valid_c]).astype(np.float32)
        return ep_arr, avg_arr

    ch_cal, ch_te = _score_windows(ca_s, len(tr_cal)), _score_windows(te_s, len(te_n))
    ep_cal, avg_cal = _to_series(ch_cal.mean(axis=1), len(tr_cal))
    ep_te, avg_te = _to_series(ch_te.mean(axis=1), len(te_n))
    scale = channel_error_scale(ch_cal)
    log_cal, _ = _to_series(log_channel_scores(ch_cal, scale), len(tr_cal))
    log_te, _ = _to_series(log_channel_scores(ch_te, scale), len(te_n))
    return {
        "primary": (ep_cal, ep_te),
        "log": (log_cal, log_te),
        "log_name": "win_end_log",
        "primary_name": "win_end",
        "secondary": (avg_cal, avg_te),
        "secondary_name": "win_overlap_avg",
        "best_epoch": best_ep,
        "best_val": best_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _train_crossad(
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    train_stride: int,
    batch_size: int,
    eval_stride: int = 1,
) -> dict[str, Any]:
    """Text-blind CrossAD with the config.yaml architecture; primary score is the window-endpoint MSE."""
    _set_seed(seed)
    t0 = time.perf_counter()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))["crossad"]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    win_size = int(cfg["win_size"])
    eval_bs = 512 if device.type == "cuda" else 32

    tr_s = torch.from_numpy(np.ascontiguousarray(tr_fit, dtype=np.float32)).to(device)
    ca_s = torch.from_numpy(np.ascontiguousarray(tr_cal, dtype=np.float32)).to(device)
    te_s = torch.from_numpy(np.ascontiguousarray(te_n, dtype=np.float32)).to(device)
    tr_ws = torch.arange(0, len(tr_fit) - win_size + 1, train_stride, device=device)
    ca_ws = torch.arange(0, len(tr_cal) - win_size + 1, train_stride, device=device)
    w_offs = torch.arange(win_size, device=device)

    arch_keys = (
        "patch_len", "ms_kernels", "ms_method", "d_model", "d_ff", "e_layers", "d_layers", "m_layers", "n_heads",
        "attn_dropout", "proj_dropout", "ff_dropout", "norm", "activation", "topk", "n_query", "query_len",
        "bank_size", "decay", "epsilon",
    )
    model = CrossADSFA(win_size=win_size, cond_dim=None, **{k: cfg[k] for k in arch_keys}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    gen = torch.Generator(device=device).manual_seed(seed)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_ws), generator=gen, device=device)
        for st in range(0, len(perm), batch_size):
            xb = tr_s[tr_ws[perm[st : st + batch_size]].unsqueeze(1) + w_offs.unsqueeze(0)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(xb)["recon_loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()

        model.eval()
        va_sum = torch.zeros(1, device=device)
        with torch.inference_mode():
            for st in range(0, len(ca_ws), eval_bs):
                ws = ca_ws[st : st + eval_bs]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    vloss = model(ca_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)])["recon_loss"]
                va_sum += vloss.float() * len(ws)
        val_loss = float((va_sum / max(len(ca_ws), 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[CrossAD] Non-finite val_loss at ep {ep}")
        if val_loss < best_val - 1e-6:
            best_val, best_ep, bad = val_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    train_sec = time.perf_counter() - t0

    def _score(series_t: torch.Tensor, total_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ws_all = torch.arange(0, total_len - win_size + 1, eval_stride, device=device)
        ep_c, wm_c, ch_c = [], [], []
        with torch.inference_mode():
            for st in range(0, len(ws_all), eval_bs):
                ws = ws_all[st : st + eval_bs]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ch_pt = model.infer(series_t[ws.unsqueeze(1) + w_offs.unsqueeze(0)])
                    pt = ch_pt.mean(dim=-1)
                ch_c.append(ch_pt[:, -1].float().cpu().numpy())
                ep_c.append(pt[:, -1].float().cpu().numpy())
                wm_c.append(pt.float().mean(dim=-1).cpu().numpy())
        ep, wm, ch = np.concatenate(ep_c), np.concatenate(wm_c), np.concatenate(ch_c)
        if eval_stride > 1:  # hold the last computed window score, so no later window is used
            idx = np.arange(total_len - win_size + 1) // eval_stride
            ep, wm, ch = ep[idx], wm[idx], ch[idx]
        return (*align_recon_scores(ep, wm, total_len, win_size), ch)

    ep_cal, wm_cal, ch_cal = _score(ca_s, len(tr_cal))
    ep_te, wm_te, ch_te = _score(te_s, len(te_n))
    _log(f"    [crossad] ep={best_ep}/{ep} val={best_val:.5f} train={train_sec:.1f}s total={time.perf_counter() - t0:.1f}s")
    return {
        "primary": (ep_cal, ep_te),
        "log": _log_pair(ch_cal, ch_te, len(tr_cal), len(te_n), win_size),
        "log_name": "endpoint_log",
        "primary_name": "endpoint_mse",
        "secondary": (wm_cal, wm_te),
        "secondary_name": "win_mean_end",
        "best_epoch": best_ep,
        "best_val": best_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_backbone_entity(
    bname: str,
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    device: torch.device,
    seed: int,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if bname == "pca":
        return _score_pca(tr_fit, tr_cal, te_n)
    if bname == "winpca":
        return _score_winpca(tr_fit, tr_cal, te_n, seed=seed)
    if bname == "conv":
        return _train_conv(tr_fit, tr_cal, te_n, device, seed, args.epochs, args.patience)
    if bname == "streamvae":
        return _train_streamvae(tr_fit, tr_cal, te_n, device, seed, args.epochs, args.patience)
    if bname == "mscad":
        tr_stride = args.mscad_train_stride_psm if dataset == "psm" else args.mscad_train_stride_smd
        return _train_mscad(
            tr_fit,
            tr_cal,
            te_n,
            device,
            seed,
            args.mscad_epochs,
            args.mscad_patience,
            train_stride=tr_stride,
            eval_stride=args.mscad_eval_stride,
        )
    if bname == "crossad":
        return _train_crossad(
            tr_fit, tr_cal, te_n, device, seed, args.crossad_epochs, args.crossad_patience,
            train_stride=20 if dataset == "psm" else 10,
            batch_size=128 if dataset == "psm" else 64,
            eval_stride=args.crossad_eval_stride,
        )
    raise ValueError(f"Unknown backbone: {bname}")


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def _summarize_dataset(
    dataset: str,
    per_backbone: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for bname, bdata in per_backbone.items():
        entities = bdata["entities"]
        n_ent = len(entities)
        eps = [e["best_epoch"] for e in entities.values()]
        b_sum: dict[str, Any] = {
            "n_entities": n_ent,
            "primary_view": bdata["primary_view"],
            "secondary_view": bdata["secondary_view"],
            "best_epoch_mean": float(np.mean(eps)),
            "best_epoch_median": float(np.median(eps)),
            "best_epoch_max": int(np.max(eps)),
            "elapsed_sec": round(sum(e["elapsed_sec"] for e in entities.values()), 2),
            "primary": {},
        }

        def _agg_view(view_key: str) -> dict[str, Any]:
            raw_v = np.asarray([e[view_key]["raw"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            ts_v = np.asarray([e[view_key]["b2_ts_0.5"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            sh_dual_v = np.asarray([e[view_key]["dual_ts_shuf_0.5_0.5"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            ga_dual_v = np.asarray([e[view_key]["dual_ts_gauss_0.5_0.5"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            sh_b2_v = np.asarray([e[view_key]["b2_shuf_0.5"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            ga_b2_v = np.asarray([e[view_key]["b2_gauss_0.5"]["VUS-PR"] for e in entities.values()], dtype=np.float64)
            out_arms: dict[str, Any] = {}
            for arm in GATE_ARMS:
                means = {mk: float(np.mean([e[view_key][arm][mk] for e in entities.values()])) for mk in METRICS}
                medians = {mk: float(np.median([e[view_key][arm][mk] for e in entities.values()])) for mk in METRICS}
                av = np.asarray([e[view_key][arm]["VUS-PR"] for e in entities.values()], dtype=np.float64)
                entry: dict[str, Any] = {"mean": means, "median": medians, "d_raw": float(np.mean(av - raw_v))}
                if n_ent > 1:
                    is_dual = arm.startswith("dual_")
                    ref_sh = sh_dual_v if is_dual else sh_b2_v
                    ref_ga = ga_dual_v if is_dual else ga_b2_v
                    entry["d_ts"] = float(np.mean(av - ts_v))
                    entry["d_shuf"] = float(np.mean(av - ref_sh))
                    entry["d_gauss"] = float(np.mean(av - ref_ga))
                    entry["wins_vs_raw"] = int(np.sum(av > raw_v))
                    entry["wins_vs_ts"] = int(np.sum(av > ts_v))
                    entry["wins_vs_shuf"] = int(np.sum(av > ref_sh))
                    entry["wins_vs_gauss"] = int(np.sum(av > ref_ga))
                    entry["p_vs_raw"] = safe_wilcoxon(av, raw_v)
                    entry["p_vs_ts"] = safe_wilcoxon(av, ts_v)
                    entry["p_vs_shuf"] = safe_wilcoxon(av, ref_sh)
                    entry["p_vs_gauss"] = safe_wilcoxon(av, ref_ga)
                out_arms[arm] = entry
            return out_arms

        b_sum["primary"] = _agg_view("primary")
        if bdata["secondary_view"] is not None:
            b_sum["secondary"] = _agg_view("secondary")
        summary[bname] = b_sum
    return summary


def _print_dataset_summary(dataset: str, summary: dict[str, Any]) -> None:
    key_arms = (
        "raw",
        "b2_ts_0.5",
        "b2_bge_curr_0.5",
        "b2_bge_past_0.5",
        "b2_shuf_0.5",
        "b2_gauss_0.5",
        "dual_ts_bge_0.5_0.2",
        "dual_ts_bge_0.5_0.5",
        "dual_ts_shuf_0.5_0.5",
        "dual_ts_gauss_0.5_0.5",
    )
    print("\n" + "=" * 98)
    print(f"SUMMARY: {dataset.upper()} (UNCLIPPED Z_base, PRIMARY VIEW)")
    print("=" * 98)
    for bname, bs in summary.items():
        n = bs["n_entities"]
        print(
            f"\n--- {bname} ({bs['primary_view']}, n={n}, best_ep mean={bs['best_epoch_mean']:.1f} "
            f"med={bs['best_epoch_median']:.1f} max={bs['best_epoch_max']}, {bs['elapsed_sec']:.1f}s) ---"
        )
        for arm in key_arms:
            a = bs["primary"][arm]
            m = a["mean"]
            if n > 1:
                p_ts = f"{a['p_vs_ts']:.3g}" if a.get("p_vs_ts") is not None else "n/a"
                p_sh = f"{a['p_vs_shuf']:.3g}" if a.get("p_vs_shuf") is not None else "n/a"
                print(
                    f"  {arm:22s} | VUS-PR={m['VUS-PR']:.4f} (dR={a['d_raw']:+.4f} wR={a['wins_vs_raw']:2d}/{n} "
                    f"dTS={a['d_ts']:+.4f} wTS={a['wins_vs_ts']:2d} pTS={p_ts:8s} pSh={p_sh:8s}) | "
                    f"AUPRC={m['AUPRC']:.4f} AUROC={m['AUROC']:.4f}"
                )
            else:
                print(
                    f"  {arm:22s} | VUS-PR={m['VUS-PR']:.4f} (dR={a['d_raw']:+.4f}) | "
                    f"VUS-ROC={m['VUS-ROC']:.4f} AUPRC={m['AUPRC']:.4f} AUROC={m['AUROC']:.4f} F1={m['Best-F1']:.4f}"
                )


def run_dataset(
    dataset: str,
    backbones: list[str],
    device: torch.device,
    args: argparse.Namespace,
    out_dir: Path,
    sync_dir: Path | None,
) -> Path:
    t_ds = time.perf_counter()
    if dataset == "psm":
        data_root = _resolve_data_root("PSM")
        tr_n, te_n, y_te, _ = load_psm(data_root, _log)
        bank = torch.load(HERE / "psm_raw_vlm_bge.pt", map_location="cpu", weights_only=False)
        entities_data = [("PSM", tr_n, te_n, y_te, {"train": bank["train"], "test": bank["test"]})]
        ent_idx = {"PSM": 0}
        out_name = "dual_b2_eval_psm.json"
    elif dataset == "smd":
        smd_ent = resolve_smd_entities_dir()
        bank = torch.load(HERE / "smd_raw_vlm_bge.pt", map_location="cpu", weights_only=False)
        machines = list(bank["machines"])
        ent_idx = {m: i for i, m in enumerate(machines)}
        if args.machines:
            req = {x.strip() for x in args.machines.split(",") if x.strip()}
            machines = [m for m in machines if m in req]
            if not machines:
                raise ValueError(f"No matching machines for --machines={args.machines}")
        entities_data = []
        for m in machines:
            tr_n, te_n, y_te = load_smd_machine(smd_ent, m)
            entities_data.append((m, tr_n, te_n, y_te, bank["per_machine"][m]))
        out_name = f"dual_b2_eval_smd{len(machines)}.json"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if args.score == "log":  # own file, so results scored the old way are never overwritten
        out_name = out_name.replace(".json", "_log.json")
    if args.out_tag:
        out_name = out_name.replace(".json", f"_{args.out_tag}.json")
    out_path = out_dir / out_name
    _log(f"=== Dataset {dataset.upper()} | entities={len(entities_data)} | backbones={backbones} | device={device} ===")

    # Precompute evaluators and zero-leak gate signals ONCE per entity
    evaluators: dict[str, FastMetricEvaluator] = {}
    gate_cache: dict[str, dict[str, np.ndarray]] = {}
    split_map: dict[str, int] = {}
    for ename, tr_n, te_n, y_te, bentry in entities_data:
        sp = int(len(tr_n) * 0.8)
        split_map[ename] = sp
        evaluators[ename] = FastMetricEvaluator(y_te, max_buffer=10)
        gate_cache[ename] = _build_gate_signals(tr_n, te_n, bentry, sp, seed=args.seed + 101 * (ent_idx[ename] + 1))
    _log(f"Gate signals ready for {len(entities_data)} entity(s) in {time.perf_counter() - t_ds:.1f}s")

    per_backbone: dict[str, dict[str, Any]] = {}
    for bname in backbones:
        tb = time.perf_counter()
        _log(f"--- Starting backbone: {bname} ({dataset.upper()}, {len(entities_data)} entity/s) ---")
        ent_results: dict[str, Any] = {}
        prim_name = sec_name = None
        for ei, (ename, tr_n, te_n, _, _) in enumerate(entities_data):
            sp = split_map[ename]
            res = _run_backbone_entity(bname, tr_n[:sp], tr_n[sp:], te_n, device, args.seed + ent_idx[ename], dataset, args)
            if args.score == "log":  # log score becomes the primary view; the previous primary stays as the secondary view
                res["secondary"], res["secondary_name"] = res["primary"], res["primary_name"]
                res["primary"], res["primary_name"] = res["log"], res["log_name"]
            prim_name = res["primary_name"]
            sec_name = res["secondary_name"]
            ev = evaluators[ename]
            gates = gate_cache[ename]
            p_metrics = _apply_gate_arms(ev, res["primary"][0], res["primary"][1], gates)
            s_metrics = _apply_gate_arms(ev, res["secondary"][0], res["secondary"][1], gates) if res["secondary"] is not None else None
            ent_results[ename] = {
                "best_epoch": int(res["best_epoch"]),
                "best_val": float(res["best_val"]),
                "elapsed_sec": float(res["elapsed_sec"]),
                "primary": p_metrics,
                "secondary": s_metrics,
            }
            if len(entities_data) == 1 or (ei + 1) % 7 == 0 or (ei + 1) == len(entities_data):
                _log(
                    f"  [{bname:9s} {ei + 1:2d}/{len(entities_data)}] {ename:12s} ep={res['best_epoch']:2d} "
                    f"raw={p_metrics['raw']['VUS-PR']:.4f} ts={p_metrics['b2_ts_0.5']['VUS-PR']:.4f} "
                    f"bge={p_metrics['b2_bge_curr_0.5']['VUS-PR']:.4f} dual={p_metrics['dual_ts_bge_0.5_0.5']['VUS-PR']:.4f} "
                    f"shuf={p_metrics['dual_ts_shuf_0.5_0.5']['VUS-PR']:.4f} ({res['elapsed_sec']:.1f}s)"
                )
        per_backbone[bname] = {
            "primary_view": prim_name,
            "secondary_view": sec_name,
            "entities": ent_results,
        }
        summary = _summarize_dataset(dataset, per_backbone)
        payload = {
            "meta": {
                "script": "run_dual_b2_eval.py",
                "dataset": dataset,
                "n_entities": len(entities_data),
                "backbones_completed": list(per_backbone.keys()),
                "seed": args.seed,
                "score": args.score,
                "epochs": args.epochs,
                "patience": args.patience,
                "mscad_epochs": args.mscad_epochs,
                "mscad_patience": args.mscad_patience,
                "crossad_epochs": args.crossad_epochs,
                "crossad_patience": args.crossad_patience,
                "crossad_eval_stride": args.crossad_eval_stride,
                "device": str(device),
                "unclipped_z_base": True,
                "split": "chronological_80_20_zero_leak",
                "elapsed_sec": round(time.perf_counter() - t_ds, 2),
                "non_finite_count": _count_nonfinite(summary),
            },
            "summary": summary,
            "per_backbone": per_backbone,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _sync_file(out_path, sync_dir)
        _log(f"Saved {out_path} ({out_path.stat().st_size} B, backbone {bname} done in {time.perf_counter() - tb:.1f}s, non_finite={payload['meta']['non_finite_count']})")

    _print_dataset_summary(dataset, _summarize_dataset(dataset, per_backbone))
    return out_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Blind-backbone + Dual B2 gate eval on PSM & SMD")
    ap.add_argument("--datasets", default="psm,smd", help="Comma-separated: psm,smd")
    ap.add_argument("--backbones", default="pca,winpca,conv,streamvae,mscad")
    ap.add_argument("--machines", default="", help="Optional SMD machine subset filter (comma-separated)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--mscad-epochs", type=int, default=50)
    ap.add_argument("--mscad-patience", type=int, default=10)
    ap.add_argument("--mscad-train-stride-psm", type=int, default=64)
    ap.add_argument("--mscad-train-stride-smd", type=int, default=128)
    ap.add_argument("--mscad-eval-stride", type=int, default=4)
    ap.add_argument("--crossad-epochs", type=int, default=50)
    ap.add_argument("--crossad-patience", type=int, default=12)
    ap.add_argument("--crossad-eval-stride", type=int, default=1)
    ap.add_argument("--score", default="log", choices=["log", "mean"], help="Primary score before gating: log per-channel score, or the plain channel mean")
    ap.add_argument("--out-tag", default="", help="Suffix for the output JSON, so a partial run never overwrites the main file")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--drive-sync-dir", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        _log(f"CUDA GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM, bf16={torch.cuda.is_bf16_supported()})")
    else:
        _log("Running on CPU")

    datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    backbones = [b.strip().lower() for b in args.backbones.split(",") if b.strip()]
    out_dir = Path(args.out_dir)
    sync_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None

    for ds in datasets:
        run_dataset(ds, backbones, device, args, out_dir, sync_dir)
    _log("ALL DONE!")


if __name__ == "__main__":
    main()

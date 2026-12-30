#!/usr/bin/env python3
"""Runner for EXP-001: TS-SFA (Semantic-Guided Dual-Axis FiLM Autoencoder).

Default mode: task='reconstruction' with zero-leak conditioning from preceding window X_past (cond_source='past').
Optional later mode: --task forecasting (multi-step future forecasting).

Stages:
  --stage smoke : Fast CPU sanity check (< 20s) — 3D/4D parity, polarity, 2-ep A0/A1a/A1b/A2, norm_entropy, forecasting shape.
  --stage 0a    : 0-LLM Gate on 3 SMD machines (PCA-Error, KMeans-Dist, A0; or Persistence/KMeans-Dist/DLinear/A0 for forecasting).
  --stage 0b    : Controlled 4-arm comparison (A0, A1a Random Orth, A1b Numeric-Stats, A2 Text-LLM->CLIP) + Go/Pivot/Kill.
  --stage 1     : Full SMD 28/28 benchmark (supports --shard idx/total for Colab MPS).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_semantic_bank import build_bank, compute_dist_scale, make_random_orthogonal_bank
from raw_caption_bank import lookup_raw_caption_embs
from src.backbones.conv_ae import ConvTSAE, DLinearForecaster, persistence_forecast
from src.backbones.crossad_sfa import CrossADSFA
from src.backbones.divad_sfa import DivadSFA, clip_grad_per_param_
from src.backbones.mscad_sfa import MSCADSFA, train_and_eval_mscad
from src.backbones.streamvae_sfa import StreamVAESFA, streamvae_loss, update_controlvae_beta
from src.sfa.clip_text_encoder import CLIPTextEncoder
from src.sfa.fusion import AdaptiveFusion
from src.sfa.modified_sfa import ModifiedSFA, split_sfa_mode
from src.sfa.text_guidance import SemanticBankGuidance
from src.utils.data_smd import (
    WindowFeatureExtractor,
    align_recon_scores,
    causal_multistep_aggregate,
    compute_numeric_stats_batch,
    gather_windows_np,
    list_smd_machines,
    load_smd_machine,
    make_recon_indices,
    make_window_indices,
)
from src.utils.metrics import channel_error_scale, evaluate_all, log_channel_scores, resolve_score_mode
from torch.distributions import Normal


def _resolve_smd_root(cfg: dict[str, Any]) -> Path:
    cfg_root = (HERE / cfg["data"]["smd_root"]).resolve()
    if cfg_root.is_dir():
        return cfg_root
    if len(HERE.parents) >= 2:
        mono_root = (HERE.parents[1] / "data" / "SMD_entities").resolve()
        if mono_root.is_dir():
            return mono_root
    return cfg_root

# Reference numbers from REPRO-2026_Ozer_STREAMVAE (SMD seed=42, fair causal)
REF_SMD_SEED42 = {
    "machine-1-1": {"STREAM-VAE_endpoint_nll": 0.5092, "STREAM-VAE_center": 0.6269},
    "machine-1-2": {"STREAM-VAE_endpoint_nll": 0.2299, "STREAM-VAE_center": 0.5070},
    "machine-2-1": {"STREAM-VAE_endpoint_nll": 0.1992, "STREAM-VAE_center": 0.2828},
    "MACRO_28": {
        "Vanilla-AE": 0.4706,
        "STREAM-VAE_endpoint_nll": 0.4081,
        "STREAM-VAE_center": 0.4919,
        "DVGCRN": 0.3677,
        "PCA-Error": 0.3675,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_and_amp(use_amp: bool) -> tuple[torch.device, bool, torch.dtype]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), bool(use_amp), dtype
    return torch.device("cpu"), False, torch.float32


def make_logger(log_file: str | None) -> tuple[Any, Any]:
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = open(log_file, "a", encoding="utf-8", buffering=1)
    else:
        fh = None

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if fh is not None:
            fh.write(line + "\n")
            fh.flush()

    return log, fh


def _split_train_val_len(n_items: int, val_ratio: float) -> tuple[int, int]:
    n_val = max(1, int(n_items * val_ratio))
    n_tr = max(1, n_items - n_val)
    return n_tr, n_val


def _eval_pca_error(
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    max_buffer: int,
    var_ratio: float = 0.90,
) -> dict[str, float]:
    """Zero-train PCA Error baseline (train-only PCA keeping 90% variance, pointwise MSE)."""
    std = train_np.std(axis=0)
    active = std > 1e-6
    tr_a = train_np[:, active]
    te_a = test_np[:, active]
    pca = PCA(n_components=var_ratio, svd_solver="full").fit(tr_a)
    recon = pca.inverse_transform(pca.transform(te_a))
    scores = np.mean((te_a - recon) ** 2, axis=1).astype(np.float32)
    return evaluate_all(test_label, scores, max_buffer=max_buffer)


def _eval_kmeans_distance(
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    win_size: int,
    train_stride: int,
    n_clusters: int,
    pca_dim: int,
    tau: float,
    seed: int,
    max_buffer: int,
    cond_source: str = "past",
) -> dict[str, Any]:
    tr_curr, _ = make_recon_indices(len(train_np), win_size, stride=train_stride, require_past=False, cond_source="curr")
    _, te_cond = make_recon_indices(len(test_np), win_size, stride=1, require_past=False, cond_source=cond_source)
    tr_w = gather_windows_np(train_np, tr_curr, win_size)
    te_w = gather_windows_np(test_np, te_cond, win_size)

    ext = WindowFeatureExtractor(pca_dim=pca_dim, seed=seed)
    tr_f = ext.fit_transform(tr_w)
    te_f = ext.transform(te_w)
    k = min(n_clusters, len(tr_f))
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(1024, len(tr_f)), n_init=3)
    km.fit(tr_f)
    centroids_np = km.cluster_centers_.astype(np.float32)
    dist_scale = compute_dist_scale(tr_f, centroids_np, seed=seed)
    router = SemanticBankGuidance(torch.from_numpy(centroids_np), torch.eye(k), tau=tau, dist_scale=dist_scale)

    te_t = torch.from_numpy(te_f)
    dists, ents = [], []
    with torch.no_grad():
        for start in range(0, len(te_t), 4096):
            _, ent, md = router(te_t[start : start + 4096])
            dists.append(md.numpy())
            ents.append(ent.numpy())
    win_dist = np.concatenate(dists, axis=0)
    win_ent = np.concatenate(ents, axis=0)

    scores, _ = align_recon_scores(win_dist, win_dist, len(test_np), win_size)
    metrics = evaluate_all(test_label, scores, max_buffer=max_buffer)
    metrics["norm_entropy_mean"] = float(win_ent.mean())
    metrics["dist_scale"] = dist_scale
    return metrics


def _eval_persistence(
    test_np: np.ndarray,
    test_label: np.ndarray,
    win_size: int,
    horizon: int,
    max_buffer: int,
) -> dict[str, float]:
    te_idx = make_window_indices(len(test_np), win_size, horizon, stride=1)
    te_t = torch.from_numpy(test_np)
    errs = []
    with torch.no_grad():
        for start in range(0, len(te_idx), 2048):
            sl = te_idx[start : start + 2048]
            xp = torch.stack([te_t[i : i + win_size] for i in sl])
            xf = torch.stack([te_t[i + win_size : i + win_size + horizon] for i in sl])
            errs.append((persistence_forecast(xp, horizon) - xf).pow(2).mean(dim=-1).numpy())
    agg, _ = causal_multistep_aggregate(np.concatenate(errs, axis=0), len(test_np), win_size, horizon)
    return evaluate_all(test_label, agg, max_buffer=max_buffer)


def _train_and_eval_model(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    seed: int,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    sfa_mode: str | None = None,
    is_dlinear: bool = False,
    epochs_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    set_seed(seed)
    t0 = time.perf_counter()

    task = str(cfg["data"].get("task", "reconstruction"))
    cond_source = str(cfg["data"].get("cond_source", "past"))
    win_size = int(cfg["data"]["win_size"])
    horizon = int(cfg["data"]["horizon"])
    tr_stride = int(cfg["data"]["train_stride"])
    val_ratio = float(cfg["data"]["val_ratio"])
    epochs = int(epochs_override if epochs_override is not None else cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    grad_clip = float(cfg["training"]["grad_clip"])
    patience = int(cfg["training"]["patience"])
    max_buffer = int(cfg["training"]["max_buffer"])
    align_w = float(cfg["model"].get("align_loss_weight", 0.0))
    rec_w = float(cfg["model"].get("rec_loss_weight", 0.0))
    n_channels = train_np.shape[1]

    if task == "reconstruction":
        all_in, all_cond = make_recon_indices(len(train_np), win_size, stride=tr_stride, require_past=(cond_source == "past"), cond_source=cond_source)
        te_in, te_cond = make_recon_indices(len(test_np), win_size, stride=1, require_past=False, cond_source=cond_source)
    else:
        all_in = make_window_indices(len(train_np), win_size, horizon, stride=tr_stride)
        all_cond = all_in
        te_in = make_window_indices(len(test_np), win_size, horizon, stride=1)
        te_cond = te_in

    n_tr, _ = _split_train_val_len(len(all_in), val_ratio)
    tr_in, va_in = all_in[:n_tr], all_in[n_tr:]
    tr_cond, va_cond = all_cond[:n_tr], all_cond[n_tr:]

    tr_feats_t = va_feats_t = te_feats_t = None
    tr_raw_t = va_raw_t = te_raw_t = None
    use_raw = raw_caption_entry is not None and raw_caption_mode is not None
    if use_raw:
        assert raw_caption_entry is not None and raw_caption_mode is not None
        tr_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", tr_in, win_size, raw_caption_mode).to(device)
        va_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", va_in, win_size, raw_caption_mode).to(device)
        te_raw_t = lookup_raw_caption_embs(raw_caption_entry, "test", te_in, win_size, raw_caption_mode).to(device)
    elif router is not None and extractor is not None:
        tr_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, tr_cond, win_size))).to(device)
        va_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, va_cond, win_size))).to(device)
        te_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(test_np, te_cond, win_size))).to(device)
        router = router.to(device).eval()

    train_s = torch.from_numpy(train_np).to(device)
    test_s = torch.from_numpy(test_np).to(device)
    tr_in_t, va_in_t, te_in_t = torch.from_numpy(tr_in).to(device), torch.from_numpy(va_in).to(device), torch.from_numpy(te_in).to(device)
    tr_co_t, va_co_t, te_co_t = torch.from_numpy(tr_cond).to(device), torch.from_numpy(va_cond).to(device), torch.from_numpy(te_cond).to(device)
    w_offs = torch.arange(win_size, device=device)
    h_offs = torch.arange(win_size, win_size + horizon, device=device)

    use_sfa = arm_name in {"A1a", "A1b", "A2", "A3", "A3shuf", "A3curr"}
    cond_dim: int | None = None
    if use_sfa:
        if arm_name == "A1b":
            cond_dim = 4 * n_channels + 2
        elif use_raw:
            assert tr_raw_t is not None
            cond_dim = int(tr_raw_t.shape[1])
        else:
            assert router is not None
            cond_dim = router.text_dim

    if is_dlinear:
        model: torch.nn.Module = DLinearForecaster(win_size=win_size, horizon=horizon).to(device)
    else:
        model = ConvTSAE(
            in_channels=n_channels,
            win_size=win_size,
            horizon=horizon,
            task=task,
            latent_channels=int(cfg["model"]["latent_channels"]),
            cond_dim=cond_dim,
            sfa_hidden=int(cfg["model"]["sfa_hidden"]),
            sfa_mode=sfa_mode or str(cfg["model"]["sfa_mode"]),
            zero_init_sfa=bool(cfg["model"]["zero_init_sfa"]),
            normalize_cond=bool(cfg["model"]["normalize_cond"]),
            align_dim=(cond_dim if (align_w > 0 and cond_dim is not None) else None),
            use_rec_head=(rec_w > 0 and task == "forecasting"),
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def get_batch(series: torch.Tensor, in_idx: torch.Tensor, co_idx: torch.Tensor, feats_all: torch.Tensor | None, raw_all: torch.Tensor | None, sel: torch.Tensor):
        si = in_idx[sel]
        x_in = series[si.unsqueeze(1) + w_offs.unsqueeze(0)]
        y_tgt = x_in if task == "reconstruction" else series[si.unsqueeze(1) + h_offs.unsqueeze(0)]
        cond = None
        ent = None
        if use_sfa:
            if arm_name == "A1b":
                sc = co_idx[sel]
                x_co = x_in if (task == "forecasting" or cond_source == "curr") else series[sc.unsqueeze(1) + w_offs.unsqueeze(0)]
                cond = compute_numeric_stats_batch(x_co)
            elif raw_all is not None:
                cond = raw_all[sel]
            else:
                assert router is not None and feats_all is not None
                cond, ent, _ = router(feats_all[sel])
        return x_in, y_tgt, cond, ent

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    last_diag: dict[str, float] = {}
    last_train_loss = float("nan")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_in_t), generator=gen, device=device)
        tr_loss_sum = torch.zeros(1, device=device)
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            sel = perm[start : start + batch_size]
            x_in, y_tgt, cond, _ = get_batch(train_s, tr_in_t, tr_co_t, tr_feats_t, tr_raw_t, sel)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if is_dlinear:
                    loss = F.mse_loss(model(x_in), y_tgt)
                else:
                    out = model(x_in, cond=cond, return_diag=False)
                    loss = F.mse_loss(out["pred"], y_tgt)
                    if rec_w > 0 and "rec" in out:
                        loss = loss + rec_w * F.mse_loss(out["rec"], x_in)
                    if align_w > 0 and "z_align" in out and cond is not None:
                        za = F.normalize(out["z_align"].float(), dim=-1)
                        ca = F.normalize(cond.float(), dim=-1)
                        loss = loss + align_w * (1.0 - (za * ca).sum(dim=-1).mean())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += loss.detach()
            n_batches += 1

        last_train_loss = float((tr_loss_sum / max(n_batches, 1)).item())

        model.eval()
        va_loss_sum = torch.zeros(1, device=device)
        va_n = 0
        diag_accum: dict[str, list[float]] = {}
        ent_vals: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(va_in_t), batch_size * 2):
                sel = torch.arange(start, min(start + batch_size * 2, len(va_in_t)), device=device)
                x_in, y_tgt, cond, ent = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if is_dlinear:
                        vloss = F.mse_loss(model(x_in), y_tgt)
                    else:
                        out = model(x_in, cond=cond, return_diag=(start == 0 and use_sfa))
                        vloss = F.mse_loss(out["pred"], y_tgt)
                        if out["diag"] is not None:
                            for k, v in out["diag"].items():
                                diag_accum.setdefault(k, []).append(float(v.item()))
                if ent is not None:
                    ent_vals.append(float(ent.mean().item()))
                va_loss_sum += vloss * len(sel)
                va_n += len(sel)

        val_loss = float((va_loss_sum / max(va_n, 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[{arm_name}] Non-finite val_loss at epoch {ep}.")
        if diag_accum:
            last_diag = {k: float(np.mean(v)) for k, v in diag_accum.items()}
        if ent_vals:
            last_diag["norm_entropy"] = float(np.mean(ent_vals))

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    err_primary_chunks = []
    err_secondary_chunks = []
    ep_ch_chunks = []
    te_ent_vals = []
    with torch.inference_mode():
        for start in range(0, len(te_in_t), batch_size * 4):
            sel = torch.arange(start, min(start + batch_size * 4, len(te_in_t)), device=device)
            x_in, y_tgt, cond, ent = get_batch(test_s, te_in_t, te_co_t, te_feats_t, te_raw_t, sel)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(x_in) if is_dlinear else model(x_in, cond=cond, return_diag=False)["pred"]
            sq_ch = (pred.float() - y_tgt.float()).pow(2)  # (B, W or H, D)
            sq = sq_ch.mean(dim=-1)  # (B, W or H)
            if task == "reconstruction":
                ep_ch_chunks.append(sq_ch[:, -1].cpu().numpy())
                err_primary_chunks.append(sq[:, -1].cpu().numpy())      # endpoint_mse
                err_secondary_chunks.append(sq.mean(dim=-1).cpu().numpy())  # win_mean_end
            else:
                err_primary_chunks.append(sq.cpu().numpy())
            if ent is not None:
                te_ent_vals.append(float(ent.mean().item()))

    score_mode = "mean"
    metrics_by_view: dict[str, dict[str, float]] = {}
    if task == "reconstruction":
        va_ch_chunks = []
        with torch.inference_mode():
            for start in range(0, len(va_in_t), batch_size * 4):
                sel = torch.arange(start, min(start + batch_size * 4, len(va_in_t)), device=device)
                x_in, y_tgt, cond, _ = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = model(x_in) if is_dlinear else model(x_in, cond=cond, return_diag=False)["pred"]
                va_ch_chunks.append((pred.float() - y_tgt.float()).pow(2)[:, -1].cpu().numpy())
        ep_log = log_channel_scores(np.concatenate(ep_ch_chunks, axis=0), channel_error_scale(np.concatenate(va_ch_chunks, axis=0)))
        ep_log_s, _ = align_recon_scores(ep_log, ep_log, len(test_np), win_size)
        ep_scores, wm_scores = align_recon_scores(
            np.concatenate(err_primary_chunks, axis=0),
            np.concatenate(err_secondary_chunks, axis=0),
            len(test_np),
            win_size,
        )
        metrics_by_view = {
            "endpoint_log": evaluate_all(test_label, ep_log_s, max_buffer=max_buffer),
            "endpoint_mse": evaluate_all(test_label, ep_scores, max_buffer=max_buffer),
            "win_mean_end": evaluate_all(test_label, wm_scores, max_buffer=max_buffer),
        }
        score_mode = resolve_score_mode(str(cfg["training"]["score_mode"]))
        metrics_primary = metrics_by_view["endpoint_log" if score_mode == "log" else "endpoint_mse"]
        metrics_secondary = metrics_by_view["win_mean_end"]
        sec_tag = "win_mean"
    else:
        agg_scores, s1_scores = causal_multistep_aggregate(
            np.concatenate(err_primary_chunks, axis=0), len(test_np), win_size, horizon
        )
        metrics_primary = evaluate_all(test_label, agg_scores, max_buffer=max_buffer)
        metrics_secondary = evaluate_all(test_label, s1_scores, max_buffer=max_buffer)
        sec_tag = "s1"

    if te_ent_vals:
        last_diag["test_norm_entropy"] = float(np.mean(te_ent_vals))
    if use_raw and tr_raw_t is not None and te_raw_t is not None:
        last_diag["raw_nonzero_tr"] = float((tr_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
        last_diag["raw_nonzero_te"] = float((te_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        disp_name = f"{arm_name}_{sfa_mode}" if (use_sfa and sfa_mode is not None) else arm_name
        diag_str = (" | " + ", ".join(f"{k}={v:.4f}" for k, v in last_diag.items())) if last_diag else ""
        view_str = f"log={metrics_by_view['endpoint_log']['VUS-PR']:.4f}, ep_mse={metrics_by_view['endpoint_mse']['VUS-PR']:.4f}, " if metrics_by_view else ""
        log_fn(
            f"  [{disp_name:15s}] VUS-PR={metrics_primary['VUS-PR']:.4f} ({view_str}{sec_tag}={metrics_secondary['VUS-PR']:.4f}) "
            f"AUPRC={metrics_primary['AUPRC']:.4f} AUROC={metrics_primary['AUROC']:.4f} "
            f"best_ep={best_epoch}/{epochs} val={best_val:.4f} ({elapsed:.1f}s){diag_str}"
        )

    return {
        "arm": arm_name,
        "task": task,
        "cond_source": cond_source,
        "score_mode": score_mode,
        "metrics": metrics_primary,
        "metrics_secondary": metrics_secondary,
        "metrics_by_view": metrics_by_view,
        "train_loss_last": last_train_loss,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "diag": last_diag,
        "elapsed_sec": round(elapsed, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def _load_or_build_bank(
    machine: str,
    smd_root: Path,
    cfg: dict[str, Any],
    provider: str,
    mock_clip: bool,
    win_size_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    k = int(cfg["kmeans"]["n_clusters"])
    default_win = int(cfg["data"]["win_size"])
    win_size = int(win_size_override if win_size_override is not None else default_win)
    w_sfx = "" if win_size == default_win else f"_w{win_size}"
    bank_path = HERE / "results" / "banks" / f"{machine}_k{k}{w_sfx}.pt"
    cap_path = HERE / "results" / "banks" / f"{machine}_k{k}{w_sfx}_captions.json"
    if bank_path.is_file():
        payload = torch.load(bank_path, map_location="cpu", weights_only=False)
        if log_fn:
            log_fn(f"  loaded bank {bank_path.name} (provider={payload['provider']}, mock={payload['is_mock_clip']})")
        return payload

    if log_fn:
        log_fn(f"  building bank {bank_path.name} (provider={provider}, mock_clip={mock_clip})...")
    task = str(cfg["data"].get("task", "reconstruction"))
    return build_bank(
        machines=[machine],
        smd_root=smd_root,
        out_path=bank_path,
        captions_json_out=cap_path,
        win_size=win_size,
        horizon=(0 if task == "reconstruction" else int(cfg["data"]["horizon"])),
        train_stride=int(cfg["data"]["train_stride"]),
        n_clusters=k,
        pca_dim=int(cfg["kmeans"]["pca_dim"]),
        n_digest_points=int(cfg["kmeans"]["n_digest_points"]),
        provider=provider,
        gemini_model=cfg["llm"]["gemini_model"],
        openai_base_url=cfg["llm"]["openai_base_url"],
        openai_model=cfg["llm"]["openai_model"],
        clip_model=cfg["llm"]["clip_model"],
        text_dim=int(cfg["model"]["text_dim"]),
        temperature=float(cfg["llm"]["temperature"]),
        max_words=int(cfg["llm"]["max_words"]),
        seed=int(cfg["seed"]),
        mock_clip=mock_clip,
    )


def run_smoke(cfg: dict[str, Any], log: Any) -> None:
    log("=== STAGE SMOKE (default RECONSTRUCTION + cond_source='past': 3D/4D parity, polarity, 2-ep A0/A1a/A1b/A2) ===")
    set_seed(int(cfg["seed"]))
    smd_root = _resolve_smd_root(cfg)
    tr, te, lb = load_smd_machine(smd_root, "machine-1-1")
    tr_s, te_s, lb_s = tr[:1600], te[:1000], lb[:1000].copy()
    if lb_s.sum() == 0:
        lb_s[400:440] = 1
        te_s[400:440] += 5.0

    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["data"].update({"task": "reconstruction", "cond_source": "past", "win_size": 64, "horizon": 8, "train_stride": 8})
    smoke_cfg["kmeans"]["n_clusters"] = 8
    smoke_cfg["training"]["batch_size"] = 64
    smoke_cfg["model"].update({"latent_channels": 32, "sfa_hidden": 64})

    d = tr_s.shape[1]
    # 1a. 3D reconstruction zero-init parity
    a0 = ConvTSAE(d, 64, task="reconstruction", latent_channels=32, cond_dim=None).eval()
    a2 = ConvTSAE(d, 64, task="reconstruction", latent_channels=32, cond_dim=512, sfa_hidden=64, zero_init_sfa=True).eval()
    a2.encoder.load_state_dict(a0.encoder.state_dict())
    a2.recon_decoder.load_state_dict(a0.recon_decoder.state_dict())
    with torch.no_grad():
        xd = torch.randn(4, 64, d)
        diff = (a2(xd, cond=torch.randn(4, 512))["pred"] - a0(xd)["pred"]).abs().max().item()
    assert diff < 1e-6, f"3D recon zero-init parity FAILED: {diff}"
    log(f"  [PASS] 3D recon zero-init parity max|A2 - A0| = {diff:.2e}")

    # 1b. 4D [B, C, H, W] upstream ModifiedSFA compatibility
    sfa2d = ModifiedSFA(feat_channels=16, height=4, width=6, text_dim=512, fusion=AdaptiveFusion(16, spatial_dims=2)).eval()
    with torch.no_grad():
        fm2d = torch.randn(2, 16, 4, 6)
        diff2d = (sfa2d(fm2d, torch.randn(2, 512)) - fm2d).abs().max().item()
    assert diff2d < 1e-6, f"4D ModifiedSFA parity FAILED: {diff2d}"
    log(f"  [PASS] 4D ModifiedSFA + AdaptiveFusion(2D) parity = {diff2d:.2e}")

    # 1c. Keep forecasting head shape verified so it never rots
    af = ConvTSAE(d, 64, horizon=8, task="forecasting", latent_channels=32, cond_dim=512, sfa_hidden=64).eval()
    with torch.no_grad():
        out_f = af(torch.randn(2, 64, d), cond=torch.randn(2, 512))["pred"]
    assert tuple(out_f.shape) == (2, 8, d), f"Forecasting shape mismatch: {tuple(out_f.shape)}"
    log(f"  [PASS] forecasting mode shape = {tuple(out_f.shape)}")

    # 2. Reconstruction endpoint alignment polarity check
    syn_ep = np.full(300, 0.1, dtype=np.float32)
    syn_y = np.zeros(363, dtype=np.int64)
    syn_y[200:215] = 1
    syn_ep[200 - 63 : 215 - 63] = 10.0
    ep_s, _ = align_recon_scores(syn_ep, syn_ep, 363, 64)
    pol = evaluate_all(syn_y, ep_s, max_buffer=5)
    assert pol["VUS-PR"] > 0.85 and pol["AUPRC"] > 0.99, f"Polarity check FAILED: {pol}"
    log(f"  [PASS] recon endpoint polarity: VUS-PR={pol['VUS-PR']:.4f}, AUPRC={pol['AUPRC']:.4f}")

    # 3. 2-epoch smoke across A0, A1a, A1b, A2 (reconstruction + X_past + mock CLIP)
    tr_curr, _ = make_recon_indices(len(tr_s), 64, stride=8, require_past=True, cond_source="past")
    ext = WindowFeatureExtractor(pca_dim=12, seed=42)
    feats = ext.fit_transform(gather_windows_np(tr_s, tr_curr, 64))
    km = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=2).fit(feats)
    centroids = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    dist_scale = compute_dist_scale(feats, km.cluster_centers_.astype(np.float32), seed=42)
    e_bank = CLIPTextEncoder(normalize=True, mock=True, text_dim=512)([f"smoke regime {i}" for i in range(8)])
    e_rand = make_random_orthogonal_bank(8, 512, seed=42)
    r_real = SemanticBankGuidance(centroids, e_bank, tau=0.5, dist_scale=dist_scale)
    r_rand = SemanticBankGuidance(centroids, e_rand, tau=0.5, dist_scale=dist_scale)

    dev = torch.device("cpu")
    for arm, rtr, ex in [("A0", None, None), ("A1a", r_rand, ext), ("A1b", None, None), ("A2", r_real, ext)]:
        res = _train_and_eval_model(
            arm, tr_s, te_s, lb_s, smoke_cfg, dev, False, torch.float32, 42,
            router=rtr, extractor=ex, epochs_override=2, log_fn=log,
        )
        assert math.isfinite(res["train_loss_last"]) and math.isfinite(res["metrics"]["VUS-PR"])
        if arm == "A2":
            ne = res["diag"].get("norm_entropy", -1.0)
            assert 0.1 < ne < 0.95, f"Smoke norm_entropy out of (0.1, 0.95): {ne:.4f}"
            log(f"  [PASS] A2 calibrated routing norm_entropy = {ne:.4f} (dist_scale={dist_scale:.4f})")
    log("=== STAGE SMOKE PASSED ===")


def _align_center_pad(scores_win: np.ndarray, win_size: int, total_len: int) -> np.ndarray:
    """Verbatim streamvae.py:415-421 centered padding (acausal diagnostic)."""
    pad_l = math.ceil((win_size - 1) / 2)
    pad_r = (win_size - 1) // 2
    if len(scores_win) >= total_len:
        return scores_win[:total_len].astype(np.float32)
    return np.concatenate(
        [
            np.full(pad_l, scores_win[0], dtype=np.float32),
            scores_win.astype(np.float32),
            np.full(pad_r, scores_win[-1], dtype=np.float32),
        ]
    )[:total_len]


def _train_and_eval_streamvae(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    sfa_mode: str | None = None,
    epochs_override: int | None = None,
    win_size_override: int | None = None,
    hidden_dim_override: int | None = None,
    latent_dim_override: int | None = None,
    train_stride_override: int | None = None,
    batch_size_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Train & evaluate STREAM-VAE + plug-in ModifiedSFA (fp32 + TF32, exact 4 score views)."""
    set_seed(seed)
    t0 = time.perf_counter()

    sv_cfg = cfg["streamvae"]
    cond_source = str(cfg["data"].get("cond_source", "past"))
    win_size = int(win_size_override if win_size_override is not None else cfg["data"]["win_size"])
    tr_stride = int(train_stride_override if train_stride_override is not None else sv_cfg["train_stride"])
    val_ratio = float(cfg["data"]["val_ratio"])
    epochs = int(epochs_override if epochs_override is not None else sv_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else sv_cfg["batch_size"])
    lr = float(sv_cfg["lr"])
    wd = float(sv_cfg["weight_decay"])
    grad_clip = float(sv_cfg["grad_clip"])
    patience = int(sv_cfg["patience"])
    target_kl = float(sv_cfg["target_kl"])
    event_l1_weight = float(sv_cfg["event_l1_weight"])
    es_mode = str(sv_cfg.get("es_mode", "val_nll"))
    sfa_gate_moe = bool(sv_cfg.get("sfa_gate_moe", False))
    latent_dim = int(latent_dim_override if latent_dim_override is not None else sv_cfg["latent_dim"])
    hidden_dim = int(hidden_dim_override if hidden_dim_override is not None else sv_cfg["hidden_dim"])
    max_buffer = int(cfg["training"]["max_buffer"])
    n_channels = train_np.shape[1]

    all_in, all_cond = make_recon_indices(
        len(train_np), win_size, stride=tr_stride, require_past=(cond_source == "past"), cond_source=cond_source
    )
    te_in, te_cond = make_recon_indices(
        len(test_np), win_size, stride=1, require_past=False, cond_source=cond_source
    )
    n_tr, _ = _split_train_val_len(len(all_in), val_ratio)
    tr_in, va_in = all_in[:n_tr], all_in[n_tr:]
    tr_cond, va_cond = all_cond[:n_tr], all_cond[n_tr:]

    tr_feats_t = va_feats_t = te_feats_t = None
    tr_raw_t = va_raw_t = te_raw_t = None
    use_raw = raw_caption_entry is not None and raw_caption_mode is not None
    if use_raw:
        assert raw_caption_entry is not None and raw_caption_mode is not None
        tr_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", tr_in, win_size, raw_caption_mode).to(device)
        va_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", va_in, win_size, raw_caption_mode).to(device)
        te_raw_t = lookup_raw_caption_embs(raw_caption_entry, "test", te_in, win_size, raw_caption_mode).to(device)
    elif router is not None and extractor is not None:
        tr_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, tr_cond, win_size))).to(device)
        va_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, va_cond, win_size))).to(device)
        te_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(test_np, te_cond, win_size))).to(device)
        router = router.to(device).eval()

    train_s = torch.from_numpy(train_np).to(device)
    test_s = torch.from_numpy(test_np).to(device)
    tr_in_t, va_in_t, te_in_t = torch.from_numpy(tr_in).to(device), torch.from_numpy(va_in).to(device), torch.from_numpy(te_in).to(device)
    tr_co_t, va_co_t, te_co_t = torch.from_numpy(tr_cond).to(device), torch.from_numpy(va_cond).to(device), torch.from_numpy(te_cond).to(device)
    w_offs = torch.arange(win_size, device=device)

    use_sfa = arm_name in {"A1a", "A1b", "A2", "A3", "A3shuf", "A3curr"}
    cond_dim: int | None = None
    if use_sfa:
        if arm_name == "A1b":
            cond_dim = 4 * n_channels + 2
        elif use_raw:
            assert tr_raw_t is not None
            cond_dim = int(tr_raw_t.shape[1])
        else:
            assert router is not None
            cond_dim = router.text_dim

    model = StreamVAESFA(
        feats=n_channels,
        win_size=win_size,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        cond_dim=cond_dim,
        sfa_hidden=int(cfg["model"]["sfa_hidden"]),
        sfa_mode=sfa_mode or str(cfg["model"]["sfa_mode"]),
        zero_init_sfa=bool(cfg["model"]["zero_init_sfa"]),
        normalize_cond=bool(cfg["model"]["normalize_cond"]),
        sfa_gate_moe=sfa_gate_moe,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def get_batch(series: torch.Tensor, in_idx: torch.Tensor, co_idx: torch.Tensor, feats_all: torch.Tensor | None, raw_all: torch.Tensor | None, sel: torch.Tensor):
        si = in_idx[sel]
        x_in = series[si.unsqueeze(1) + w_offs.unsqueeze(0)]
        cond = None
        ent = None
        if use_sfa:
            if arm_name == "A1b":
                sc = co_idx[sel]
                x_co = x_in if cond_source == "curr" else series[sc.unsqueeze(1) + w_offs.unsqueeze(0)]
                cond = compute_numeric_stats_batch(x_co)
            elif raw_all is not None:
                cond = raw_all[sel]
            else:
                assert router is not None and feats_all is not None
                cond, ent, _ = router(feats_all[sel])
        return x_in, cond, ent

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    kl_ema: float | None = None
    last_diag: dict[str, float] = {}
    last_train_loss = float("nan")
    last_kl = float("nan")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_in_t), generator=gen, device=device)
        tr_loss_sum = torch.zeros(1, device=device)
        kl_sum = torch.zeros(1, device=device)
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            sel = perm[start : start + batch_size]
            x_in, cond, _ = get_batch(train_s, tr_in_t, tr_co_t, tr_feats_t, tr_raw_t, sel)
            opt.zero_grad(set_to_none=True)
            out = model(x_in, cond=cond, return_diag=False)
            loss, _, kl = streamvae_loss(out, x_in, beta=model.beta, event_l1_weight=event_l1_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_loss_sum += loss.detach()
            kl_sum += kl.detach()
            n_batches += 1

        last_train_loss = float((tr_loss_sum / max(n_batches, 1)).item())
        last_kl = float((kl_sum / max(n_batches, 1)).item())
        kl_ema = update_controlvae_beta(model, last_kl, kl_ema, target_kl=target_kl)

        model.eval()
        va_nll_sum = torch.zeros(1, device=device)
        va_tot_sum = torch.zeros(1, device=device)
        va_n = 0
        diag_accum: dict[str, list[float]] = {}
        ent_vals: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(va_in_t), batch_size * 2):
                sel = torch.arange(start, min(start + batch_size * 2, len(va_in_t)), device=device)
                x_in, cond, ent = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
                out = model(x_in, cond=cond, return_diag=(start == 0 and use_sfa))
                v_tot, v_nll, _ = streamvae_loss(out, x_in, beta=model.beta, event_l1_weight=event_l1_weight)
                if out["diag"] is not None:
                    for k, v in out["diag"].items():
                        diag_accum.setdefault(k, []).append(float(v.item()))
                if ent is not None:
                    ent_vals.append(float(ent.mean().item()))
                va_nll_sum += v_nll * len(sel)
                va_tot_sum += v_tot * len(sel)
                va_n += len(sel)

        val_nll = float((va_nll_sum / max(va_n, 1)).item())
        val_tot = float((va_tot_sum / max(va_n, 1)).item())
        monitor = val_nll if es_mode == "val_nll" else val_tot
        if not math.isfinite(monitor):
            raise RuntimeError(f"[{arm_name}/streamvae] Non-finite val metric at epoch {ep}.")
        if diag_accum:
            last_diag = {k: float(np.mean(v)) for k, v in diag_accum.items()}
        if ent_vals:
            last_diag["norm_entropy"] = float(np.mean(ent_vals))

        if monitor < best_score - 1e-6:
            best_score = monitor
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    ep_nll_chunks, ep_mse_chunks, wm_nll_chunks, ep_ch_chunks, te_ent_vals = [], [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(te_in_t), batch_size * 4):
            sel = torch.arange(start, min(start + batch_size * 4, len(te_in_t)), device=device)
            x_in, cond, ent = get_batch(test_s, te_in_t, te_co_t, te_feats_t, te_raw_t, sel)
            out = model(x_in, cond=cond, return_diag=False)
            nll_pt = -Normal(out["rec_mu"], out["rec_std"]).log_prob(x_in).mean(dim=-1)  # (B, W)
            mse_pt = (out["rec_mu"] - x_in).pow(2).mean(dim=-1)                         # (B, W)
            ep_nll_chunks.append(nll_pt[:, -1].cpu().numpy())
            ep_mse_chunks.append(mse_pt[:, -1].cpu().numpy())
            ep_ch_chunks.append((out["rec_mu"] - x_in).pow(2)[:, -1].cpu().numpy())
            wm_nll_chunks.append(nll_pt.mean(dim=-1).cpu().numpy())
            if ent is not None:
                te_ent_vals.append(float(ent.mean().item()))

    va_ch_chunks = []
    with torch.inference_mode():
        for start in range(0, len(va_in_t), batch_size * 4):
            sel = torch.arange(start, min(start + batch_size * 4, len(va_in_t)), device=device)
            x_in, cond, _ = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
            out = model(x_in, cond=cond, return_diag=False)
            va_ch_chunks.append((out["rec_mu"] - x_in).pow(2)[:, -1].cpu().numpy())
    ep_log = log_channel_scores(np.concatenate(ep_ch_chunks, axis=0), channel_error_scale(np.concatenate(va_ch_chunks, axis=0)))

    wm_nll_arr = np.concatenate(wm_nll_chunks, axis=0)
    ep_log_s, _ = align_recon_scores(ep_log, wm_nll_arr, len(test_np), win_size)
    ep_nll_s, wm_end_s = align_recon_scores(np.concatenate(ep_nll_chunks, axis=0), wm_nll_arr, len(test_np), win_size)
    ep_mse_s, _ = align_recon_scores(np.concatenate(ep_mse_chunks, axis=0), wm_nll_arr, len(test_np), win_size)
    wm_ctr_s = _align_center_pad(wm_nll_arr, win_size, len(test_np))

    m_ep_log = evaluate_all(test_label, ep_log_s, max_buffer=max_buffer)
    m_ep_nll = evaluate_all(test_label, ep_nll_s, max_buffer=max_buffer)
    m_ep_mse = evaluate_all(test_label, ep_mse_s, max_buffer=max_buffer)
    m_wm_end = evaluate_all(test_label, wm_end_s, max_buffer=max_buffer)
    m_wm_ctr = evaluate_all(test_label, wm_ctr_s, max_buffer=max_buffer)
    score_mode = resolve_score_mode(str(cfg["training"]["score_mode"]))
    m_primary = m_ep_log if score_mode == "log" else m_ep_nll

    if te_ent_vals:
        last_diag["test_norm_entropy"] = float(np.mean(te_ent_vals))
    if use_raw and tr_raw_t is not None and te_raw_t is not None:
        last_diag["raw_nonzero_tr"] = float((tr_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
        last_diag["raw_nonzero_te"] = float((te_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        disp_name = f"{arm_name}_{sfa_mode}" if (use_sfa and sfa_mode is not None) else arm_name
        diag_str = (" | " + ", ".join(f"{k}={v:.4f}" for k, v in last_diag.items())) if last_diag else ""
        log_fn(
            f"  [{disp_name:15s}] log={m_ep_log['VUS-PR']:.4f} ep_nll={m_ep_nll['VUS-PR']:.4f} (ep_mse={m_ep_mse['VUS-PR']:.4f}, "
            f"wm_end={m_wm_end['VUS-PR']:.4f}, wm_ctr={m_wm_ctr['VUS-PR']:.4f}) "
            f"AUPRC={m_primary['AUPRC']:.4f} best_ep={best_epoch}/{epochs} beta={model.beta:.3f} kl={last_kl:.1f} ({elapsed:.1f}s){diag_str}"
        )

    return {
        "arm": arm_name,
        "backbone": "streamvae",
        "es_mode": es_mode,
        "sfa_gate_moe": sfa_gate_moe,
        "score_mode": score_mode,
        "metrics": m_primary,
        "metrics_secondary": m_wm_end,
        "metrics_by_view": {
            "endpoint_log": m_ep_log,
            "endpoint_nll": m_ep_nll,
            "endpoint_mse": m_ep_mse,
            "win_mean_end": m_wm_end,
            "win_mean_center": m_wm_ctr,
        },
        "train_loss_last": last_train_loss,
        "last_kl": last_kl,
        "final_beta": float(model.beta),
        "best_val_score": best_score,
        "best_epoch": best_epoch,
        "diag": last_diag,
        "elapsed_sec": round(elapsed, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def run_smoke_streamvae(cfg: dict[str, Any], log: Any) -> None:
    log("=== STAGE SMOKE (STREAM-VAE + ModifiedSFA, cond_source='past', es_mode='val_nll') ===")
    set_seed(int(cfg["seed"]))
    smd_root = _resolve_smd_root(cfg)
    tr, te, lb = load_smd_machine(smd_root, "machine-1-1")
    tr_s, te_s, lb_s = tr[:800], te[:600], lb[:600].copy()
    if lb_s.sum() == 0:
        lb_s[250:280] = 1
        te_s[250:280] += 5.0

    d = tr_s.shape[1]
    # 1. Exact zero-init parity check (A2 vs vanilla A0 sharing weights, sfa_gate_moe=False)
    sv0 = StreamVAESFA(d, win_size=32, latent_dim=16, hidden_dim=32, cond_dim=None).eval()
    sv2 = StreamVAESFA(d, win_size=32, latent_dim=16, hidden_dim=32, cond_dim=512, sfa_hidden=32, zero_init_sfa=True, sfa_gate_moe=False).eval()
    sv0_sd = sv0.state_dict()
    sv2.load_state_dict(sv0_sd, strict=False)
    with torch.no_grad():
        xd = torch.randn(4, 32, d)
        out0 = sv0(xd)
        out2 = sv2(xd, cond=torch.randn(4, 512))
        diff = (out2["rec_mu"] - out0["rec_mu"]).abs().max().item()
    assert diff < 1e-6, f"StreamVAESFA zero-init parity FAILED: {diff}"
    log(f"  [PASS] StreamVAESFA zero-init parity max|A2 - A0| = {diff:.2e}")

    # 2. 2-epoch smoke across A0, A1a, A1b, A2
    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["data"].update({"task": "reconstruction", "cond_source": "past", "win_size": 32})
    smoke_cfg["model"].update({"sfa_hidden": 32})
    tr_curr, _ = make_recon_indices(len(tr_s), 32, stride=8, require_past=True, cond_source="past")
    ext = WindowFeatureExtractor(pca_dim=12, seed=42)
    feats = ext.fit_transform(gather_windows_np(tr_s, tr_curr, 32))
    km = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=2).fit(feats)
    centroids = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    dist_scale = compute_dist_scale(feats, km.cluster_centers_.astype(np.float32), seed=42)
    e_bank = CLIPTextEncoder(normalize=True, mock=True, text_dim=512)([f"sv smoke regime {i}" for i in range(8)])
    e_rand = make_random_orthogonal_bank(8, 512, seed=42)
    r_real = SemanticBankGuidance(centroids, e_bank, tau=0.5, dist_scale=dist_scale)
    r_rand = SemanticBankGuidance(centroids, e_rand, tau=0.5, dist_scale=dist_scale)

    dev = torch.device("cpu")
    for arm, rtr, ex in [("A0", None, None), ("A1a", r_rand, ext), ("A1b", None, None), ("A2", r_real, ext)]:
        res = _train_and_eval_streamvae(
            arm, tr_s, te_s, lb_s, smoke_cfg, dev, 42,
            router=rtr, extractor=ex, epochs_override=2,
            win_size_override=32, hidden_dim_override=32, latent_dim_override=16,
            train_stride_override=16, batch_size_override=64, log_fn=log,
        )
        assert math.isfinite(res["train_loss_last"]) and math.isfinite(res["metrics"]["VUS-PR"])
        assert all(math.isfinite(v["VUS-PR"]) for v in res["metrics_by_view"].values())
        if arm == "A2":
            ne = res["diag"].get("norm_entropy", -1.0)
            assert 0.1 < ne < 0.95, f"StreamVAESFA norm_entropy out of (0.1, 0.95): {ne:.4f}"
            log(f"  [PASS] A2 StreamVAESFA norm_entropy = {ne:.4f} (dist_scale={dist_scale:.4f})")
    log("=== STREAM-VAE STAGE SMOKE PASSED ===")


def _train_and_eval_crossad(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    seed: int,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    sfa_mode: str | None = None,
    epochs_override: int | None = None,
    win_size_override: int | None = None,
    d_model_override: int | None = None,
    layers_override: int | None = None,
    n_heads_override: int | None = None,
    bank_size_override: int | None = None,
    train_stride_override: int | None = None,
    eval_stride_override: int | None = None,
    batch_size_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Train & evaluate CrossAD + plug-in ModifiedSFA (AMP with fp32 FFT/EMA guards)."""
    set_seed(seed)
    t0 = time.perf_counter()

    ca_cfg = cfg["crossad"]
    cond_source = str(cfg["data"].get("cond_source", "past"))
    win_size = int(win_size_override if win_size_override is not None else ca_cfg["win_size"])
    tr_stride = int(train_stride_override if train_stride_override is not None else ca_cfg["train_stride"])
    ev_stride = int(eval_stride_override if eval_stride_override is not None else ca_cfg.get("eval_stride", 1))
    val_ratio = float(cfg["data"]["val_ratio"])
    epochs = int(epochs_override if epochs_override is not None else ca_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else ca_cfg["batch_size"])
    eval_batch_size = int(batch_size_override * 2 if batch_size_override is not None else ca_cfg.get("eval_batch_size", batch_size * 2))
    lr = float(ca_cfg["lr"])
    wd = float(ca_cfg["weight_decay"])
    grad_clip = float(ca_cfg["grad_clip"])
    patience = int(ca_cfg["patience"])
    max_buffer = int(cfg["training"]["max_buffer"])
    n_channels = train_np.shape[1]

    d_model = int(d_model_override if d_model_override is not None else ca_cfg["d_model"])
    e_layers = int(layers_override if layers_override is not None else ca_cfg["e_layers"])
    d_layers = int(layers_override if layers_override is not None else ca_cfg["d_layers"])
    m_layers = int(layers_override if layers_override is not None else ca_cfg["m_layers"])
    n_heads = int(n_heads_override if n_heads_override is not None else ca_cfg["n_heads"])
    bank_size = int(bank_size_override if bank_size_override is not None else ca_cfg["bank_size"])

    all_in, all_cond = make_recon_indices(
        len(train_np), win_size, stride=tr_stride, require_past=(cond_source == "past"), cond_source=cond_source
    )
    te_in, te_cond = make_recon_indices(
        len(test_np), win_size, stride=ev_stride, require_past=False, cond_source=cond_source
    )
    n_tr, _ = _split_train_val_len(len(all_in), val_ratio)
    tr_in, va_in = all_in[:n_tr], all_in[n_tr:]
    tr_cond, va_cond = all_cond[:n_tr], all_cond[n_tr:]

    tr_feats_t = va_feats_t = te_feats_t = None
    tr_raw_t = va_raw_t = te_raw_t = None
    use_raw = raw_caption_entry is not None and raw_caption_mode is not None
    if use_raw:
        assert raw_caption_entry is not None and raw_caption_mode is not None
        tr_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", tr_in, win_size, raw_caption_mode).to(device)
        va_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", va_in, win_size, raw_caption_mode).to(device)
        te_raw_t = lookup_raw_caption_embs(raw_caption_entry, "test", te_in, win_size, raw_caption_mode).to(device)
    elif router is not None and extractor is not None:
        tr_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, tr_cond, win_size))).to(device)
        va_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, va_cond, win_size))).to(device)
        te_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(test_np, te_cond, win_size))).to(device)
        router = router.to(device).eval()

    train_s = torch.from_numpy(train_np).to(device)
    test_s = torch.from_numpy(test_np).to(device)
    tr_in_t, va_in_t, te_in_t = torch.from_numpy(tr_in).to(device), torch.from_numpy(va_in).to(device), torch.from_numpy(te_in).to(device)
    tr_co_t, va_co_t, te_co_t = torch.from_numpy(tr_cond).to(device), torch.from_numpy(va_cond).to(device), torch.from_numpy(te_cond).to(device)
    w_offs = torch.arange(win_size, device=device)

    use_sfa = arm_name in {"A1a", "A1b", "A2", "A3", "A3shuf", "A3curr"}
    cond_dim: int | None = None
    if use_sfa:
        if arm_name == "A1b":
            cond_dim = 4 * n_channels + 2
        elif use_raw:
            assert tr_raw_t is not None
            cond_dim = int(tr_raw_t.shape[1])
        else:
            assert router is not None
            cond_dim = router.text_dim

    model = CrossADSFA(
        win_size=win_size,
        n_feats=n_channels,
        patch_len=int(ca_cfg["patch_len"]),
        ms_kernels=ca_cfg["ms_kernels"],
        ms_method=str(ca_cfg.get("ms_method", "average_pooling")),
        d_model=d_model,
        d_ff=ca_cfg.get("d_ff"),
        e_layers=e_layers,
        d_layers=d_layers,
        m_layers=m_layers,
        n_heads=n_heads,
        attn_dropout=float(ca_cfg.get("attn_dropout", 0.1)),
        proj_dropout=float(ca_cfg.get("proj_dropout", 0.1)),
        ff_dropout=float(ca_cfg.get("ff_dropout", 0.1)),
        norm=str(ca_cfg.get("norm", "layernorm")),
        activation=str(ca_cfg.get("activation", "gelu")),
        topk=int(ca_cfg.get("topk", 10)),
        n_query=int(ca_cfg.get("n_query", 5)),
        query_len=int(ca_cfg.get("query_len", 5)),
        bank_size=bank_size,
        decay=float(ca_cfg.get("decay", 0.95)),
        epsilon=float(ca_cfg.get("epsilon", 1e-5)),
        cond_dim=cond_dim,
        sfa_hidden=int(cfg["model"]["sfa_hidden"]),
        sfa_mode=sfa_mode or str(cfg["model"]["sfa_mode"]),
        zero_init_sfa=bool(cfg["model"]["zero_init_sfa"]),
        normalize_cond=bool(cfg["model"]["normalize_cond"]),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def get_batch(series: torch.Tensor, in_idx: torch.Tensor, co_idx: torch.Tensor, feats_all: torch.Tensor | None, raw_all: torch.Tensor | None, sel: torch.Tensor):
        si = in_idx[sel]
        x_in = series[si.unsqueeze(1) + w_offs.unsqueeze(0)]
        cond = None
        ent = None
        if use_sfa:
            if arm_name == "A1b":
                sc = co_idx[sel]
                x_co = x_in if cond_source == "curr" else series[sc.unsqueeze(1) + w_offs.unsqueeze(0)]
                cond = compute_numeric_stats_batch(x_co)
            elif raw_all is not None:
                cond = raw_all[sel]
            else:
                assert router is not None and feats_all is not None
                cond, ent, _ = router(feats_all[sel])
        return x_in, cond, ent

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    last_diag: dict[str, float] = {}
    last_train_loss = float("nan")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_in_t), generator=gen, device=device)
        tr_loss_sum = torch.zeros(1, device=device)
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            sel = perm[start : start + batch_size]
            x_in, cond, _ = get_batch(train_s, tr_in_t, tr_co_t, tr_feats_t, tr_raw_t, sel)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x_in, cond=cond, return_diag=False)
                loss = out["recon_loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += loss.detach()
            n_batches += 1

        last_train_loss = float((tr_loss_sum / max(n_batches, 1)).item())

        model.eval()
        va_loss_sum = torch.zeros(1, device=device)
        va_n = 0
        diag_accum: dict[str, list[float]] = {}
        ent_vals: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(va_in_t), eval_batch_size):
                sel = torch.arange(start, min(start + eval_batch_size, len(va_in_t)), device=device)
                x_in, cond, ent = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(x_in, cond=cond, return_diag=(start == 0 and use_sfa))
                    vloss = out["recon_loss"]
                    if out["diag"] is not None:
                        for k, v in out["diag"].items():
                            diag_accum.setdefault(k, []).append(float(v.item()))
                if ent is not None:
                    ent_vals.append(float(ent.mean().item()))
                va_loss_sum += vloss * len(sel)
                va_n += len(sel)

        val_loss = float((va_loss_sum / max(va_n, 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[{arm_name}/crossad] Non-finite val_loss at epoch {ep}.")
        if diag_accum:
            last_diag = {k: float(np.mean(v)) for k, v in diag_accum.items()}
        if ent_vals:
            last_diag["norm_entropy"] = float(np.mean(ent_vals))

        if val_loss < best_score - 1e-6:
            best_score = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    ep_mse_chunks, wm_mse_chunks, ep_ch_chunks, te_ent_vals = [], [], [], []
    full_len = len(test_np)
    ov_sum = np.zeros(full_len, dtype=np.float64) if ev_stride > 1 else None
    ov_cnt = np.zeros(full_len, dtype=np.float64) if ev_stride > 1 else None
    with torch.inference_mode():
        for start in range(0, len(te_in_t), eval_batch_size):
            sel = torch.arange(start, min(start + eval_batch_size, len(te_in_t)), device=device)
            x_in, cond, ent = get_batch(test_s, te_in_t, te_co_t, te_feats_t, te_raw_t, sel)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ch_score = model.infer(x_in, cond=cond)  # (B, W, D)
                pt_score = ch_score.mean(dim=-1)  # (B, W)
            ep_ch_chunks.append(ch_score[:, -1].float().cpu().numpy())
            pt_np = pt_score.float().cpu().numpy()
            ep_mse_chunks.append(pt_np[:, -1])
            wm_mse_chunks.append(pt_np.mean(axis=-1))
            if ov_sum is not None and ov_cnt is not None:
                starts_np = te_in[start : start + len(sel)]
                for bi, s_pos in enumerate(starts_np):
                    ov_sum[s_pos : s_pos + win_size] += pt_np[bi]
                    ov_cnt[s_pos : s_pos + win_size] += 1.0
            if ent is not None:
                te_ent_vals.append(float(ent.mean().item()))

    va_ch_chunks = []
    with torch.inference_mode():
        for start in range(0, len(va_in_t), eval_batch_size):
            sel = torch.arange(start, min(start + eval_batch_size, len(va_in_t)), device=device)
            x_in, cond, _ = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ch_score = model.infer(x_in, cond=cond)
            va_ch_chunks.append(ch_score[:, -1].float().cpu().numpy())
    ep_log = log_channel_scores(np.concatenate(ep_ch_chunks, axis=0), channel_error_scale(np.concatenate(va_ch_chunks, axis=0)))

    ep_arr = np.concatenate(ep_mse_chunks, axis=0)
    wm_arr = np.concatenate(wm_mse_chunks, axis=0)
    metrics_by_view: dict[str, dict[str, float]] = {}
    if ev_stride == 1:
        ep_mse_s, wm_end_s = align_recon_scores(ep_arr, wm_arr, full_len, win_size)
        ep_log_s, _ = align_recon_scores(ep_log, wm_arr, full_len, win_size)
        wm_ctr_s = _align_center_pad(wm_arr, win_size, full_len)
        m_ep_mse = evaluate_all(test_label, ep_mse_s, max_buffer=max_buffer)
        m_wm_end = evaluate_all(test_label, wm_end_s, max_buffer=max_buffer)
        m_wm_ctr = evaluate_all(test_label, wm_ctr_s, max_buffer=max_buffer)
        metrics_by_view = {
            "endpoint_mse": m_ep_mse,
            "win_mean_end": m_wm_end,
            "win_mean_center": m_wm_ctr,
        }
    else:
        assert ov_sum is not None and ov_cnt is not None
        end_pos = te_in + (win_size - 1)
        all_pos = np.arange(full_len)
        ep_mse_s = np.interp(all_pos, end_pos, ep_arr).astype(np.float32)
        ep_log_s = np.interp(all_pos, end_pos, ep_log).astype(np.float32)
        wm_end_s = np.interp(all_pos, end_pos, wm_arr).astype(np.float32)
        dense_wm = np.interp(np.arange(full_len - win_size + 1), te_in, wm_arr).astype(np.float32)
        wm_ctr_s = _align_center_pad(dense_wm, win_size, full_len)
        valid = ov_cnt > 0
        ov_arr = np.zeros(full_len, dtype=np.float32)
        ov_arr[valid] = (ov_sum[valid] / ov_cnt[valid]).astype(np.float32)
        if not np.all(valid):
            ov_arr = np.interp(all_pos, all_pos[valid], ov_arr[valid]).astype(np.float32)
        m_ep_mse = evaluate_all(test_label, ep_mse_s, max_buffer=max_buffer)
        m_wm_end = evaluate_all(test_label, wm_end_s, max_buffer=max_buffer)
        m_wm_ctr = evaluate_all(test_label, wm_ctr_s, max_buffer=max_buffer)
        m_ov = evaluate_all(test_label, ov_arr, max_buffer=max_buffer)
        metrics_by_view = {
            "endpoint_mse": m_ep_mse,
            "win_mean_end": m_wm_end,
            "win_mean_center": m_wm_ctr,
            "overlap_mean": m_ov,
        }
    metrics_by_view["endpoint_log"] = evaluate_all(test_label, ep_log_s, max_buffer=max_buffer)
    score_mode = resolve_score_mode(str(cfg["training"]["score_mode"]))
    m_primary = metrics_by_view["endpoint_log" if score_mode == "log" else "endpoint_mse"]

    if te_ent_vals:
        last_diag["test_norm_entropy"] = float(np.mean(te_ent_vals))
    if use_raw and tr_raw_t is not None and te_raw_t is not None:
        last_diag["raw_nonzero_tr"] = float((tr_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
        last_diag["raw_nonzero_te"] = float((te_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        disp_name = f"{arm_name}_{sfa_mode}" if (use_sfa and sfa_mode is not None) else arm_name
        diag_str = (" | " + ", ".join(f"{k}={v:.4f}" for k, v in last_diag.items())) if last_diag else ""
        ov_str = f", ov={metrics_by_view['overlap_mean']['VUS-PR']:.4f}" if "overlap_mean" in metrics_by_view else ""
        log_fn(
            f"  [{disp_name:15s}] log={metrics_by_view['endpoint_log']['VUS-PR']:.4f} ep_mse={m_ep_mse['VUS-PR']:.4f} (wm_end={m_wm_end['VUS-PR']:.4f}, "
            f"wm_ctr={m_wm_ctr['VUS-PR']:.4f}{ov_str}) AUPRC={m_primary['AUPRC']:.4f} "
            f"best_ep={best_epoch}/{epochs} val={best_score:.4f} ({elapsed:.1f}s){diag_str}"
        )

    return {
        "arm": arm_name,
        "backbone": "crossad",
        "win_size": win_size,
        "eval_stride": ev_stride,
        "score_mode": score_mode,
        "metrics": m_primary,
        "metrics_secondary": m_wm_end,
        "metrics_by_view": metrics_by_view,
        "train_loss_last": last_train_loss,
        "best_val_score": best_score,
        "best_epoch": best_epoch,
        "diag": last_diag,
        "elapsed_sec": round(elapsed, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def run_smoke_crossad(cfg: dict[str, Any], log: Any) -> None:
    log("=== STAGE SMOKE (CrossAD + ModifiedSFA, win_size=192, cond_source='past') ===")
    set_seed(int(cfg["seed"]))
    smd_root = _resolve_smd_root(cfg)
    if (smd_root / "train" / "machine-1-1.txt").is_file():
        tr, te, lb = load_smd_machine(smd_root, "machine-1-1")
        tr_s, te_s, lb_s = tr[:1400], te[:900], lb[:900].copy()
        if lb_s.sum() == 0:
            lb_s[450:490] = 1
            te_s[450:490] += 5.0
    else:
        log("  [INFO] SMD machine-1-1 not found locally; using deterministic synthetic 38-ch series for smoke test.")
        rng = np.random.default_rng(int(cfg["seed"]))
        t_tr = np.linspace(0, 40 * math.pi, 1400, dtype=np.float32)[:, None]
        t_te = np.linspace(0, 26 * math.pi, 900, dtype=np.float32)[:, None]
        phase = rng.uniform(0, 2 * math.pi, size=(1, 38)).astype(np.float32)
        tr_s = (np.sin(t_tr + phase) + 0.1 * rng.standard_normal((1400, 38))).astype(np.float32)
        te_s = (np.sin(t_te + phase) + 0.1 * rng.standard_normal((900, 38))).astype(np.float32)
        lb_s = np.zeros(900, dtype=np.int64)
        lb_s[450:490] = 1
        te_s[450:490] += 5.0

    ca_cfg = cfg["crossad"]
    win_size = int(ca_cfg["win_size"])
    device, use_amp, amp_dtype = get_device_and_amp(bool(cfg["training"].get("use_amp", True)))

    # 1. Exact zero-init parity check at default win_size=192 (ms_pn == 31)
    m0 = CrossADSFA(
        win_size=win_size, patch_len=int(ca_cfg["patch_len"]), ms_kernels=ca_cfg["ms_kernels"],
        d_model=32, e_layers=1, d_layers=1, m_layers=1, n_heads=2, bank_size=8, cond_dim=None,
    ).eval()
    m2 = CrossADSFA(
        win_size=win_size, patch_len=int(ca_cfg["patch_len"]), ms_kernels=ca_cfg["ms_kernels"],
        d_model=32, e_layers=1, d_layers=1, m_layers=1, n_heads=2, bank_size=8,
        cond_dim=512, sfa_hidden=32, zero_init_sfa=True,
    ).eval()
    assert m0.ms_pn == 31, f"Expected ms_pn=31 for win_size={win_size}, got {m0.ms_pn}"
    m2.load_state_dict(m0.state_dict(), strict=False)
    with torch.no_grad():
        xd = torch.randn(2, win_size, tr_s.shape[1])
        diff = (m2.infer(xd, cond=torch.randn(2, 512)) - m0.infer(xd)).abs().max().item()
    assert diff < 1e-6, f"CrossADSFA zero-init parity FAILED: {diff}"
    log(f"  [PASS] CrossADSFA ms_pn={m0.ms_pn}, zero-init parity max|A2 - A0| = {diff:.2e}")

    # 2. 2-epoch smoke across A0, A1a, A1b, A2
    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["data"].update({"task": "reconstruction", "cond_source": "past"})
    smoke_cfg["model"].update({"sfa_hidden": 32})
    tr_curr, _ = make_recon_indices(len(tr_s), win_size, stride=32, require_past=True, cond_source="past")
    ext = WindowFeatureExtractor(pca_dim=12, seed=42)
    feats = ext.fit_transform(gather_windows_np(tr_s, tr_curr, win_size))
    km = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=2).fit(feats)
    centroids = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    dist_scale = compute_dist_scale(feats, km.cluster_centers_.astype(np.float32), seed=42)
    e_bank = CLIPTextEncoder(normalize=True, mock=True, text_dim=512)([f"ca smoke regime {i}" for i in range(8)])
    e_rand = make_random_orthogonal_bank(8, 512, seed=42)
    r_real = SemanticBankGuidance(centroids, e_bank, tau=0.5, dist_scale=dist_scale)
    r_rand = SemanticBankGuidance(centroids, e_rand, tau=0.5, dist_scale=dist_scale)

    log(f"  [INFO] running 2-epoch smoke on device={device} amp={use_amp} ({amp_dtype})")
    for arm, rtr, ex in [("A0", None, None), ("A1a", r_rand, ext), ("A1b", None, None), ("A2", r_real, ext)]:
        res = _train_and_eval_crossad(
            arm, tr_s, te_s, lb_s, smoke_cfg, device, use_amp, amp_dtype, 42,
            router=rtr, extractor=ex, epochs_override=2, win_size_override=win_size,
            d_model_override=32, layers_override=1, n_heads_override=2, bank_size_override=8,
            train_stride_override=32, batch_size_override=16, log_fn=log,
        )
        assert math.isfinite(res["train_loss_last"]) and math.isfinite(res["metrics"]["VUS-PR"])
        assert all(math.isfinite(v["VUS-PR"]) for v in res["metrics_by_view"].values())
        if arm == "A2":
            ne = res["diag"].get("norm_entropy", -1.0)
            assert 0.1 < ne < 0.95, f"CrossADSFA norm_entropy out of (0.1, 0.95): {ne:.4f}"
            log(f"  [PASS] A2 CrossADSFA norm_entropy = {ne:.4f} (dist_scale={dist_scale:.4f})")
    log("=== CROSSAD STAGE SMOKE PASSED ===")


def _train_and_eval_divad(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    sfa_mode: str | None = None,
    epochs_override: int | None = None,
    train_stride_override: int | None = None,
    batch_size_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Train & evaluate DIVAD + plug-in ModifiedSFA (fp32 + TF32; reconstruction and latent score views)."""
    set_seed(seed)
    t0 = time.perf_counter()

    dv_cfg = cfg["divad"]
    cond_source = str(cfg["data"].get("cond_source", "past"))
    win_size = int(dv_cfg["win_size"])
    tr_stride = int(train_stride_override if train_stride_override is not None else dv_cfg["train_stride"])
    val_ratio = float(cfg["data"]["val_ratio"])
    epochs = int(epochs_override if epochs_override is not None else dv_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else dv_cfg["batch_size"])
    eval_batch_size = int(dv_cfg["eval_batch_size"])
    beta = float(dv_cfg["beta"])
    d_weight = float(dv_cfg["d_classifier_weight"])
    grad_clip = float(dv_cfg["grad_clip"])
    patience = int(dv_cfg["patience"])
    score_mode = resolve_score_mode(str(cfg["training"]["score_mode"]))
    primary_score = "endpoint_log" if score_mode == "log" else str(dv_cfg["primary_score"])
    max_buffer = int(cfg["training"]["max_buffer"])
    n_channels = train_np.shape[1]

    all_in, all_cond = make_recon_indices(
        len(train_np), win_size, stride=tr_stride, require_past=(cond_source == "past"), cond_source=cond_source
    )
    te_in, te_cond = make_recon_indices(
        len(test_np), win_size, stride=1, require_past=False, cond_source=cond_source
    )
    n_tr, _ = _split_train_val_len(len(all_in), val_ratio)
    tr_in, va_in = all_in[:n_tr], all_in[n_tr:]
    tr_cond, va_cond = all_cond[:n_tr], all_cond[n_tr:]

    tr_feats_t = va_feats_t = te_feats_t = None
    tr_raw_t = va_raw_t = te_raw_t = None
    use_raw = raw_caption_entry is not None and raw_caption_mode is not None
    if use_raw:
        assert raw_caption_entry is not None and raw_caption_mode is not None
        tr_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", tr_in, win_size, raw_caption_mode).to(device)
        va_raw_t = lookup_raw_caption_embs(raw_caption_entry, "train", va_in, win_size, raw_caption_mode).to(device)
        te_raw_t = lookup_raw_caption_embs(raw_caption_entry, "test", te_in, win_size, raw_caption_mode).to(device)
    elif router is not None and extractor is not None:
        tr_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, tr_cond, win_size))).to(device)
        va_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(train_np, va_cond, win_size))).to(device)
        te_feats_t = torch.from_numpy(extractor.transform(gather_windows_np(test_np, te_cond, win_size))).to(device)
        router = router.to(device).eval()

    train_s = torch.from_numpy(train_np).to(device)
    test_s = torch.from_numpy(test_np).to(device)
    tr_in_t, va_in_t, te_in_t = torch.from_numpy(tr_in).to(device), torch.from_numpy(va_in).to(device), torch.from_numpy(te_in).to(device)
    tr_co_t, va_co_t, te_co_t = torch.from_numpy(tr_cond).to(device), torch.from_numpy(va_cond).to(device), torch.from_numpy(te_cond).to(device)
    w_offs = torch.arange(win_size, device=device)

    use_sfa = arm_name in {"A1a", "A1b", "A2", "A3", "A3shuf", "A3curr"}
    cond_dim: int | None = None
    if use_sfa:
        if arm_name == "A1b":
            cond_dim = 4 * n_channels + 2
        elif use_raw:
            assert tr_raw_t is not None
            cond_dim = int(tr_raw_t.shape[1])
        else:
            assert router is not None
            cond_dim = router.text_dim

    # The authors use one domain per source file; each run here trains on a single machine, hence one domain.
    model = DivadSFA(
        feats=n_channels,
        win_size=win_size,
        n_domains=1,
        latent_dim=int(dv_cfg["latent_dim"]),
        hidden_dim=int(dv_cfg["hidden_dim"]),
        conv_channels=int(dv_cfg["conv_channels"]),
        kernel_size=int(dv_cfg["kernel_size"]),
        prior_components=int(dv_cfg["prior_components"]),
        prior_softplus_scale=float(dv_cfg["prior_softplus_scale"]),
        softplus_shift=float(dv_cfg["softplus_shift"]),
        cond_dim=cond_dim,
        sfa_hidden=int(cfg["model"]["sfa_hidden"]),
        sfa_mode=sfa_mode or str(cfg["model"]["sfa_mode"]),
        zero_init_sfa=bool(cfg["model"]["zero_init_sfa"]),
        normalize_cond=bool(cfg["model"]["normalize_cond"]),
    ).to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=float(dv_cfg["lr"]), weight_decay=float(dv_cfg["weight_decay"]), eps=1e-7)
    set_seed(seed)  # same posterior noise for every arm, whether or not SFA layers were initialized

    def get_batch(series: torch.Tensor, in_idx: torch.Tensor, co_idx: torch.Tensor, feats_all: torch.Tensor | None, raw_all: torch.Tensor | None, sel: torch.Tensor):
        si = in_idx[sel]
        x_in = series[si.unsqueeze(1) + w_offs.unsqueeze(0)]
        cond = None
        ent = None
        if use_sfa:
            if arm_name == "A1b":
                sc = co_idx[sel]
                x_co = x_in if cond_source == "curr" else series[sc.unsqueeze(1) + w_offs.unsqueeze(0)]
                cond = compute_numeric_stats_batch(x_co)
            elif raw_all is not None:
                cond = raw_all[sel]
            else:
                assert router is not None and feats_all is not None
                cond, ent, _ = router(feats_all[sel])
        return x_in, cond, ent

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    last_diag: dict[str, float] = {}
    last_train_loss = float("nan")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_in_t), generator=gen, device=device)
        tr_loss_sum = torch.zeros(1, device=device)
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            sel = perm[start : start + batch_size]
            x_in, cond, _ = get_batch(train_s, tr_in_t, tr_co_t, tr_feats_t, tr_raw_t, sel)
            domain = torch.zeros(len(sel), dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = model.loss(model(x_in, cond=cond), x_in, domain, beta, d_weight)["total"]
            loss.backward()
            clip_grad_per_param_(params, grad_clip)
            opt.step()
            tr_loss_sum += loss.detach()
            n_batches += 1

        last_train_loss = float((tr_loss_sum / max(n_batches, 1)).item())

        model.eval()
        va_sums: dict[str, torch.Tensor] = {}
        va_n = 0
        diag_accum: dict[str, list[float]] = {}
        ent_vals: list[float] = []
        # The validation loss samples the posterior like the authors do, with the same noise at every epoch.
        with torch.inference_mode(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            for start in range(0, len(va_in_t), eval_batch_size):
                sel = torch.arange(start, min(start + eval_batch_size, len(va_in_t)), device=device)
                x_in, cond, ent = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
                domain = torch.zeros(len(sel), dtype=torch.long, device=device)
                out = model(x_in, cond=cond, return_diag=(start == 0 and use_sfa))
                for k, v in model.loss(out, x_in, domain, beta, d_weight).items():
                    va_sums[k] = va_sums.get(k, 0.0) + v * len(sel)
                if out["diag"] is not None:
                    for k, v in out["diag"].items():
                        diag_accum.setdefault(k, []).append(float(v.item()))
                if ent is not None:
                    ent_vals.append(float(ent.mean().item()))
                va_n += len(sel)

        va_means = {k: float((v / max(va_n, 1)).item()) for k, v in va_sums.items()}
        val_loss = va_means["total"]
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[{arm_name}/divad] Non-finite val_loss at epoch {ep}.")

        if val_loss < best_score - 1e-6:
            best_score = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            last_diag = {k: float(np.mean(v)) for k, v in diag_accum.items()}
            if ent_vals:
                last_diag["norm_entropy"] = float(np.mean(ent_vals))
            last_diag.update({f"val_{k}": va_means[k] for k in ("nll", "zy_kl", "zd_kl", "d_loss")})
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Aggregated posterior of z_y on normal (train + val) windows, for the agg_post score.
    with torch.inference_mode():
        zy_normal = torch.cat([
            model.qzy_x(train_s[idx.unsqueeze(1) + w_offs.unsqueeze(0)]).mean
            for idx in torch.cat([tr_in_t, va_in_t]).split(eval_batch_size)
        ]).cpu().numpy()
    agg_post = GaussianMixture(n_components=int(dv_cfg["agg_post_components"]), random_state=0).fit(zy_normal)

    ep_nll_chunks, ep_mse_chunks, wm_nll_chunks, prior_chunks, agg_chunks, ep_ch_chunks, te_ent_vals = [], [], [], [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(te_in_t), eval_batch_size):
            sel = torch.arange(start, min(start + eval_batch_size, len(te_in_t)), device=device)
            x_in, cond, ent = get_batch(test_s, te_in_t, te_co_t, te_feats_t, te_raw_t, sel)
            out = model(x_in, cond=cond, sample=False)
            nll_pt = -out["px"].log_prob(x_in).mean(dim=-1)       # (B, W)
            mse_pt = (out["px"].mean - x_in).pow(2).mean(dim=-1)  # (B, W)
            zy_mean = out["qzy"].mean
            ep_nll_chunks.append(nll_pt[:, -1].cpu().numpy())
            ep_mse_chunks.append(mse_pt[:, -1].cpu().numpy())
            ep_ch_chunks.append((out["px"].mean - x_in).pow(2)[:, -1].cpu().numpy())
            wm_nll_chunks.append(nll_pt.mean(dim=-1).cpu().numpy())
            prior_chunks.append(-model.pzy.log_prob(zy_mean).cpu().numpy())
            agg_chunks.append(-agg_post.score_samples(zy_mean.cpu().numpy()))
            if ent is not None:
                te_ent_vals.append(float(ent.mean().item()))

    va_ch_chunks = []
    with torch.inference_mode():
        for start in range(0, len(va_in_t), eval_batch_size):
            sel = torch.arange(start, min(start + eval_batch_size, len(va_in_t)), device=device)
            x_in, cond, _ = get_batch(train_s, va_in_t, va_co_t, va_feats_t, va_raw_t, sel)
            out = model(x_in, cond=cond, sample=False)
            va_ch_chunks.append((out["px"].mean - x_in).pow(2)[:, -1].cpu().numpy())
    ep_log = log_channel_scores(np.concatenate(ep_ch_chunks, axis=0), channel_error_scale(np.concatenate(va_ch_chunks, axis=0)))

    wm_nll_arr = np.concatenate(wm_nll_chunks, axis=0)

    def to_end(chunks: list[np.ndarray]) -> np.ndarray:
        return align_recon_scores(np.concatenate(chunks, axis=0), wm_nll_arr, len(test_np), win_size)[0]

    views = {
        "endpoint_log": to_end([ep_log]),
        "endpoint_nll": to_end(ep_nll_chunks),
        "endpoint_mse": to_end(ep_mse_chunks),
        "win_mean_end": to_end(wm_nll_chunks),
        "win_mean_center": _align_center_pad(wm_nll_arr, win_size, len(test_np)),
        "prior_nll": to_end(prior_chunks),
        "agg_post_nll": to_end(agg_chunks),
    }
    if primary_score not in views:
        raise ValueError(f"divad.primary_score must be one of {sorted(views)}, got '{primary_score}'.")
    m_views = {name: evaluate_all(test_label, s, max_buffer=max_buffer) for name, s in views.items()}

    if te_ent_vals:
        last_diag["test_norm_entropy"] = float(np.mean(te_ent_vals))
    if use_raw and tr_raw_t is not None and te_raw_t is not None:
        last_diag["raw_nonzero_tr"] = float((tr_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
        last_diag["raw_nonzero_te"] = float((te_raw_t.abs().sum(dim=-1) > 0).float().mean().item())
    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        disp_name = f"{arm_name}_{sfa_mode}" if (use_sfa and sfa_mode is not None) else arm_name
        diag_str = " | " + ", ".join(f"{k}={v:.4f}" for k, v in last_diag.items())
        log_fn(
            f"  [{disp_name:15s}] log={m_views['endpoint_log']['VUS-PR']:.4f} ep_nll={m_views['endpoint_nll']['VUS-PR']:.4f} (ep_mse={m_views['endpoint_mse']['VUS-PR']:.4f}, "
            f"wm_end={m_views['win_mean_end']['VUS-PR']:.4f}, prior={m_views['prior_nll']['VUS-PR']:.4f}, "
            f"agg_post={m_views['agg_post_nll']['VUS-PR']:.4f}) primary={primary_score} "
            f"AUPRC={m_views[primary_score]['AUPRC']:.4f} best_ep={best_epoch}/{epochs} val={best_score:.4f} ({elapsed:.1f}s){diag_str}"
        )

    return {
        "arm": arm_name,
        "backbone": "divad",
        "win_size": win_size,
        "score_mode": score_mode,
        "primary_score": primary_score,
        "metrics": m_views[primary_score],
        "metrics_secondary": m_views["win_mean_end"],
        "metrics_by_view": m_views,
        "train_loss_last": last_train_loss,
        "best_val_score": best_score,
        "best_epoch": best_epoch,
        "diag": last_diag,
        "elapsed_sec": round(elapsed, 2),
        "n_params": int(sum(p.numel() for p in params)),
    }


def run_smoke_divad(cfg: dict[str, Any], log: Any) -> None:
    win_size = int(cfg["divad"]["win_size"])
    log(f"=== STAGE SMOKE (DIVAD + ModifiedSFA, win_size={win_size}, cond_source='past') ===")
    seed = int(cfg["seed"])
    set_seed(seed)
    smd_root = _resolve_smd_root(cfg)
    if (smd_root / "train" / "machine-1-1.txt").is_file():
        tr, te, lb = load_smd_machine(smd_root, "machine-1-1")
        tr_s, te_s, lb_s = tr[:1400], te[:900], lb[:900].copy()
        if lb_s.sum() == 0:
            lb_s[450:490] = 1
            te_s[450:490] += 5.0
    else:
        log("  [INFO] SMD machine-1-1 not found locally; using deterministic synthetic 38-ch series for smoke test.")
        rng = np.random.default_rng(seed)
        t_tr = np.linspace(0, 40 * math.pi, 1400, dtype=np.float32)[:, None]
        t_te = np.linspace(0, 26 * math.pi, 900, dtype=np.float32)[:, None]
        phase = rng.uniform(0, 2 * math.pi, size=(1, 38)).astype(np.float32)
        tr_s = (np.sin(t_tr + phase) + 0.1 * rng.standard_normal((1400, 38))).astype(np.float32)
        te_s = (np.sin(t_te + phase) + 0.1 * rng.standard_normal((900, 38))).astype(np.float32)
        lb_s = np.zeros(900, dtype=np.int64)
        lb_s[450:490] = 1
        te_s[450:490] += 5.0

    # 1. Exact zero-init parity check (A2 vs A0 sharing weights)
    d = tr_s.shape[1]
    m0 = DivadSFA(d, win_size=win_size, cond_dim=None).eval()
    m2 = DivadSFA(d, win_size=win_size, cond_dim=512, sfa_hidden=32, zero_init_sfa=True).eval()
    m2.load_state_dict(m0.state_dict(), strict=False)
    with torch.no_grad():
        xd = torch.randn(4, win_size, d)
        p0 = m0(xd, sample=False)["px"]
        p2 = m2(xd, cond=torch.randn(4, 512), sample=False)["px"]
        diff = max((p2.mean - p0.mean).abs().max().item(), (p2.stddev - p0.stddev).abs().max().item())
    assert diff < 1e-6, f"DivadSFA zero-init parity FAILED: {diff}"
    log(f"  [PASS] DivadSFA zero-init parity max|A2 - A0| = {diff:.2e}")

    # 2. 2-epoch smoke across A0, A1a, A1b, A2
    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["data"].update({"task": "reconstruction", "cond_source": "past"})
    smoke_cfg["model"].update({"sfa_hidden": 32})
    smoke_cfg["divad"].update({"lr": 1.0e-3})
    tr_curr, _ = make_recon_indices(len(tr_s), win_size, stride=8, require_past=True, cond_source="past")
    ext = WindowFeatureExtractor(pca_dim=12, seed=42)
    feats = ext.fit_transform(gather_windows_np(tr_s, tr_curr, win_size))
    km = MiniBatchKMeans(n_clusters=8, random_state=42, n_init=2).fit(feats)
    centroids = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    dist_scale = compute_dist_scale(feats, km.cluster_centers_.astype(np.float32), seed=42)
    e_bank = CLIPTextEncoder(normalize=True, mock=True, text_dim=512)([f"dv smoke regime {i}" for i in range(8)])
    e_rand = make_random_orthogonal_bank(8, 512, seed=42)
    r_real = SemanticBankGuidance(centroids, e_bank, tau=0.5, dist_scale=dist_scale)
    r_rand = SemanticBankGuidance(centroids, e_rand, tau=0.5, dist_scale=dist_scale)

    dev = torch.device("cpu")
    for arm, rtr, ex in [("A0", None, None), ("A1a", r_rand, ext), ("A1b", None, None), ("A2", r_real, ext)]:
        res = _train_and_eval_divad(
            arm, tr_s, te_s, lb_s, smoke_cfg, dev, 42, router=rtr, extractor=ex,
            epochs_override=2, train_stride_override=4, batch_size_override=64, log_fn=log,
        )
        assert math.isfinite(res["train_loss_last"])
        assert all(math.isfinite(v["VUS-PR"]) for v in res["metrics_by_view"].values())
        if arm == "A2":
            ne = res["diag"].get("norm_entropy", -1.0)
            assert 0.1 < ne < 0.95, f"DivadSFA norm_entropy out of (0.1, 0.95): {ne:.4f}"
            assert res["diag"]["beta_c_abs"] > 0, "DivadSFA text branch did not train."
            log(f"  [PASS] A2 DivadSFA norm_entropy = {ne:.4f} (dist_scale={dist_scale:.4f})")
    log("=== DIVAD STAGE SMOKE PASSED ===")


def _train_and_eval_mscad(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    sfa_mode: str | None = None,
    eval_stride_override: int | None = None,
    batch_size_override: int | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Train & evaluate MSCAD (2026_Guo_MSCAD) + plug-in ModifiedSFA using cfg['mscad']."""
    ms_cfg = cfg["mscad"]
    return train_and_eval_mscad(
        arm_name=arm_name,
        train_np=train_np,
        test_np=test_np,
        test_label=test_label,
        device=device,
        seed=seed,
        win_size=int(ms_cfg["win_size"]),
        patch_sizes=tuple(int(p) for p in ms_cfg["patch_sizes"]),
        d_model=int(ms_cfg["d_model"]),
        n_heads=int(ms_cfg["n_heads"]),
        n_layers_per_scale=int(ms_cfg["n_layers_per_scale"]),
        bridge_depth=int(ms_cfg["bridge_depth"]),
        dropout=float(ms_cfg["dropout"]),
        train_stride=int(ms_cfg["train_stride"]),
        eval_stride=int(eval_stride_override if eval_stride_override is not None else ms_cfg["eval_stride"]),
        val_ratio=float(ms_cfg["val_ratio"]),
        epochs=int(ms_cfg["epochs"]),
        patience=int(ms_cfg["patience"]),
        batch_size=int(batch_size_override if batch_size_override is not None else ms_cfg["batch_size"]),
        eval_batch_size=int(ms_cfg["eval_batch_size"]),
        lr=float(ms_cfg["lr"]),
        max_buffer=int(cfg["training"]["max_buffer"]),
        score_mode=str(cfg["training"]["score_mode"]),
        sfa_mode=sfa_mode or "temporal",
        sfa_hidden=int(ms_cfg["sfa_hidden"]),
        router=router,
        extractor=extractor,
        raw_caption_entry=raw_caption_entry,
        raw_caption_mode=raw_caption_mode,
        log_fn=log_fn,
    )


def run_smoke_mscad(cfg: dict[str, Any], log: Any) -> None:
    ms_cfg = cfg["mscad"]
    win_size = int(ms_cfg["win_size"])
    log(f"=== STAGE SMOKE (MSCAD + ModifiedSFA, win_size={win_size}) ===")
    seed = int(cfg["seed"])
    set_seed(seed)
    smd_root = _resolve_smd_root(cfg)
    if (smd_root / "train" / "machine-1-1.txt").is_file():
        tr, te, lb = load_smd_machine(smd_root, "machine-1-1")
        tr_s, te_s, lb_s = tr[:640, :4], te[:512, :4], lb[:512].copy()
        if lb_s.sum() == 0:
            lb_s[250:290] = 1
            te_s[250:290] += 5.0
    else:
        log("  [INFO] SMD machine-1-1 not found locally; using deterministic synthetic 4-ch series for smoke test.")
        rng = np.random.default_rng(seed)
        t_tr = np.linspace(0, 20 * math.pi, 640, dtype=np.float32)[:, None]
        t_te = np.linspace(0, 16 * math.pi, 512, dtype=np.float32)[:, None]
        phase = rng.uniform(0, 2 * math.pi, size=(1, 4)).astype(np.float32)
        tr_s = (np.sin(t_tr + phase) + 0.1 * rng.standard_normal((640, 4))).astype(np.float32)
        te_s = (np.sin(t_te + phase) + 0.1 * rng.standard_normal((512, 4))).astype(np.float32)
        lb_s = np.zeros(512, dtype=np.int64)
        lb_s[250:290] = 1
        te_s[250:290] += 5.0

    # 1. Exact zero-init parity check (A2 vs A0 sharing base weights)
    m0 = MSCADSFA(
        win_size=win_size, patch_sizes=tuple(int(p) for p in ms_cfg["patch_sizes"]),
        d_model=32, n_heads=2, n_layers_per_scale=1, bridge_depth=1, dropout=0.0, cond_dim=None,
    ).eval()
    m2 = MSCADSFA(
        win_size=win_size, patch_sizes=tuple(int(p) for p in ms_cfg["patch_sizes"]),
        d_model=32, n_heads=2, n_layers_per_scale=1, bridge_depth=1, dropout=0.0,
        cond_dim=512, sfa_hidden=32, sfa_mode="temporal", zero_init_sfa=True,
    ).eval()
    m2.load_state_dict(m0.state_dict(), strict=False)
    with torch.no_grad():
        xd = torch.randn(2, win_size, 1)
        _, s0 = m0(xd)
        _, s2 = m2(xd, cond=torch.randn(2, 512))
        diff = (s2 - s0).abs().max().item()
    assert diff < 1e-6, f"MSCADSFA zero-init parity FAILED: {diff}"
    log(f"  [PASS] MSCADSFA zero-init parity max|A2 - A0| = {diff:.2e}")

    # 2. 2-epoch smoke on A0 & A3_temporal with mock raw caption bank
    def _mock_split(n_pts: int, n_blk: int) -> dict[str, Any]:
        edges = np.linspace(0, n_pts, n_blk + 1, dtype=np.int64)
        embs = F.normalize(torch.randn(n_blk, 512), dim=-1)
        return {
            "starts": edges[:-1],
            "ends": edges[1:],
            "embs": embs,
            "shuf_perm": np.random.default_rng(seed).permutation(n_blk).astype(np.int64),
        }

    mock_raw = {"train": _mock_split(len(tr_s), 5), "test": _mock_split(len(te_s), 4)}
    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["mscad"].update({
        "d_model": 32, "n_heads": 2, "n_layers_per_scale": 1, "bridge_depth": 1,
        "train_stride": 32, "eval_stride": 16, "epochs": 2, "patience": 2,
        "batch_size": 32, "eval_batch_size": 64, "sfa_hidden": 32,
    })
    dev = torch.device("cpu")
    for arm, r_entry, r_mode in [("A0", None, None), ("A3_temporal", mock_raw, "past")]:
        res = _train_and_eval_mscad(
            arm, tr_s, te_s, lb_s, smoke_cfg, dev, seed,
            raw_caption_entry=r_entry, raw_caption_mode=r_mode, sfa_mode="temporal", log_fn=log,
        )
        assert math.isfinite(res["metrics"]["VUS-PR"])
        assert all(math.isfinite(v["VUS-PR"]) for v in res["metrics_by_view"].values())
    log("=== MSCAD STAGE SMOKE PASSED ===")


def _verdict_stage0b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[float]] = {}
    diags_a2: list[dict[str, float]] = []
    for r in rows:
        for arm, vals in r["arms"].items():
            by_arm.setdefault(arm, []).append(vals["metrics"]["VUS-PR"])
        if "A2" in r["arms"]:
            diags_a2.append(r["arms"]["A2"].get("diag", {}))

    means = {k: float(np.mean(v)) for k, v in by_arm.items()}
    if not all(k in means for k in ("A0", "A1a", "A1b", "A2", "KMeans-Dist")):
        out: dict[str, Any] = {"verdict": "ARM_SUBSET", "macro_vus_pr": means}
        if "A0" in means and "A1b" in means:
            out["delta_A1b_vs_A0"] = round(means["A1b"] - means["A0"], 4)
        return out

    d_a0 = means["A2"] - means["A0"]
    d_a1a = means["A2"] - means["A1a"]
    d_a1b = means["A2"] - means["A1b"]
    d_km = means["A2"] - means["KMeans-Dist"]
    d_pca = (means["A2"] - means["PCA-Error"]) if "PCA-Error" in means else None

    film_ok = all(d.get("gamma_c_abs", 0.0) > 1e-3 or d.get("beta_c_abs", 0.0) > 1e-3 for d in diags_a2)
    ent_ok = all(0.1 < d.get("norm_entropy", 0.5) < 0.95 for d in diags_a2)

    if d_a0 >= 0.015 and d_a1a >= 0.005 and d_a1b >= 0.005 and d_km >= 0.005 and film_ok and ent_ok:
        verdict = "GO"
    elif d_a0 > 0:
        verdict = "PIVOT"
    else:
        verdict = "KILL"
    return {
        "verdict": verdict,
        "macro_vus_pr": means,
        "delta_A2_vs_A0": round(d_a0, 4),
        "delta_A2_vs_A1a": round(d_a1a, 4),
        "delta_A2_vs_A1b": round(d_a1b, 4),
        "delta_A2_vs_KMeansDist": round(d_km, 4),
        "delta_A2_vs_PCAError": round(d_pca, 4) if d_pca is not None else None,
        "film_healthy": film_ok,
        "routing_healthy": ent_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-001 TS-SFA runner")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--stage", required=True, choices=["smoke", "0a", "0b", "1"])
    parser.add_argument("--backbone", default="conv", choices=["conv", "streamvae", "crossad", "divad", "mscad"])
    parser.add_argument("--es-mode", default=None, choices=["val_nll", "val_loss"])
    parser.add_argument("--sfa-gate-moe", action="store_true")
    parser.add_argument("--task", default=None, choices=["reconstruction", "forecasting"])
    parser.add_argument("--cond-source", default=None, choices=["past", "curr"])
    parser.add_argument("--eval-stride", type=int, default=None, help="Optional eval_stride override for crossad/mscad.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch_size override for crossad/mscad.")
    parser.add_argument("--machines", default=None, help="Comma-separated SMD machines.")
    parser.add_argument("--shard", default=None, help="Optional shard idx/total (e.g. 0/2) for Colab MPS.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--provider", default=None, choices=["gemini", "openai_compat", "template"])
    parser.add_argument("--mock-clip", action="store_true")
    parser.add_argument("--sfa-ablation", action="store_true", help="Also run channel-only & temporal-only in Stage 0b.")
    parser.add_argument("--arms", default=None, help="Comma-separated arm subset (default: A0,A1a,A1b,A2; supports suffixes e.g. A2_temporal,A1a_temporal; A3_post-temporal puts the text on the decoder output instead of the latent).")
    parser.add_argument("--shared-bank", default=None, help="Path to a shared .pt semantic bank reused across all machines.")
    parser.add_argument("--raw-caption-bank", default=None, help="Path to per-window raw VLM CLIP bank (.pt) for A3/A3shuf/A3curr.")
    parser.add_argument("--out-tag", default=None, help="Optional output filename prefix replacing stage{stage}{sfx}.")
    parser.add_argument("--score", default=None, choices=["log", "mean"], help="Primary anomaly score (default: training.score_mode in the config).")
    parser.add_argument("--align-weight", type=float, default=None)
    parser.add_argument("--rec-weight", type=float, default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.task is not None:
        cfg["data"]["task"] = args.task
    if args.cond_source is not None:
        cfg["data"]["cond_source"] = args.cond_source
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.score is not None:
        cfg["training"]["score_mode"] = args.score
    resolve_score_mode(str(cfg["training"]["score_mode"]))
    if args.align_weight is not None:
        cfg["model"]["align_loss_weight"] = args.align_weight
    if args.rec_weight is not None:
        cfg["model"]["rec_loss_weight"] = args.rec_weight

    task = str(cfg["data"].get("task", "reconstruction"))
    cond_source = str(cfg["data"].get("cond_source", "past"))

    if args.es_mode is not None:
        cfg["streamvae"]["es_mode"] = args.es_mode
    if args.sfa_gate_moe:
        cfg["streamvae"]["sfa_gate_moe"] = True
    backbone = args.backbone
    if backbone in {"streamvae", "crossad", "divad", "mscad"} and task != "reconstruction":
        raise ValueError(f"{backbone} backbone currently supports --task reconstruction only.")

    log, fh = make_logger(args.log_file)
    try:
        if args.stage == "smoke":
            if backbone == "streamvae":
                run_smoke_streamvae(cfg, log)
            elif backbone == "crossad":
                run_smoke_crossad(cfg, log)
            elif backbone == "divad":
                run_smoke_divad(cfg, log)
            elif backbone == "mscad":
                run_smoke_mscad(cfg, log)
            else:
                run_smoke(cfg, log)
            return

        device, use_amp, amp_dtype = get_device_and_amp(bool(cfg["training"].get("use_amp", True)))
        active_win_size = int(cfg[backbone]["win_size"]) if backbone in {"crossad", "divad", "mscad"} else int(cfg["data"]["win_size"])
        log(f"EXP-001 stage={args.stage} backbone={backbone} task={task} cond={cond_source} win={active_win_size} device={device} amp={use_amp} ({amp_dtype}) seed={cfg['seed']}")

        smd_root = _resolve_smd_root(cfg)
        if args.machines:
            machines = [m.strip() for m in args.machines.split(",") if m.strip()]
        elif args.stage == "1":
            machines = list_smd_machines(smd_root)
        else:
            machines = list(cfg["data"]["stage0_machines"])

        if args.shard:
            s_idx, s_tot = [int(x) for x in args.shard.split("/")]
            machines = [m for i, m in enumerate(machines) if i % s_tot == s_idx]
            log(f"Shard {s_idx}/{s_tot}: {len(machines)} machines")

        # Log-scored runs get their own file names, so they never overwrite results scored the old way.
        score_sfx = "_log" if (cfg["training"]["score_mode"] == "log" and task == "reconstruction") else ""
        log(f"Primary score: {'endpoint_log' if score_sfx else 'mean over channels'}")
        seed = int(cfg["seed"])
        provider = args.provider or str(cfg["llm"]["provider"])
        out_dir = HERE / "results"
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.stage == "0a":
            rows = []
            for m in machines:
                log(f"\n--- [{m}] Stage 0a ({task}, 0-LLM Gate) ---")
                tr, te, lb = load_smd_machine(smd_root, m)
                row: dict[str, Any] = {"machine": m}
                if task == "reconstruction":
                    pca_m = _eval_pca_error(tr, te, lb, int(cfg["training"]["max_buffer"]))
                    log(f"  [{'PCA-Error':12s}] VUS-PR={pca_m['VUS-PR']:.4f} AUPRC={pca_m['AUPRC']:.4f} AUROC={pca_m['AUROC']:.4f}")
                    row["PCA-Error"] = pca_m
                else:
                    pers = _eval_persistence(te, lb, int(cfg["data"]["win_size"]), int(cfg["data"]["horizon"]), int(cfg["training"]["max_buffer"]))
                    log(f"  [{'Persistence':12s}] VUS-PR={pers['VUS-PR']:.4f} AUPRC={pers['AUPRC']:.4f} AUROC={pers['AUROC']:.4f}")
                    row["Persistence"] = pers

                km = _eval_kmeans_distance(
                    tr, te, lb, active_win_size, int(cfg["data"]["train_stride"]),
                    int(cfg["kmeans"]["n_clusters"]), int(cfg["kmeans"]["pca_dim"]), float(cfg["kmeans"]["tau"]),
                    seed, int(cfg["training"]["max_buffer"]), cond_source=cond_source,
                )
                log(f"  [{'KMeans-Dist':12s}] VUS-PR={km['VUS-PR']:.4f} AUPRC={km['AUPRC']:.4f} H(w)={km['norm_entropy_mean']:.4f} scale={km['dist_scale']:.2f}")
                row["KMeans-Dist"] = km

                if backbone == "streamvae":
                    row["A0"] = _train_and_eval_streamvae("A0", tr, te, lb, cfg, device, seed, log_fn=log)
                elif backbone == "crossad":
                    row["A0"] = _train_and_eval_crossad("A0", tr, te, lb, cfg, device, use_amp, amp_dtype, seed, eval_stride_override=args.eval_stride, batch_size_override=args.batch_size, log_fn=log)
                elif backbone == "divad":
                    row["A0"] = _train_and_eval_divad("A0", tr, te, lb, cfg, device, seed, log_fn=log)
                elif backbone == "mscad":
                    row["A0"] = _train_and_eval_mscad("A0", tr, te, lb, cfg, device, seed, eval_stride_override=args.eval_stride, batch_size_override=args.batch_size, log_fn=log)
                else:
                    if task == "forecasting":
                        row["DLinear"] = _train_and_eval_model("DLinear", tr, te, lb, cfg, device, use_amp, amp_dtype, seed, is_dlinear=True, log_fn=log)
                    row["A0"] = _train_and_eval_model("A0", tr, te, lb, cfg, device, use_amp, amp_dtype, seed, log_fn=log)

                ref = REF_SMD_SEED42.get(m, {})
                if ref:
                    log(f"  [REF] STREAM-VAE endpoint_nll={ref.get('STREAM-VAE_endpoint_nll')} | center={ref.get('STREAM-VAE_center')}")
                row["ref"] = ref
                rows.append(row)

            keys = ["PCA-Error", "KMeans-Dist", "A0"] if task == "reconstruction" else ["Persistence", "KMeans-Dist", "DLinear", "A0"]
            macro = {
                name: float(np.mean([r[name]["VUS-PR"] if name in {"PCA-Error", "Persistence", "KMeans-Dist"} else r[name]["metrics"]["VUS-PR"] for r in rows]))
                for name in keys
            }
            sfx = f"_{backbone}" if backbone != "conv" else ""
            out_file = out_dir / f"stage0a{sfx}{score_sfx}_results.json"
            out_file.write_text(json.dumps({"stage": "0a", "backbone": backbone, "task": task, "cond_source": cond_source, "seed": seed, "machines": machines, "macro_vus_pr": macro, "rows": rows}, indent=2), encoding="utf-8")
            log(f"\n=== Stage 0a ({backbone}/{task}) Macro VUS-PR: {macro} -> saved {out_file} ===")
            return

        # Stage 0b or Stage 1
        selected_arms = (
            [a.strip() for a in args.arms.split(",") if a.strip()]
            if args.arms
            else ["A0", "A1a", "A1b", "A2"]
        )
        valid_bases = {"A0", "A1a", "A1b", "A2", "A3", "A3shuf", "A3curr"}
        valid_modes = {None, "adaptive", "channel", "temporal", "sum"}
        for arm_spec in selected_arms:
            if arm_spec in {"PCA-Error", "KMeans-Dist", "DLinear"}:
                continue
            if "_" in arm_spec:
                base_arm, mode = arm_spec.split("_", 1)
            else:
                base_arm, mode = arm_spec, None
            fusion_mode = split_sfa_mode(mode)[1] if mode is not None else None  # 'post-temporal' -> 'temporal'
            if base_arm not in valid_bases or fusion_mode not in valid_modes:
                raise ValueError(f"Unsupported arm spec '{arm_spec}'.")

        need_bank = any(a.split("_")[0] in {"A1a", "A2"} for a in selected_arms if a not in {"PCA-Error", "KMeans-Dist", "DLinear"})
        need_raw_bank = any(a.split("_")[0] in {"A3", "A3shuf", "A3curr"} for a in selected_arms if a not in {"PCA-Error", "KMeans-Dist", "DLinear"})
        is_full_default = args.arms is None

        shared_bank_payload = None
        if args.shared_bank and need_bank:
            shared_bank_path = Path(args.shared_bank)
            shared_bank_payload = torch.load(shared_bank_path, map_location="cpu", weights_only=False)
            log(
                f"Loaded SHARED bank {shared_bank_path} "
                f"(machines={len(shared_bank_payload.get('machines', []))}, "
                f"e_bank={tuple(shared_bank_payload['e_bank'].shape)}, "
                f"dist_scale={float(shared_bank_payload.get('dist_scale', 1.0)):.4f}, "
                f"provider={shared_bank_payload.get('provider')}, "
                f"mock={shared_bank_payload.get('is_mock_clip')})"
            )

        raw_bank_payload = None
        if need_raw_bank:
            raw_bank_path = Path(args.raw_caption_bank) if args.raw_caption_bank else (HERE / "results" / "banks" / "smd_raw_vlm_clip.pt")
            if not raw_bank_path.is_file():
                raise FileNotFoundError(f"Raw caption bank not found: {raw_bank_path}")
            raw_bank_payload = torch.load(raw_bank_path, map_location="cpu", weights_only=False)
            log(
                f"Loaded RAW VLM bank {raw_bank_path} "
                f"(machines={len(raw_bank_payload.get('per_machine', {}))}, "
                f"total_captions={raw_bank_payload.get('total_captions')}, "
                f"text_dim={raw_bank_payload.get('text_dim')}, "
                f"mock={raw_bank_payload.get('is_mock_clip')})"
            )

        rows = []
        raw_mode_map = {"A3": "past", "A3shuf": "shuf", "A3curr": "curr"}
        for m in machines:
            log(f"\n--- [{m}] Stage {args.stage} ({task}, cond={cond_source}, arms={selected_arms}) ---")
            tr, te, lb = load_smd_machine(smd_root, m)
            bank = None
            ext = None
            router_real = router_rand = None
            if need_bank:
                bank = (
                    shared_bank_payload
                    if shared_bank_payload is not None
                    else _load_or_build_bank(m, smd_root, cfg, provider, args.mock_clip, win_size_override=active_win_size, log_fn=log)
                )
                ext = WindowFeatureExtractor.from_state_dict(bank["extractor_state"])
                centroids = bank["centroids"]
                dist_scale = float(bank.get("dist_scale", 1.0))
                tau = float(cfg["kmeans"]["tau"])
                router_real = SemanticBankGuidance(centroids, bank["e_bank"], tau=tau, dist_scale=dist_scale)
                router_rand = SemanticBankGuidance(centroids, bank["e_bank_random_orth"], tau=tau, dist_scale=dist_scale)

            raw_entry = raw_bank_payload["per_machine"][m] if (raw_bank_payload is not None) else None

            arms: dict[str, Any] = {}
            if task == "reconstruction" and (is_full_default or "PCA-Error" in selected_arms):
                pca_m = _eval_pca_error(tr, te, lb, int(cfg["training"]["max_buffer"]))
                log(f"  [{'PCA-Error':12s}] VUS-PR={pca_m['VUS-PR']:.4f} AUPRC={pca_m['AUPRC']:.4f}")
                arms["PCA-Error"] = {"metrics": pca_m}

            if is_full_default or "KMeans-Dist" in selected_arms:
                km = _eval_kmeans_distance(
                    tr, te, lb, active_win_size, int(cfg["data"]["train_stride"]),
                    int(cfg["kmeans"]["n_clusters"]), int(cfg["kmeans"]["pca_dim"]), float(cfg["kmeans"]["tau"]),
                    seed, int(cfg["training"]["max_buffer"]), cond_source=cond_source,
                )
                log(f"  [{'KMeans-Dist':12s}] VUS-PR={km['VUS-PR']:.4f} AUPRC={km['AUPRC']:.4f} H(w)={km['norm_entropy_mean']:.4f}")
                arms["KMeans-Dist"] = {"metrics": km}

            if backbone == "streamvae":
                runner_fn = lambda name, rtr=None, ex=None, re=None, rm=None, mode=None: _train_and_eval_streamvae(name, tr, te, lb, cfg, device, seed, router=rtr, extractor=ex, raw_caption_entry=re, raw_caption_mode=rm, sfa_mode=mode, log_fn=log)
            elif backbone == "crossad":
                runner_fn = lambda name, rtr=None, ex=None, re=None, rm=None, mode=None: _train_and_eval_crossad(name, tr, te, lb, cfg, device, use_amp, amp_dtype, seed, router=rtr, extractor=ex, raw_caption_entry=re, raw_caption_mode=rm, sfa_mode=mode, eval_stride_override=args.eval_stride, batch_size_override=args.batch_size, log_fn=log)
            elif backbone == "divad":
                runner_fn = lambda name, rtr=None, ex=None, re=None, rm=None, mode=None: _train_and_eval_divad(name, tr, te, lb, cfg, device, seed, router=rtr, extractor=ex, raw_caption_entry=re, raw_caption_mode=rm, sfa_mode=mode, log_fn=log)
            elif backbone == "mscad":
                runner_fn = lambda name, rtr=None, ex=None, re=None, rm=None, mode=None: _train_and_eval_mscad(name, tr, te, lb, cfg, device, seed, router=rtr, extractor=ex, raw_caption_entry=re, raw_caption_mode=rm, sfa_mode=mode, eval_stride_override=args.eval_stride, batch_size_override=args.batch_size, log_fn=log)
            else:
                runner_fn = lambda name, rtr=None, ex=None, re=None, rm=None, mode=None: _train_and_eval_model(name, tr, te, lb, cfg, device, use_amp, amp_dtype, seed, router=rtr, extractor=ex, raw_caption_entry=re, raw_caption_mode=rm, sfa_mode=mode, log_fn=log)
            for arm_spec in selected_arms:
                if arm_spec in {"PCA-Error", "KMeans-Dist"}:
                    continue
                if arm_spec == "DLinear":
                    if backbone != "conv" or task != "forecasting":
                        raise ValueError("DLinear arm is supported only with --backbone conv --task forecasting.")
                    res = _train_and_eval_model("DLinear", tr, te, lb, cfg, device, use_amp, amp_dtype, seed, is_dlinear=True, log_fn=log)
                    arms["DLinear"] = res
                    continue
                if "_" in arm_spec:
                    base_arm, mode = arm_spec.split("_", 1)
                else:
                    base_arm, mode = arm_spec, None
                rtr = router_rand if base_arm == "A1a" else (router_real if base_arm == "A2" else None)
                ex = ext if base_arm in {"A1a", "A2"} else None
                rm = raw_mode_map.get(base_arm)
                re = raw_entry if rm is not None else None
                res = runner_fn(base_arm, rtr=rtr, ex=ex, re=re, rm=rm, mode=mode)
                res["arm"] = arm_spec
                res["sfa_mode"] = mode or str(cfg["model"]["sfa_mode"])
                if base_arm == "A3curr":
                    res["acausal_diagnostic"] = True
                arms[arm_spec] = res

            if args.sfa_ablation and "A2" in selected_arms:
                for mode in ("channel", "temporal"):
                    arm_key = f"A2_{mode}"
                    if arm_key in arms:
                        continue
                    res = runner_fn("A2", rtr=router_real, ex=ext, mode=mode)
                    res["arm"] = arm_key
                    res["sfa_mode"] = mode
                    arms[arm_key] = res

            rows.append({
                "machine": m,
                "bank_provider": bank["provider"] if bank is not None else "none",
                "is_mock_clip": bank["is_mock_clip"] if bank is not None else False,
                "arms": arms,
            })

        verdict = _verdict_stage0b(rows)
        sfx = f"_{backbone}" if backbone != "conv" else ""
        base_tag = args.out_tag if args.out_tag else f"stage{args.stage}{sfx}"
        tag = base_tag + (f"_s{args.shard.replace('/', 'of')}" if args.shard else "")
        out_file = out_dir / f"{tag}{score_sfx}_results.json"
        out_file.write_text(json.dumps({"stage": args.stage, "backbone": backbone, "task": task, "cond_source": cond_source, "seed": seed, "verdict": verdict, "rows": rows}, indent=2), encoding="utf-8")
        log(f"\n=== Stage {args.stage} ({backbone}/{task}) Verdict: {verdict['verdict']} | Macro VUS-PR: {verdict['macro_vus_pr']} -> saved {out_file} ===")
    finally:
        if fh is not None:
            fh.close()


if __name__ == "__main__":
    main()

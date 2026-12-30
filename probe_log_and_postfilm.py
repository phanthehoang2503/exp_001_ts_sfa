#!/usr/bin/env python3
"""Test user's two-part spec on ConvTSAE_recon (PSM + SMD 28/28, zero-leak 80/20):

Part 1 — Log-normalized channel-wise anomaly score (strictly val-only m[d]):
  e[t, d] = (x_hat[t, d] - x[t, d])^2   (window endpoint, left-padded)
  m[d]    = mean_val(e[:, d]) + 0.001
  s_log[t]= (1/D) * sum_d ln(1 + e[t, d] / m[d])
  (compared side-by-side against standard s_mse[t] = mean_d e[t, d])

Part 2 — Zero-init channel FiLM F(h, c) = gamma * h + beta, (gamma, beta) = MLP(c):
  film_pos='none' : blind Base (A0) — also evaluated w/ post-decoder Dual B2 gates
  film_pos='pre'  : z' = z + F(z, c); x_hat = Decoder(z')
  film_pos='post' : x0 = Decoder(z);  x_hat = x0 + F(x0, c)

9 pre-registered arms (same seed, same chronological 80/20 split, bf16 AMP + TF32):
  base, pre_{past,curr,shuf,gauss}, post_{past,curr,shuf,gauss}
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from probe_encoders import l2_norm_np, resolve_smd_entities_dir
from probe_smd_cure import FastMetricEvaluator, make_gauss_cone, robust_stats, safe_wilcoxon
from raw_caption_bank import lookup_raw_caption_embs
from run_dual_b2_eval import _build_gate_signals
from run_multidataset import _resolve_data_root, load_psm
from src.backbones.conv_ae import ConvTSAE
from src.utils.data_smd import load_smd_machine

METRICS = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "Best-F1")
ALL_ARMS = (
    "base",
    "pre_past",
    "pre_curr",
    "pre_shuf",
    "pre_gauss",
    "post_past",
    "post_curr",
    "post_shuf",
    "post_gauss",
)
B2_ARMS = (
    "raw",
    "b2_ts_0.5",
    "b2_bge_curr_0.5",
    "dual_ts_bge_0.5_0.2",
    "dual_ts_bge_0.5_0.5",
    "dual_ts_shuf_0.5_0.5",
    "dual_ts_gauss_0.5_0.5",
)


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _left_pad_2d(ep_ch: np.ndarray, total_len: int, win_size: int) -> np.ndarray:
    """Align window-endpoint per-channel errors (N_w, D) to [W-1..total_len-1], left-padded."""
    pad_l = win_size - 1
    out = np.empty((total_len, ep_ch.shape[1]), dtype=np.float32)
    out[:pad_l] = ep_ch[0]
    end_idx = min(total_len, pad_l + len(ep_ch))
    out[pad_l:end_idx] = ep_ch[: end_idx - pad_l]
    if end_idx < total_len:
        out[end_idx:] = ep_ch[-1]
    return out


class SimpleFiLM(nn.Module):
    """Zero-init channel FiLM: F(h, c) = gamma * h + beta, (gamma, beta) = MLP(L2norm(c))."""

    def __init__(self, feat_dim: int, text_dim: int = 768, hidden: int = 256) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.fc1 = nn.Linear(text_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2 * feat_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def params_from_cond(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_n = F.normalize(c.float(), dim=-1, eps=1e-8).to(c.dtype)
        gb = self.fc2(F.gelu(self.fc1(c_n)))
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma, beta


class ConvTSAEPrePostFiLM(nn.Module):
    """ConvTSAE_recon with optional exact zero-init FiLM before ('pre') or after ('post') decoder."""

    def __init__(
        self,
        in_channels: int,
        win_size: int = 100,
        latent_channels: int = 128,
        text_dim: int = 768,
        film_hidden: int = 256,
        film_pos: str = "none",
    ) -> None:
        super().__init__()
        if film_pos not in {"none", "pre", "post"}:
            raise ValueError(f"Unsupported film_pos: {film_pos}")
        self.film_pos = film_pos
        self.base = ConvTSAE(
            in_channels=in_channels,
            win_size=win_size,
            task="reconstruction",
            latent_channels=latent_channels,
            cond_dim=None,
        )
        if film_pos == "pre":
            self.film: SimpleFiLM | None = SimpleFiLM(latent_channels, text_dim, film_hidden)
        elif film_pos == "post":
            self.film = SimpleFiLM(in_channels, text_dim, film_hidden)
        else:
            self.film = None

    def forward(
        self, x_in: torch.Tensor, cond: torch.Tensor | None = None, return_diag: bool = False
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        z = self.base.encoder(x_in.transpose(1, 2))  # (B, C, L)
        diag: dict[str, float] | None = None

        if self.film_pos == "pre":
            assert self.film is not None and cond is not None
            g, b = self.film.params_from_cond(cond)
            delta = g.unsqueeze(-1) * z + b.unsqueeze(-1)
            if return_diag:
                h_rms = z.float().pow(2).mean().sqrt().clamp_min(1e-8)
                d_rms = delta.float().pow(2).mean().sqrt()
                diag = {
                    "gamma_abs": float(g.detach().float().abs().mean().item()),
                    "beta_abs": float(b.detach().float().abs().mean().item()),
                    "delta_rel_rms": float((d_rms / h_rms).item()),
                }
            z = z + delta

        assert self.base.recon_decoder is not None
        h = self.base.recon_decoder(z)
        if h.shape[-1] != self.base.win_size:
            h = F.interpolate(h, size=self.base.win_size, mode="linear", align_corners=False)
        x_hat = h.transpose(1, 2)  # (B, W, D)

        if self.film_pos == "post":
            assert self.film is not None and cond is not None
            g, b = self.film.params_from_cond(cond)
            delta = g.unsqueeze(1) * x_hat + b.unsqueeze(1)
            if return_diag:
                h_rms = x_hat.float().pow(2).mean().sqrt().clamp_min(1e-8)
                d_rms = delta.float().pow(2).mean().sqrt()
                diag = {
                    "gamma_abs": float(g.detach().float().abs().mean().item()),
                    "beta_abs": float(b.detach().float().abs().mean().item()),
                    "delta_rel_rms": float((d_rms / h_rms).item()),
                }
            x_hat = x_hat + delta

        return x_hat, diag


def verify_zero_init_parity() -> None:
    """Assert exact step-0 parity across none/pre/post and finite non-zero MLP gradients."""
    torch.manual_seed(0)
    x = torch.randn(4, 100, 25)
    c = F.normalize(torch.randn(4, 768), dim=-1)
    m_base = ConvTSAEPrePostFiLM(25, 100, 128, 768, 256, "none").eval()
    base_state = m_base.base.state_dict()

    with torch.no_grad():
        y_base, _ = m_base(x, None)

    for pos in ("pre", "post"):
        m = ConvTSAEPrePostFiLM(25, 100, 128, 768, 256, pos)
        m.base.load_state_dict(copy.deepcopy(base_state))
        m.eval()
        with torch.no_grad():
            y_pos, _ = m(x, c)
        diff = float((y_pos - y_base).abs().max().item())
        assert diff == 0.0, f"Step-0 parity failed for {pos}: max_abs_diff={diff}"

        # Step-1 & step-2 gradient health check (step 1 wakes fc2, step 2 wakes fc1)
        m.train()
        opt = torch.optim.SGD(m.parameters(), lr=1e-2)
        for step in (1, 2):
            opt.zero_grad(set_to_none=True)
            yh, _ = m(x, c)
            loss = F.mse_loss(yh, x)
            loss.backward()
            g2 = m.film.fc2.weight.grad
            assert g2 is not None and torch.isfinite(g2).all() and float(g2.abs().sum().item()) > 0.0, (
                f"[{pos}] step {step} fc2 grad dead/non-finite!"
            )
            if step == 2:
                g1 = m.film.fc1.weight.grad
                assert g1 is not None and torch.isfinite(g1).all() and float(g1.abs().sum().item()) > 0.0, (
                    f"[{pos}] step 2 fc1 grad dead/non-finite!"
                )
            opt.step()
    _log("[Parity Check] none / pre / post exact diff=0.00e+00 & healthy grads (PASS)")


def _make_cond_bank_with_gauss(bank_entry: dict[str, dict[str, Any]], split_t: int, seed: int) -> dict[str, dict[str, Any]]:
    tr_e_all = l2_norm_np(bank_entry["train"]["embs"].float().numpy())
    tr_ends = np.asarray(bank_entry["train"]["ends"], dtype=np.int64)
    fit_m = tr_ends <= split_t
    if int(fit_m.sum()) < 5:
        fit_m = np.zeros(len(tr_ends), dtype=bool)
        fit_m[: max(1, int(len(tr_ends) * 0.8))] = True
    g_tr, g_te = make_gauss_cone(tr_e_all[fit_m], len(tr_e_all), len(bank_entry["test"]["embs"]), seed=seed)
    gauss_entry = {
        "train": {
            "starts": bank_entry["train"]["starts"],
            "ends": bank_entry["train"]["ends"],
            "embs": torch.from_numpy(g_tr),
            "shuf_perm": bank_entry["train"]["shuf_perm"],
        },
        "test": {
            "starts": bank_entry["test"]["starts"],
            "ends": bank_entry["test"]["ends"],
            "embs": torch.from_numpy(g_te),
            "shuf_perm": bank_entry["test"]["shuf_perm"],
        },
    }
    return {"real": bank_entry, "gauss": gauss_entry}


def _train_eval_arm(
    arm: str,
    tr_fit: np.ndarray,
    tr_cal: np.ndarray,
    te_n: np.ndarray,
    split_t: int,
    banks: dict[str, dict[str, Any]],
    ev: FastMetricEvaluator,
    gates: dict[str, np.ndarray] | None,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    win_size: int = 100,
    train_stride: int = 4,
    eps: float = 0.001,
) -> dict[str, Any]:
    _set_seed(seed)
    t0 = time.perf_counter()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    use_amp = bool(use_bf16)
    amp_dtype = torch.bfloat16
    bs = 512 if device.type == "cuda" else 128

    if arm == "base":
        film_pos, cond_mode = "none", None
    else:
        film_pos, cond_mode = arm.split("_", 1)

    tr_s = torch.from_numpy(np.ascontiguousarray(tr_fit, dtype=np.float32)).to(device)
    ca_s = torch.from_numpy(np.ascontiguousarray(tr_cal, dtype=np.float32)).to(device)
    te_s = torch.from_numpy(np.ascontiguousarray(te_n, dtype=np.float32)).to(device)

    tr_ws_np = np.arange(0, len(tr_fit) - win_size + 1, train_stride, dtype=np.int64)
    ca_ws_tr_np = np.arange(0, len(tr_cal) - win_size + 1, train_stride, dtype=np.int64)
    ca_ws_ev_np = np.arange(0, len(tr_cal) - win_size + 1, 1, dtype=np.int64)
    te_ws_ev_np = np.arange(0, len(te_n) - win_size + 1, 1, dtype=np.int64)

    tr_ws = torch.from_numpy(tr_ws_np).to(device)
    ca_ws_tr = torch.from_numpy(ca_ws_tr_np).to(device)
    ca_ws_ev = torch.from_numpy(ca_ws_ev_np).to(device)
    te_ws_ev = torch.from_numpy(te_ws_ev_np).to(device)
    w_offs = torch.arange(win_size, device=device)

    c_tr = c_ca_tr = c_ca_ev = c_te_ev = None
    if cond_mode is not None:
        b_key = "gauss" if cond_mode == "gauss" else "real"
        lk_mode = "curr" if cond_mode == "gauss" else cond_mode
        be = banks[b_key]
        c_tr = lookup_raw_caption_embs(be, "train", tr_ws_np, win_size, lk_mode).to(device)
        c_ca_tr = lookup_raw_caption_embs(be, "train", ca_ws_tr_np + split_t, win_size, lk_mode).to(device)
        c_ca_ev = lookup_raw_caption_embs(be, "train", ca_ws_ev_np + split_t, win_size, lk_mode).to(device)
        c_te_ev = lookup_raw_caption_embs(be, "test", te_ws_ev_np, win_size, lk_mode).to(device)

    model = ConvTSAEPrePostFiLM(
        in_channels=tr_fit.shape[1],
        win_size=win_size,
        latent_channels=128,
        text_dim=768,
        film_hidden=256,
        film_pos=film_pos,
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
        for st in range(0, len(perm), bs):
            sel = perm[st : st + bs]
            ws = tr_ws[sel]
            xb = tr_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
            cb = c_tr[sel] if c_tr is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred, _ = model(xb, cb, return_diag=False)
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
            for st in range(0, len(ca_ws_tr), bs * 2):
                ws = ca_ws_tr[st : st + bs * 2]
                xb = ca_s[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                cb = c_ca_tr[st : st + bs * 2] if c_ca_tr is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred, _ = model(xb, cb, return_diag=False)
                    vloss = F.mse_loss(pred, xb)
                va_sum += vloss.float() * len(ws)
                va_n += len(ws)
        val_loss = float((va_sum / max(va_n, 1)).item())
        if not math.isfinite(val_loss):
            raise RuntimeError(f"[{arm}] Non-finite val_loss at ep {ep}")
        if val_loss < best_val - 1e-6:
            best_val, best_ep, bad = val_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def _per_ch_endpoint_err(series_t: torch.Tensor, ws_all: torch.Tensor, c_all: torch.Tensor | None, total_len: int, want_diag: bool = False):
        chunks = []
        diags = []
        bs_ev = bs * 4
        with torch.inference_mode():
            for st in range(0, len(ws_all), bs_ev):
                ws = ws_all[st : st + bs_ev]
                xb = series_t[ws.unsqueeze(1) + w_offs.unsqueeze(0)]
                cb = c_all[st : st + bs_ev] if c_all is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred, dg = model(xb, cb, return_diag=(want_diag and cb is not None))
                ep_err = (pred[:, -1, :].float() - xb[:, -1, :].float()).pow(2).cpu().numpy()
                chunks.append(ep_err)
                if dg is not None:
                    diags.append(dg)
        ep_pad = _left_pad_2d(np.concatenate(chunks, axis=0), total_len, win_size)
        dg_mean = {k: float(np.mean([d[k] for d in diags])) for k in diags[0]} if diags else {}
        return ep_pad, dg_mean

    e_cal, _ = _per_ch_endpoint_err(ca_s, ca_ws_ev, c_ca_ev, len(tr_cal), want_diag=False)
    e_te, diag = _per_ch_endpoint_err(te_s, te_ws_ev, c_te_ev, len(te_n), want_diag=(cond_mode is not None))

    # Part 1: exact MSE vs val-normalized LOG score (zero test/label leakage)
    s_mse_cal = e_cal.mean(axis=1)
    s_mse_te = e_te.mean(axis=1)
    m_d = e_cal.mean(axis=0, keepdims=True) + eps
    s_log_cal = np.log1p(e_cal / m_d).mean(axis=1).astype(np.float32)
    s_log_te = np.log1p(e_te / m_d).mean(axis=1).astype(np.float32)

    out: dict[str, Any] = {
        "best_epoch": best_ep,
        "best_val": best_val,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "diag": diag,
        "mse": ev.eval_fast(s_mse_te),
        "log": ev.eval_fast(s_log_te),
    }

    if arm == "base" and gates is not None:
        s_ts = _sigmoid(gates["ts"])
        s_curr = _sigmoid(gates["curr"])
        s_shuf = _sigmoid(gates["shuf"])
        s_gauss = _sigmoid(gates["gauss"])
        for sc_name, (sc_c, sc_t) in (("mse", (s_mse_cal, s_mse_te)), ("log", (s_log_cal, s_log_te))):
            med, scale = robust_stats(sc_c)
            zb = np.nan_to_num((sc_t.astype(np.float64) - med) / scale, nan=0.0, posinf=1e6, neginf=-1e6)
            pos, neg = np.maximum(zb, 0.0), np.minimum(zb, 0.0)
            scored = {
                "raw": zb,
                "b2_ts_0.5": pos * (1.0 + 0.5 * s_ts) + neg,
                "b2_bge_curr_0.5": pos * (1.0 + 0.5 * s_curr) + neg,
                "dual_ts_bge_0.5_0.2": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.2 * s_curr) + neg,
                "dual_ts_bge_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_curr) + neg,
                "dual_ts_shuf_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_shuf) + neg,
                "dual_ts_gauss_0.5_0.5": pos * (1.0 + 0.5 * s_ts) * (1.0 + 0.5 * s_gauss) + neg,
            }
            out[f"base_b2_{sc_name}"] = {a: ev.eval_fast(scored[a]) for a in B2_ARMS}

    return out


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def _summarize(per_entity: dict[str, dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    n = len(per_entity)
    out: dict[str, Any] = {"arms": {}, "base_b2": {}}
    for arm in arms:
        if not all(arm in e for e in per_entity.values()):
            continue
        eps = [e[arm]["best_epoch"] for e in per_entity.values()]
        entry: dict[str, Any] = {
            "best_epoch_mean": float(np.mean(eps)),
            "best_epoch_med": float(np.median(eps)),
        }
        d_keys = list(per_entity[next(iter(per_entity))][arm]["diag"].keys())
        if d_keys:
            entry["diag_mean"] = {dk: float(np.mean([e[arm]["diag"][dk] for e in per_entity.values()])) for dk in d_keys}
        for sc in ("mse", "log"):
            means = {mk: float(np.mean([e[arm][sc][mk] for e in per_entity.values()])) for mk in METRICS}
            sc_e: dict[str, Any] = {"mean": means}
            if "base" in arms and all("base" in e for e in per_entity.values()):
                bv = np.asarray([e["base"][sc]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
                av = np.asarray([e[arm][sc]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
                sc_e["d_base"] = float(np.mean(av - bv))
                if n > 1 and arm != "base":
                    sc_e["wins_base"] = int(np.sum(av > bv))
                    sc_e["p_base"] = safe_wilcoxon(av, bv)
                if arm != "base":
                    pos_p = arm.split("_", 1)[0]
                    for ctrl in ("shuf", "gauss"):
                        ck = f"{pos_p}_{ctrl}"
                        if ck in arms and arm != ck and all(ck in e for e in per_entity.values()):
                            cv = np.asarray([e[ck][sc]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
                            sc_e[f"d_{ctrl}"] = float(np.mean(av - cv))
                            if n > 1:
                                sc_e[f"p_{ctrl}"] = safe_wilcoxon(av, cv)
            entry[sc] = sc_e
        out["arms"][arm] = entry

    if "base" in arms and all("base_b2_mse" in e["base"] for e in per_entity.values()):
        for sc in ("mse", "log"):
            bk = f"base_b2_{sc}"
            raw_v = np.asarray([e["base"][bk]["raw"]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
            ts_v = np.asarray([e["base"][bk]["b2_ts_0.5"]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
            sh_v = np.asarray([e["base"][bk]["dual_ts_shuf_0.5_0.5"]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
            sc_out: dict[str, Any] = {}
            for ba in B2_ARMS:
                av = np.asarray([e["base"][bk][ba]["VUS-PR"] for e in per_entity.values()], dtype=np.float64)
                means = {mk: float(np.mean([e["base"][bk][ba][mk] for e in per_entity.values()])) for mk in METRICS}
                be: dict[str, Any] = {"mean": means, "d_raw": float(np.mean(av - raw_v))}
                if n > 1:
                    be["wins_raw"] = int(np.sum(av > raw_v))
                    be["d_ts"] = float(np.mean(av - ts_v))
                    be["wins_ts"] = int(np.sum(av > ts_v))
                    be["p_ts"] = safe_wilcoxon(av, ts_v)
                    be["p_shuf"] = safe_wilcoxon(av, sh_v)
                sc_out[ba] = be
            out["base_b2"][sc] = sc_out
    return out


def _print_summary(dataset: str, n: int, summary: dict[str, Any]) -> None:
    print("\n" + "=" * 98)
    print(f"SUMMARY: {dataset.upper()} (n={n}) — ConvTSAE_recon MSE vs LOG & PRE vs POST FiLM")
    print("=" * 98)
    for arm, info in summary["arms"].items():
        mm = info["mse"]["mean"]["VUS-PR"]
        ml = info["log"]["mean"]["VUS-PR"]
        dg = info.get("diag_mean", {})
        dg_s = f" | g={dg['gamma_abs']:.3f} b={dg['beta_abs']:.3f} drms={dg['delta_rel_rms']:.3f}" if dg else ""
        if n > 1 and arm != "base":
            pb_m = info["mse"].get("p_base", 1.0)
            pb_l = info["log"].get("p_base", 1.0)
            print(
                f"  {arm:11s} (ep={info['best_epoch_med']:4.1f}) | "
                f"MSE={mm:.4f} (dB={info['mse']['d_base']:+.4f} w={info['mse']['wins_base']:2d} p={pb_m:.3g}) | "
                f"LOG={ml:.4f} (dB={info['log']['d_base']:+.4f} w={info['log']['wins_base']:2d} p={pb_l:.3g}){dg_s}"
            )
        else:
            print(
                f"  {arm:11s} (ep={info['best_epoch_med']:4.1f}) | "
                f"MSE={mm:.4f} (dB={info['mse'].get('d_base', 0.0):+.4f}) | "
                f"LOG={ml:.4f} (dB={info['log'].get('d_base', 0.0):+.4f}) | dLog-MSE={ml - mm:+.4f}{dg_s}"
            )
    if summary["base_b2"]:
        print("\n  --- Base + Post-Decoder Dual B2 (unclipped Z_base) ---")
        for sc in ("mse", "log"):
            print(f"  [{sc.upper()}]")
            for ba in B2_ARMS:
                be = summary["base_b2"][sc][ba]
                v = be["mean"]["VUS-PR"]
                if n > 1:
                    print(
                        f"    {ba:22s} | VUS-PR={v:.4f} (dR={be['d_raw']:+.4f} wR={be['wins_raw']:2d}/{n} "
                        f"dTS={be['d_ts']:+.4f} pTS={be['p_ts']:.3g} pSh={be['p_shuf']:.3g}) | F1={be['mean']['Best-F1']:.4f}"
                    )
                else:
                    print(f"    {ba:22s} | VUS-PR={v:.4f} (dR={be['d_raw']:+.4f}) | F1={be['mean']['Best-F1']:.4f}")


def run_dataset(dataset: str, arms: list[str], device: torch.device, args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    if dataset == "psm":
        data_root = _resolve_data_root("PSM")
        tr_n, te_n, y_te, _ = load_psm(data_root, _log)
        bank = torch.load(HERE / "psm_raw_vlm_bge.pt", map_location="cpu", weights_only=False)
        entities = [("PSM", 0, tr_n, te_n, y_te, {"train": bank["train"], "test": bank["test"]})]
        out_name = "log_postfilm_psm.json"
    else:
        smd_ent = resolve_smd_entities_dir()
        bank = torch.load(HERE / "smd_raw_vlm_bge.pt", map_location="cpu", weights_only=False)
        machines = list(bank["machines"])
        idx_map = {m: i for i, m in enumerate(machines)}
        if args.machines:
            req = {x.strip() for x in args.machines.split(",") if x.strip()}
            machines = [m for m in machines if m in req]
        entities = [(m, idx_map[m], *load_smd_machine(smd_ent, m), bank["per_machine"][m]) for m in machines]
        out_name = f"log_postfilm_smd{len(machines)}.json"

    if args.out_tag:
        out_name = out_name.replace(".json", f"_{args.out_tag}.json")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    sync_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None

    _log(f"=== {dataset.upper()} | n={len(entities)} | arms={arms} | ep={args.epochs} pat={args.patience} | device={device} ===")
    per_entity: dict[str, dict[str, Any]] = {e[0]: {} for e in entities}

    # Precompute evaluators, cond banks, and base Dual B2 gates
    cache: dict[str, Any] = {}
    for ename, eidx, tr_n, te_n, y_te, bentry in entities:
        sp = int(len(tr_n) * 0.8)
        cache[ename] = {
            "sp": sp,
            "ev": FastMetricEvaluator(y_te, max_buffer=10),
            "banks": _make_cond_bank_with_gauss(bentry, sp, seed=args.seed + 307 * (eidx + 1)),
            "gates": _build_gate_signals(tr_n, te_n, bentry, sp, seed=args.seed + 101 * (eidx + 1)) if "base" in arms else None,
        }

    for arm in arms:
        ta = time.perf_counter()
        _log(f"--- Arm: {arm} ({dataset.upper()}, n={len(entities)}) ---")
        for pos_i, (ename, eidx, tr_n, te_n, _, _) in enumerate(entities):
            c = cache[ename]
            sp = c["sp"]
            res = _train_eval_arm(
                arm, tr_n[:sp], tr_n[sp:], te_n, sp, c["banks"], c["ev"], c["gates"],
                device, args.seed + eidx, args.epochs, args.patience,
            )
            per_entity[ename][arm] = res
            if len(entities) == 1 or (pos_i + 1) % 7 == 0 or (pos_i + 1) == len(entities):
                _log(
                    f"  [{arm:10s} {pos_i + 1:2d}/{len(entities)}] {ename:12s} ep={res['best_epoch']:2d} "
                    f"MSE={res['mse']['VUS-PR']:.4f} LOG={res['log']['VUS-PR']:.4f} ({res['elapsed_sec']:.1f}s)"
                )
        summary = _summarize(per_entity, arms)
        nf = _count_nonfinite(summary)
        payload = {
            "meta": {
                "script": "probe_log_and_postfilm.py",
                "dataset": dataset,
                "n_entities": len(entities),
                "arms_completed": list(summary["arms"].keys()),
                "seed": args.seed,
                "epochs": args.epochs,
                "patience": args.patience,
                "eps": 0.001,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "non_finite_count": nf,
            },
            "summary": summary,
            "per_entity": per_entity,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if sync_dir is not None:
            try:
                sync_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_path, sync_dir / out_path.name)
            except Exception as exc:
                _log(f"WARNING Drive sync failed: {exc}")
        _log(f"Saved {out_path} ({out_path.stat().st_size} B, arm {arm} done in {time.perf_counter() - ta:.1f}s, non_finite={nf})")

    _print_summary(dataset, len(entities), _summarize(per_entity, arms))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="psm,smd")
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--machines", default="")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--drive-sync-dir", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    verify_zero_init_parity()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        amp_str = "bf16" if (torch.cuda.is_bf16_supported() and cap[0] >= 8) else "fp32"
        _log(f"CUDA GPU: {props.name} sm_{cap[0]}{cap[1]} ({props.total_memory / 1e9:.1f} GB VRAM, amp={amp_str})")
    else:
        _log("Running on CPU")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for ds in [d.strip().lower() for d in args.datasets.split(",") if d.strip()]:
        run_dataset(ds, arms, device, args)
    _log("ALL DONE!")


if __name__ == "__main__":
    main()

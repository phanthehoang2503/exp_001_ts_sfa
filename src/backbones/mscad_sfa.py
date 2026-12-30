#!/usr/bin/env python3
"""Self-contained reproduced MSCAD (2026_Guo_MSCAD) + zero-init ModifiedSFA plugin for EXP-001.

Mirrors 04_experiments/repro_2026_Guo_MSCAD/upstream_mscad/model.py exactly and injects
per-scale ModifiedSFA right after CrossScaleBridge, before each scale's linear decoder.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.data_smd import WindowFeatureExtractor, align_recon_scores, gather_windows_np
from src.sfa.fusion import AdaptiveFusion
from src.utils.metrics import channel_error_scale, evaluate_all, log_channel_scores, resolve_score_mode
from src.sfa.modified_sfa import ModifiedSFA, apply_output_sfa, build_output_sfa, split_sfa_mode
from raw_caption_bank import lookup_raw_caption_embs
from src.sfa.text_guidance import SemanticBankGuidance


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int, d_model: int):
        super().__init__()
        self.patch_size = patch_size
        self.stride = patch_size // 2
        self.projection = nn.Linear(patch_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.squeeze(-1).unfold(1, self.patch_size, self.stride)
        return self.norm(self.projection(patches))


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError("A scale has more than 512 tokens; reduce win_size or increase patch sizes.")
        return x + self.pe[:, : x.size(1)]


class ScaleBranch(nn.Module):
    def __init__(self, patch_size: int, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = PatchEmbedding(patch_size, d_model)
        self.pos_enc = LearnablePositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.decoder = nn.Linear(d_model, patch_size)

    def encode(self, x: torch.Tensor):
        encoded = self.encoder(self.pos_enc(self.patch_embed(x)))
        original = x.squeeze(-1).unfold(1, self.patch_size, self.patch_embed.stride)
        return encoded, original

    def decode(self, encoded: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        return self.error(self.decoder(encoded), original)

    @staticmethod
    def error(reconstructed: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(reconstructed.float(), original.float(), reduction="none").mean(dim=-1).mean(dim=-1)


class CrossScaleBridge(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, encoded_list):
        if len(encoded_list) < 2:
            return encoded_list
        outputs = []
        for index, query in enumerate(encoded_list):
            context = torch.cat([tokens for other, tokens in enumerate(encoded_list) if other != index], dim=1)
            attention, _ = self.cross_attn(query, context, context, need_weights=False)
            residual = self.norm1(query + attention)
            outputs.append(self.norm2(residual + self.ff(residual)))
        return outputs


class MSCADSFA(nn.Module):
    """Exact MSCAD (2026_Guo_MSCAD) with optional zero-init ModifiedSFA per scale after CrossScaleBridge."""

    def __init__(
        self,
        win_size: int = 128,
        patch_sizes: Sequence[int] = (4, 16, 64),
        d_model: int = 256,
        n_heads: int = 4,
        n_layers_per_scale: int = 2,
        bridge_depth: int = 2,
        dropout: float = 0.1,
        cond_dim: int | None = None,
        sfa_hidden: int = 128,
        sfa_mode: str = "temporal",
        zero_init_sfa: bool = True,
        normalize_cond: bool = True,
    ):
        super().__init__()
        self.win_size = int(win_size)
        self.patch_sizes = tuple(int(p) for p in patch_sizes)
        self.d_model = int(d_model)
        self.cond_dim = cond_dim
        self.sfa_post, sfa_mode = split_sfa_mode(sfa_mode)
        self.branches = nn.ModuleList([
            ScaleBranch(patch, d_model, n_heads, n_layers_per_scale, dropout)
            for patch in self.patch_sizes
        ])
        self.cross_scale_bridge = nn.ModuleList([
            CrossScaleBridge(d_model, n_heads, dropout)
            for _ in range(bridge_depth if len(self.patch_sizes) > 1 else 0)
        ])
        if cond_dim is not None and not self.sfa_post:
            self.sfas = nn.ModuleList([
                ModifiedSFA(
                    feat_channels=d_model,
                    height=1,
                    width=(self.win_size - patch) // (patch // 2) + 1,
                    text_dim=cond_dim,
                    hidden=sfa_hidden,
                    fusion=AdaptiveFusion(d_model, spatial_dims=1),
                    normalize_text=normalize_cond,
                    zero_init=zero_init_sfa,
                    sfa_mode=sfa_mode,
                )
                for patch in self.patch_sizes
            ])
        else:
            self.sfas = None
        # Text on each scale's reconstructed patches instead of the latent (sfa_mode='post...').
        self.out_sfas: nn.ModuleList | None = None
        if cond_dim is not None and self.sfa_post:
            self.out_sfas = nn.ModuleList([
                build_output_sfa(
                    patch, (self.win_size - patch) // (patch // 2) + 1,
                    cond_dim, sfa_hidden, sfa_mode, zero_init_sfa, normalize_cond,
                )
                for patch in self.patch_sizes
            ])

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None, return_diag: bool = False):
        encoded_original = [branch.encode(x) for branch in self.branches]
        encoded = [tokens for tokens, _ in encoded_original]
        for bridge in self.cross_scale_bridge:
            encoded = bridge(encoded)

        diag_items: list[dict[str, torch.Tensor]] = []
        if self.sfas is not None and cond is not None:
            new_encoded = []
            for sfa, tokens in zip(self.sfas, encoded):
                # (B, T_s, d_model) -> (B, d_model, T_s) -> ModifiedSFA -> (B, T_s, d_model)
                fmap = tokens.transpose(1, 2)
                sfa.track_diag = return_diag
                mod = sfa(fmap, cond)
                if return_diag and sfa.last_diag is not None:
                    diag_items.append(sfa.last_diag)
                new_encoded.append(mod.transpose(1, 2))
            encoded = new_encoded

        if self.out_sfas is not None and cond is not None:
            errors = []
            for branch, sfa, tokens, (_, original) in zip(self.branches, self.out_sfas, encoded, encoded_original):
                recon, dg = apply_output_sfa(sfa, branch.decoder(tokens), cond, return_diag)
                errors.append(branch.error(recon, original))
                if dg is not None:
                    diag_items.append(dg)
        else:
            errors = [
                branch.decode(tokens, original)
                for branch, tokens, (_, original) in zip(self.branches, encoded, encoded_original)
            ]
        scale_errors = torch.stack(errors, dim=-1)
        win_scores = scale_errors.mean(dim=-1)
        if return_diag:
            diag = (
                {k: torch.stack([d[k] for d in diag_items]).mean() for k in diag_items[0]}
                if diag_items
                else None
            )
            return scale_errors, win_scores, diag
        return scale_errors, win_scores


def _align_center_pad(scores_win: np.ndarray, win_size: int, total_len: int) -> np.ndarray:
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


def train_and_eval_mscad(
    arm_name: str,
    train_np: np.ndarray,
    test_np: np.ndarray,
    test_label: np.ndarray,
    device: torch.device,
    seed: int = 42,
    win_size: int = 128,
    patch_sizes: Sequence[int] = (4, 16, 64),
    d_model: int = 256,
    n_heads: int = 4,
    n_layers_per_scale: int = 2,
    bridge_depth: int = 2,
    dropout: float = 0.1,
    train_stride: int = 32,
    eval_stride: int = 2,
    val_ratio: float = 0.1,
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 512,
    eval_batch_size: int = 1024,
    lr: float = 1e-3,
    max_buffer: int = 10,
    sfa_mode: str = "temporal",
    sfa_hidden: int = 128,
    router: SemanticBankGuidance | None = None,
    extractor: WindowFeatureExtractor | None = None,
    raw_caption_entry: dict[str, Any] | None = None,
    raw_caption_mode: str | None = None,
    score_mode: str = "mean",
    log_fn: Any = None,
) -> dict[str, Any]:
    """GPU-resident channel-independent MSCAD (+ ModifiedSFA) train & eval loop (bf16 AMP on A100)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.perf_counter()

    n_ch = train_np.shape[1]
    n_tr_win = max(0, (len(train_np) - win_size) // train_stride + 1)
    tr_win_starts = np.arange(n_tr_win, dtype=np.int64) * train_stride
    n_te_win = max(0, (len(test_np) - win_size) // eval_stride + 1)
    te_win_starts = np.arange(n_te_win, dtype=np.int64) * eval_stride

    use_sfa = arm_name != "A0"
    use_raw = use_sfa and raw_caption_entry is not None and raw_caption_mode is not None
    tr_cond_all = te_cond_all = None
    cond_dim: int | None = None
    if use_raw:
        assert raw_caption_entry is not None and raw_caption_mode is not None
        tr_cond_all = lookup_raw_caption_embs(raw_caption_entry, "train", tr_win_starts, win_size, raw_caption_mode).to(device)
        te_cond_all = lookup_raw_caption_embs(raw_caption_entry, "test", te_win_starts, win_size, raw_caption_mode).to(device)
        cond_dim = int(tr_cond_all.shape[1])
    elif use_sfa and router is not None and extractor is not None:
        tr_past_starts = np.maximum(0, tr_win_starts - win_size)
        te_past_starts = np.maximum(0, te_win_starts - win_size)
        tr_f = torch.from_numpy(extractor.transform(gather_windows_np(train_np, tr_past_starts, win_size))).to(device)
        te_f = torch.from_numpy(extractor.transform(gather_windows_np(test_np, te_past_starts, win_size))).to(device)
        router = router.to(device).eval()
        with torch.no_grad():
            tr_cond_all = torch.cat([router(tr_f[i : i + 4096])[0] for i in range(0, len(tr_f), 4096)], dim=0)
            te_cond_all = torch.cat([router(te_f[i : i + 4096])[0] for i in range(0, len(te_f), 4096)], dim=0)
        cond_dim = int(router.text_dim)

    train_s = torch.from_numpy(np.ascontiguousarray(train_np, dtype=np.float32)).to(device)
    test_s = torch.from_numpy(np.ascontiguousarray(test_np, dtype=np.float32)).to(device)
    tr_ws_t = torch.from_numpy(tr_win_starts).to(device)
    te_ws_t = torch.from_numpy(te_win_starts).to(device)
    w_offs = torch.arange(win_size, device=device)

    total_samples = n_tr_win * n_ch
    perm_all = torch.randperm(total_samples, device=device)
    n_val = min(total_samples - 1, max(1, int(total_samples * val_ratio)))
    va_ids = perm_all[:n_val]
    tr_ids = perm_all[n_val:]

    model = MSCADSFA(
        win_size=win_size,
        patch_sizes=patch_sizes,
        d_model=d_model,
        n_heads=n_heads,
        n_layers_per_scale=n_layers_per_scale,
        bridge_depth=bridge_depth,
        dropout=dropout,
        cond_dim=cond_dim,
        sfa_hidden=sfa_hidden,
        sfa_mode=sfa_mode,
        zero_init_sfa=True,
        normalize_cond=True,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    last_diag: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        order = tr_ids[torch.randperm(len(tr_ids), device=device)]
        for start in range(0, len(order), batch_size):
            sel = order[start : start + batch_size]
            ch_idx = sel // n_tr_win
            win_idx = sel % n_tr_win
            t_idx = tr_ws_t[win_idx].unsqueeze(1) + w_offs.unsqueeze(0)
            xb = train_s[t_idx, ch_idx.unsqueeze(1)].unsqueeze(-1)  # (B, W, 1)
            cb = tr_cond_all[win_idx] if tr_cond_all is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, scores = model(xb, cond=cb, return_diag=False)
                loss = scores.mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_sum = torch.zeros(1, device=device)
        diag_acc: dict[str, list[float]] = {}
        with torch.inference_mode():
            for start in range(0, len(va_ids), eval_batch_size):
                sel = va_ids[start : start + eval_batch_size]
                ch_idx = sel // n_tr_win
                win_idx = sel % n_tr_win
                t_idx = tr_ws_t[win_idx].unsqueeze(1) + w_offs.unsqueeze(0)
                xb = train_s[t_idx, ch_idx.unsqueeze(1)].unsqueeze(-1)
                cb = tr_cond_all[win_idx] if tr_cond_all is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if start == 0 and use_sfa:
                        _, scores, dg = model(xb, cond=cb, return_diag=True)
                        if dg is not None:
                            for k, v in dg.items():
                                diag_acc.setdefault(k, []).append(float(v.item()))
                    else:
                        _, scores = model(xb, cond=cb, return_diag=False)
                va_sum += scores.float().sum()
        val_loss = float((va_sum / max(n_val, 1)).item())
        if diag_acc:
            last_diag = {k: float(np.mean(v)) for k, v in diag_acc.items()}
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

    # Score test windows (average across all channels for each window start)
    win_scores = np.zeros(n_te_win, dtype=np.float32)
    win_ch_scores = np.zeros((n_te_win, n_ch), dtype=np.float32)
    win_per_batch = max(1, eval_batch_size // n_ch)
    ch_offs = torch.arange(n_ch, device=device)
    with torch.inference_mode():
        for w0 in range(0, n_te_win, win_per_batch):
            w1 = min(n_te_win, w0 + win_per_batch)
            bw = w1 - w0
            ws_sl = te_ws_t[w0:w1]  # (bw,)
            t_idx = ws_sl.unsqueeze(1) + w_offs.unsqueeze(0)  # (bw, W)
            # Expand to (bw * n_ch, W, 1)
            xw = test_s[t_idx, :].permute(0, 2, 1).reshape(bw * n_ch, win_size, 1)
            cw = te_cond_all[w0:w1].unsqueeze(1).expand(bw, n_ch, -1).reshape(bw * n_ch, -1) if te_cond_all is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, sc = model(xw, cond=cw, return_diag=False)
            sc_ch = sc.float().view(bw, n_ch)
            win_scores[w0:w1] = sc_ch.mean(dim=1).cpu().numpy()
            win_ch_scores[w0:w1] = sc_ch.cpu().numpy()

    # Normal score level of each channel, from the held-out (window, channel) validation pairs
    va_ch_sum = torch.zeros(n_ch, device=device)
    va_ch_cnt = torch.zeros(n_ch, device=device)
    with torch.inference_mode():
        for start in range(0, len(va_ids), eval_batch_size):
            sel = va_ids[start : start + eval_batch_size]
            ch_idx = sel // n_tr_win
            win_idx = sel % n_tr_win
            t_idx = tr_ws_t[win_idx].unsqueeze(1) + w_offs.unsqueeze(0)
            xb = train_s[t_idx, ch_idx.unsqueeze(1)].unsqueeze(-1)
            cb = tr_cond_all[win_idx] if tr_cond_all is not None else None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, sc = model(xb, cond=cb, return_diag=False)
            va_ch_sum.index_add_(0, ch_idx, sc.float())
            va_ch_cnt.index_add_(0, ch_idx, torch.ones_like(sc, dtype=torch.float32))
    ch_mean = torch.where(va_ch_cnt > 0, va_ch_sum / va_ch_cnt.clamp_min(1.0), va_ch_sum.sum() / va_ch_cnt.sum())
    win_log = log_channel_scores(win_ch_scores, channel_error_scale(ch_mean.cpu().numpy()[None]))

    # Map strided window scores to full-length test series (both causal end-align and acausal center-align)
    full_len = len(test_np)
    sum_c = np.zeros(full_len, dtype=np.float64)
    cnt_c = np.zeros(full_len, dtype=np.float64)
    end_s = np.full(full_len, np.nan, dtype=np.float64)
    for w_idx, s_pos in enumerate(te_win_starts):
        val = float(win_scores[w_idx])
        sum_c[s_pos : s_pos + win_size] += val
        cnt_c[s_pos : s_pos + win_size] += 1.0
        end_pos = s_pos + win_size - 1
        if end_pos < full_len:
            end_s[end_pos] = val

    # Fill causal end scores forward/backward cleanly
    valid_e = ~np.isnan(end_s)
    idxs = np.arange(full_len)
    if np.any(valid_e):
        ep_arr = np.interp(idxs, idxs[valid_e], end_s[valid_e]).astype(np.float32)
    else:
        ep_arr = np.zeros(full_len, dtype=np.float32)
    # Causal overlap-free left-pad matches end_pos
    valid_c = cnt_c > 0
    avg_arr = np.zeros(full_len, dtype=np.float32)
    avg_arr[valid_c] = (sum_c[valid_c] / cnt_c[valid_c]).astype(np.float32)
    ctr_arr = _align_center_pad(np.interp(np.arange(len(test_np) - win_size + 1), te_win_starts, win_scores).astype(np.float32), win_size, full_len)

    log_arr = np.interp(idxs, te_win_starts + win_size - 1, win_log).astype(np.float32)
    m_log = evaluate_all(test_label, log_arr, max_buffer=max_buffer)
    m_ep = evaluate_all(test_label, ep_arr, max_buffer=max_buffer)
    m_avg = evaluate_all(test_label, avg_arr, max_buffer=max_buffer)
    m_ctr = evaluate_all(test_label, ctr_arr, max_buffer=max_buffer)
    m_primary = m_log if resolve_score_mode(score_mode) == "log" else m_ep
    elapsed = time.perf_counter() - t0
    if log_fn is not None:
        dg_str = (" | " + ", ".join(f"{k}={v:.4f}" for k, v in last_diag.items())) if last_diag else ""
        log_fn(
            f"  [MSCAD/{arm_name:15s}] log={m_log['VUS-PR']:.4f} end_VUS-PR={m_ep['VUS-PR']:.4f} (avg={m_avg['VUS-PR']:.4f}, ctr={m_ctr['VUS-PR']:.4f}) "
            f"AUPRC={m_primary['AUPRC']:.4f} best_ep={best_epoch}/{epochs} ({elapsed:.1f}s){dg_str}"
        )

    return {
        "arm": arm_name,
        "backbone": "mscad",
        "score_mode": score_mode,
        "metrics": m_primary,
        "metrics_by_view": {
            "win_end_log": m_log,
            "win_end": m_ep,
            "win_overlap_avg": m_avg,
            "win_center": m_ctr,
        },
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "diag": last_diag,
        "elapsed_sec": round(elapsed, 2),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "acausal_diagnostic": (raw_caption_mode == "curr"),
    }

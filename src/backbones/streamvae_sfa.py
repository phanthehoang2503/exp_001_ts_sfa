"""Self-contained STREAM-VAE + ModifiedSFA module for EXP-001 (Colab rz.sh ready).

Vendors exact-math FastLearnableEMA (repro_2026_Ozer_STREAMVAE/fast_ema.py) and
StreamVAEModel architecture (upstream_streamvae/models/streamvae.py), plugging
ModifiedSFA + AdaptiveFusion directly after `out2` (streamvae.py:210) before the decoder.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence

from src.sfa.fusion import AdaptiveFusion
from src.sfa.modified_sfa import ModifiedSFA, apply_output_sfa, build_output_sfa, split_sfa_mode


class MultiheadGQA(nn.Module):
    """Verbatim Grouped Query Attention from streamvae.py."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        bsz, seq_len, _ = query.shape
        q = self.w_q(query).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(key).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(value).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.w_o(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1))


class LearnableSoftThreshold(nn.Module):
    """Verbatim LearnableSoftThreshold from streamvae.py."""

    def __init__(self, n_feats: int, init: float = 1.0) -> None:
        super().__init__()
        self.log_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(init))) * torch.ones(n_feats))

    def forward(self, x: Tensor) -> Tensor:
        tau = F.softplus(self.log_tau).view(1, 1, -1)
        return torch.sign(x) * F.relu(torch.abs(x) - tau)


class FastLearnableEMA(nn.Module):
    """Exact-math vectorized causal EMA (verbatim from repro_2026_Ozer_STREAMVAE/fast_ema.py)."""

    def __init__(self, n_feats: int, init_alpha: float = 0.9) -> None:
        super().__init__()
        alpha = float(init_alpha)
        logit_alpha = math.log(alpha / (1.0 - alpha))
        self.n_feats = int(n_feats)
        self.logit_alpha = nn.Parameter(torch.full((n_feats,), logit_alpha))
        self._cached_T: int = -1
        self.register_buffer("_diff", torch.empty(0), persistent=False)
        self.register_buffer("_tril", torch.empty(0), persistent=False)
        self.register_buffer("_is_first", torch.empty(0), persistent=False)

    def _ensure_indices(self, T: int, device: torch.device, dtype: torch.dtype) -> None:
        if self._cached_T == T and self._diff.device == device and self._diff.dtype == dtype:
            return
        idx = torch.arange(T, device=device)
        diff = (idx[:, None] - idx[None, :]).clamp_min(0).to(dtype)
        tril = (idx[:, None] >= idx[None, :]).to(dtype)
        is_first = torch.zeros(1, T, device=device, dtype=dtype)
        is_first[0, 0] = 1.0
        self._diff = diff
        self._tril = tril
        self._is_first = is_first
        self._cached_T = T

    def forward(self, x: Tensor) -> Tensor:
        _, T, D = x.shape
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        self._ensure_indices(T, x.device, work_dtype)
        logit = self.logit_alpha.to(work_dtype)
        log_alpha = -F.softplus(-logit).view(D, 1, 1)
        one_minus_alpha = torch.sigmoid(-logit).view(D, 1, 1)
        powers = torch.exp(log_alpha * self._diff.unsqueeze(0)) * self._tril.unsqueeze(0)
        scale = self._is_first.unsqueeze(0) + (1.0 - self._is_first.unsqueeze(0)) * one_minus_alpha
        mat = powers * scale
        out = torch.einsum("bjd,dtj->btd", x.to(work_dtype), mat)
        return out.to(x.dtype)


class StreamVAESFA(nn.Module):
    """STREAM-VAE with optional ModifiedSFA + AdaptiveFusion inserted at `out2` (streamvae.py:210)."""

    def __init__(
        self,
        feats: int,
        win_size: int = 100,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        cond_dim: int | None = None,
        sfa_hidden: int = 256,
        sfa_mode: str = "adaptive",
        zero_init_sfa: bool = True,
        normalize_cond: bool = True,
        sfa_gate_moe: bool = False,
    ) -> None:
        super().__init__()
        self.name = "StreamVAESFA"
        self.sfa_post, sfa_mode = split_sfa_mode(sfa_mode)
        self.n_feats = feats
        self.win_size = win_size
        self.n_hidden = hidden_dim
        self.n_latent = latent_dim
        self.beta = 1e-4
        self.sfa_gate_moe = bool(sfa_gate_moe)

        # --- Encoder ---
        self.enc_l1 = nn.LSTM(feats, self.n_hidden, 1, bidirectional=True, batch_first=True)
        self.enc_l2 = nn.LSTM(self.n_hidden * 2, self.n_hidden // 2, 1, bidirectional=True, batch_first=True)
        enc_out_dim = self.n_hidden

        self.inj = nn.Linear(feats, self.n_latent, bias=False)
        self.inj_gate = nn.Parameter(torch.tensor(-2.0))
        self.to_mean = nn.Linear(enc_out_dim + self.n_latent, self.n_latent)
        self.to_logvar = nn.Linear(enc_out_dim + self.n_latent, self.n_latent)

        # --- Core / Dual-Path Attention ---
        self.proj_z = nn.Linear(self.n_latent, self.n_latent)
        self.proj_enc = nn.Linear(enc_out_dim, self.n_latent)
        self.ema_z = FastLearnableEMA(self.n_latent, init_alpha=0.9)
        self.ema_enc = FastLearnableEMA(self.n_latent, init_alpha=0.9)

        heads = max(2, self.n_latent // 8)
        self.attn_a = MultiheadGQA(self.n_latent, heads)
        self.attn_b = MultiheadGQA(self.n_latent, heads)
        self.attn_gain = nn.Parameter(torch.zeros(1))
        self.gate_merge = nn.Linear(2, 1)

        self.ln1 = nn.LayerNorm(self.n_latent)
        self.ffn = nn.Sequential(
            nn.Linear(self.n_latent, self.n_latent * 3),
            nn.GELU(),
            nn.Linear(self.n_latent * 3, self.n_latent),
        )
        self.ln2 = nn.LayerNorm(self.n_latent)
        self.ffn_scale = nn.Parameter(torch.zeros(1))

        # --- Plug-in ModifiedSFA at `out2` ---
        self.sfa: ModifiedSFA | None = None
        if cond_dim is not None and not self.sfa_post:
            fusion = AdaptiveFusion(self.n_latent, spatial_dims=1) if sfa_mode == "adaptive" else None
            self.sfa = ModifiedSFA(
                feat_channels=self.n_latent,
                height=1,
                width=win_size,
                text_dim=cond_dim,
                hidden=sfa_hidden,
                residual=True,
                fusion=fusion,
                normalize_text=normalize_cond,
                zero_init=zero_init_sfa,
                sfa_mode=sfa_mode,
            )

        # --- Decoder ---
        self.dec_l1 = nn.LSTM(self.n_latent, self.n_hidden // 2, 1, bidirectional=True, batch_first=True)
        self.dec_l2 = nn.LSTM(self.n_hidden, self.n_hidden, 1, bidirectional=True, batch_first=True)
        dec_out_dim = self.n_hidden * 2
        self.K = 4

        self.dec_mean_k = nn.Linear(dec_out_dim, feats * self.K)
        self.dec_logvar = nn.Parameter(torch.full((feats,), -1.0))
        self.dec_gate = nn.Linear(self.n_latent, feats * self.K)

        self.event_head = nn.Linear(self.n_latent, feats, bias=False)
        self.event_shrink = LearnableSoftThreshold(feats)
        self.event_gate = nn.Parameter(torch.tensor(-3.0))
        self.ev_gamma = nn.Parameter(torch.zeros(feats))

        # Text on the decoder output instead of the latent (sfa_mode='post...').
        self.out_sfa: ModifiedSFA | None = None
        if cond_dim is not None and self.sfa_post:
            self.out_sfa = build_output_sfa(
                feats, win_size, cond_dim, sfa_hidden, sfa_mode, zero_init_sfa, normalize_cond
            )

    @staticmethod
    def _rms(x: Tensor, eps: float = 1e-8) -> Tensor:
        return (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()

    @staticmethod
    def _first_diff(x: Tensor) -> Tensor:
        d = x[:, 1:] - x[:, :-1]
        z0 = torch.zeros_like(x[:, :1])
        return torch.cat([z0, d], dim=1)

    def forward(
        self,
        x: Tensor,
        cond: Tensor | None = None,
        return_diag: bool = False,
    ) -> dict[str, Any]:
        bs, win, _ = x.shape

        # 1. Encode
        h, _ = self.enc_l1(x)
        h, _ = self.enc_l2(h)
        s = self.inj(x)
        alpha = torch.sigmoid(self.inj_gate)
        h_cat = torch.cat([h, alpha * s], dim=-1)
        mu = self.to_mean(h_cat)
        lv = self.to_logvar(h_cat)
        std = torch.sqrt(F.softplus(lv) + 1e-8)
        z = mu + std * torch.randn_like(mu) if self.training else mu

        # 2. Dual-Path Attention Core
        z_proj = self.proj_z(z)
        enc_proj = self.proj_enc(h)
        enc_smooth = self.ema_enc(enc_proj)
        z_smooth = self.ema_z(z_proj)

        enc_grad = self._first_diff(enc_smooth)
        qa = F.normalize(enc_grad, dim=-1)
        out_a = self.attn_a(qa, qa, z_smooth)

        enc_dev = enc_proj - enc_smooth
        z_dev = z_proj - z_smooth
        qb = F.normalize(enc_dev, dim=-1)
        out_b = self.attn_b(qb, qb, z_dev)

        wa = out_a.pow(2).mean(dim=-1, keepdim=True)
        wb = out_b.pow(2).mean(dim=-1, keepdim=True)
        g = torch.sigmoid(self.gate_merge(torch.cat([wa, wb], dim=-1)))
        attn_out = self.attn_gain * (g * out_a + (1.0 - g) * out_b)

        scale = self._rms(attn_out).detach() / (self._rms(z_proj).detach() + 1e-8)
        out1 = self.ln1(z_proj * scale + attn_out)
        out2 = self.ln2(out1 + self.ffn_scale * self.ffn(out1))

        # 2b. Plug-in ModifiedSFA directly after out2
        diag: dict[str, Tensor] | None = None
        if self.sfa is not None:
            if cond is None:
                raise ValueError("cond is required when ModifiedSFA is enabled.")
            self.sfa.track_diag = return_diag
            out2 = self.sfa(out2.transpose(1, 2), cond).transpose(1, 2)
            if return_diag:
                diag = self.sfa.last_diag

        # 3. Decode
        h_dec, _ = self.dec_l1(out2)
        h_dec, _ = self.dec_l2(h_dec)
        mu_k = self.dec_mean_k(h_dec).view(bs, win, self.n_feats, self.K)

        gate_src = out2 if self.sfa_gate_moe else z_proj
        gate_logits = self.dec_gate(gate_src).view(bs, win, self.n_feats, self.K)
        gate_norm = (gate_logits - gate_logits.mean(-1, keepdim=True)) / (
            gate_logits.std(-1, keepdim=True) + 1e-5
        )
        gate_probs = F.softmax(gate_norm, dim=-1)
        mu_base = (mu_k * gate_probs).sum(dim=-1)

        z_spike = self._first_diff(z_proj)
        ev_raw = self.event_head(z_spike)
        ev_norm = ev_raw / (self._rms(ev_raw.detach()) + 1e-8)
        ev_shrunk = self.event_shrink(ev_norm)
        ev_final = ev_shrunk * self._rms(mu_base.detach()) * torch.exp(self.ev_gamma).view(1, 1, -1)
        ev_res = torch.sigmoid(self.event_gate) * ev_final

        rec_mu = mu_base + ev_res
        if self.out_sfa is not None:
            rec_mu, diag = apply_output_sfa(self.out_sfa, rec_mu, cond, return_diag)
        rec_std = torch.sqrt(F.softplus(self.dec_logvar.view(1, 1, -1)) + 1e-4)

        return {
            "rec_mu": rec_mu,
            "rec_std": rec_std,
            "mu": mu,
            "std": std,
            "gate_probs": gate_probs,
            "ev_res": ev_res,
            "diag": diag,
        }


def streamvae_loss(
    out: dict[str, Any],
    x_in: Tensor,
    beta: float,
    event_l1_weight: float = 1e-3,
) -> tuple[Tensor, Tensor, Tensor]:
    """Verbatim StreamVAE loss returning (total_loss, nll, kl)."""
    dist = Normal(out["rec_mu"], out["rec_std"])
    nll = -dist.log_prob(x_in).sum(dim=(1, 2)).mean()
    q = Normal(out["mu"], out["std"])
    p = Normal(torch.zeros_like(out["mu"]), torch.ones_like(out["std"]))
    kl = kl_divergence(q, p).sum(dim=(1, 2)).mean()
    gates = out["gate_probs"]
    entropy = -(gates * (gates + 1e-8).log()).sum(-1).mean()
    reg_entropy = 0.001 * (math.log(4) * 0.5 - entropy).relu()
    l1_events = out["ev_res"].abs().mean()
    total = nll + beta * kl + reg_entropy + event_l1_weight * l1_events
    return total, nll, kl


def update_controlvae_beta(
    model: StreamVAESFA,
    kl_val: float,
    kl_ema: float | None,
    target_kl: float = 100.0,
) -> float:
    """Verbatim ControlVAE beta update from streamvae.py."""
    kl_ema = kl_val if kl_ema is None else (0.95 * kl_ema + 0.05 * kl_val)
    err = (kl_ema - target_kl) / (target_kl + 1e-8)
    new_beta = model.beta * float(np.exp(0.01 * err))
    model.beta = float(np.clip(new_beta, 1e-6, 10.0))
    return kl_ema

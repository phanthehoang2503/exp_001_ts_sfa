"""Dual-axis Semantic Feature Adjustment mirroring tools/Modified-SFA-main/Modified-SFA-main/Modified_SFA_v1.py."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.sfa.fusion import AdaptiveFusion


def split_sfa_mode(sfa_mode: str) -> tuple[bool, str]:
    """Split the injection point from the fusion mode.

    'temporal' -> (False, 'temporal'): text modulates the latent, before the decoder.
    'post' -> (True, 'adaptive'), 'post-temporal' -> (True, 'temporal'): text modulates the decoder output.
    """
    if sfa_mode == "post":
        return True, "adaptive"
    if sfa_mode.startswith("post-"):
        return True, sfa_mode[len("post-"):]
    return False, sfa_mode


class ModifiedSFA(nn.Module):
    """Channel and spatial/temporal semantic feature adjustment.

    Supports both:
      - 3D TS latent [B, C, T'] (set height=1, width=T')
      - 4D 2D grid/spectrogram [B, C, H, W] (exact upstream Modified_SFA_v1.py behavior)

    Upgrades over upstream:
      - Optional L2-normalization of text embedding e (default True)
      - Optional zero-init on final Linear layers (default True) so step 0 == base identity
      - sfa_mode ablation switch: 'adaptive' | 'channel' | 'temporal' ('spatial') | 'sum' | 'xattn'
    """

    def __init__(
        self,
        feat_channels: int,
        height: int = 1,
        width: int = 25,
        text_dim: int = 512,
        hidden: Optional[int] = None,
        residual: bool = True,
        fusion: Optional[nn.Module] = None,
        normalize_text: bool = True,
        zero_init: bool = True,
        sfa_mode: str = "adaptive",
    ) -> None:
        super().__init__()
        if sfa_mode not in {"adaptive", "channel", "temporal", "spatial", "sum", "xattn"}:
            raise ValueError(f"Unsupported sfa_mode: {sfa_mode}")

        self.feat_channels = feat_channels
        self.height = height
        self.width = width
        self.text_dim = text_dim
        self.residual = residual
        self.fusion = None if sfa_mode == "xattn" else fusion
        self.normalize_text = bool(normalize_text)
        self.sfa_mode = sfa_mode
        self.track_diag: bool = False
        self.last_diag: dict[str, Tensor] | None = None

        hidden_dim = hidden if hidden is not None else max(256, feat_channels)

        if sfa_mode == "xattn":
            self.xattn_num_tokens = 8
            self.xattn_num_heads = 4
            self.xattn_dim = max(32, min(128, ((feat_channels + 3) // 4) * 4))
            self.xattn_head_dim = self.xattn_dim // self.xattn_num_heads
            self.xattn_text_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.xattn_num_tokens * self.xattn_dim),
            )
            self.xattn_slot_emb = nn.Parameter(
                torch.randn(1, self.xattn_num_tokens, self.xattn_dim) * 0.02
            )
            self.xattn_q_norm = nn.LayerNorm(feat_channels)
            self.xattn_kv_norm = nn.LayerNorm(self.xattn_dim)
            self.xattn_q = nn.Linear(feat_channels, self.xattn_dim)
            self.xattn_k = nn.Linear(self.xattn_dim, self.xattn_dim)
            self.xattn_v = nn.Linear(self.xattn_dim, self.xattn_dim)
            self.xattn_out = nn.Linear(self.xattn_dim, feat_channels)
            if zero_init:
                nn.init.zeros_(self.xattn_out.weight)
                nn.init.zeros_(self.xattn_out.bias)
        else:
            # Channel branch (exact upstream naming)
            self.proj_channel = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 2 * feat_channels),
            )

            # Spatial / Temporal branch (exact upstream naming)
            self.proj_spatial = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 2 * height * width),
            )

            if zero_init:
                nn.init.zeros_(self.proj_channel[-1].weight)
                nn.init.zeros_(self.proj_channel[-1].bias)
                nn.init.zeros_(self.proj_spatial[-1].weight)
                nn.init.zeros_(self.proj_spatial[-1].bias)

    def _forward_xattn(self, fmap: Tensor, cond: Tensor) -> Tensor:
        batch = fmap.shape[0]
        if fmap.ndim not in (3, 4) or fmap.shape[1] != self.feat_channels:
            raise ValueError(
                f"Expected 3D/4D fmap with C={self.feat_channels}, got {tuple(fmap.shape)}"
            )
        cond_t = cond.to(fmap.dtype)
        z_seq = fmap.reshape(batch, self.feat_channels, -1).transpose(1, 2)  # [B, L, C]
        t_tok = (
            self.xattn_text_proj(cond_t).reshape(batch, self.xattn_num_tokens, self.xattn_dim)
            + self.xattn_slot_emb.to(fmap.dtype)
        )
        q_in = self.xattn_q_norm(z_seq)
        kv_in = self.xattn_kv_norm(t_tok)
        seq_len = q_in.shape[1]
        q = self.xattn_q(q_in).view(batch, seq_len, self.xattn_num_heads, self.xattn_head_dim).transpose(1, 2)
        k = self.xattn_k(kv_in).view(batch, self.xattn_num_tokens, self.xattn_num_heads, self.xattn_head_dim).transpose(1, 2)
        v = self.xattn_v(kv_in).view(batch, self.xattn_num_tokens, self.xattn_num_heads, self.xattn_head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        fused = (
            self.xattn_out(attn_out.transpose(1, 2).reshape(batch, seq_len, self.xattn_dim))
            .transpose(1, 2)
            .reshape_as(fmap)
        )

        if self.track_diag:
            with torch.no_grad():
                scores = torch.matmul(q.detach().float(), k.detach().float().transpose(-2, -1)) / math.sqrt(
                    self.xattn_head_dim
                )
                probs = F.softmax(scores, dim=-1)
                ent_norm = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean() / math.log(
                    self.xattn_num_tokens
                )
                delta_rms = fused.detach().float().norm() / (fmap.detach().float().norm() + 1e-8)
                zero = torch.tensor(0.0, device=fmap.device)
                self.last_diag = {
                    "gamma_c_abs": zero,
                    "beta_c_abs": zero,
                    "gamma_t_abs": delta_rms,
                    "beta_t_abs": fused.detach().abs().mean(),
                    "alpha_mean": ent_norm,
                    "delta_rms": delta_rms,
                    "attn_ent": ent_norm,
                }

        return fused + fmap if self.residual else fused

    def forward(self, fmap: Tensor, e: Tensor) -> Tensor:
        batch = fmap.shape[0]
        if e.shape != (batch, self.text_dim):
            raise ValueError(f"Expected e shape [{batch}, {self.text_dim}], got {tuple(e.shape)}")

        cond = F.normalize(e.float(), dim=-1).to(e.dtype) if self.normalize_text else e

        if self.sfa_mode == "xattn":
            return self._forward_xattn(fmap, cond)

        if fmap.ndim == 3:
            if self.height != 1 or fmap.shape[1:] != (self.feat_channels, self.width):
                raise ValueError(
                    f"Expected 3D (C, T')=({self.feat_channels}, {self.width}) with height=1, got {tuple(fmap.shape)}"
                )
            gamma_c, beta_c = self.proj_channel(cond).reshape(batch, 2, self.feat_channels, 1).unbind(dim=1)
            gamma_s, beta_s = self.proj_spatial(cond).reshape(batch, 2, 1, self.width).unbind(dim=1)
        elif fmap.ndim == 4:
            expected = (self.feat_channels, self.height, self.width)
            if fmap.shape[1:] != expected:
                raise ValueError(f"Expected 4D (C, H, W)={expected}, got {tuple(fmap.shape)}")
            gamma_c, beta_c = self.proj_channel(cond).reshape(batch, 2, self.feat_channels, 1, 1).unbind(dim=1)
            gamma_s, beta_s = self.proj_spatial(cond).reshape(batch, 2, 1, self.height, self.width).unbind(dim=1)
        else:
            raise ValueError(f"Expected 3D or 4D fmap, got {tuple(fmap.shape)}")

        channel_out = gamma_c * fmap + beta_c
        spatial_out = gamma_s * fmap + beta_s

        if self.sfa_mode == "channel":
            fused = channel_out
        elif self.sfa_mode in ("temporal", "spatial"):
            fused = spatial_out
        elif self.sfa_mode == "sum" or self.fusion is None:
            fused = channel_out + spatial_out
        else:
            if hasattr(self.fusion, "track_diag"):
                self.fusion.track_diag = self.track_diag
            fused = self.fusion(channel_out, spatial_out)

        if self.track_diag:
            alpha_val = getattr(self.fusion, "last_alpha_mean", None) if self.fusion is not None else None
            self.last_diag = {
                "gamma_c_abs": gamma_c.detach().abs().mean(),
                "beta_c_abs": beta_c.detach().abs().mean(),
                "gamma_t_abs": gamma_s.detach().abs().mean(),
                "beta_t_abs": beta_s.detach().abs().mean(),
                "alpha_mean": alpha_val if alpha_val is not None else torch.tensor(0.5, device=fmap.device),
            }

        return fused + fmap if self.residual else fused


def build_output_sfa(
    out_channels: int,
    out_len: int,
    text_dim: int,
    hidden: int,
    fusion_mode: str,
    zero_init: bool = True,
    normalize_text: bool = True,
) -> ModifiedSFA:
    """ModifiedSFA for a decoder output [B, out_channels, out_len].

    Build it after every other layer, so that each arm starts from the same base weights for a given seed.
    """
    return ModifiedSFA(
        feat_channels=out_channels,
        height=1,
        width=out_len,
        text_dim=text_dim,
        hidden=hidden,
        residual=True,
        fusion=AdaptiveFusion(out_channels, spatial_dims=1) if fusion_mode == "adaptive" else None,
        normalize_text=normalize_text,
        zero_init=zero_init,
        sfa_mode=fusion_mode,
    )


def apply_output_sfa(
    sfa: ModifiedSFA, recon: Tensor, cond: Optional[Tensor], return_diag: bool = False
) -> tuple[Tensor, Optional[dict[str, Tensor]]]:
    """Modulate a decoder output given as [B, length, channels]; returns (same shape, diag)."""
    if cond is None:
        raise ValueError("cond is required when ModifiedSFA is enabled.")
    sfa.track_diag = return_diag
    out = sfa(recon.transpose(1, 2), cond).transpose(1, 2)
    return out, (sfa.last_diag if return_diag else None)

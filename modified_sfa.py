"""Dual-axis Semantic Feature Adjustment mirroring tools/Modified-SFA-main/Modified-SFA-main/Modified_SFA_v1.py."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ModifiedSFA(nn.Module):
    """Channel and spatial/temporal semantic feature adjustment.

    Supports both:
      - 3D TS latent [B, C, T'] (set height=1, width=T')
      - 4D 2D grid/spectrogram [B, C, H, W] (exact upstream Modified_SFA_v1.py behavior)

    Upgrades over upstream:
      - Optional L2-normalization of text embedding e (default True)
      - Optional zero-init on final Linear layers (default True) so step 0 == base identity
      - sfa_mode ablation switch: 'adaptive' | 'channel' | 'temporal' ('spatial') | 'sum'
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
        if sfa_mode not in {"adaptive", "channel", "temporal", "spatial", "sum"}:
            raise ValueError(f"Unsupported sfa_mode: {sfa_mode}")

        self.feat_channels = feat_channels
        self.height = height
        self.width = width
        self.text_dim = text_dim
        self.residual = residual
        self.fusion = fusion
        self.normalize_text = bool(normalize_text)
        self.sfa_mode = sfa_mode
        self.track_diag: bool = False
        self.last_diag: dict[str, Tensor] | None = None

        hidden_dim = hidden if hidden is not None else max(256, feat_channels)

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

    def forward(self, fmap: Tensor, e: Tensor) -> Tensor:
        batch = fmap.shape[0]
        if e.shape != (batch, self.text_dim):
            raise ValueError(f"Expected e shape [{batch}, {self.text_dim}], got {tuple(e.shape)}")

        cond = F.normalize(e.float(), dim=-1).to(e.dtype) if self.normalize_text else e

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

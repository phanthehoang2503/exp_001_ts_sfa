"""Models for EXP-001: ConvTSAE (reconstruction default | forecasting optional) + ModifiedSFA + baselines."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.sfa.fusion import AdaptiveFusion
from src.sfa.modified_sfa import ModifiedSFA, apply_output_sfa, build_output_sfa, split_sfa_mode


class ConvTSAE(nn.Module):
    """1D-Conv AE (A0) with optional ModifiedSFA bottleneck (A1a/A1b/A2).

    Supports:
      - task='reconstruction' (default): X_curr (B, W, D) -> X_curr_hat (B, W, D); cond comes from X_past.
      - task='forecasting' (for later): X_past (B, W, D) -> X_future_hat (B, H, D).
    """

    def __init__(
        self,
        in_channels: int,
        win_size: int,
        horizon: int = 16,
        task: str = "reconstruction",
        latent_channels: int = 128,
        cond_dim: int | None = None,
        sfa_hidden: int = 256,
        sfa_mode: str = "adaptive",
        zero_init_sfa: bool = True,
        normalize_cond: bool = True,
        align_dim: int | None = None,
        use_rec_head: bool = False,
    ) -> None:
        super().__init__()
        if task not in {"reconstruction", "forecasting"}:
            raise ValueError(f"Unsupported task: {task}")
        self.sfa_post, sfa_mode = split_sfa_mode(sfa_mode)
        self.in_channels = in_channels
        self.win_size = win_size
        self.horizon = horizon
        self.task = task
        self.latent_channels = latent_channels
        self.use_rec_head = bool(use_rec_head and task == "forecasting")

        mid_channels = max(64, latent_channels // 2)
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(mid_channels, latent_channels, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, win_size)
            self.latent_len = int(self.encoder(dummy).shape[-1])

        self.sfa: ModifiedSFA | None = None
        if cond_dim is not None and not self.sfa_post:
            fusion = AdaptiveFusion(latent_channels, spatial_dims=1) if sfa_mode == "adaptive" else None
            self.sfa = ModifiedSFA(
                feat_channels=latent_channels,
                height=1,
                width=self.latent_len,
                text_dim=cond_dim,
                hidden=sfa_hidden,
                residual=True,
                fusion=fusion,
                normalize_text=normalize_cond,
                zero_init=zero_init_sfa,
                sfa_mode=sfa_mode,
            )

        if self.task == "reconstruction":
            self.recon_decoder = nn.Sequential(
                nn.ConvTranspose1d(latent_channels, mid_channels, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                nn.ConvTranspose1d(mid_channels, in_channels, kernel_size=4, stride=2, padding=1),
            )
            self.dec_conv1 = self.dec_time = self.dec_conv2 = None
        else:
            self.recon_decoder = None
            self.dec_conv1 = nn.Conv1d(latent_channels, latent_channels, kernel_size=3, padding=1)
            self.dec_time = nn.Linear(self.latent_len, horizon)
            self.dec_conv2 = nn.Conv1d(latent_channels, in_channels, kernel_size=3, padding=1)

        self.rec_head: nn.Module | None = None
        if self.use_rec_head:
            self.rec_head = nn.Sequential(
                nn.Linear(self.latent_len, win_size),
                nn.GELU(),
                nn.Conv1d(latent_channels, in_channels, kernel_size=3, padding=1),
            )

        self.align_proj: nn.Module | None = (
            nn.Linear(latent_channels, align_dim) if align_dim is not None else None
        )

        # Text on the decoder output instead of the latent (sfa_mode='post...').
        self.out_sfa: ModifiedSFA | None = None
        if cond_dim is not None and self.sfa_post:
            self.out_sfa = build_output_sfa(
                in_channels, win_size if task == "reconstruction" else horizon, cond_dim, sfa_hidden, sfa_mode, zero_init_sfa, normalize_cond
            )

    def forward(
        self,
        x_in: Tensor,
        cond: Tensor | None = None,
        return_diag: bool = False,
    ) -> dict[str, Any]:
        # x_in: (B, W, D) -> conv expects (B, D, W)
        z = self.encoder(x_in.transpose(1, 2))
        diag: dict[str, Tensor] | None = None
        if self.sfa is not None:
            if cond is None:
                raise ValueError("cond is required when ModifiedSFA is enabled.")
            self.sfa.track_diag = return_diag
            z = self.sfa(z, cond)
            if return_diag:
                diag = self.sfa.last_diag

        if self.task == "reconstruction":
            assert self.recon_decoder is not None
            h = self.recon_decoder(z)
            if h.shape[-1] != self.win_size:
                h = F.interpolate(h, size=self.win_size, mode="linear", align_corners=False)
            pred = h.transpose(1, 2)  # (B, W, D)
        else:
            assert self.dec_conv1 is not None and self.dec_time is not None and self.dec_conv2 is not None
            h = F.gelu(self.dec_conv1(z))
            h = F.gelu(self.dec_time(h))
            pred = self.dec_conv2(h).transpose(1, 2)  # (B, H, D)

        if self.out_sfa is not None:
            pred, diag = apply_output_sfa(self.out_sfa, pred, cond, return_diag)

        out: dict[str, Any] = {"pred": pred, "diag": diag}
        if self.rec_head is not None:
            hr = F.gelu(self.rec_head[0](z))
            out["rec"] = self.rec_head[2](hr).transpose(1, 2)
        if self.align_proj is not None:
            out["z_align"] = self.align_proj(z.mean(dim=-1))
        return out


# Backward-compatible alias
ConvForecastingAE = ConvTSAE


class DLinearForecaster(nn.Module):
    """Minimal strong DLinear baseline (for forecasting mode)."""

    def __init__(self, win_size: int, horizon: int, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.pad = (self.kernel_size - 1) // 2
        self.linear_trend = nn.Linear(win_size, horizon)
        self.linear_seasonal = nn.Linear(win_size, horizon)

    def forward(self, x_past: Tensor) -> Tensor:
        xt = x_past.transpose(1, 2)
        padded = F.pad(xt, (self.pad, self.pad), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=self.kernel_size, stride=1)
        seasonal = xt - trend
        out = self.linear_trend(trend) + self.linear_seasonal(seasonal)
        return out.transpose(1, 2)


def persistence_forecast(x_past: Tensor, horizon: int) -> Tensor:
    """Zero-train Persistence baseline: repeat last observed timestep across horizon."""
    return x_past[:, -1:, :].expand(-1, horizon, -1)

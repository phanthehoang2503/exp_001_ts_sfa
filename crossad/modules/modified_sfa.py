"""1D channel/temporal FiLM modulation (Modified-SFA) for CrossAD encoder latents."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


_VALID_SFA_MODES = {"adaptive", "channel", "temporal", "sum", "gated_residual"}


class AdaptiveFusion1D(nn.Module):
    """Per-channel, per-patch sigmoid gate blending channel and temporal FiLM outputs."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be positive, got {channels}.")
        self.channels = int(channels)
        self.gate = nn.Sequential(
            nn.Conv1d(2 * self.channels, self.channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.track_diag: bool = True
        self.last_alpha_mean: float | None = None

    def forward(self, channel_out: Tensor, spatial_out: Tensor) -> Tensor:
        if channel_out.shape != spatial_out.shape or channel_out.ndim != 3:
            raise ValueError(
                f"Expected matching 3D tensors [N, C, P], got {tuple(channel_out.shape)} and {tuple(spatial_out.shape)}."
            )
        if channel_out.size(1) != self.channels:
            raise ValueError(f"Expected C={self.channels}, got {channel_out.size(1)}.")

        alpha = self.gate(torch.cat((channel_out, spatial_out), dim=1))
        if self.track_diag:
            self.last_alpha_mean = float(alpha.detach().mean().item())
        return alpha * channel_out + (1.0 - alpha) * spatial_out


class TSModifiedSFA(nn.Module):
    """Semantic Feature Adjustment over CrossAD CI encoder latents [B*C, P, D].

    Zero-initialized final layers guarantee exact 0.00e+00 identity parity (z_new == z_ci) at step 0.
    Smooth tanh clamping on gamma prevents over-modulation observed in exp_001_ts_sfa/stage0b.log.
    """

    def __init__(
        self,
        feat_dim: int = 128,
        n_patches: int = 31,
        text_dim: int = 128,
        hidden: int = 256,
        sfa_mode: str = "adaptive",
        max_gamma: float = 2.0,
        zero_init: bool = True,
        track_diag: bool = True,
    ) -> None:
        super().__init__()
        if sfa_mode not in _VALID_SFA_MODES:
            raise ValueError(f"Unsupported sfa_mode={sfa_mode!r}; expected one of {sorted(_VALID_SFA_MODES)}.")
        if max_gamma <= 0.0:
            raise ValueError(f"max_gamma must be positive, got {max_gamma}.")

        self.feat_dim = int(feat_dim)
        self.n_patches = int(n_patches)
        self.text_dim = int(text_dim)
        self.sfa_mode = sfa_mode
        self.max_gamma = float(max_gamma)
        self.track_diag = bool(track_diag)
        self.last_diag: dict[str, float] = {}

        if sfa_mode == "gated_residual":
            self.gate_proj = nn.Linear(self.feat_dim + self.text_dim, self.feat_dim)
            self.t_proj = nn.Linear(self.text_dim, self.feat_dim)
            # Zero-init ONLY res_scale so step-0 is exact identity (z_ci + 0*delta)
            # without creating a 0*0 gradient deadlock on res_scale, t_proj, and gate_proj.
            init_scale = 0.0 if zero_init else 1.0
            self.res_scale = nn.Parameter(torch.full((1,), init_scale))
        else:
            self.proj_channel = nn.Sequential(
                nn.Linear(self.text_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 2 * self.feat_dim),
            )
            self.proj_temporal = nn.Sequential(
                nn.Linear(self.text_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 2 * self.n_patches),
            )
            self.fusion = AdaptiveFusion1D(self.feat_dim) if sfa_mode == "adaptive" else None

            if zero_init:
                nn.init.zeros_(self.proj_channel[-1].weight)
                nn.init.zeros_(self.proj_channel[-1].bias)
                nn.init.zeros_(self.proj_temporal[-1].weight)
                nn.init.zeros_(self.proj_temporal[-1].bias)

    def _bound_gamma(self, raw_gamma: Tensor) -> Tensor:
        # Smoothly bounds modulation magnitude while preserving exact 0.0 when raw_gamma == 0.
        return self.max_gamma * torch.tanh(raw_gamma / self.max_gamma)

    def forward(self, z_ci: Tensor, t_prime: Tensor, bs: int, n_vars: int) -> Tensor:
        """Modulate z_ci [B*C, P, D] with aligned text t_prime [B, text_dim]."""
        expected_n = bs * n_vars
        if z_ci.shape != (expected_n, self.n_patches, self.feat_dim):
            raise ValueError(
                f"Expected z_ci shape ({expected_n}, {self.n_patches}, {self.feat_dim}), got {tuple(z_ci.shape)}."
            )
        if t_prime.shape != (bs, self.text_dim):
            raise ValueError(f"Expected t_prime shape ({bs}, {self.text_dim}), got {tuple(t_prime.shape)}.")

        # Broadcast per-window text conditioning across all C channel-independent series.
        t_prime_ci = t_prime.unsqueeze(1).expand(bs, n_vars, self.text_dim).reshape(expected_n, self.text_dim)
        cond = F.normalize(t_prime_ci.float(), dim=-1, eps=1e-6).to(dtype=z_ci.dtype)

        if self.sfa_mode == "gated_residual":
            cond_p = cond.unsqueeze(1).expand(expected_n, self.n_patches, self.text_dim)
            gate = torch.sigmoid(self.gate_proj(torch.cat((z_ci, cond_p), dim=-1)))
            delta = gate * self.t_proj(cond_p)
            scale = self.res_scale.to(dtype=z_ci.dtype)
            out = z_ci + scale * delta
            if self.track_diag:
                self.last_diag = {
                    "gamma_c_abs": 0.0,
                    "beta_c_abs": float((scale * delta).detach().abs().mean().item()),
                    "gamma_t_abs": 0.0,
                    "beta_t_abs": 0.0,
                    "alpha_mean": float(gate.detach().mean().item()),
                }
            return out

        fmap = z_ci.transpose(1, 2)  # [B*C, D, P]

        raw_gc, beta_c = self.proj_channel(cond).view(expected_n, 2, self.feat_dim, 1).unbind(dim=1)
        gamma_c = self._bound_gamma(raw_gc)

        raw_gt, beta_t = self.proj_temporal(cond).view(expected_n, 2, 1, self.n_patches).unbind(dim=1)
        gamma_t = self._bound_gamma(raw_gt)

        ch_out = gamma_c * fmap + beta_c
        sp_out = gamma_t * fmap + beta_t

        alpha_mean = 0.5
        if self.sfa_mode == "channel":
            fused = ch_out
            alpha_mean = 1.0
        elif self.sfa_mode == "temporal":
            fused = sp_out
            alpha_mean = 0.0
        elif self.sfa_mode == "sum":
            fused = 0.5 * (ch_out + sp_out)
        else:  # adaptive
            assert self.fusion is not None
            self.fusion.track_diag = self.track_diag
            fused = self.fusion(ch_out, sp_out)
            if self.fusion.last_alpha_mean is not None:
                alpha_mean = self.fusion.last_alpha_mean

        if self.track_diag:
            self.last_diag = {
                "gamma_c_abs": float(gamma_c.detach().abs().mean().item()),
                "beta_c_abs": float(beta_c.detach().abs().mean().item()),
                "gamma_t_abs": float(gamma_t.detach().abs().mean().item()),
                "beta_t_abs": float(beta_t.detach().abs().mean().item()),
                "alpha_mean": alpha_mean,
            }

        return (fmap + fused).transpose(1, 2)  # [B*C, P, D]

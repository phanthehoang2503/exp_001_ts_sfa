"""Optional residual VAE bottleneck head with ControlVAE KL beta adaptation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class ResidualVAEHead(nn.Module):
    """Residual Gaussian latent bottleneck over CrossAD encoder latents [B*C, P, D].

    Zero-init residual mean and negative logvar bias (-6.0, std ~ 0.05) keep the
    pretrained manifold intact at step 0 and preserve exact identity in eval mode.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dim: int | None = None,
        target_kl: float = 0.5,
        init_beta: float = 1e-4,
        beta_min: float = 1e-6,
        beta_max: float = 10.0,
        ema_decay: float = 0.95,
        kp: float = 0.01,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        h_dim = int(hidden_dim) if hidden_dim is not None else self.latent_dim

        self.target_kl = float(target_kl)
        self.beta = float(init_beta)
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.ema_decay = float(ema_decay)
        self.kp = float(kp)
        self.kl_ema: float | None = None

        self.mu_delta = nn.Sequential(
            nn.Linear(self.latent_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, self.latent_dim),
        )
        self.logvar_head = nn.Linear(self.latent_dim, self.latent_dim)

        nn.init.zeros_(self.mu_delta[-1].weight)
        nn.init.zeros_(self.mu_delta[-1].bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -6.0)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (z_sample, kl_loss, mu, logvar); kl_loss is mean per-element N(0, I) KL."""
        mu = z + self.mu_delta(z)
        logvar = self.logvar_head(z).clamp(min=-10.0, max=2.0)

        if self.training:
            std = torch.exp(0.5 * logvar.float())
            eps = torch.randn_like(std)
            z_sample = (mu.float() + std * eps).to(dtype=z.dtype)
        else:
            z_sample = mu

        # Mean over all dims keeps KL O(1) independent of (P, D) for target_kl tuning.
        kl_elem = 0.5 * (mu.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float())
        kl_loss = kl_elem.mean()
        return z_sample, kl_loss, mu, logvar

    def update_kl_beta(self, kl_val: float) -> float:
        """ControlVAE exponential beta update (adapted from exp_001_ts_sfa/streamvae_sfa.py)."""
        kl_val = float(kl_val)
        if not math.isfinite(kl_val):
            return self.kl_ema if self.kl_ema is not None else 0.0

        if self.kl_ema is None:
            self.kl_ema = kl_val
        else:
            self.kl_ema = self.ema_decay * self.kl_ema + (1.0 - self.ema_decay) * kl_val

        err = (self.kl_ema - self.target_kl) / (self.target_kl + 1e-8)
        step = max(-5.0, min(5.0, self.kp * err))
        self.beta = float(min(max(self.beta * math.exp(step), self.beta_min), self.beta_max))
        return self.kl_ema

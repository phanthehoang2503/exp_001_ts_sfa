"""2-branch text <-> time-series latent alignment module."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


_VALID_LOSS_TYPES = {"infonce", "cosine", "hybrid", "none"}


class TextTSAlign(nn.Module):
    """Project CLIP text embeddings and pooled encoder latents into a shared space.

    Text branch: optional train-split centering + L2-norm -> 2-layer MLP -> t' [B, align_dim].
    TS branch:   mean-pool encoder latent z [B*C, P, D] over (C, P) -> optional detach -> MLP -> z_align [B, align_dim].
    """

    def __init__(
        self,
        text_dim: int = 512,
        latent_dim: int = 128,
        align_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        center_text: bool = True,
        text_mean: Tensor | None = None,
        align_loss_type: str = "infonce",
        init_temp: float = 0.07,
        stop_grad_z: bool = True,
    ) -> None:
        super().__init__()
        if align_loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"Unsupported align_loss_type={align_loss_type!r}; expected one of {sorted(_VALID_LOSS_TYPES)}."
            )
        if not (0.03 <= init_temp <= 0.5):
            raise ValueError(f"init_temp must be in [0.03, 0.5], got {init_temp}.")

        self.text_dim = int(text_dim)
        self.latent_dim = int(latent_dim)
        self.align_dim = int(align_dim)
        self.center_text = bool(center_text)
        self.align_loss_type = align_loss_type
        self.stop_grad_z = bool(stop_grad_z)

        self.register_buffer("text_mean", torch.zeros(self.text_dim, dtype=torch.float32))
        if text_mean is not None:
            self.set_text_mean(text_mean)

        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.align_dim),
        )

        self.ts_proj = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, self.align_dim),
            nn.GELU(),
            nn.Linear(self.align_dim, self.align_dim),
        )

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp), dtype=torch.float32))

    @torch.no_grad()
    def set_text_mean(self, tensor: Tensor | Any) -> None:
        """Copy train-split text mean [text_dim] into the registered buffer."""
        t = torch.as_tensor(tensor, dtype=torch.float32, device=self.text_mean.device)
        if t.shape != (self.text_dim,):
            raise ValueError(f"Expected text_mean shape ({self.text_dim},), got {tuple(t.shape)}.")
        self.text_mean.copy_(t)

    def forward(self, z_ci: Tensor, text_emb: Tensor, bs: int, n_vars: int) -> dict[str, Any]:
        """Align pooled encoder latent z_ci [B*C, P, D] with text_emb [B, text_dim]."""
        if z_ci.ndim != 3 or z_ci.shape[0] != bs * n_vars or z_ci.shape[2] != self.latent_dim:
            raise ValueError(
                f"Expected z_ci shape ({bs * n_vars}, P, {self.latent_dim}), got {tuple(z_ci.shape)}."
            )
        if text_emb.shape != (bs, self.text_dim):
            raise ValueError(f"Expected text_emb shape ({bs}, {self.text_dim}), got {tuple(text_emb.shape)}.")

        # Centering with an all-zero buffer is an exact no-op, avoiding a per-step host sync.
        t_f32 = text_emb.float()
        if self.center_text:
            t_f32 = t_f32 - self.text_mean.to(device=t_f32.device, dtype=torch.float32)
        t_in = F.normalize(t_f32, dim=-1, eps=1e-6).to(dtype=text_emb.dtype)
        t_prime = self.text_proj(t_in)  # [B, align_dim]

        n_patches = z_ci.shape[1]
        z_pool = z_ci.reshape(bs, n_vars, n_patches, self.latent_dim).mean(dim=(1, 2))  # [B, D]
        if self.stop_grad_z:
            z_pool = z_pool.detach()
        z_align = self.ts_proj(z_pool)  # [B, align_dim]

        # Compute similarity, temperature scaling, and contrastive logits in fp32 for AMP stability.
        z_hat = F.normalize(z_align.float(), dim=-1, eps=1e-6)
        t_hat = F.normalize(t_prime.float(), dim=-1, eps=1e-6)
        cos_sim = (z_hat * t_hat).sum(dim=-1)  # [B]
        discrepancy = 1.0 - cos_sim  # [B]

        # Clamp scale so temperature stays strictly inside [0.03, 0.5].
        scale = self.logit_scale.float().exp().clamp(min=2.0, max=1.0 / 0.03)
        temp = 1.0 / scale

        cosine_loss = discrepancy.mean()
        if self.align_loss_type == "none":
            align_loss = z_ci.new_zeros((), dtype=torch.float32)
        elif self.align_loss_type == "cosine":
            align_loss = cosine_loss
        else:
            if bs < 2:
                infonce_loss = cosine_loss
            else:
                logits = (z_hat @ t_hat.t()) * scale
                labels = torch.arange(bs, device=logits.device)
                infonce_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
            if self.align_loss_type == "infonce":
                align_loss = infonce_loss
            else:  # hybrid
                align_loss = 0.5 * infonce_loss + 0.5 * cosine_loss

        return {
            "t_prime": t_prime,
            "z_align": z_align,
            "align_loss": align_loss,
            "discrepancy": discrepancy,
            "cos_sim_mean": float(cos_sim.detach().mean().item()),
            "temp": float(temp.detach().item()),
        }

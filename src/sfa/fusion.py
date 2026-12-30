"""Adaptive feature fusion mirroring tools/Modified-SFA-main/Modified-SFA-main/fusion.py."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class AdaptiveFusion(nn.Module):
    """Blend two [B, C, T'] (spatial_dims=1) or [B, C, H, W] (spatial_dims=2) maps with a learned gate."""

    def __init__(self, channels: int, spatial_dims: int = 1) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive.")
        if spatial_dims not in (1, 2):
            raise ValueError(f"spatial_dims must be 1 or 2, got {spatial_dims}.")

        self.channels = channels
        self.spatial_dims = spatial_dims
        conv_cls = nn.Conv1d if spatial_dims == 1 else nn.Conv2d
        self.gate = nn.Sequential(
            conv_cls(2 * channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.track_diag: bool = False
        self.last_alpha_mean: Tensor | None = None

    def forward(self, channel_out: Tensor, spatial_out: Tensor) -> Tensor:
        if channel_out.shape != spatial_out.shape:
            raise ValueError("Both feature maps must have the same shape.")
        expected_ndim = 2 + self.spatial_dims
        if channel_out.ndim != expected_ndim or channel_out.size(1) != self.channels:
            raise ValueError(
                f"Expected {expected_ndim}D tensor with C={self.channels}, got {tuple(channel_out.shape)}."
            )

        combined = torch.cat((channel_out, spatial_out), dim=1)
        alpha = self.gate(combined)
        if self.track_diag:
            self.last_alpha_mean = alpha.detach().mean()
        return alpha * channel_out + (1.0 - alpha) * spatial_out

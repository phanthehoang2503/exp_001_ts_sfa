"""Text guidance wrappers mirroring tools/Modified-SFA-main/Modified-SFA-main/text_guidance.py."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.sfa.clip_text_encoder import CLIPTextEncoder
from src.sfa.ts_captioner import TimeSeriesCaptioner


class TextGuidance(nn.Module):
    """Extract semantic text embeddings from time-series digests (mirrors upstream TextGuidance)."""

    def __init__(
        self,
        gemini_model: str = "gemini-2.5-flash",
        clip_model: str = CLIPTextEncoder.DEFAULT_MODEL,
        temperature: float = 0.0,
        provider: str = "gemini",
        openai_base_url: str = "http://localhost:11434/v1",
        openai_model: str = "qwen2.5:7b",
        max_words: int = 40,
        normalize: bool = True,
        mock_clip: bool = False,
        text_dim: int = 512,
    ) -> None:
        super().__init__()
        self.captioner = TimeSeriesCaptioner(
            model_name=gemini_model,
            temperature=temperature,
            provider=provider,
            openai_base_url=openai_base_url,
            openai_model=openai_model,
            max_words=max_words,
        )
        self.text_encoder = CLIPTextEncoder(
            model_name=clip_model,
            normalize=normalize,
            mock=mock_clip,
            text_dim=text_dim,
        )
        self.text_dim = self.text_encoder.text_dim

    def forward(
        self,
        digests: list[str],
        stats_list: list[dict[str, float]] | None = None,
    ) -> tuple[Tensor, list[str]]:
        captions = self.captioner(digests, stats_list=stats_list)
        embeds = self.text_encoder(captions)
        return embeds, captions


class SemanticBankGuidance(nn.Module):
    """Offline-cached runtime counterpart: queries a train-normal CLIP E_bank via soft-attention."""

    def __init__(
        self,
        centroids: Tensor,
        e_bank: Tensor,
        tau: float = 0.5,
        dist_scale: float | Tensor = 1.0,
    ) -> None:
        super().__init__()
        if centroids.ndim != 2 or e_bank.ndim != 2 or centroids.shape[0] != e_bank.shape[0]:
            raise ValueError(f"Invalid centroids {tuple(centroids.shape)} / e_bank {tuple(e_bank.shape)}")
        scale_val = float(dist_scale.item() if isinstance(dist_scale, Tensor) else dist_scale)
        scale_val = max(scale_val, 1e-4)

        self.register_buffer("centroids", centroids.float())
        self.register_buffer("e_bank", F.normalize(e_bank.float(), dim=-1))
        self.register_buffer("dist_scale", torch.tensor(scale_val, dtype=torch.float32))
        self.tau = float(tau)
        self.n_clusters = int(centroids.shape[0])
        self.text_dim = int(e_bank.shape[1])

    def forward(self, feats: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """feats: (B, F) -> returns (e_cond (B, D_clip), norm_entropy (B,), min_dist (B,))."""
        f = feats.float()
        # Normalize squared distance by train median d2 so tau behaves consistently across PCA scales
        d2 = (f.unsqueeze(1) - self.centroids.unsqueeze(0)).pow(2).mean(dim=-1)
        denom = (self.dist_scale * max(self.tau, 1e-6)).clamp_min(1e-6)
        w = F.softmax(-d2 / denom, dim=-1)
        e = w @ self.e_bank
        log_k = math.log(max(self.n_clusters, 2))
        norm_ent = -(w * w.clamp_min(1e-12).log()).sum(dim=-1) / log_k
        min_dist = d2.min(dim=-1).values.clamp_min(0.0).sqrt()
        return e.to(feats.dtype), norm_ent, min_dist

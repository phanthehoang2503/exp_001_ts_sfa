"""Frozen CLIP text encoder mirroring tools/Modified-SFA-main/Modified-SFA-main/clip_text_encoder.py."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class CLIPTextEncoder(nn.Module):
    """Frozen CLIP text encoder with optional L2-normalization and offline mock mode."""

    DEFAULT_MODEL = "openai/clip-vit-base-patch16"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        normalize: bool = True,
        mock: bool = False,
        text_dim: int = 512,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.normalize = bool(normalize)
        self.mock = bool(mock)

        if self.mock:
            self.tokenizer = None
            self.clip = None
            self.text_dim = int(text_dim)
            return

        from transformers import AutoTokenizer, CLIPTextModelWithProjection

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.clip = CLIPTextModelWithProjection.from_pretrained(model_name)
        self.clip.requires_grad_(False).eval()
        self.text_dim = int(self.clip.config.projection_dim)

    def train(self, mode: bool = True):
        """Keep CLIP frozen in evaluation mode."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, captions: list[str]) -> Tensor:
        """Extract projected (optionally L2-normalized) text embeddings."""
        if self.mock:
            embs = []
            for cap in captions:
                seed = int.from_bytes(hashlib.sha256(cap.encode("utf-8")).digest()[:8], "little") % (2**32)
                rng = np.random.default_rng(seed)
                vec = rng.standard_normal(self.text_dim).astype(np.float32)
                if self.normalize:
                    vec /= np.linalg.norm(vec) + 1e-8
                embs.append(vec)
            return torch.from_numpy(np.stack(embs, axis=0))

        assert self.tokenizer is not None and self.clip is not None
        tokens = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.clip.config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.clip.device)
        embeds = self.clip(**tokens).text_embeds.float()
        return F.normalize(embeds, dim=-1) if self.normalize else embeds

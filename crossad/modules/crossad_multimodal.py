"""CrossAD backbone wrapper integrating TextTSAlign, TSModifiedSFA, and optional ResidualVAEHead."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from crossad_core.Basic_CrossAD import Model as CrossADBackbone

from .modified_sfa import TSModifiedSFA
from .text_align import TextTSAlign
from .vae_head import ResidualVAEHead


_VALID_TRAIN_MODES = {"adapter_only", "adapter_plus_decoder", "full_finetune"}


def _to_namespace(cfg: SimpleNamespace | dict[str, Any]) -> SimpleNamespace:
    if isinstance(cfg, SimpleNamespace):
        return cfg
    if isinstance(cfg, dict):
        return SimpleNamespace(**cfg)
    return cfg


def _count_params(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


class CrossADMultimodal(nn.Module):
    """Wraps pretrained CrossAD with latent-space text alignment and Modified-SFA modulation."""

    def __init__(
        self,
        backbone_cfg: SimpleNamespace | dict[str, Any],
        multimodal_cfg: dict[str, Any] | None = None,
        text_mean: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.backbone_cfg = _to_namespace(backbone_cfg)
        mcfg = dict(multimodal_cfg or {})

        self.backbone = CrossADBackbone(self.backbone_cfg)
        self.ms_pn = int(sum(self.backbone.ms_p_lens[:-1]))
        self.latent_dim = int(self.backbone_cfg.d_model)

        text_dim = int(mcfg.get("text_dim", 512))
        align_dim = int(mcfg.get("align_dim", 128))
        align_hidden = int(mcfg.get("align_hidden", 256))
        align_dropout = float(mcfg.get("align_dropout", 0.1))
        center_text = bool(mcfg.get("center_text", True))
        align_loss_type = str(mcfg.get("align_loss_type", "infonce"))
        self.align_weight = float(mcfg.get("align_weight", 0.1))
        init_temp = float(mcfg.get("init_temp", 0.07))
        stop_grad_z = bool(mcfg.get("stop_grad_z", True))

        sfa_mode = str(mcfg.get("sfa_mode", "adaptive"))
        sfa_hidden = int(mcfg.get("sfa_hidden", 256))
        max_gamma = float(mcfg.get("max_gamma", 2.0))

        self.use_vae = bool(mcfg.get("use_vae", False))
        vae_target_kl = float(mcfg.get("vae_target_kl", 0.5))
        vae_init_beta = float(mcfg.get("vae_init_beta", 1e-4))

        self.align = TextTSAlign(
            text_dim=text_dim,
            latent_dim=self.latent_dim,
            align_dim=align_dim,
            hidden_dim=align_hidden,
            dropout=align_dropout,
            center_text=center_text,
            text_mean=text_mean,
            align_loss_type=align_loss_type,
            init_temp=init_temp,
            stop_grad_z=stop_grad_z,
        )
        self.fusion = TSModifiedSFA(
            feat_dim=self.latent_dim,
            n_patches=self.ms_pn,
            text_dim=align_dim,
            hidden=sfa_hidden,
            sfa_mode=sfa_mode,
            max_gamma=max_gamma,
            zero_init=True,
        )
        self.vae_head: ResidualVAEHead | None = (
            ResidualVAEHead(
                latent_dim=self.latent_dim,
                target_kl=vae_target_kl,
                init_beta=vae_init_beta,
            )
            if self.use_vae
            else None
        )

        self.train_mode: str = "adapter_only"
        self.freeze_context_net: bool = True
        self._frozen_modules: list[nn.Module] = []
        self.configure_trainable(train_mode="adapter_only", freeze_context_net=True)

    def load_pretrained_backbone(self, ckpt_path: str | Path) -> dict[str, int]:
        """Load pretrained CrossAD weights, stripping leftover thop profile buffers."""
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            raw_sd = ckpt["state_dict"]
        else:
            raw_sd = ckpt

        clean_sd: dict[str, Tensor] = {}
        n_stripped = 0
        for k, v in raw_sd.items():
            if k.endswith(("total_ops", "total_params")):
                n_stripped += 1
                continue
            clean_sd[k] = v

        self.backbone.load_state_dict(clean_sd, strict=True)
        return {"loaded_keys": len(clean_sd), "stripped_thop_keys": n_stripped}

    def _adapter_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [self.align, self.fusion]
        if self.vae_head is not None:
            mods.append(self.vae_head)
        return mods

    def configure_trainable(
        self,
        train_mode: str = "adapter_only",
        freeze_context_net: bool = True,
    ) -> dict[str, int]:
        """Set parameter grad flags and track modules forced to eval() during training."""
        if train_mode not in _VALID_TRAIN_MODES:
            raise ValueError(
                f"Unsupported train_mode={train_mode!r}; expected one of {sorted(_VALID_TRAIN_MODES)}."
            )
        self.train_mode = train_mode
        self.freeze_context_net = bool(freeze_context_net)
        self._frozen_modules = []

        # Default: freeze backbone, train multimodal adapters.
        for p in self.backbone.parameters():
            p.requires_grad = False
        for mod in self._adapter_modules():
            for p in mod.parameters():
                p.requires_grad = True

        if train_mode == "adapter_only":
            self._frozen_modules.append(self.backbone)
        elif train_mode == "adapter_plus_decoder":
            unfrozen_names: set[str] = set()
            for name in ("decoder", "linear_head"):
                sub = getattr(self.backbone, name, None)
                if sub is not None:
                    unfrozen_names.add(name)
                    for p in sub.parameters():
                        p.requires_grad = True
            for name, child in self.backbone.named_children():
                if name not in unfrozen_names:
                    self._frozen_modules.append(child)
        else:  # full_finetune
            for p in self.backbone.parameters():
                p.requires_grad = True
            if self.freeze_context_net and hasattr(self.backbone, "context_net"):
                for p in self.backbone.context_net.parameters():
                    p.requires_grad = False
                self._frozen_modules.append(self.backbone.context_net)

        # Ensure frozen modules immediately enter eval mode (protects context_net EMA bank).
        self.train(self.training)

        backbone_trainable = _count_params(self.backbone, trainable_only=True)
        adapter_trainable = sum(_count_params(m, trainable_only=True) for m in self._adapter_modules())
        return {
            "trainable_params": backbone_trainable + adapter_trainable,
            "total_params": _count_params(self, trainable_only=False),
            "backbone_trainable": backbone_trainable,
            "adapter_trainable": adapter_trainable,
        }

    def train(self, mode: bool = True) -> "CrossADMultimodal":
        super().train(mode)
        # Force frozen backbone parts and context_net back to eval() so EMA buffers never drift.
        for mod in self._frozen_modules:
            mod.eval()
        if self.freeze_context_net and hasattr(self.backbone, "context_net"):
            self.backbone.context_net.eval()
        return self

    def get_param_groups(
        self,
        adapter_lr: float = 1e-3,
        backbone_lr: float = 1e-5,
        weight_decay: float = 1e-5,
    ) -> list[dict[str, Any]]:
        """Build differential LR optimizer parameter groups (omitting empty groups)."""
        adapter_params = [
            p for m in self._adapter_modules() for p in m.parameters() if p.requires_grad
        ]
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]

        groups: list[dict[str, Any]] = []
        if adapter_params:
            groups.append({"params": adapter_params, "lr": float(adapter_lr), "weight_decay": float(weight_decay)})
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(backbone_lr), "weight_decay": float(weight_decay)})
        return groups

    def _make_latent_hook(self, text_emb: Tensor, cache: dict[str, Any]):
        def hook(z: Tensor, bs: int, n_vars: int) -> Tensor:
            if self.vae_head is not None:
                z_work, kl_loss, _, _ = self.vae_head(z)
            else:
                z_work = z
                kl_loss = z.new_zeros((), dtype=torch.float32)

            align_out = self.align(z_work, text_emb, bs, n_vars)
            z_new = self.fusion(z_work, align_out["t_prime"], bs, n_vars)

            cache["align_out"] = align_out
            cache["kl_loss"] = kl_loss
            return z_new

        return hook

    def _collect_diag(self, align_out: dict[str, Any]) -> dict[str, float]:
        diag: dict[str, float] = dict(self.fusion.last_diag)
        diag["cos_sim_mean"] = align_out["cos_sim_mean"]
        diag["temp"] = align_out["temp"]
        diag["kl_beta"] = self.vae_head.beta if self.vae_head is not None else 0.0
        return diag

    def forward(self, x_enc: Tensor, text_emb: Tensor) -> dict[str, Any]:
        """Training forward pass returning total loss, components, and diagnostics."""
        cache: dict[str, Any] = {}
        hook = self._make_latent_hook(text_emb, cache)
        recon_loss, q_latent_distance = self.backbone.forward(x_enc, latent_hook=hook)

        align_out = cache["align_out"]
        align_loss = align_out["align_loss"]
        kl_loss = cache["kl_loss"]
        kl_beta = self.vae_head.beta if self.vae_head is not None else 0.0

        loss = recon_loss + self.align_weight * align_loss + kl_beta * kl_loss
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "align_loss": align_loss,
            "kl_loss": kl_loss,
            "q_latent_distance": q_latent_distance,
            "align_discrepancy": align_out["discrepancy"],
            "diag": self._collect_diag(align_out),
        }

    def infer(self, x_enc: Tensor, text_emb: Tensor) -> dict[str, Any]:
        """Inference pass returning point-level recon scores [B, L] and window alignment scores [B]."""
        cache: dict[str, Any] = {}
        hook = self._make_latent_hook(text_emb, cache)
        out = self.backbone.infer(x_enc, latent_hook=hook)
        raw_channel_score = out[0] if isinstance(out, (tuple, list)) else out  # [B, L, C]

        point_recon_score = raw_channel_score.float().mean(dim=-1)  # [B, L]
        align_out = cache["align_out"]
        return {
            "point_recon_score": point_recon_score,
            "raw_channel_score": raw_channel_score,
            "window_align_score": align_out["discrepancy"],
            "diag": self._collect_diag(align_out),
        }

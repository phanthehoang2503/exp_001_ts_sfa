"""Self-contained DIVAD + ModifiedSFA backbone for EXP-001.

PyTorch port of the recurrent DIVAD-GM variant (exathlonbenchmark/divad @ 47a0893,
detection/detectors/helpers/tf_divad.py) with the settings the authors use on ASD
(scripts/asd/evaluate_all_divads.sh). ModifiedSFA is plugged in between the sampled
latent [z_y, z_d] and the decoder, on the latent repeated over time.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence

from src.sfa.fusion import AdaptiveFusion
from src.sfa.modified_sfa import ModifiedSFA, apply_output_sfa, build_output_sfa, split_sfa_mode


def _positive(params: Tensor, shift: float, scale: float = 1.0) -> Tensor:
    return shift + F.softplus(scale * params)


def _init_keras_(module: nn.Module) -> None:
    """Keras default initializers used by the authors (glorot kernels, orthogonal recurrent, zero bias)."""
    for name, p in module.named_parameters():
        if "bias" in name:
            nn.init.zeros_(p)
        elif "weight_hh" in name:
            nn.init.orthogonal_(p)
        else:
            nn.init.xavier_uniform_(p)


class PosteriorEncoder(nn.Module):
    """q(z|x): Conv1D + ReLU -> GRU (last state) -> diagonal Normal."""

    def __init__(self, feats: int, conv_channels: int, kernel_size: int, hidden_dim: int, latent_dim: int, softplus_shift: float) -> None:
        super().__init__()
        self.softplus_shift = float(softplus_shift)
        self.conv = nn.Conv1d(feats, conv_channels, kernel_size, padding=kernel_size // 2)
        self.gru = nn.GRU(conv_channels, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 2 * latent_dim)
        _init_keras_(self)
        nn.init.kaiming_uniform_(self.conv.weight, nonlinearity="relu")

    def forward(self, x: Tensor) -> Normal:
        h = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(h)
        loc, raw_scale = self.head(h[:, -1]).chunk(2, dim=-1)
        return Normal(loc, _positive(raw_scale, self.softplus_shift))


class GMPrior(nn.Module):
    """Learnable Gaussian-mixture prior p(z_y)."""

    def __init__(self, latent_dim: int, n_components: int, softplus_shift: float, softplus_scale: float) -> None:
        super().__init__()
        self.softplus_shift = float(softplus_shift)
        self.softplus_scale = float(softplus_scale)
        self.mixture_weights = nn.Parameter(torch.zeros(n_components))
        self.means = nn.Parameter(torch.randn(n_components, latent_dim))
        self.std_params = nn.Parameter(torch.randn(n_components, latent_dim))

    def log_prob(self, z: Tensor) -> Tensor:
        comp = Normal(self.means, _positive(self.std_params, self.softplus_shift, self.softplus_scale))
        log_comp = comp.log_prob(z.unsqueeze(-2)).sum(dim=-1)  # [B, K]
        return torch.logsumexp(F.log_softmax(self.mixture_weights, dim=0) + log_comp, dim=-1)


class DivadSFA(nn.Module):
    """DIVAD with optional zero-init ModifiedSFA between [z_y, z_d] and the decoder."""

    def __init__(
        self,
        feats: int,
        win_size: int = 20,
        n_domains: int = 1,
        latent_dim: int = 16,
        hidden_dim: int = 32,
        conv_channels: int = 32,
        kernel_size: int = 5,
        prior_components: int = 8,
        prior_softplus_scale: float = 1.0,
        softplus_shift: float = 1e-4,
        cond_dim: int | None = None,
        sfa_hidden: int = 256,
        sfa_mode: str = "adaptive",
        zero_init_sfa: bool = True,
        normalize_cond: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        self.name = "DivadSFA"
        self.sfa_post, sfa_mode = split_sfa_mode(sfa_mode)
        self.n_feats = int(feats)
        self.win_size = int(win_size)
        self.n_domains = int(n_domains)
        self.softplus_shift = float(softplus_shift)
        z_dim = 2 * latent_dim

        enc_args = (feats, conv_channels, kernel_size, hidden_dim, latent_dim, softplus_shift)
        self.qzy_x = PosteriorEncoder(*enc_args)
        self.qzd_x = PosteriorEncoder(*enc_args)
        self.pzy = GMPrior(latent_dim, prior_components, softplus_shift, prior_softplus_scale)
        self.pzd_d = nn.Sequential(nn.Linear(n_domains, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, z_dim))
        self.qd_zd = nn.Sequential(nn.ReLU(), nn.Linear(latent_dim, n_domains))

        self.dec_gru = nn.GRU(z_dim, hidden_dim, batch_first=True)
        self.dec_conv = nn.ConvTranspose1d(hidden_dim, 2 * feats, kernel_size, padding=kernel_size // 2)
        for module in (self.pzd_d, self.qd_zd, self.dec_gru, self.dec_conv):
            _init_keras_(module)

        # Created last so that every arm starts from the same base weights for a given seed.
        self.sfa: ModifiedSFA | None = None
        if cond_dim is not None and not self.sfa_post:
            fusion = AdaptiveFusion(z_dim, spatial_dims=1) if sfa_mode == "adaptive" else None
            self.sfa = ModifiedSFA(
                feat_channels=z_dim,
                height=1,
                width=self.win_size,
                text_dim=cond_dim,
                hidden=sfa_hidden,
                residual=True,
                fusion=fusion,
                normalize_text=normalize_cond,
                zero_init=zero_init_sfa,
                sfa_mode=sfa_mode,
            )

        # Text on the decoder output instead of the latent (sfa_mode='post...').
        self.out_sfa: ModifiedSFA | None = None
        if cond_dim is not None and self.sfa_post:
            self.out_sfa = build_output_sfa(
                feats, self.win_size, cond_dim, sfa_hidden, sfa_mode, zero_init_sfa, normalize_cond
            )

    def decode(self, z: Tensor, cond: Tensor | None = None, return_diag: bool = False) -> tuple[Normal, dict[str, Tensor] | None]:
        z_seq = z.unsqueeze(-1).expand(-1, -1, self.win_size)  # [B, 2L, W]
        diag: dict[str, Tensor] | None = None
        if self.sfa is not None:
            if cond is None:
                raise ValueError("cond is required when ModifiedSFA is enabled.")
            self.sfa.track_diag = return_diag
            z_seq = self.sfa(z_seq, cond)
            if return_diag:
                diag = self.sfa.last_diag
        h, _ = self.dec_gru(z_seq.transpose(1, 2))
        loc, raw_scale = self.dec_conv(h.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        if self.out_sfa is not None:
            loc, diag = apply_output_sfa(self.out_sfa, loc, cond, return_diag)
        return Normal(loc, _positive(raw_scale, self.softplus_shift)), diag

    def forward(
        self,
        x: Tensor,
        cond: Tensor | None = None,
        sample: bool = True,
        return_diag: bool = False,
    ) -> dict[str, Any]:
        """Decode a posterior sample (training/validation) or the posterior means (scoring)."""
        qzy, qzd = self.qzy_x(x), self.qzd_x(x)
        zy = qzy.rsample() if sample else qzy.mean
        zd = qzd.rsample() if sample else qzd.mean
        px, diag = self.decode(torch.cat([zy, zd], dim=-1), cond=cond, return_diag=return_diag)
        return {"px": px, "qzy": qzy, "qzd": qzd, "zd": zd, "diag": diag}

    def loss(
        self,
        out: dict[str, Any],
        x: Tensor,
        domain: Tensor,
        beta: float,
        d_classifier_weight: float,
    ) -> dict[str, Tensor]:
        """Negative ELBO + weighted domain classification, averaged over the batch."""
        nll = -out["px"].log_prob(x).sum(dim=(1, 2))
        qzy, qzd = out["qzy"], out["qzd"]
        zy = qzy.rsample()
        zy_kl = qzy.log_prob(zy).sum(dim=-1) - self.pzy.log_prob(zy)  # 1-sample estimate
        loc, raw_scale = self.pzd_d(F.one_hot(domain, self.n_domains).to(x.dtype)).chunk(2, dim=-1)
        zd_kl = kl_divergence(qzd, Normal(loc, _positive(raw_scale, self.softplus_shift))).sum(dim=-1)
        d_loss = F.cross_entropy(self.qd_zd(out["zd"]), domain, reduction="none")
        total = nll + beta * (zy_kl + zd_kl) + d_classifier_weight * d_loss
        return {
            "total": total.mean(),
            "nll": nll.mean(),
            "zy_kl": zy_kl.mean(),
            "zd_kl": zd_kl.mean(),
            "d_loss": d_loss.mean(),
        }


@torch.no_grad()
def clip_grad_per_param_(params: list[nn.Parameter], max_norm: float) -> None:
    """Keras `clipnorm`: clip the gradient of each parameter tensor on its own."""
    grads = [p.grad for p in params if p.grad is not None]
    norms = torch._foreach_norm(grads)
    torch._foreach_mul_(grads, [(max_norm / n.clamp_min(1e-12)).clamp_max(1.0) for n in norms])

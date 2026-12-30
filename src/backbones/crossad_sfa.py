"""Self-contained CrossAD + ModifiedSFA backbone for EXP-001.

Cleanly vendors the core CrossAD multi-scale architecture (SDPA attention,
scale-independent encoder, FFT-routed EMA context bank, next-scale decoder)
with fp32 guards around cuFFT / EMA math for safe bf16/fp16 AMP, and injects
zero-init ModifiedSFA directly after the encoder.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.sfa.fusion import AdaptiveFusion
from src.sfa.modified_sfa import ModifiedSFA, apply_output_sfa, build_output_sfa, split_sfa_mode


class Transpose(nn.Module):
    def __init__(self, *dims: int, contiguous: bool = False) -> None:
        super().__init__()
        self.dims = dims
        self.contiguous = contiguous

    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(*self.dims).contiguous() if self.contiguous else x.transpose(*self.dims)


def _make_norm(norm: str, d_model: int) -> nn.Module:
    if "batch" in norm.lower():
        return nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
    return nn.LayerNorm(d_model)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, attn_dropout: float = 0.0) -> None:
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None = None) -> tuple[Tensor, None]:
        # q: [B, H, Q, Dk], k: [B, H, Dk, K], v: [B, H, K, Dv]
        k_t = k.transpose(-2, -1)
        sdpa_mask = None
        if attn_mask is not None:
            # CrossAD marks masked positions as True; PyTorch SDPA marks attended positions as True.
            sdpa_mask = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask.to(dtype=q.dtype)
        dropout_p = self.attn_dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k_t, v, attn_mask=sdpa_mask, dropout_p=dropout_p)
        return out.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_k: int | None = None,
        d_v: int | None = None,
        proj_dropout: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=qkv_bias)
        self.attn = attention
        self.proj = nn.Sequential(nn.Linear(n_heads * d_v, d_model), nn.Dropout(proj_dropout))

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, attn_mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
        bs = Q.size(0)
        q_s = self.W_Q(Q).view(bs, -1, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        k_s = self.W_K(K).view(bs, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)
        v_s = self.W_V(V).view(bs, -1, self.n_heads, self.d_v).permute(0, 2, 1, 3)
        out, attn_weights = self.attn(q_s, k_s, v_s, attn_mask=attn_mask)
        out = out.permute(0, 2, 1, 3).contiguous().view(bs, -1, self.n_heads * self.d_v)
        out = self.proj(out)
        attn_weights = attn_weights.mean(dim=1) if attn_weights is not None else None
        return out, attn_weights


class EncoderLayer(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        norm: str = "layernorm",
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = _make_norm(norm, d_model)
        self.norm2 = _make_norm(norm, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        x_attn, attn_weights = self.attention(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(x_attn))
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn_weights


class Encoder(nn.Module):
    def __init__(self, layers: Sequence[nn.Module], norm_layer: nn.Module | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        attn_weights = None
        for layer in self.layers:
            x, attn_weights = layer(x, attn_mask=attn_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x, attn_weights


class DecoderLayer(nn.Module):
    def __init__(
        self,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        norm: str = "layernorm",
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = _make_norm(norm, d_model)
        self.norm2 = _make_norm(norm, d_model)
        self.norm3 = _make_norm(norm, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: Tensor,
        cross: Tensor,
        x_mask: Tensor | None = None,
        cross_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        x_sa, x_attn_weights = self.self_attention(x, x, x, attn_mask=x_mask)
        x = self.norm1(x + self.dropout(x_sa))

        x_ca, cross_attn_weights = self.cross_attention(x, cross, cross, attn_mask=cross_mask)
        x = self.norm2(x + self.dropout(x_ca))

        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y), x_attn_weights, cross_attn_weights


class Decoder(nn.Module):
    def __init__(
        self,
        layers: Sequence[nn.Module],
        norm_layer: nn.Module | None = None,
        projection: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(
        self,
        x: Tensor,
        cross: Tensor,
        x_mask: Tensor | None = None,
        cross_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        x_attn_weights = cross_attn_weights = None
        for layer in self.layers:
            x, x_attn_weights, cross_attn_weights = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)
        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x, x_attn_weights, cross_attn_weights


class Router(nn.Module):
    def __init__(self, seq_len: int, n_vars: int, n_query: int, topk: int = 10) -> None:
        super().__init__()
        self.k = min(int(topk), seq_len // 2 + 1)
        self.fc = nn.Sequential(nn.Flatten(-2), nn.Linear(seq_len * n_vars, n_query))

    def forward(self, x: Tensor) -> Tensor:
        _, t, _ = x.shape
        # Guard cuFFT in fp32 because fp16/bf16 rfft fails on non-power-of-2 lengths such as 192.
        x_freq = torch.fft.rfft(x.float(), dim=1, n=t)
        _, indices = torch.topk(x_freq.abs(), self.k, dim=1)  # [B*D, k, 1]
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(x_freq.size(0), device=x_freq.device),
            torch.arange(x_freq.size(2), device=x_freq.device),
            indexing="ij",
        )
        mask = torch.zeros_like(x_freq, dtype=torch.bool)
        mask[mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1)] = True
        x_freq = x_freq.masked_fill(~mask, 0.0)
        x_filt = torch.fft.irfft(x_freq, dim=1, n=t).to(x.dtype)
        logits = self.fc(x_filt)
        return F.gumbel_softmax(logits.float(), tau=1.0, hard=True).to(x.dtype)


class ExtractorLayer(nn.Module):
    def __init__(
        self,
        cross_attention: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        norm: str = "layernorm",
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = _make_norm(norm, d_model)
        self.norm2 = _make_norm(norm, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, q: Tensor, local_repr: Tensor, mask: Tensor | None = None) -> Tensor:
        q = self.norm1(q + self.dropout(self.cross_attention(q, local_repr, local_repr, attn_mask=mask)[0]))
        y = self.dropout(self.activation(self.conv1(q.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(q + y)


class Extractor(nn.Module):
    def __init__(
        self,
        layers: Sequence[nn.Module],
        context_size: int = 32,
        query_len: int = 5,
        d_model: int = 128,
        decay: float = 0.95,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        self.context_size = int(context_size)
        self.query_len = int(query_len)
        self.d_model = int(d_model)
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.register_buffer("context", torch.randn(context_size, query_len, d_model, dtype=torch.float32))
        self.register_buffer("ema_count", torch.ones(context_size, dtype=torch.float32))
        self.register_buffer("ema_dw", torch.zeros(context_size, query_len, d_model, dtype=torch.float32))
        self.extractor = nn.ModuleList(layers)

    def update_context(self, q: Tensor) -> tuple[Tensor, Tensor]:
        # Run distance and EMA updates strictly in fp32 to avoid AMP drift/overflow.
        q_f = q.float()
        _, q_len, d = q_f.shape
        q_flat = q_f.reshape(-1, q_len * d)
        g_flat = self.context.float().reshape(-1, q_len * d)
        n_ctx, flat_dim = g_flat.shape

        distances = (
            torch.sum(q_flat**2, dim=1, keepdim=True)
            + torch.sum(g_flat**2, dim=1)
            - 2.0 * torch.matmul(q_flat, g_flat.t())
        )
        indices = torch.argmin(distances, dim=-1)
        encodings = F.one_hot(indices, n_ctx).float()
        q_context = torch.einsum("bn,nqd->bqd", encodings, self.context.float())
        q_hat = torch.einsum("bn,bqd->nqd", encodings, q_f)

        query_latent_distances = F.mse_loss(q_context.detach(), q_f, reduction="none").mean(dim=(1, 2))

        if self.training:
            with torch.no_grad():
                self.ema_count = self.decay * self.ema_count + (1.0 - self.decay) * encodings.sum(dim=0)
                n_sum = self.ema_count.sum()
                self.ema_count = (self.ema_count + self.epsilon) / (n_sum + flat_dim * self.epsilon) * n_sum

                dw = torch.einsum("bn,bqd->nqd", encodings, q_f)
                self.ema_dw = self.decay * self.ema_dw + (1.0 - self.decay) * dw
                self.context = self.ema_dw / self.ema_count.unsqueeze(-1).unsqueeze(-1)
        return query_latent_distances, q_hat.to(q.dtype)

    def concat_context(self, context: Tensor) -> Tensor:
        return context.view(-1, self.d_model)

    def forward(self, q: Tensor, local_repr: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        for layer in self.extractor:
            q = layer(q, local_repr, mask)
        query_latent_distances, q_hat = self.update_context(q)
        q_hat_f = q_hat.float()
        context = self.concat_context(q_hat_f + self.context.detach() - q_hat_f.detach()).to(q.dtype)
        return query_latent_distances, context


class ContextNet(nn.Module):
    def __init__(self, router: Router, querys: nn.Parameter, extractor: Extractor) -> None:
        super().__init__()
        self.router = router
        self.querys = querys
        self.extractor = extractor

    def forward(self, x_enc: Tensor, local_repr: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        q_indices = self.router(x_enc)
        q = torch.einsum("bn,nqd->bqd", q_indices, self.querys.to(q_indices.dtype))
        return self.extractor(q, local_repr, mask)


class MS_Utils(nn.Module):
    def __init__(self, kernels: Sequence[int], method: str = "average_pooling") -> None:
        super().__init__()
        self.kernels = tuple(int(k) for k in kernels)
        self.method = method

    def concat_sampling_list(self, x_list: Sequence[Tensor]) -> Tensor:
        return torch.concat(list(x_list), dim=1)

    def split_2_list(self, x: Tensor, ms_t_lens: Sequence[int], mode: str = "encoder") -> list[Tensor]:
        sections = list(ms_t_lens[:-1]) if mode == "encoder" else list(ms_t_lens[1:])
        return list(torch.split(x, split_size_or_sections=sections, dim=1))

    def scale_ind_mask(self, ms_p_lens: Sequence[int]) -> Tensor:
        total = sum(ms_p_lens[:-1])
        d = torch.cat([torch.full((length,), i) for i, length in enumerate(ms_p_lens[:-1])]).view(1, total, 1)
        return torch.where(d == d.transpose(1, 2), 0.0, -torch.inf).reshape(1, 1, total, total).contiguous().bool()

    def next_scale_mask(self, ms_p_lens: Sequence[int]) -> Tensor:
        total = sum(ms_p_lens[1:])
        d = torch.cat([torch.full((length,), i) for i, length in enumerate(ms_p_lens[1:])]).view(1, total, 1)
        return torch.where(d >= d.transpose(1, 2), 0.0, -torch.inf).reshape(1, 1, total, total).contiguous().bool()

    def down(self, x_enc: Tensor) -> list[Tensor]:
        x_t = x_enc.permute(0, 2, 1)  # [B, C, T]
        out: list[Tensor] = []
        for kernel in self.kernels:
            padded = F.pad(x_t, pad=(0, kernel - 1), mode="replicate")
            chunks = padded.unfold(dimension=-1, size=kernel, step=kernel)
            if self.method == "average_pooling":
                x_i = torch.mean(chunks, dim=-1)
            elif self.method == "interval_sampling":
                x_i = chunks[:, :, :, 0]
            else:
                raise ValueError(f"Unsupported ms_method: {self.method}")
            out.append(x_i.permute(0, 2, 1))
        return out

    def up(self, x_list: list[Tensor], ms_t_lens: Sequence[int]) -> list[Tensor]:
        for i in range(len(ms_t_lens) - 1):
            x_t = x_list[i].permute(0, 2, 1)
            x_list[i] = F.interpolate(x_t, size=ms_t_lens[i + 1], mode="nearest").permute(0, 2, 1)
        return x_list

    @torch.no_grad()
    def _dummy_forward(self, input_len: int) -> list[int]:
        dummy_x = torch.ones((1, input_len, 1))
        ms_t_lens = [s.shape[1] for s in self.down(dummy_x)]
        ms_t_lens.append(input_len)
        return ms_t_lens

    def forward(self, x_enc: Tensor) -> list[Tensor]:
        return self.down(x_enc)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, t_len: int) -> Tensor:
        return self.pe[:, :t_len]


class PatchEmbedding(nn.Module):
    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int, dropout: float) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @torch.no_grad()
    def _dummy_forward(self, input_lens: Sequence[int]) -> list[int]:
        ms_p_lens: list[int] = []
        for input_len in input_lens:
            dummy_x = torch.ones((1, 1, input_len))
            dummy_x = self.padding_patch_layer(dummy_x)
            dummy_x = dummy_x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            ms_p_lens.append(int(dummy_x.shape[2]))
        return ms_p_lens

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x_patch = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        return self.dropout(self.value_embedding(x_patch)), x_patch


class CrossADSFA(nn.Module):
    """CrossAD with optional zero-init ModifiedSFA injected right after the encoder."""

    def __init__(
        self,
        win_size: int = 192,
        patch_len: int = 6,
        ms_kernels: Sequence[int] = (32, 16, 8, 4, 2),
        ms_method: str = "average_pooling",
        d_model: int = 128,
        d_ff: int | None = None,
        e_layers: int = 2,
        d_layers: int = 2,
        m_layers: int = 2,
        n_heads: int = 4,
        attn_dropout: float = 0.1,
        proj_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        norm: str = "layernorm",
        activation: str = "gelu",
        topk: int = 10,
        n_query: int = 5,
        query_len: int = 5,
        bank_size: int = 32,
        decay: float = 0.95,
        epsilon: float = 1e-5,
        cond_dim: int | None = None,
        sfa_hidden: int = 256,
        sfa_mode: str = "adaptive",
        zero_init_sfa: bool = True,
        normalize_cond: bool = True,
        n_feats: int | None = None,
    ) -> None:
        super().__init__()
        self.name = "CrossADSFA"
        self.sfa_post, sfa_mode = split_sfa_mode(sfa_mode)
        self.win_size = int(win_size)
        self.d_model = int(d_model)
        self.n_scales = len(ms_kernels)

        self.ms_utils = MS_Utils(ms_kernels, ms_method)
        self.pos_embedding = PositionalEmbedding(d_model)
        self.patch_embedding = PatchEmbedding(
            d_model, patch_len=patch_len, stride=patch_len, padding=patch_len - 1, dropout=0.0
        )
        self.ms_t_lens = self.ms_utils._dummy_forward(self.win_size)
        self.ms_p_lens = self.patch_embedding._dummy_forward(self.ms_t_lens)
        self.ms_t_lens_ = [pn * patch_len for pn in self.ms_p_lens]
        self.ms_pn = int(sum(self.ms_p_lens[:-1]))

        self.register_buffer("scale_ind_mask", self.ms_utils.scale_ind_mask(self.ms_p_lens), persistent=False)
        self.register_buffer("next_scale_mask", self.ms_utils.next_scale_mask(self.ms_p_lens), persistent=False)

        self.encoder = Encoder(
            layers=[
                EncoderLayer(
                    attention=AttentionLayer(
                        ScaledDotProductAttention(attn_dropout=attn_dropout),
                        d_model=d_model,
                        n_heads=n_heads,
                        proj_dropout=proj_dropout,
                    ),
                    d_model=d_model,
                    d_ff=d_ff,
                    norm=norm,
                    dropout=ff_dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=_make_norm(norm, d_model),
        )

        # Plug-in ModifiedSFA right after encoder (before ContextNet and Decoder)
        self.sfa: ModifiedSFA | None = None
        if cond_dim is not None and not self.sfa_post:
            fusion = AdaptiveFusion(d_model, spatial_dims=1) if sfa_mode == "adaptive" else None
            self.sfa = ModifiedSFA(
                feat_channels=d_model,
                height=1,
                width=self.ms_pn,
                text_dim=cond_dim,
                hidden=sfa_hidden,
                residual=True,
                fusion=fusion,
                normalize_text=normalize_cond,
                zero_init=zero_init_sfa,
                sfa_mode=sfa_mode,
            )

        self.decoder = Decoder(
            layers=[
                DecoderLayer(
                    self_attention=AttentionLayer(
                        ScaledDotProductAttention(attn_dropout=attn_dropout),
                        d_model=d_model,
                        n_heads=n_heads,
                        proj_dropout=proj_dropout,
                    ),
                    cross_attention=AttentionLayer(
                        ScaledDotProductAttention(attn_dropout=attn_dropout),
                        d_model=d_model,
                        n_heads=n_heads,
                        proj_dropout=proj_dropout,
                    ),
                    d_model=d_model,
                    d_ff=d_ff,
                    norm=norm,
                    dropout=ff_dropout,
                    activation=activation,
                )
                for _ in range(d_layers)
            ],
            norm_layer=_make_norm(norm, d_model),
            projection=nn.Sequential(nn.Linear(d_model, patch_len), nn.Flatten(-2)),
        )

        self.context_net = ContextNet(
            router=Router(seq_len=self.ms_t_lens[-1], n_vars=1, n_query=n_query, topk=topk),
            querys=nn.Parameter(torch.randn(n_query, query_len, d_model)),
            extractor=Extractor(
                layers=[
                    ExtractorLayer(
                        cross_attention=AttentionLayer(
                            ScaledDotProductAttention(attn_dropout=attn_dropout),
                            d_model=d_model,
                            n_heads=n_heads,
                            proj_dropout=proj_dropout,
                        ),
                        d_model=d_model,
                        d_ff=d_ff,
                        norm=norm,
                        dropout=ff_dropout,
                        activation=activation,
                    )
                    for _ in range(m_layers)
                ],
                context_size=bank_size,
                query_len=query_len,
                d_model=d_model,
                decay=decay,
                epsilon=epsilon,
            ),
        )

        # Text on the multi-scale decoder output instead of the latent (sfa_mode='post...').
        self.out_sfa: ModifiedSFA | None = None
        if cond_dim is not None and self.sfa_post:
            if n_feats is None:
                raise ValueError("n_feats is required when sfa_mode starts with 'post'.")
            self.out_sfa = build_output_sfa(
                n_feats, int(sum(self.ms_t_lens[1:])), cond_dim, sfa_hidden, sfa_mode, zero_init_sfa, normalize_cond
            )

    def _forward(
        self,
        x_enc: Tensor,
        cond: Tensor | None = None,
        return_diag: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor] | None]:
        bs, t, c = x_enc.shape

        # Channel-independent reshape: [B, W, D] -> [B*D, W, 1] (each sample's D channels are contiguous).
        x_ci = x_enc.permute(0, 2, 1).reshape(bs * c, t, 1)
        router_input = x_ci

        ms_x_enc_list = self.ms_utils(x_ci)
        ms_gt = self.ms_utils.concat_sampling_list(ms_x_enc_list[1:] + [x_ci])  # [B*D, ms_t, 1]
        ms_gt = ms_gt.reshape(bs, c, -1).permute(0, 2, 1)  # [B, ms_t, D]

        emb_list: list[Tensor] = []
        for i in range(self.n_scales):
            x_emb_i, _ = self.patch_embedding(ms_x_enc_list[i].permute(0, 2, 1))
            emb_list.append(x_emb_i)
        ms_x_enc = self.ms_utils.concat_sampling_list(emb_list)  # [B*D, ms_pn, d_model]

        pos_emb = self.pos_embedding(self.ms_p_lens[-1]).to(ms_x_enc.dtype)
        ms_pos_emb = self.ms_utils.concat_sampling_list(self.ms_utils(pos_emb))
        ms_x_enc = ms_x_enc + ms_pos_emb

        ms_x_enc, _ = self.encoder(ms_x_enc, self.scale_ind_mask)  # [B*D, ms_pn, d_model]

        diag: dict[str, Tensor] | None = None
        if self.sfa is not None:
            if cond is None:
                raise ValueError("cond is required when ModifiedSFA is enabled.")
            cond_ci = cond.repeat_interleave(c, dim=0)  # [B*D, cond_dim]
            self.sfa.track_diag = return_diag
            ms_x_enc = self.sfa(ms_x_enc.transpose(1, 2), cond_ci).transpose(1, 2)
            if return_diag:
                diag = self.sfa.last_diag

        if self.training:
            query_latent_distances, context = self.context_net(router_input, ms_x_enc)
            context = context.unsqueeze(0).expand(bs * c, -1, -1)
            query_latent_distances = query_latent_distances.reshape(bs, c, 1).permute(0, 2, 1)
        else:
            query_latent_distances = torch.zeros(bs, 1, c, device=x_enc.device, dtype=torch.float32)
            context = self.context_net.extractor.concat_context(
                self.context_net.extractor.context.to(ms_x_enc.dtype)
            )
            context = context.unsqueeze(0).expand(bs * c, -1, -1)

        ms_x_enc_split = self.ms_utils.split_2_list(ms_x_enc, ms_t_lens=self.ms_p_lens, mode="encoder")
        ms_x_dec_list = self.ms_utils.up(ms_x_enc_split, ms_t_lens=self.ms_p_lens)
        ms_x_dec = self.ms_utils.concat_sampling_list(ms_x_dec_list)

        ms_x_dec, _, _ = self.decoder(ms_x_dec, context, self.next_scale_mask)
        ms_x_dec = ms_x_dec.reshape(bs, c, -1).permute(0, 2, 1)
        ms_x_dec_split = self.ms_utils.split_2_list(ms_x_dec, ms_t_lens=self.ms_t_lens_, mode="decoder")
        for i in range(len(ms_x_dec_split)):
            ms_x_dec_split[i] = ms_x_dec_split[i][:, : self.ms_t_lens[i + 1]]
        ms_x_dec = self.ms_utils.concat_sampling_list(ms_x_dec_split)  # [B, ms_t, D]
        if self.out_sfa is not None:
            ms_x_dec, diag = apply_output_sfa(self.out_sfa, ms_x_dec, cond, return_diag)

        return ms_gt, ms_x_dec, query_latent_distances, diag

    def _ms_anomaly_score(self, ms_x_dec: Tensor, ms_gt: Tensor) -> Tensor:
        ms_score = F.mse_loss(ms_x_dec.float(), ms_gt.float(), reduction="none")
        ms_score_list = self.ms_utils.split_2_list(ms_score, ms_t_lens=self.ms_t_lens, mode="decoder")
        for i in range(len(ms_score_list) - 1):
            loss_i = ms_score_list[i].permute(0, 2, 1)
            up_loss_i = F.interpolate(loss_i, size=ms_score_list[-1].shape[1], mode="linear").permute(0, 2, 1)
            ms_score_list[-1] = ms_score_list[-1] + up_loss_i
        return ms_score_list[-1]  # [B, W, D]

    def forward(self, x: Tensor, cond: Tensor | None = None, return_diag: bool = False) -> dict[str, Any]:
        ms_gt, ms_x_dec, q_dist, diag = self._forward(x, cond=cond, return_diag=return_diag)
        return {
            "recon_loss": F.mse_loss(ms_x_dec.float(), ms_gt.float()),
            "q_dist": q_dist.float().mean(),
            "diag": diag,
        }

    def infer(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        ms_gt, ms_x_dec, _, _ = self._forward(x, cond=cond, return_diag=False)
        return self._ms_anomaly_score(ms_x_dec, ms_gt)

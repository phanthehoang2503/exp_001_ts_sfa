"""SMD data loading, train-only normalization, compressed window features, and causal scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def list_smd_machines(smd_root: Path) -> list[str]:
    train_dir = smd_root / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"SMD train directory not found: {train_dir}")
    files = sorted(p.stem for p in train_dir.glob("machine-*.txt"))
    if not files:
        raise FileNotFoundError(f"No machine-*.txt files in {train_dir}")
    return files


def load_smd_machine(smd_root: Path, machine: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one SMD entity with exact train-only z-score (matching repro_2026_Ozer_STREAMVAE)."""
    train = np.loadtxt(smd_root / "train" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    test = np.loadtxt(smd_root / "test" / f"{machine}.txt", delimiter=",", dtype=np.float32)
    label = np.loadtxt(smd_root / "test_label" / f"{machine}.txt", delimiter=",", dtype=np.int64).reshape(-1)
    if train.ndim == 1:
        train = train[:, None]
    if test.ndim == 1:
        test = test[:, None]
    if len(test) != len(label):
        raise ValueError(f"Mismatch {machine}: test={len(test)} vs label={len(label)}")

    mu = train.mean(axis=0, keepdims=True)
    sd = train.std(axis=0, keepdims=True)
    sd = np.where(sd == 0.0, 1e-8, sd)
    train_n = ((train - mu) / sd).astype(np.float32)
    test_n = ((test - mu) / sd).astype(np.float32)
    return train_n, test_n, label


def make_recon_indices(
    n_steps: int,
    win_size: int,
    stride: int = 1,
    require_past: bool = True,
    cond_source: str = "past",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (curr_starts, cond_starts) for reconstruction mode.

    When require_past=True and cond_source='past' (training default), curr starts at win_size
    so cond = x[curr-W:curr] is strictly non-overlapping (zero leakage into target window).
    When require_past=False (eval_stride=1), cond_starts = max(0, curr-W) so every test index
    is scored causally.
    """
    last_start = n_steps - win_size
    if last_start < 0:
        raise ValueError(f"Series too short (n_steps={n_steps}) for win_size={win_size}.")
    if require_past and cond_source == "past":
        if last_start < win_size:
            raise ValueError(f"Series too short (n_steps={n_steps}) for non-overlapping past+curr (2*W={2 * win_size}).")
        curr = np.arange(win_size, last_start + 1, stride, dtype=np.int64)
        cond = curr - win_size
        return curr, cond

    curr = np.arange(0, last_start + 1, stride, dtype=np.int64)
    cond = np.maximum(0, curr - win_size) if cond_source == "past" else curr
    return curr, cond


def align_recon_scores(
    endpoint_err: np.ndarray,
    win_mean_err: np.ndarray,
    total_len: int,
    win_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align window reconstruction errors [N-W+1] to window end [W-1..N-1], left-padded (matches STREAM-VAE)."""
    pad_l = win_size - 1

    def _pad(arr: np.ndarray) -> np.ndarray:
        out = np.empty(total_len, dtype=np.float32)
        out[:pad_l] = arr[0]
        end_idx = min(total_len, pad_l + len(arr))
        out[pad_l:end_idx] = arr[: end_idx - pad_l]
        if end_idx < total_len:
            out[end_idx:] = arr[-1]
        return out

    return _pad(endpoint_err.astype(np.float32)), _pad(win_mean_err.astype(np.float32))


def make_window_indices(n_steps: int, win_size: int, horizon: int, stride: int = 1) -> np.ndarray:
    """Return valid start indices i such that past=[i:i+W], future=[i+W:i+W+H]."""
    last_start = n_steps - win_size - horizon
    if last_start < 0:
        raise ValueError(f"Series too short (n_steps={n_steps}) for win_size={win_size} + horizon={horizon}.")
    return np.arange(0, last_start + 1, stride, dtype=np.int64)


def _raw_summary_matrix(windows: np.ndarray, n_segments: int = 4) -> np.ndarray:
    """Compact temporal-pooled summary per window: [seg_means, seg_stds, slope] -> (N, (2*S+1)*D)."""
    n, w, d = windows.shape
    seg_len = max(1, w // n_segments)
    usable = seg_len * n_segments
    seg = windows[:, w - usable :, :].reshape(n, n_segments, seg_len, d)
    seg_mean = seg.mean(axis=2).reshape(n, n_segments * d)
    seg_std = seg.std(axis=2).reshape(n, n_segments * d)

    t = np.linspace(-0.5, 0.5, w, dtype=np.float32)
    t_norm = t / float(np.sum(t * t) + 1e-8)
    slope = np.einsum("t,ntd->nd", t_norm, windows)
    return np.concatenate([seg_mean, seg_std, slope], axis=1).astype(np.float32)


class WindowFeatureExtractor:
    """Train-only StandardScaler + PCA over compact window summaries (avoids 3,800-dim K-Means)."""

    def __init__(self, pca_dim: int = 24, n_segments: int = 4, seed: int = 42) -> None:
        self.pca_dim = int(pca_dim)
        self.n_segments = int(n_segments)
        self.seed = int(seed)
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.out_dim: int = 0

    def fit(self, x_past_np: np.ndarray, max_fit_samples: int = 20000) -> WindowFeatureExtractor:
        if len(x_past_np) > max_fit_samples:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(x_past_np), size=max_fit_samples, replace=False)
            fit_w = x_past_np[idx]
        else:
            fit_w = x_past_np
        raw = _raw_summary_matrix(fit_w, self.n_segments)
        raw_s = self.scaler.fit_transform(raw)
        n_comp = max(1, min(self.pca_dim, raw_s.shape[0], raw_s.shape[1]))
        self.pca = PCA(n_components=n_comp, random_state=self.seed)
        self.pca.fit(raw_s)
        self.out_dim = int(n_comp)
        return self

    def transform(self, x_past_np: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("WindowFeatureExtractor must be fit() before transform().")
        outs = []
        pca_mean = np.asarray(self.pca.mean_, dtype=np.float32)
        pca_comp_t = np.asarray(self.pca.components_, dtype=np.float32).T
        for start in range(0, len(x_past_np), chunk_size):
            raw = _raw_summary_matrix(x_past_np[start : start + chunk_size], self.n_segments)
            raw_s = self.scaler.transform(raw).astype(np.float32)
            outs.append(((raw_s - pca_mean) @ pca_comp_t).astype(np.float32))
        return np.concatenate(outs, axis=0)

    def fit_transform(self, x_past_np: np.ndarray) -> np.ndarray:
        self.fit(x_past_np)
        return self.transform(x_past_np)

    def state_dict(self) -> dict[str, Any]:
        if self.pca is None:
            raise RuntimeError("Extractor not fitted.")
        return {
            "pca_dim": self.pca_dim,
            "n_segments": self.n_segments,
            "seed": self.seed,
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "pca_mean": self.pca.mean_.astype(np.float32),
            "pca_components": self.pca.components_.astype(np.float32),
            "out_dim": self.out_dim,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> WindowFeatureExtractor:
        ext = cls(
            pca_dim=int(state["pca_dim"]),
            n_segments=int(state["n_segments"]),
            seed=int(state["seed"]),
        )
        mean = np.asarray(state["scaler_mean"], dtype=np.float64)
        scale = np.asarray(state["scaler_scale"], dtype=np.float64)
        ext.scaler.mean_ = mean
        ext.scaler.scale_ = scale
        ext.scaler.var_ = scale * scale
        ext.scaler.n_features_in_ = mean.shape[0]

        pca_mean = np.asarray(state["pca_mean"], dtype=np.float32)
        pca_comp = np.asarray(state["pca_components"], dtype=np.float32)
        pca = PCA(n_components=pca_comp.shape[0], random_state=ext.seed)
        pca.mean_ = pca_mean
        pca.components_ = pca_comp
        pca.n_features_in_ = pca_comp.shape[1]
        ext.pca = pca
        ext.out_dim = int(state["out_dim"])
        return ext


def compute_numeric_stats_batch(x_past: torch.Tensor) -> torch.Tensor:
    """Fast vectorized numeric summary per window on CPU/GPU for A1b (Numeric-Stats SFA).

    Input: x_past (B, W, D)
    Output: (B, 4*D + 2) -> [mean, std, slope, delta, fft_peak_ratio, mean_abs_corr]
    """
    b, w, d = x_past.shape
    mean = x_past.mean(dim=1)
    std = x_past.std(dim=1, unbiased=False)
    delta = x_past[:, -1, :] - x_past[:, 0, :]

    t = torch.linspace(-0.5, 0.5, w, device=x_past.device, dtype=x_past.dtype)
    t_norm = t / (t.pow(2).sum() + 1e-8)
    slope = torch.einsum("t,btd->bd", t_norm, x_past)

    # Global dominant FFT peak share (excluding DC)
    centered = x_past - mean.unsqueeze(1)
    spec = torch.fft.rfft(centered.float(), dim=1).abs()[:, 1:, :]
    spec_sum = spec.sum(dim=(1, 2)) + 1e-8
    fft_peak = spec.amax(dim=(1, 2)) / spec_sum
    fft_peak = fft_peak.to(x_past.dtype).unsqueeze(-1)

    # Mean absolute off-diagonal cross-channel correlation (guarded for constant channels)
    if d <= 1:
        mean_abs_corr = torch.zeros((b, 1), device=x_past.device, dtype=x_past.dtype)
    else:
        normed = centered / (std.unsqueeze(1).clamp_min(1e-5))
        corr = torch.matmul(normed.transpose(1, 2), normed) / max(w, 1)
        eye = torch.eye(d, device=x_past.device, dtype=x_past.dtype).unsqueeze(0)
        off_diag = corr.abs() * (1.0 - eye)
        mean_abs_corr = (off_diag.sum(dim=(1, 2)) / (d * (d - 1))).unsqueeze(-1)

    return torch.cat([mean, std, slope, delta, fft_peak, mean_abs_corr], dim=-1)


def gather_windows_np(series: np.ndarray, indices: np.ndarray, win_size: int) -> np.ndarray:
    """Gather (N, W, D) windows from a 2D array (T, D) using explicit start indices."""
    idx = indices[:, None] + np.arange(win_size, dtype=np.int64)[None, :]
    return series[idx]


def causal_multistep_aggregate(
    pred_errors: np.ndarray,
    total_len: int,
    win_size: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal multi-step error aggregation for eval_stride=1.

    pred_errors[i, h] is the MSE predicting timestep t = i + win_size + h using ONLY x[i:i+win_size].
    Returns:
      - agg_scores (total_len,): mean error across all past windows forecasting t (left-padded [:W]).
      - step1_scores (total_len,): horizon=1 error aligned to t = i + win_size (left-padded [:W]).
    """
    n_win, h_dim = pred_errors.shape
    if h_dim != horizon:
        raise ValueError(f"Expected horizon={horizon}, got {h_dim}.")
    sum_err = np.zeros(total_len, dtype=np.float64)
    cnt = np.zeros(total_len, dtype=np.float64)

    for h in range(horizon):
        start_t = win_size + h
        end_t = min(total_len, start_t + n_win)
        length = end_t - start_t
        if length <= 0:
            break
        sum_err[start_t:end_t] += pred_errors[:length, h]
        cnt[start_t:end_t] += 1.0

    valid = cnt > 0
    agg = np.zeros(total_len, dtype=np.float32)
    agg[valid] = (sum_err[valid] / cnt[valid]).astype(np.float32)
    first_valid_idx = int(np.argmax(valid)) if np.any(valid) else 0
    if first_valid_idx > 0:
        agg[:first_valid_idx] = agg[first_valid_idx]

    step1 = np.zeros(total_len, dtype=np.float32)
    end_s1 = min(total_len, win_size + n_win)
    len_s1 = max(0, end_s1 - win_size)
    if len_s1 > 0:
        step1[win_size:end_s1] = pred_errors[:len_s1, 0].astype(np.float32)
        step1[:win_size] = step1[win_size]
        if end_s1 < total_len:
            step1[end_s1:] = step1[end_s1 - 1]

    return agg, step1

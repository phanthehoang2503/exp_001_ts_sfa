"""SMD dataset loader aligned with precomputed CrossAD chunk-level CLIP embeddings."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

VALID_COND_MODES = ("curr", "past", "random", "zero")


def _load_tensor_safe(path: Path) -> torch.Tensor:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor in {path}, got {type(tensor).__name__}")
    return tensor.float().contiguous()


def make_random_orthogonal_bank(n_chunks: int, dim: int = 512, seed: int = 42) -> torch.Tensor:
    """Build a deterministic L2-normalized random embedding bank for control ablations.

    Uses QR orthogonalization when ``n_chunks <= dim`` and isotropic Gaussian unit vectors
    otherwise (nearly orthogonal in R^512).
    """
    rng = np.random.default_rng(seed + 1009)
    if n_chunks <= dim:
        mat = rng.standard_normal((dim, n_chunks)).astype(np.float32)
        q, _ = np.linalg.qr(mat, mode="reduced")
        bank = q.T.copy()
    else:
        bank = rng.standard_normal((n_chunks, dim)).astype(np.float32)
    norms = np.linalg.norm(bank, axis=1, keepdims=True) + 1e-8
    return torch.from_numpy((bank / norms).astype(np.float32))


class SMDClipDataset(Dataset):
    """Sliding-window SMD dataset paired with chunk-aligned CLIP text embeddings.

    Window count matches ``CrossAD/data_provider/data_provider.py``:
    ``(len(data) - seq_len) // step + 1``.
    """

    def __init__(
        self,
        data: np.ndarray | torch.Tensor,
        clip_emb: torch.Tensor,
        seq_len: int = 192,
        step: int = 192,
        cond_mode: str = "curr",
        seed: int = 42,
        max_windows: int | None = None,
        random_bank: torch.Tensor | None = None,
    ) -> None:
        if cond_mode not in VALID_COND_MODES:
            raise ValueError(f"Unsupported cond_mode={cond_mode!r}; expected one of {VALID_COND_MODES}")
        if step <= 0 or seq_len <= 0:
            raise ValueError(f"seq_len ({seq_len}) and step ({step}) must be positive integers")

        if isinstance(data, torch.Tensor):
            self.data = data.float().contiguous()
        else:
            self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))

        if self.data.shape[0] < seq_len:
            raise ValueError(f"Series length {self.data.shape[0]} < seq_len {seq_len}")

        self.clip_emb = clip_emb.float().contiguous()
        self.seq_len = int(seq_len)
        self.step = int(step)
        self.cond_mode = cond_mode
        self.n_chunks = int(self.clip_emb.shape[0])
        self.text_dim = int(self.clip_emb.shape[1])

        total_windows = (self.data.shape[0] - self.seq_len) // self.step + 1
        if max_windows is not None:
            self.n_windows = max(0, min(total_windows, int(max_windows)))
        else:
            self.n_windows = total_windows

        if self.cond_mode == "random":
            if random_bank is not None:
                self.random_bank = random_bank.float().contiguous()
            else:
                self.random_bank = make_random_orthogonal_bank(self.n_chunks, self.text_dim, seed=seed)
        else:
            self.random_bank = None

        self._zero_vec = torch.zeros(self.text_dim, dtype=torch.float32)

    def __len__(self) -> int:
        return self.n_windows

    def _chunk_id(self, start: int) -> int:
        # Clamp trailing windows that fall past the last non-overlapping CLIP chunk.
        return min(start // self.seq_len, self.n_chunks - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.step
        x = self.data[start : start + self.seq_len]
        cid = self._chunk_id(start)

        if self.cond_mode == "curr":
            text_emb = self.clip_emb[cid]
        elif self.cond_mode == "past":
            text_emb = self.clip_emb[max(0, cid - 1)]
        elif self.cond_mode == "random":
            assert self.random_bank is not None
            text_emb = self.random_bank[cid]
        else:  # "zero"
            text_emb = self._zero_vec

        return x, text_emb


def load_smd_arrays(data_dir: str | Path) -> dict[str, Any]:
    """Load prepared SMD numpy splits and precomputed CLIP embedding tensors."""
    data_root = Path(data_dir)
    npz_path = data_root / "smd_prepared.npz"
    clip_dir = data_root / "text_captions" / "SMD"

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing prepared SMD archive: {npz_path}")

    with np.load(npz_path) as npz:
        train_x = np.asarray(npz["train"], dtype=np.float32)
        val_x = np.asarray(npz["val"], dtype=np.float32)
        test_x = np.asarray(npz["test"], dtype=np.float32)
        test_label = np.asarray(npz["test_label"], dtype=np.uint8)

    train_clip = _load_tensor_safe(clip_dir / "train_clip.pt")
    val_clip = _load_tensor_safe(clip_dir / "val_clip.pt")
    test_clip = _load_tensor_safe(clip_dir / "test_clip.pt")

    return {
        "train": train_x,
        "val": val_x,
        "test": test_x,
        "test_label": test_label,
        "train_clip": train_clip,
        "val_clip": val_clip,
        "test_clip": test_clip,
    }


def build_smd_dataloaders(
    data_dir: str | Path,
    seq_len: int = 192,
    train_step: int = 16,
    eval_step: int = 192,
    batch_size: int = 256,
    eval_batch_size: int = 256,
    cond_mode: str = "curr",
    seed: int = 42,
    num_workers: int = 2,
    pin_memory: bool = True,
    max_train_windows: int | None = None,
    max_eval_windows: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    """Build train/val/test DataLoaders and leakage-free metadata for SMD."""
    raw = load_smd_arrays(data_dir)
    train_clip: torch.Tensor = raw["train_clip"]
    val_clip: torch.Tensor = raw["val_clip"]
    test_clip: torch.Tensor = raw["test_clip"]

    # Strict train-only mean for text centering.
    text_mean = train_clip.mean(dim=0).clone()

    # Keep random orthogonal banks deterministic and distinct per split.
    rand_train = rand_val = rand_test = None
    if cond_mode == "random":
        text_dim = int(train_clip.shape[1])
        rand_train = make_random_orthogonal_bank(len(train_clip), text_dim, seed=seed)
        rand_val = make_random_orthogonal_bank(len(val_clip), text_dim, seed=seed + 17)
        rand_test = make_random_orthogonal_bank(len(test_clip), text_dim, seed=seed + 31)

    train_ds = SMDClipDataset(
        raw["train"],
        train_clip,
        seq_len=seq_len,
        step=train_step,
        cond_mode=cond_mode,
        seed=seed,
        max_windows=max_train_windows,
        random_bank=rand_train,
    )
    val_ds = SMDClipDataset(
        raw["val"],
        val_clip,
        seq_len=seq_len,
        step=eval_step,
        cond_mode=cond_mode,
        seed=seed + 17,
        max_windows=max_eval_windows,
        random_bank=rand_val,
    )
    test_ds = SMDClipDataset(
        raw["test"],
        test_clip,
        seq_len=seq_len,
        step=eval_step,
        cond_mode=cond_mode,
        seed=seed + 31,
        max_windows=max_eval_windows,
        random_bank=rand_test,
    )

    effective_pin = bool(pin_memory and torch.cuda.is_available())
    # Windows spawn pickles the full SMD arrays per worker and can hang on partial iterator reads.
    effective_workers = 0 if sys.platform == "win32" else (int(num_workers) if effective_pin else 0)
    persistent = effective_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=effective_workers,
        pin_memory=effective_pin,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=effective_workers,
        pin_memory=effective_pin,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=effective_workers,
        pin_memory=effective_pin,
        persistent_workers=persistent,
    )

    # Trim trailing test labels so length equals len(test_ds) * seq_len (708,288 on full SMD test).
    trimmed_labels = raw["test_label"][: len(test_ds) * seq_len].astype(np.int64, copy=False)

    meta: dict[str, Any] = {
        "text_mean": text_mean,
        "test_labels": trimmed_labels,
        "n_train_windows": len(train_ds),
        "n_val_windows": len(val_ds),
        "n_test_windows": len(test_ds),
        "n_features": int(raw["train"].shape[1]),
        "text_dim": int(train_clip.shape[1]),
        "seq_len": int(seq_len),
        "train_step": int(train_step),
        "eval_step": int(eval_step),
        "cond_mode": cond_mode,
        "effective_num_workers": effective_workers,
        "effective_pin_memory": effective_pin,
    }
    return train_loader, val_loader, test_loader, meta

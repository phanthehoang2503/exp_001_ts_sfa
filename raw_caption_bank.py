#!/usr/bin/env python3
"""Per-window raw-plot VLM caption -> Frozen CLIP bank builder & zero-leak lookup for EXP-001.

Aligns CrossAD-style global SMD caption JSONLs (train/val/test_captions.jsonl) back to
each of the 28 individual machines in data/SMD_entities/ using the exact machine order
verified against smd_scaled_cache.npz (max_err == 0.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src.sfa.clip_text_encoder import CLIPTextEncoder, create_text_encoder

CROSSAD_SMD_ORDER = [
    "machine-1-5", "machine-2-7", "machine-2-6", "machine-3-2", "machine-3-11", "machine-2-5",
    "machine-1-8", "machine-1-3", "machine-3-4", "machine-2-2", "machine-1-4", "machine-3-10",
    "machine-2-9", "machine-1-7", "machine-3-7", "machine-1-6", "machine-2-3", "machine-3-8",
    "machine-3-5", "machine-3-3", "machine-1-1", "machine-1-2", "machine-2-1", "machine-2-8",
    "machine-2-4", "machine-3-9", "machine-3-6", "machine-3-1",
]


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_raw_caption_bank(
    smd_caption_dir: Path,
    smd_entities_dir: Path,
    out_path: Path,
    clip_model: str = CLIPTextEncoder.DEFAULT_MODEL,
    encoder_name: str = "clip",
    batch_size: int = 256,
    seed: int = 42,
    mock_clip: bool = False,
) -> dict[str, Any]:
    """Slice global CrossAD SMD captions per machine and encode with frozen CLIP (fp16 storage)."""
    tr_lens = {m: _count_lines(smd_entities_dir / "train" / f"{m}.txt") for m in CROSSAD_SMD_ORDER}
    te_lens = {m: _count_lines(smd_entities_dir / "test" / f"{m}.txt") for m in CROSSAD_SMD_ORDER}
    sum_tr = sum(tr_lens.values())
    sum_te = sum(te_lens.values())
    assert sum_tr == 708405, f"Expected sum_tr=708405, got {sum_tr}"
    assert sum_te == 708420, f"Expected sum_te=708420, got {sum_te}"
    val_offset = int(sum_tr * 0.8)
    assert val_offset == 566724, f"Expected val_offset=566724, got {val_offset}"

    tr_caps = _load_jsonl(smd_caption_dir / "train_captions.jsonl")
    va_caps = _load_jsonl(smd_caption_dir / "val_captions.jsonl")
    te_caps = _load_jsonl(smd_caption_dir / "test_captions.jsonl")

    tr_all = [(int(c["start"]), int(c["end"]), str(c["text"])) for c in tr_caps] + [
        (val_offset + int(c["start"]), val_offset + int(c["end"]), str(c["text"])) for c in va_caps
    ]
    te_all = [(int(c["start"]), int(c["end"]), str(c["text"])) for c in te_caps]

    meta_per_machine: dict[str, dict[str, dict[str, Any]]] = {}
    all_texts: list[str] = []
    pos_tr = pos_te = 0
    for m_idx, m in enumerate(CROSSAD_SMD_ORDER):
        ltr, lte = tr_lens[m], te_lens[m]
        entry: dict[str, dict[str, Any]] = {}
        for split, src, g_start, length, split_off in (
            ("train", tr_all, pos_tr, ltr, 0),
            ("test", te_all, pos_te, lte, 1000003),
        ):
            g_end = g_start + length
            strict_in = [(s - g_start, e - g_start, txt) for s, e, txt in src if s >= g_start and e <= g_end]
            strict_in.sort(key=lambda x: (x[1], x[0]))
            if not strict_in:
                raise RuntimeError(f"No strict-in captions for {m}/{split}")
            starts = np.asarray([x[0] for x in strict_in], dtype=np.int64)
            ends = np.asarray([x[1] for x in strict_in], dtype=np.int64)
            texts = [x[2] for x in strict_in]
            off = len(all_texts)
            all_texts.extend(texts)
            shuf_perm = np.random.default_rng(seed + 7919 * (m_idx + 1) + split_off).permutation(len(texts)).astype(np.int64)
            entry[split] = {
                "starts": starts,
                "ends": ends,
                "slice": (off, off + len(texts)),
                "shuf_perm": shuf_perm,
            }
        meta_per_machine[m] = entry
        pos_tr += ltr
        pos_te += lte

    total_texts = len(all_texts)
    device = torch.device("cuda" if torch.cuda.is_available() and not mock_clip else "cpu")
    enc_spec = clip_model if (encoder_name.lower() == "clip" and clip_model != CLIPTextEncoder.DEFAULT_MODEL) else encoder_name
    print(f"Encoding {total_texts} strict-in raw captions (encoder={enc_spec}, mock={mock_clip}, device={device})...", flush=True)
    encoder = create_text_encoder(enc_spec, normalize=True, mock=mock_clip)
    if not mock_clip:
        encoder = encoder.to(device)
    encoder.eval()

    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, total_texts, batch_size):
            batch = all_texts[start : start + batch_size]
            emb = encoder(batch)
            chunks.append(emb.detach().cpu().to(torch.float16))
            done = min(start + batch_size, total_texts)
            if done == total_texts or done % (batch_size * 4) == 0:
                print(f"  encoded {done}/{total_texts}", flush=True)
    all_embs = torch.cat(chunks, dim=0)

    per_machine: dict[str, dict[str, dict[str, Any]]] = {}
    for m in CROSSAD_SMD_ORDER:
        per_machine[m] = {}
        for split in ("train", "test"):
            info = meta_per_machine[m][split]
            s_i, e_i = info["slice"]
            per_machine[m][split] = {
                "starts": info["starts"],
                "ends": info["ends"],
                "embs": all_embs[s_i:e_i].contiguous(),
                "shuf_perm": info["shuf_perm"],
            }

    payload: dict[str, Any] = {
        "clip_model": "mock" if mock_clip else getattr(encoder, "model_name", enc_spec),
        "encoder": enc_spec,
        "is_mock_clip": bool(mock_clip),
        "text_dim": int(all_embs.shape[1]),
        "seed": int(seed),
        "total_captions": int(total_texts),
        "machines": list(CROSSAD_SMD_ORDER),
        "per_machine": per_machine,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, text_dim={payload['text_dim']})", flush=True)
    return payload


def lookup_raw_caption_embs(
    machine_entry: dict[str, Any],
    split: str,
    win_starts: np.ndarray,
    win_size: int,
    mode: str,
) -> torch.Tensor:
    """Lookup per-window caption embeddings strictly honoring causality for 'past'/'shuf'.

    Args:
        machine_entry: payload["per_machine"][machine]
        split: "train" | "test"
        win_starts: int64 array of window start indices i in machine-local coordinates.
        win_size: window length W (used for mode='curr' endpoint i+W-1).
        mode:
          - "past": latest strict-in block with end <= i (zero overlap, zero future peek).
          - "shuf": same valid mask & timing as "past", mapped via deterministic shuf_perm.
          - "curr": ACAUSAL diagnostic ablation selecting block covering endpoint t_end = i + W - 1.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    if mode not in {"past", "shuf", "curr"}:
        raise ValueError(f"Unsupported raw caption lookup mode: {mode}")

    entry = machine_entry[split]
    starts = np.asarray(entry["starts"], dtype=np.int64)
    ends = np.asarray(entry["ends"], dtype=np.int64)
    embs = entry["embs"].float()
    ws = np.asarray(win_starts, dtype=np.int64)

    if mode in {"past", "shuf"}:
        idx = np.searchsorted(ends, ws, side="right") - 1
        valid = idx >= 0
        if np.any(valid):
            assert np.all(ends[idx[valid]] <= ws[valid]), "Causal violation in raw_caption_bank lookup!"
        out = torch.zeros((len(ws), embs.shape[1]), dtype=torch.float32)
        if np.any(valid):
            chosen = idx[valid]
            if mode == "shuf":
                chosen = np.asarray(entry["shuf_perm"], dtype=np.int64)[chosen]
            out[torch.from_numpy(valid)] = embs[torch.from_numpy(chosen)]
        return out

    # ACAUSAL diagnostic ablation: block covering window endpoint i + W - 1
    t_end = ws + (int(win_size) - 1)
    idx = np.clip(np.searchsorted(starts, t_end, side="right") - 1, 0, len(starts) - 1)
    return embs[torch.from_numpy(idx)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-window raw-plot VLM -> Frozen CLIP bank for SMD 28/28.")
    cap_candidates: list[Path] = [HERE / "captions" / "SMD", HERE / "data" / "SMD"]
    ent_candidates: list[Path] = [HERE / "data" / "SMD_entities"]
    if len(HERE.parents) >= 2:
        cap_candidates.append(HERE.parents[1] / "data" / "SMD")
        ent_candidates.append(HERE.parents[1] / "data" / "SMD_entities")
    default_cap_dir = next((p for p in cap_candidates if p.is_dir()), cap_candidates[0])
    default_ent_dir = next((p for p in ent_candidates if p.is_dir()), ent_candidates[0])
    parser.add_argument("--smd-caption-dir", default=str(default_cap_dir))
    parser.add_argument("--smd-entities-dir", default=str(default_ent_dir))
    parser.add_argument("--out", default=str(HERE / "results" / "banks" / "smd_raw_vlm_clip.pt"))
    parser.add_argument("--clip-model", default=CLIPTextEncoder.DEFAULT_MODEL)
    parser.add_argument("--encoder", default="clip", help="clip | bge | HuggingFace model id")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock-clip", action="store_true")
    args = parser.parse_args()

    build_raw_caption_bank(
        smd_caption_dir=Path(args.smd_caption_dir),
        smd_entities_dir=Path(args.smd_entities_dir),
        out_path=Path(args.out),
        clip_model=args.clip_model,
        encoder_name=args.encoder,
        batch_size=args.batch_size,
        seed=args.seed,
        mock_clip=args.mock_clip,
    )


if __name__ == "__main__":
    main()

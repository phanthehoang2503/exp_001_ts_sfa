"""Offline 64-Centroid Text-LLM -> Frozen CLIP Semantic Bank builder for EXP-001.

Reuses mirrored modules (ts_captioner.py, clip_text_encoder.py, text_guidance.py) so the
structure matches tools/Modified-SFA-main/Modified-SFA-main/ cleanly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src.sfa.clip_text_encoder import CLIPTextEncoder
from src.utils.data_smd import (
    WindowFeatureExtractor,
    gather_windows_np,
    list_smd_machines,
    load_smd_machine,
    make_window_indices,
)
from src.sfa.text_guidance import TextGuidance
from src.sfa.ts_captioner import build_numeric_digest


def make_random_orthogonal_bank(n_clusters: int, text_dim: int, seed: int) -> torch.Tensor:
    """Deterministic L2-normalized random orthogonal bank for A1a capacity control."""
    rng = np.random.default_rng(seed + 1009)
    if n_clusters <= text_dim:
        mat = rng.standard_normal((text_dim, n_clusters)).astype(np.float32)
        q, _ = np.linalg.qr(mat, mode="reduced")
        bank = q.T.copy()
    else:
        bank = rng.standard_normal((n_clusters, text_dim)).astype(np.float32)
    norms = np.linalg.norm(bank, axis=1, keepdims=True) + 1e-8
    return torch.from_numpy((bank / norms).astype(np.float32))


def compute_dist_scale(feats: np.ndarray, centroids: np.ndarray, max_samples: int = 4096, seed: int = 42) -> float:
    """Median train-to-centroid mean squared distance so tau behaves consistently across machines."""
    if len(feats) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(feats), size=max_samples, replace=False)
        f = feats[idx]
    else:
        f = feats
    d2 = np.mean((f[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    return float(max(np.median(d2), 1e-4))


def build_bank(
    machines: list[str],
    smd_root: Path,
    out_path: Path,
    captions_json_out: Path,
    win_size: int = 100,
    horizon: int = 16,
    train_stride: int = 4,
    n_clusters: int = 64,
    pca_dim: int = 24,
    n_digest_points: int = 20,
    provider: str = "gemini",
    gemini_model: str = "gemini-2.5-flash",
    openai_base_url: str = "http://localhost:11434/v1",
    openai_model: str = "qwen2.5:7b",
    clip_model: str = CLIPTextEncoder.DEFAULT_MODEL,
    text_dim: int = 512,
    temperature: float = 0.0,
    max_words: int = 40,
    seed: int = 42,
    captions_json_in: Path | None = None,
    mock_clip: bool = False,
) -> dict[str, Any]:
    """Fit train-only PCA + MiniBatchKMeans, run TextGuidance (or re-encode JSON), and cache .pt + .json."""
    all_windows = []
    all_raw_ts = []
    for m in machines:
        tr, _, _ = load_smd_machine(smd_root, m)
        idx = make_window_indices(len(tr), win_size, horizon, stride=train_stride)
        all_windows.append(gather_windows_np(tr, idx, win_size))
        all_raw_ts.append(tr)
    x_past_train = np.concatenate(all_windows, axis=0)
    raw_concat = np.concatenate(all_raw_ts, axis=0)

    extractor = WindowFeatureExtractor(pca_dim=pca_dim, seed=seed)
    feats = extractor.fit_transform(x_past_train)
    k = min(n_clusters, len(feats))

    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=min(1024, len(feats)),
        n_init=3,
    )
    labels = kmeans.fit_predict(feats)
    centroids = kmeans.cluster_centers_.astype(np.float32)
    dist_scale = compute_dist_scale(feats, centroids, seed=seed)

    if captions_json_in is not None:
        loaded = json.loads(captions_json_in.read_text(encoding="utf-8"))
        captions = [str(item["caption"]) for item in loaded]
        stats_list = [item.get("stats", {}) for item in loaded]
        if len(captions) != k:
            raise ValueError(f"captions_json_in has {len(captions)} captions, expected K={k}.")
        encoder = CLIPTextEncoder(model_name=clip_model, normalize=True, mock=mock_clip, text_dim=text_dim)
        e_bank = encoder(captions).cpu()
        used_provider = f"from_file:{captions_json_in.name}"
    else:
        n_pca3 = min(3, raw_concat.shape[1])
        pca3 = PCA(n_components=n_pca3, random_state=seed).fit(raw_concat)
        digests = []
        stats_list = []
        for c in range(k):
            members = np.flatnonzero(labels == c)
            if len(members) == 0:
                medoid_idx = 0
            else:
                d2 = np.sum((feats[members] - centroids[c : c + 1]) ** 2, axis=1)
                medoid_idx = int(members[int(np.argmin(d2))])
            digest, stats = build_numeric_digest(x_past_train[medoid_idx], pca3, n_pts=n_digest_points)
            digests.append(digest)
            stats_list.append(stats)

        guidance = TextGuidance(
            gemini_model=gemini_model,
            clip_model=clip_model,
            temperature=temperature,
            provider=provider,
            openai_base_url=openai_base_url,
            openai_model=openai_model,
            max_words=max_words,
            normalize=True,
            mock_clip=mock_clip,
            text_dim=text_dim,
        )
        e_bank, captions = guidance(digests, stats_list=stats_list)
        e_bank = e_bank.cpu()
        used_provider = provider

    e_bank_rand = make_random_orthogonal_bank(k, e_bank.shape[1], seed=seed)

    captions_json_out.parent.mkdir(parents=True, exist_ok=True)
    cap_records = [
        {"cluster": c, "caption": captions[c], "stats": stats_list[c], "count": int(np.sum(labels == c))}
        for c in range(k)
    ]
    captions_json_out.write_text(json.dumps(cap_records, indent=2, ensure_ascii=False), encoding="utf-8")

    payload = {
        "machines": machines,
        "n_clusters": k,
        "pca_dim": extractor.out_dim,
        "text_dim": int(e_bank.shape[1]),
        "dist_scale": dist_scale,
        "provider": used_provider,
        "clip_model": "mock" if mock_clip else clip_model,
        "is_mock_clip": bool(mock_clip),
        "seed": seed,
        "extractor_state": extractor.state_dict(),
        "centroids": torch.from_numpy(centroids),
        "e_bank": e_bank,
        "e_bank_random_orth": e_bank_rand,
        "captions": captions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 64-centroid LLM->CLIP Semantic Bank for EXP-001.")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--machines", default=None, help="Comma-separated SMD machines (default: stage0_machines).")
    parser.add_argument("--shared", action="store_true", help="Build one shared bank across all listed machines.")
    parser.add_argument("--all-machines", action="store_true", help="Use all 28 SMD machines.")
    parser.add_argument("--provider", default=None, choices=["gemini", "openai_compat", "template"])
    parser.add_argument("--captions-json", default=None, help="Re-encode existing captions JSON without calling LLM.")
    parser.add_argument("--mock-clip", action="store_true", help="Offline hashed mock CLIP embeddings (smoke only).")
    parser.add_argument("--n-clusters", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--out-dir", default=str(HERE / "results" / "banks"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    smd_root = (HERE / cfg["data"]["smd_root"]).resolve()
    if not smd_root.is_dir() and len(HERE.parents) >= 2:
        mono_root = (HERE.parents[1] / "data" / "SMD_entities").resolve()
        if mono_root.is_dir():
            smd_root = mono_root
    if args.all_machines:
        machines = list_smd_machines(smd_root)
    elif args.machines:
        machines = [m.strip() for m in args.machines.split(",") if m.strip()]
    else:
        machines = list(cfg["data"]["stage0_machines"])

    provider = args.provider or cfg["llm"]["provider"]
    k = args.n_clusters or int(cfg["kmeans"]["n_clusters"])
    task = str(cfg["data"].get("task", "reconstruction"))
    horizon = 0 if task == "reconstruction" else int(cfg["data"]["horizon"])
    out_dir = Path(args.out_dir)

    targets = [("shared", machines)] if args.shared else [(m, [m]) for m in machines]
    for tag, m_list in targets:
        out_pt = out_dir / f"{tag}_k{k}.pt"
        out_json = out_dir / f"{tag}_k{k}_captions.json"
        print(f"Building bank '{tag}' ({len(m_list)} machine(s), K={k}, provider={provider})...", flush=True)
        payload = build_bank(
            machines=m_list,
            smd_root=smd_root,
            out_path=out_pt,
            captions_json_out=out_json,
            win_size=int(cfg["data"]["win_size"]),
            horizon=horizon,
            train_stride=(args.train_stride if args.train_stride is not None else int(cfg["data"]["train_stride"])),
            n_clusters=k,
            pca_dim=int(cfg["kmeans"]["pca_dim"]),
            n_digest_points=int(cfg["kmeans"]["n_digest_points"]),
            provider=provider,
            gemini_model=cfg["llm"]["gemini_model"],
            openai_base_url=cfg["llm"]["openai_base_url"],
            openai_model=cfg["llm"]["openai_model"],
            clip_model=cfg["llm"]["clip_model"],
            text_dim=int(cfg["model"]["text_dim"]),
            temperature=float(cfg["llm"]["temperature"]),
            max_words=int(cfg["llm"]["max_words"]),
            seed=int(cfg["seed"]),
            captions_json_in=Path(args.captions_json) if args.captions_json else None,
            mock_clip=args.mock_clip,
        )
        print(
            f"  saved {out_pt} (e_bank={tuple(payload['e_bank'].shape)}, dist_scale={payload['dist_scale']:.4f}, mock={payload['is_mock_clip']})",
            flush=True,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Multi-dataset runner for EXP-001 on Colab GPU: PSM (raw VLM captions), MSL, SMAP.

Evaluates 3 backbones on each dataset:
  1. STREAM-VAE (2026_Ozer_STREAMVAE, es_mode='val_nll', including --sfa-gate-moe)
  2. ConvTSAE (reconstruction AND forecasting H=16 + DLinear)
  3. MSCAD (2026_Guo_MSCAD, exact d_model=256, patch_sizes=(4,16,64))
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data"
REPO_ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run import (
    _eval_pca_error,
    _train_and_eval_crossad,
    _train_and_eval_model,
    _train_and_eval_streamvae,
    get_device_and_amp,
    set_seed,
)
from src.backbones.mscad_sfa import train_and_eval_mscad
from src.sfa.clip_text_encoder import CLIPTextEncoder, create_text_encoder
from src.sfa.text_guidance import SemanticBankGuidance
from src.utils.data_smd import WindowFeatureExtractor
from src.utils.metrics import resolve_score_mode


def _resolve_data_root(dataset_name: str | None = None) -> Path:
    local_data = HERE / "data"
    if dataset_name is not None:
        if (local_data / dataset_name).is_dir():
            return local_data
        if (REPO_ROOT / "data" / dataset_name).is_dir():
            return REPO_ROOT / "data"
    if local_data.is_dir():
        return local_data
    return REPO_ROOT / "data"


def _resolve_psm_captions_dir() -> Path:
    for candidate in (
        HERE / "captions" / "PSM",
        DATA_ROOT / "PSM_captions",
        REPO_ROOT / "data" / "PSM_captions",
    ):
        if candidate.is_dir():
            return candidate
    return HERE / "captions" / "PSM"

DATASET_ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1YU_d9kIaP2EubyUhGWOwSKAhJxNntB8W&export=download&confirm=t"
)
META_URL = (
    "https://raw.githubusercontent.com/decisionintelligence/CrossAD/"
    "dev_tsb-ad/dataset/DETECT_META.csv"
)


class _HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        _, cr = self._fetch(0, 0)
        self.size = int(cr.rsplit("/", 1)[-1])

    def _fetch(self, first: int, last: int, retries: int = 4):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    cr = resp.headers.get("Content-Range")
                    if resp.status != 206 or not cr:
                        raise RuntimeError("Drive did not return 206 byte range.")
                    return resp.read(), cr
            except OSError:
                if attempt == retries:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        last = min(self.pos + len(buffer), self.size) - 1
        data, _ = self._fetch(self.pos, last)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _zscore_train_only(train_raw: np.ndarray, test_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train_raw.mean(axis=0, keepdims=True, dtype=np.float64)
    sd = train_raw.std(axis=0, keepdims=True, dtype=np.float64)
    sd = np.where(sd == 0.0, 1e-8, sd)
    return ((train_raw - mu) / sd).astype(np.float32), ((test_raw - mu) / sd).astype(np.float32)


def load_psm(data_dir: Path, log_fn: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fetch PSM.csv from CrossAD official Drive zip (cached), return z-scored (train, test, label, train_lens)."""
    psm_dir = data_dir / "PSM"
    cache_npz = psm_dir / "psm_raw_and_label.npz"
    if cache_npz.is_file():
        d = np.load(cache_npz)
        tr_raw, te_raw, lb = d["train"], d["test"], d["label"]
        tr, te = _zscore_train_only(tr_raw, te_raw)
        log_fn(f"Loaded cached PSM: train={tr.shape}, test={te.shape}, pos_rate={lb.mean():.4f}")
        return tr, te, lb.astype(np.int64), int(len(tr_raw))

    psm_dir.mkdir(parents=True, exist_ok=True)
    meta_path = psm_dir / "DETECT_META.csv"
    if not meta_path.is_file():
        log_fn("Downloading CrossAD DETECT_META.csv...")
        with urllib.request.urlopen(META_URL, timeout=60) as resp:
            meta_path.write_bytes(resp.read())
    meta = pd.read_csv(meta_path)
    matched = meta[meta["file_name"].str.contains("PSM", na=False)]
    file_name = str(matched["file_name"].values[0])
    train_lens = int(matched["train_lens"].values[0])

    csv_path = psm_dir / file_name
    if not csv_path.is_file():
        log_fn(f"Streaming {file_name} via HTTP Range from CrossAD zip...")
        tmp = csv_path.with_name(csv_path.name + ".part")
        remote = io.BufferedReader(_HttpRangeFile(DATASET_ZIP_URL), buffer_size=8 << 20)
        with zipfile.ZipFile(remote) as zf:
            info = zf.getinfo(f"dataset/data/{file_name}")
            with zf.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 << 20)
        tmp.replace(csv_path)

    log_fn(f"Parsing {csv_path}...")
    df = pd.read_csv(csv_path, usecols=["data", "cols"], dtype={"data": np.float32, "cols": str})
    n_points = int(df["cols"].value_counts().max())
    n_cols = len(df) // n_points
    col_names = df["cols"].iloc[::n_points].tolist()
    values = df["data"].to_numpy(dtype=np.float32).reshape(n_cols, n_points)
    feat_idx = [i for i, name in enumerate(col_names) if name != "label"]
    lbl_idx = [i for i, name in enumerate(col_names) if name == "label"]
    assert len(lbl_idx) == 1, f"Expected 1 label column, got {lbl_idx}"

    x_all = values[feat_idx].T
    y_all = (values[lbl_idx[0]] > 0.5).astype(np.int64)
    tr_raw, te_raw, lb = x_all[:train_lens], x_all[train_lens:], y_all[train_lens:]
    np.savez(cache_npz, train=tr_raw, test=te_raw, label=lb)
    tr, te = _zscore_train_only(tr_raw, te_raw)
    log_fn(f"PSM ready: train={tr.shape}, test={te.shape}, pos_rate={lb.mean():.4f}")
    return tr, te, lb, int(train_lens)


def encode_psm_raw_vlm_bank(
    cap_dir: Path,
    train_lens: int,
    device: torch.device,
    seed: int = 42,
    encoder_name: str = "clip",
    log_fn: Any = None,
) -> dict[str, Any]:
    val_offset = int(train_lens * 0.8)
    tr_caps = json.loads((cap_dir / "train_captions.json").read_text(encoding="utf-8"))
    va_caps = json.loads((cap_dir / "val_captions.json").read_text(encoding="utf-8"))
    te_caps = json.loads((cap_dir / "test_captions.json").read_text(encoding="utf-8"))

    tr_all = sorted(
        [(int(c["start"]), int(c["end"]), str(c["text"])) for c in tr_caps]
        + [(val_offset + int(c["start"]), val_offset + int(c["end"]), str(c["text"])) for c in va_caps],
        key=lambda x: (x[1], x[0]),
    )
    te_all = sorted([(int(c["start"]), int(c["end"]), str(c["text"])) for c in te_caps], key=lambda x: (x[1], x[0]))

    all_texts = [x[2] for x in tr_all] + [x[2] for x in te_all]
    if log_fn:
        log_fn(f"Encoding {len(all_texts)} PSM raw VLM captions with frozen encoder={encoder_name!r} on {device}...")
    enc = create_text_encoder(encoder_name, normalize=True, mock=False).to(device).eval()
    embs = []
    with torch.inference_mode():
        for i in range(0, len(all_texts), 256):
            embs.append(enc(all_texts[i : i + 256]).detach().cpu().to(torch.float16))
    all_embs = torch.cat(embs, dim=0)
    if log_fn:
        log_fn(f"Encoded PSM bank shape={tuple(all_embs.shape)}, text_dim={enc.text_dim}")
    ntr = len(tr_all)
    return {
        "train": {
            "starts": np.asarray([x[0] for x in tr_all], dtype=np.int64),
            "ends": np.asarray([x[1] for x in tr_all], dtype=np.int64),
            "embs": all_embs[:ntr].contiguous(),
            "shuf_perm": np.random.default_rng(seed + 101).permutation(ntr).astype(np.int64),
        },
        "test": {
            "starts": np.asarray([x[0] for x in te_all], dtype=np.int64),
            "ends": np.asarray([x[1] for x in te_all], dtype=np.int64),
            "embs": all_embs[ntr:].contiguous(),
            "shuf_perm": np.random.default_rng(seed + 202).permutation(len(te_all)).astype(np.int64),
        },
        "text_dim": int(enc.text_dim),
        "encoder": encoder_name,
    }


def load_npy_dataset(data_dir: Path, name: str, log_fn: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = data_dir / name
    tr_raw = np.load(d / "train.npy").astype(np.float32)
    te_raw = np.load(d / "test.npy").astype(np.float32)
    lb = (np.load(d / "test_label.npy").reshape(-1) > 0.5).astype(np.int64)
    tr, te = _zscore_train_only(tr_raw, te_raw)
    log_fn(f"Loaded {name}: train={tr.shape}, test={te.shape}, pos_rate={lb.mean():.4f}")
    return tr, te, lb


def encode_preclip_bank(preclip_path: Path, device: torch.device, log_fn: Any) -> dict[str, Any]:
    p = torch.load(preclip_path, map_location="cpu", weights_only=False)
    enc = CLIPTextEncoder(normalize=True, mock=False).to(device).eval()
    with torch.inference_mode():
        e_bank = enc(p["captions"]).detach().cpu().float()
    p["e_bank"] = e_bank
    p["is_mock_clip"] = False
    if log_fn:
        log_fn(f"Encoded {preclip_path.name} -> e_bank={tuple(e_bank.shape)}, dist_scale={p['dist_scale']:.4f}")
    return p


def _scored_path(path: Path, cfg: dict[str, Any]) -> Path:
    """Log-scored runs get their own file, so they never overwrite results scored the old way."""
    return path.with_name(f"{path.stem}_log{path.suffix}") if cfg["training"]["score_mode"] == "log" else path


def _save_and_sync(out_path: Path, payload: dict[str, Any], drive_dir: Path | None, log_fn: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if drive_dir is not None and drive_dir.exists():
        shutil.copy2(out_path, drive_dir / out_path.name)
    log_fn(f"Saved {out_path.name}" + (f" (+ synced to Drive)" if drive_dir is not None else ""))


def _print_psm_comparison(out: dict[str, Any], sfa_mode: str, log_fn: Any) -> None:
    """Print side-by-side VUS-PR & AUPRC vs saved CLIP+FiLM PSM baselines if present."""
    if out["score_mode"] == "log":
        log_fn("Skipped the CLIP+FiLM comparison: the saved baselines use the mean score, this run uses the log score.")
        return
    base_path = HERE / "results" / "multidataset_psm_results.json"
    ca_path = HERE / "results" / "multidataset_psm_crossad_results.json"
    clip_data: dict[str, Any] = {}
    if base_path.is_file():
        clip_data.update(json.loads(base_path.read_text(encoding="utf-8")).get("results", {}))
    if ca_path.is_file():
        clip_data.update(json.loads(ca_path.read_text(encoding="utf-8")).get("results", {}))
    if not clip_data:
        return

    def _m(entry: dict[str, Any] | None, key: str) -> str:
        if not entry:
            return "-"
        v = entry.get("metrics", {}).get(key)
        return "-" if v is None else f"{float(v)*100:.2f}"

    log_fn(f"\n=== PSM Comparison: CLIP+FiLM (temporal) vs {out.get('encoder')}+{sfa_mode} (VUS-PR / AUPRC %) ===")
    log_fn(f"{'Backbone':<18} | {'A0':^13} | {'CLIP Shuf':^13} | {'CLIP VLM':^13} | {'New Shuf':^13} | {'New VLM':^13} | {'New Curr':^13}")
    log_fn("-" * 114)
    for bb, new_arms in out.get("results", {}).items():
        if bb == "PCA-Error" or not isinstance(new_arms, dict):
            continue
        old_arms = clip_data.get(bb, {})
        c_a0 = f"{_m(new_arms.get('A0'), 'VUS-PR')}/{_m(new_arms.get('A0'), 'AUPRC')}"
        c_os = f"{_m(old_arms.get('A3shuf_temporal'), 'VUS-PR')}/{_m(old_arms.get('A3shuf_temporal'), 'AUPRC')}"
        c_ov = f"{_m(old_arms.get('A3_temporal'), 'VUS-PR')}/{_m(old_arms.get('A3_temporal'), 'AUPRC')}"
        ns_k = f"A3shuf_{sfa_mode}"
        nv_k = f"A3_{sfa_mode}"
        nc_k = f"A3curr_{sfa_mode}"
        c_ns = f"{_m(new_arms.get(ns_k), 'VUS-PR')}/{_m(new_arms.get(ns_k), 'AUPRC')}"
        c_nv = f"{_m(new_arms.get(nv_k), 'VUS-PR')}/{_m(new_arms.get(nv_k), 'AUPRC')}"
        c_nc = f"{_m(new_arms.get(nc_k), 'VUS-PR')}/{_m(new_arms.get(nc_k), 'AUPRC')}"
        log_fn(f"{bb:<18} | {c_a0:^13} | {c_os:^13} | {c_ov:^13} | {c_ns:^13} | {c_nv:^13} | {c_nc:^13}")


def run_dataset_psm(
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    drive_dir: Path | None,
    log_fn: Any,
    backbones: set[str] | None = None,
    eval_stride_override: int | None = None,
    batch_size_override: int | None = None,
    encoder_name: str = "clip",
    sfa_mode: str = "temporal",
    out_tag: str = "",
    include_crossad: bool = False,
) -> dict[str, Any]:
    log_fn(
        f"\n================ DATASET: PSM (encoder={encoder_name}, sfa_mode={sfa_mode}, "
        f"out_tag={out_tag or 'default'}) ================"
    )
    tr, te, lb, train_lens = load_psm(_resolve_data_root("PSM"), log_fn)
    raw_entry = encode_psm_raw_vlm_bank(
        _resolve_psm_captions_dir(), train_lens, device, seed=int(cfg["seed"]),
        encoder_name=encoder_name, log_fn=log_fn,
    )
    seed = int(cfg["seed"])
    out: dict[str, Any] = {
        "dataset": "PSM",
        "seed": seed,
        "encoder": encoder_name,
        "sfa_mode": sfa_mode,
        "score_mode": str(cfg["training"]["score_mode"]),
        "text_dim": int(raw_entry["text_dim"]),
        "train_shape": list(tr.shape),
        "test_shape": list(te.shape),
        "pos_rate": float(lb.mean()),
        "results": {},
    }

    sfa_modes = [m.strip() for m in sfa_mode.split(",") if m.strip()]  # e.g. "temporal,post-temporal": before and after the decoder
    mode_tag = "+".join(sfa_modes)
    text_arms = [
        (f"{arm}_{mode}", arm, rmode, mode)
        for mode in sfa_modes
        for arm, rmode in (("A3", "past"), ("A3shuf", "shuf"), ("A3curr", "curr"))
    ]

    is_custom = bool(out_tag or encoder_name != "clip" or sfa_mode != "temporal")
    out_path = (
        HERE / "results" / f"multidataset_psm_{out_tag}.json"
        if out_tag
        else (
            HERE / "results" / f"multidataset_psm_{encoder_name}_{mode_tag}.json"
            if is_custom
            else (
                HERE / "results" / "multidataset_psm_crossad_results.json"
                if backbones == {"crossad"}
                else HERE / "results" / "multidataset_psm_results.json"
            )
        )
    )

    out_path = _scored_path(out_path, cfg)

    def _run_crossad() -> dict[str, Any]:
        ca_cfg = copy.deepcopy(cfg)
        ca_cfg["data"]["task"] = "reconstruction"
        ca_res = {}
        ev_stride = int(eval_stride_override) if eval_stride_override is not None else 8
        bs = int(batch_size_override) if batch_size_override is not None else 128
        for label, base_arm, rmode, smode in [
            ("A0", "A0", None, None),
            *text_arms,
        ]:
            r = _train_and_eval_crossad(
                base_arm, tr, te, lb, ca_cfg, device, use_amp, amp_dtype, seed,
                raw_caption_entry=(raw_entry if rmode else None), raw_caption_mode=rmode,
                sfa_mode=smode, train_stride_override=20, eval_stride_override=ev_stride,
                batch_size_override=bs, log_fn=log_fn,
            )
            r["arm"] = label
            r["acausal_diagnostic"] = (rmode == "curr")
            ca_res[label] = r
        return ca_res

    # CrossAD-only gap-fill mode
    if backbones == {"crossad"}:
        out["results"]["CrossAD"] = _run_crossad()
        _save_and_sync(out_path, out, drive_dir, log_fn)
        if is_custom:
            for mode in sfa_modes:
                _print_psm_comparison(out, mode, log_fn)
        return out

    out["results"]["PCA-Error"] = _eval_pca_error(tr, te, lb, int(cfg["training"]["max_buffer"]))
    log_fn(f"  [PCA-Error   ] VUS-PR={out['results']['PCA-Error']['VUS-PR']:.4f} AUPRC={out['results']['PCA-Error']['AUPRC']:.4f}")

    # 1. STREAM-VAE (use train_stride=20 so large 132k train runs briskly on GPU)
    sv_cfg = copy.deepcopy(cfg)
    sv_cfg["streamvae"]["train_stride"] = 20
    sv_cfg["streamvae"]["batch_size"] = 256
    sv_cfg["streamvae"]["epochs"] = 25
    sv_arms = (
        [
            ("A0", "A0", None, None, False),
            *((*arm, False) for arm in text_arms),
        ]
        if is_custom
        else [
            ("A0", "A0", None, None, False),
            ("A1b", "A1b", None, None, False),
            ("A3", "A3", "past", "adaptive", False),
            ("A3_temporal", "A3", "past", "temporal", False),
            ("A3shuf_temporal", "A3shuf", "shuf", "temporal", False),
            ("A3curr_temporal", "A3curr", "curr", "temporal", False),
            ("A3_temporal_moe", "A3", "past", "temporal", True),
        ]
    )
    sv_res = {}
    for label, base_arm, rmode, smode, use_moe in sv_arms:
        c_run = copy.deepcopy(sv_cfg)
        c_run["streamvae"]["sfa_gate_moe"] = use_moe
        r = _train_and_eval_streamvae(
            base_arm, tr, te, lb, c_run, device, seed,
            raw_caption_entry=(raw_entry if rmode else None), raw_caption_mode=rmode,
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        r["acausal_diagnostic"] = (rmode == "curr")
        sv_res[label] = r
    out["results"]["STREAM-VAE"] = sv_res
    if is_custom:
        _save_and_sync(out_path, out, drive_dir, log_fn)

    # 2. ConvTSAE Reconstruction
    cr_cfg = copy.deepcopy(cfg)
    cr_cfg["data"]["task"] = "reconstruction"
    cr_cfg["data"]["train_stride"] = 10
    cr_cfg["training"]["batch_size"] = 512
    cr_res = {}
    for label, base_arm, rmode, smode in [
        ("A0", "A0", None, None),
        *text_arms,
    ]:
        r = _train_and_eval_model(
            base_arm, tr, te, lb, cr_cfg, device, use_amp, amp_dtype, seed,
            raw_caption_entry=(raw_entry if rmode else None), raw_caption_mode=rmode,
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        r["acausal_diagnostic"] = (rmode == "curr")
        cr_res[label] = r
    out["results"]["ConvTSAE_recon"] = cr_res
    if is_custom:
        _save_and_sync(out_path, out, drive_dir, log_fn)

    # 3. ConvTSAE Forecasting (H=16)
    cf_cfg = copy.deepcopy(cfg)
    cf_cfg["data"]["task"] = "forecasting"
    cf_cfg["data"]["train_stride"] = 10
    cf_cfg["training"]["batch_size"] = 512
    cf_res = {}
    if not is_custom:
        cf_res["DLinear"] = _train_and_eval_model("DLinear", tr, te, lb, cf_cfg, device, use_amp, amp_dtype, seed, is_dlinear=True, log_fn=log_fn)
    for label, base_arm, rmode, smode in [
        ("A0", "A0", None, None),
        *(arm for arm in text_arms if arm[1] != "A3curr"),
    ]:
        r = _train_and_eval_model(
            base_arm, tr, te, lb, cf_cfg, device, use_amp, amp_dtype, seed,
            raw_caption_entry=(raw_entry if rmode else None), raw_caption_mode=rmode,
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        cf_res[label] = r
    out["results"]["ConvTSAE_forecast"] = cf_res
    if is_custom:
        _save_and_sync(out_path, out, drive_dir, log_fn)

    # 4. MSCAD (2026_Guo_MSCAD exact d_model=256)
    ms_res = {}
    for label, _, rmode, smode in [("A0", "A0", None, None), *text_arms]:
        ms_res[label] = train_and_eval_mscad(
            label, tr, te, lb, device, seed=seed, train_stride=32, eval_stride=2,
            epochs=20, patience=5, batch_size=512, eval_batch_size=1024,
            sfa_mode=smode or "temporal", raw_caption_entry=(raw_entry if rmode else None),
            raw_caption_mode=rmode, score_mode=str(cfg["training"]["score_mode"]), log_fn=log_fn,
        )
    out["results"]["MSCAD"] = ms_res
    if is_custom:
        _save_and_sync(out_path, out, drive_dir, log_fn)

    # 5. Optional CrossAD in same full 5-backbone pass
    if include_crossad:
        out["results"]["CrossAD"] = _run_crossad()

    _save_and_sync(out_path, out, drive_dir, log_fn)
    if is_custom:
        for mode in sfa_modes:
            _print_psm_comparison(out, mode, log_fn)
    return out


def run_dataset_bank(
    name: str,
    cfg: dict[str, Any],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    drive_dir: Path | None,
    log_fn: Any,
) -> dict[str, Any]:
    log_fn(f"\n================ DATASET: {name} (64-Centroid Gemini->CLIP Bank) ================")
    tr, te, lb = load_npy_dataset(_resolve_data_root(name), name, log_fn)
    preclip = HERE / "results" / "banks" / f"{name.lower()}_k64_preclip.pt"
    bank = encode_preclip_bank(preclip, device, log_fn)
    ext = WindowFeatureExtractor.from_state_dict(bank["extractor_state"])
    tau = float(cfg["kmeans"]["tau"])
    dscale = float(bank["dist_scale"])
    router_real = SemanticBankGuidance(bank["centroids"], bank["e_bank"], tau=tau, dist_scale=dscale)
    router_rand = SemanticBankGuidance(bank["centroids"], bank["e_bank_random_orth"], tau=tau, dist_scale=dscale)

    seed = int(cfg["seed"])
    out: dict[str, Any] = {"dataset": name, "seed": seed, "score_mode": str(cfg["training"]["score_mode"]), "train_shape": list(tr.shape), "test_shape": list(te.shape), "pos_rate": float(lb.mean()), "results": {}}

    out["results"]["PCA-Error"] = _eval_pca_error(tr, te, lb, int(cfg["training"]["max_buffer"]))
    log_fn(f"  [PCA-Error   ] VUS-PR={out['results']['PCA-Error']['VUS-PR']:.4f} AUPRC={out['results']['PCA-Error']['AUPRC']:.4f}")

    # 1. STREAM-VAE
    sv_cfg = copy.deepcopy(cfg)
    sv_cfg["streamvae"]["train_stride"] = 10 if name == "MSL" else 20
    sv_cfg["streamvae"]["batch_size"] = 256
    sv_cfg["streamvae"]["epochs"] = 25
    sv_res = {}
    for label, base_arm, rtr, smode, use_moe in [
        ("A0", "A0", None, None, False),
        ("A1b", "A1b", None, None, False),
        ("A1a_temporal", "A1a", router_rand, "temporal", False),
        ("A2", "A2", router_real, "adaptive", False),
        ("A2_temporal", "A2", router_real, "temporal", False),
        ("A2_temporal_moe", "A2", router_real, "temporal", True),
    ]:
        c_run = copy.deepcopy(sv_cfg)
        c_run["streamvae"]["sfa_gate_moe"] = use_moe
        r = _train_and_eval_streamvae(
            base_arm, tr, te, lb, c_run, device, seed,
            router=rtr, extractor=(ext if rtr is not None else None),
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        sv_res[label] = r
    out["results"]["STREAM-VAE"] = sv_res

    # 2. ConvTSAE Reconstruction
    cr_cfg = copy.deepcopy(cfg)
    cr_cfg["data"]["task"] = "reconstruction"
    cr_cfg["data"]["train_stride"] = 6 if name == "MSL" else 12
    cr_cfg["training"]["batch_size"] = 512
    cr_res = {}
    for label, base_arm, rtr, smode in [
        ("A0", "A0", None, None),
        ("A1a_temporal", "A1a", router_rand, "temporal"),
        ("A2_temporal", "A2", router_real, "temporal"),
    ]:
        r = _train_and_eval_model(
            base_arm, tr, te, lb, cr_cfg, device, use_amp, amp_dtype, seed,
            router=rtr, extractor=(ext if rtr is not None else None),
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        cr_res[label] = r
    out["results"]["ConvTSAE_recon"] = cr_res

    # 3. ConvTSAE Forecasting (H=16)
    cf_cfg = copy.deepcopy(cfg)
    cf_cfg["data"]["task"] = "forecasting"
    cf_cfg["data"]["train_stride"] = 6 if name == "MSL" else 12
    cf_cfg["training"]["batch_size"] = 512
    cf_res = {}
    cf_res["DLinear"] = _train_and_eval_model("DLinear", tr, te, lb, cf_cfg, device, use_amp, amp_dtype, seed, is_dlinear=True, log_fn=log_fn)
    for label, base_arm, rtr, smode in [
        ("A0", "A0", None, None),
        ("A1a_temporal", "A1a", router_rand, "temporal"),
        ("A2_temporal", "A2", router_real, "temporal"),
    ]:
        r = _train_and_eval_model(
            base_arm, tr, te, lb, cf_cfg, device, use_amp, amp_dtype, seed,
            router=rtr, extractor=(ext if rtr is not None else None),
            sfa_mode=smode, log_fn=log_fn,
        )
        r["arm"] = label
        cf_res[label] = r
    out["results"]["ConvTSAE_forecast"] = cf_res

    # 4. MSCAD (2026_Guo_MSCAD exact d_model=256)
    ms_stride = 16 if name == "MSL" else 32
    ms_eval_stride = 2 if name == "MSL" else 4
    ms_res = {}
    for label, rtr in [("A0", None), ("A1a_temporal", router_rand), ("A2_temporal", router_real)]:
        ms_res[label] = train_and_eval_mscad(
            label, tr, te, lb, device, seed=seed, train_stride=ms_stride, eval_stride=ms_eval_stride,
            epochs=20, patience=5, batch_size=512, eval_batch_size=1024,
            sfa_mode="temporal", router=rtr, extractor=(ext if rtr is not None else None),
            score_mode=str(cfg["training"]["score_mode"]), log_fn=log_fn,
        )
    out["results"]["MSCAD"] = ms_res

    _save_and_sync(_scored_path(HERE / "results" / f"multidataset_{name.lower()}_results.json", cfg), out, drive_dir, log_fn)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument("--datasets", default="psm,msl,smap")
    parser.add_argument("--backbones", default="all", help="all or comma-separated subset (e.g. crossad for PSM gap-fill)")
    parser.add_argument("--eval-stride", type=int, default=None, help="Optional eval_stride override (CrossAD PSM default: 8)")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch_size override (CrossAD PSM default: 128)")
    parser.add_argument("--encoder", default="clip", help="Text encoder for raw VLM captions: clip | bge | HF model id")
    parser.add_argument("--sfa-mode", default="temporal", help="Fusion mode: adaptive | channel | temporal | sum | xattn; prefix post- = text on the decoder output; comma-separated modes run together (e.g. temporal,post-temporal)")
    parser.add_argument("--out-tag", default="", help="Optional output tag saving to multidataset_psm_<out-tag>.json")
    parser.add_argument("--include-crossad", action="store_true", help="Include CrossAD in the full PSM pass")
    parser.add_argument("--score", default=None, choices=["log", "mean"], help="Primary anomaly score (default: training.score_mode in the config)")
    parser.add_argument("--drive-dir", default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.score is not None:
        cfg["training"]["score_mode"] = args.score
    resolve_score_mode(str(cfg["training"]["score_mode"]))
    set_seed(int(cfg["seed"]))
    device, use_amp, amp_dtype = get_device_and_amp(bool(cfg["training"].get("use_amp", True)))
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    backbones = None if args.backbones.strip().lower() == "all" else {b.strip().lower() for b in args.backbones.split(",") if b.strip()}

    fh = open(args.log_file, "a", encoding="utf-8", buffering=1) if args.log_file else None

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if fh is not None:
            fh.write(line + "\n")
            fh.flush()

    try:
        log(f"Multi-dataset EXP-001 start | device={device} amp={use_amp} ({amp_dtype}) datasets={args.datasets} score={cfg['training']['score_mode']}")
        for ds in [x.strip().lower() for x in args.datasets.split(",") if x.strip()]:
            t0 = time.perf_counter()
            if ds == "psm":
                run_dataset_psm(
                    cfg, device, use_amp, amp_dtype, drive_dir, log,
                    backbones=backbones, eval_stride_override=args.eval_stride,
                    batch_size_override=args.batch_size,
                    encoder_name=args.encoder, sfa_mode=args.sfa_mode,
                    out_tag=args.out_tag.strip(), include_crossad=bool(args.include_crossad),
                )
            elif ds in {"msl", "smap"}:
                run_dataset_bank(ds.upper(), cfg, device, use_amp, amp_dtype, drive_dir, log)
            else:
                raise ValueError(f"Unknown dataset: {ds}")
            log(f"Finished dataset {ds.upper()} in {(time.perf_counter() - t0)/60:.1f} min")
        if args.log_file and drive_dir is not None and drive_dir.exists():
            shutil.copy2(args.log_file, drive_dir / Path(args.log_file).name)
        log("ALL MULTI-DATASET RUNS COMPLETE!")
    finally:
        if fh is not None:
            fh.close()


if __name__ == "__main__":
    main()

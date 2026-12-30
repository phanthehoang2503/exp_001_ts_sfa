#!/usr/bin/env python3
"""Generate concise English pattern descriptions for PSM windows via Gemini API.

If `<root_path>/data/PSM.csv` is missing it is fetched from CrossAD's official
dataset.zip on Google Drive, reading only that one member (about 46 MB of 605 MB).

Matches CrossAD's preprocessing (StandardScaler fit on train) and 80/20 train/val
plus test splits from `data_provider/data_provider.py`, caches scaled arrays to
avoid re-parsing the long-format CSV on resume, renders clean 2-panel plots with PIL,
and writes resumable JSONL + sorted JSON caption files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# CrossAD's official sources (see "Data preparation" in its README).
DATASET_ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1YU_d9kIaP2EubyUhGWOwSKAhJxNntB8W&export=download&confirm=t"
)
META_URL = (
    "https://raw.githubusercontent.com/decisionintelligence/CrossAD/"
    "dev_tsb-ad/dataset/DETECT_META.csv"
)

# Only datasets for which CrossAD keeps every channel. MSL, SMAP and SWAT drop
# discrete channels in data_provider.py, which this script does not replicate.
SUPPORTED_DATASETS = ("PSM", "SMD")

PROMPT = (
    "In one English sentence of at most 40 words, describe the visible "
    "temporal patterns in this time series plot by trend, periodicity, "
    "level, variability and any abrupt changes with their relative position, "
    "duration, direction and shape when clear, stating if no abrupt changes "
    "are clearly visible and avoiding anomaly judgments."
)

# Distinct readable colors for the top-8 highest-variance channels.
TOP_CHANNEL_COLORS: List[Tuple[int, int, int]] = [
    (31, 119, 180),   # blue
    (255, 127, 14),   # orange
    (44, 160, 44),    # green
    (214, 39, 40),    # red
    (148, 103, 189),  # purple
    (140, 86, 75),    # brown
    (23, 190, 207),   # teal
    (227, 119, 194),  # magenta
]

BATCH_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "idx": {"type": "integer"},
            "text": {"type": "string"},
        },
        "required": ["idx", "text"],
    },
}

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
    },
    "required": ["text"],
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_root = script_dir.parent / "dataset"

    parser = argparse.ArgumentParser(
        description="Generate PSM window captions via Gemini API."
    )
    parser.add_argument("--root_path", type=str, default=str(default_root))
    parser.add_argument("--dataset", type=str, default="PSM", choices=SUPPORTED_DATASETS)
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--step", type=int, default=192)
    parser.add_argument(
        "--out_dir", type=str, default=None,
        help="Default: <root_path>/text_captions/<dataset>",
    )
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--max_chunks", type=int, default=None)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--rpm_delay", type=float, default=0.5)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument(
        "--thinking_level",
        type=str,
        default="minimal",
        choices=["minimal", "low", "medium", "high", "none"],
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--vertexai",
        action="store_true",
        help="Use Vertex AI Express Mode instead of AI Studio endpoint.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent API worker threads.",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--save_sample_plots", type=int, default=0)
    parser.add_argument(
        "--rebuild_cache", action="store_true",
        help="Ignore existing scaled .npz cache and re-parse the CSV.",
    )
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = str(Path(args.root_path) / "text_captions" / args.dataset)
    return args


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, so zipfile can read one member."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        _, content_range = self._fetch(0, 0)
        self.size = int(content_range.rsplit("/", 1)[-1])

    def _fetch(self, first: int, last: int, retries: int = 4) -> Tuple[bytes, str]:
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={first}-{last}"}
        )
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=60) as resp:
                    content_range = resp.headers.get("Content-Range")
                    if resp.status != 206 or not content_range:
                        raise RuntimeError(
                            "Google Drive did not return file data (quota or access page)."
                        )
                    return resp.read(), content_range
            except OSError:
                if attempt == retries:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("Unreachable retry state")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        last = min(self.pos + len(buffer), self.size) - 1
        data, _ = self._fetch(self.pos, last)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def ensure_dataset(root_path: Path, dataset: str) -> None:
    """Download DETECT_META.csv and <dataset>.csv into root_path when missing."""
    meta_path = root_path / "DETECT_META.csv"
    if not meta_path.exists():
        root_path.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {meta_path.name} ...")
        with urllib.request.urlopen(META_URL, timeout=60) as resp:
            meta_path.write_bytes(resp.read())

    csv_path = root_path / "data" / f"{dataset}.csv"
    if csv_path.exists():
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_name(csv_path.name + ".part")
    print(f"Downloading {csv_path.name} from CrossAD's dataset.zip ...")
    try:
        remote = io.BufferedReader(HttpRangeFile(DATASET_ZIP_URL), buffer_size=8 << 20)
        with zipfile.ZipFile(remote) as archive:
            info = archive.getinfo(f"dataset/data/{dataset}.csv")
            # zipfile verifies the member's CRC once it has been read to the end.
            with archive.open(info) as src, tmp_path.open("wb") as dst, tqdm(
                total=info.file_size, unit="B", unit_scale=True, desc=csv_path.name
            ) as pbar:
                while chunk := src.read(4 << 20):
                    dst.write(chunk)
                    pbar.update(len(chunk))
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Automatic download failed: {exc}\nDownload dataset.zip from the link in "
            f"CrossAD's README and place {dataset}.csv at {csv_path}"
        ) from exc
    tmp_path.replace(csv_path)


def load_or_build_splits(
    root_path: Path, dataset: str, out_dir: Path, rebuild_cache: bool = False
) -> Dict[str, np.ndarray]:
    """Load scaled train/val/test arrays matching CrossAD's TrainSegLoader."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{dataset.lower()}_scaled_cache.npz"

    if cache_path.exists() and not rebuild_cache:
        print(f"Loading cached scaled splits from {cache_path} ...")
        data = np.load(cache_path)
        return {k: data[k] for k in ("train", "val", "test")}

    ensure_dataset(root_path, dataset)
    meta_path = root_path / "DETECT_META.csv"
    meta = pd.read_csv(meta_path)
    matched = meta[meta["file_name"].str.contains(dataset, na=False)]
    if matched.empty:
        raise ValueError(f"Dataset '{dataset}' not found in {meta_path}")

    file_name = str(matched["file_name"].values[0])
    train_lens = int(matched["train_lens"].values[0])
    csv_path = root_path / "data" / file_name

    print(f"Reading {csv_path} (this runs once and will be cached) ...")
    df = pd.read_csv(
        csv_path,
        usecols=["data", "cols"],
        dtype={"data": np.float32, "cols": str},
    )

    n_rows = len(df)
    n_points = int(df["cols"].value_counts().max())
    if n_rows % n_points != 0:
        raise ValueError(
            f"Unexpected CSV layout: {n_rows} rows is not divisible by n_points={n_points}"
        )
    n_cols = n_rows // n_points

    col_names = df["cols"].iloc[::n_points].tolist()
    if len(set(col_names)) != n_cols:
        col_names = df["cols"].unique().tolist()
    if len(col_names) != n_cols:
        raise ValueError(
            f"Column count mismatch: expected {n_cols}, got {len(col_names)}"
        )

    # Reshape contiguous column blocks (n_cols, n_points) -> drop label -> (n_points, C).
    values = df["data"].to_numpy(dtype=np.float32).reshape(n_cols, n_points)
    feature_indices = [i for i, name in enumerate(col_names) if name != "label"]
    if len(feature_indices) == n_cols:
        raise ValueError(f"Expected a 'label' column in {col_names[-3:]}")
    x_all = values[feature_indices].T  # (n_points, C)

    train_raw = x_all[:train_lens]
    test_raw = x_all[train_lens:]

    # Exact StandardScaler semantics (population std, ddof=0) without sklearn dependency.
    mean = train_raw.mean(axis=0, dtype=np.float64)
    std = train_raw.std(axis=0, dtype=np.float64)
    std[std == 0.0] = 1.0

    train_scaled = ((train_raw - mean) / std).astype(np.float32)
    test_scaled = ((test_raw - mean) / std).astype(np.float32)

    train_end = int(len(train_scaled) * 0.8)
    splits = {
        "train": train_scaled[:train_end],
        "val": train_scaled[train_end:],
        "test": test_scaled,
    }

    print(f"Saving scaled cache to {cache_path} ...")
    np.savez(cache_path, **splits)
    return splits


def count_chunks(split_len: int, seq_len: int, step: int) -> int:
    if split_len < seq_len:
        return 0
    return (split_len - seq_len) // step + 1


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Tuple[int, int, int],
    dash: int = 6,
    gap: int = 4,
    width: int = 1,
) -> None:
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length <= 0:
        return
    dx = (x1 - x0) / length
    dy = (y1 - y0) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        draw.line(
            (x0 + dx * pos, y0 + dy * pos, x0 + dx * end, y0 + dy * end),
            fill=color,
            width=width,
        )
        pos += dash + gap


def _format_tick(val: float) -> str:
    if abs(val) >= 100:
        return f"{val:.0f}"
    if abs(val) >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def render_window_plot(
    window: np.ndarray,
    width: int = 640,
    height: int = 400,
    jpeg_quality: int = 85,
) -> bytes:
    """Render a multivariate window (L, C) into a crisp 2-panel JPEG via PIL."""
    seq_len, n_ch = window.shape
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    margin_left = 54
    margin_right = 16
    header_h = 24
    footer_h = 24
    gap_h = 18

    plot_w = width - margin_left - margin_right
    usable_h = height - header_h - footer_h - gap_h
    top_h = int(usable_h * 0.62)
    bot_h = usable_h - top_h

    top_y0 = header_h
    top_y1 = top_y0 + top_h
    bot_y0 = top_y1 + gap_h
    bot_y1 = bot_y0 + bot_h
    x0 = margin_left
    x1 = margin_left + plot_w

    # Robust y-limits shared across both panels so amplitudes stay comparable.
    w_min = float(np.nanmin(window))
    w_max = float(np.nanmax(window))
    if not np.isfinite(w_min) or not np.isfinite(w_max):
        w_min, w_max = -1.0, 1.0
    span = w_max - w_min
    if span < 1e-4:
        pad = 1.0
        y_min, y_max = w_min - pad, w_max + pad
    else:
        pad = 0.06 * span
        y_min, y_max = w_min - pad, w_max + pad

    xs = np.linspace(x0, x1, seq_len)

    def to_y(vals: np.ndarray, py0: int, py1: int) -> np.ndarray:
        frac = (vals - y_min) / (y_max - y_min)
        return py1 - frac * (py1 - py0)

    # Header & subtle vertical gridlines at 0%, 25%, 50%, 75%, 100%.
    draw.text(
        (x0, 6),
        f"Window L={seq_len}, C={n_ch} (z-score) | Top: all ch (gray) + top-8 var ch",
        fill=(30, 30, 30),
        font=font,
    )
    for pct in (0, 25, 50, 75, 100):
        gx = x0 + (pct / 100.0) * plot_w
        if 0 < pct < 100:
            draw.line((gx, top_y0, gx, top_y1), fill=(235, 235, 235), width=1)
            draw.line((gx, bot_y0, gx, bot_y1), fill=(235, 235, 235), width=1)
        label = f"{pct}%"
        lx = gx - 10 if pct < 100 else gx - 24
        if pct == 0:
            lx = gx - 2
        draw.text((lx, bot_y1 + 6), label, fill=(70, 70, 70), font=font)

    # Panel borders and y-axis labels (min, 0 if inside range, max).
    for py0, py1 in ((top_y0, top_y1), (bot_y0, bot_y1)):
        draw.rectangle((x0, py0, x1, py1), outline=(140, 140, 140), width=1)
        if y_min < 0.0 < y_max:
            y_zero = float(to_y(np.array([0.0]), py0, py1)[0])
            _draw_dashed_line(draw, x0, y_zero, x1, y_zero, (190, 190, 190), dash=4, gap=4)
            draw.text((6, y_zero - 5), "0", fill=(100, 100, 100), font=font)
        draw.text((6, py0 - 2), _format_tick(y_max), fill=(70, 70, 70), font=font)
        draw.text((6, py1 - 10), _format_tick(y_min), fill=(70, 70, 70), font=font)

    # Top panel: background channels in faint gray, top-8 variance channels on top.
    ch_var = np.nanvar(window, axis=0)
    top_k = min(8, n_ch)
    top_indices = np.argsort(ch_var)[::-1][:top_k]
    top_set = set(top_indices.tolist())

    for c in range(n_ch):
        if c in top_set:
            continue
        ys = to_y(window[:, c], top_y0, top_y1)
        pts = [(float(xs[t]), float(ys[t])) for t in range(seq_len)]
        draw.line(pts, fill=(210, 210, 215), width=1)

    for rank, c in enumerate(top_indices):
        ys = to_y(window[:, c], top_y0, top_y1)
        pts = [(float(xs[t]), float(ys[t])) for t in range(seq_len)]
        draw.line(pts, fill=TOP_CHANNEL_COLORS[rank % len(TOP_CHANNEL_COLORS)], width=2)

    # Bottom panel: cross-channel min-max envelope, mean curve, and extreme deviation.
    draw.text(
        (x0, top_y1 + 4),
        "Bottom: min-max envelope (light blue) | mean (navy) | signed max|x| (red)",
        fill=(40, 40, 40),
        font=font,
    )
    ch_min = np.nanmin(window, axis=1)
    ch_max = np.nanmax(window, axis=1)
    ch_mean = np.nanmean(window, axis=1)
    ext_idx = np.argmax(np.abs(window), axis=1)
    ch_ext = window[np.arange(seq_len), ext_idx]

    y_env_min = to_y(ch_min, bot_y0, bot_y1)
    y_env_max = to_y(ch_max, bot_y0, bot_y1)
    poly = [(float(xs[t]), float(y_env_max[t])) for t in range(seq_len)]
    poly += [(float(xs[t]), float(y_env_min[t])) for t in range(seq_len - 1, -1, -1)]
    draw.polygon(poly, fill=(208, 228, 247))

    # Re-draw panel border cleanly over polygon edge.
    draw.rectangle((x0, bot_y0, x1, bot_y1), outline=(140, 140, 140), width=1)

    y_mean = to_y(ch_mean, bot_y0, bot_y1)
    mean_pts = [(float(xs[t]), float(y_mean[t])) for t in range(seq_len)]
    draw.line(mean_pts, fill=(16, 42, 92), width=2)

    y_ext = to_y(ch_ext, bot_y0, bot_y1)
    ext_pts = [(float(xs[t]), float(y_ext[t])) for t in range(seq_len)]
    draw.line(ext_pts, fill=(200, 30, 45), width=2)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    return buf.getvalue()


def load_existing_records(jsonl_path: Path) -> Dict[int, dict]:
    records: Dict[int, dict] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "idx" in obj and isinstance(obj.get("text"), str) and obj["text"].strip():
                    records[int(obj["idx"])] = obj
            except json.JSONDecodeError:
                continue
    return records


def export_sorted_json(jsonl_path: Path, json_path: Path) -> List[dict]:
    records = load_existing_records(jsonl_path)
    ordered = [records[k] for k in sorted(records.keys())]
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)
    return ordered


def normalize_caption(text: str) -> str:
    return " ".join(text.strip().split())


def make_generate_config(
    types_mod,
    schema: dict,
    temperature: float,
    thinking_level: str,
    use_thinking: bool,
):
    kwargs = {
        "response_mime_type": "application/json",
        "response_schema": schema,
        "temperature": temperature,
    }
    if use_thinking and thinking_level != "none":
        kwargs["thinking_config"] = types_mod.ThinkingConfig(
            thinking_level=thinking_level
        )
    return types_mod.GenerateContentConfig(**kwargs)


def extract_usage(response) -> Tuple[int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    prompt_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    cand_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    thought_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return prompt_tok, cand_tok, thought_tok


def call_gemini_with_retry(
    client,
    types_mod,
    model: str,
    contents: list,
    schema: dict,
    temperature: float,
    thinking_level: str,
    thinking_state: Dict[str, bool],
    max_retries: int,
):
    """Call Gemini with exponential backoff and graceful ThinkingConfig fallback."""
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            config = make_generate_config(
                types_mod=types_mod,
                schema=schema,
                temperature=temperature,
                thinking_level=thinking_level,
                use_thinking=thinking_state["enabled"],
            )
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            msg = str(exc)
            # Fall back once if the SDK or model rejects thinking_level.
            if (
                thinking_state["enabled"]
                and ("thinking" in msg.lower())
                and any(tok in msg.lower() for tok in ("unknown", "invalid", "unsupported", "not support", "extra_forbidden"))
            ):
                print(
                    f"\n[WARN] Model/SDK rejected thinking_level='{thinking_level}'. "
                    f"Retrying without thinking_config. ({msg[:180]})"
                )
                thinking_state["enabled"] = False
                continue

            if attempt == max_retries:
                raise
            wait_s = min(delay * (2 ** (attempt - 1)), 60.0)
            print(
                f"\n[WARN] API call failed (attempt {attempt}/{max_retries}): {msg[:180]} "
                f"-> retrying in {wait_s:.1f}s"
            )
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry state")


def request_single(
    client,
    types_mod,
    model: str,
    img_bytes: bytes,
    temperature: float,
    thinking_level: str,
    thinking_state: Dict[str, bool],
    max_retries: int,
) -> Tuple[str, Tuple[int, int, int]]:
    contents = [
        types_mod.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        PROMPT,
    ]
    resp = call_gemini_with_retry(
        client, types_mod, model, contents, SINGLE_SCHEMA,
        temperature, thinking_level, thinking_state, max_retries,
    )
    usage = extract_usage(resp)
    raw = (resp.text or "").strip()
    try:
        parsed = json.loads(raw)
        text = normalize_caption(str(parsed.get("text", "")))
    except json.JSONDecodeError:
        text = normalize_caption(raw)
    if not text:
        raise ValueError(f"Empty caption returned from single request: {raw!r}")
    return text, usage


def request_batch(
    client,
    types_mod,
    model: str,
    items: List[Tuple[int, bytes]],
    temperature: float,
    thinking_level: str,
    thinking_state: Dict[str, bool],
    max_retries: int,
    rpm_delay: float,
) -> Tuple[Dict[int, str], Tuple[int, int, int]]:
    if len(items) == 1:
        idx, img_bytes = items[0]
        text, usage = request_single(
            client, types_mod, model, img_bytes,
            temperature, thinking_level, thinking_state, max_retries,
        )
        return {idx: text}, usage

    contents: list = []
    for idx, img_bytes in items:
        contents.append(f"Plot idx={idx}:")
        contents.append(types_mod.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    contents.append(
        f"For each plot above, follow this exact instruction:\n{PROMPT}\n"
        'Return a JSON array with one object per plot: '
        '{"idx": <int>, "text": "<one sentence <= 40 words>"}.'
    )

    resp = call_gemini_with_retry(
        client, types_mod, model, contents, BATCH_SCHEMA,
        temperature, thinking_level, thinking_state, max_retries,
    )
    total_in, total_out, total_think = extract_usage(resp)
    expected_ids = {idx for idx, _ in items}
    results: Dict[int, str] = {}

    raw = (resp.text or "").strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            for entry in parsed:
                if not isinstance(entry, dict) or "idx" not in entry or "text" not in entry:
                    continue
                e_idx = int(entry["idx"])
                e_text = normalize_caption(str(entry["text"]))
                if e_idx in expected_ids and e_text:
                    results[e_idx] = e_text
    except json.JSONDecodeError:
        print(f"\n[WARN] Could not parse batch JSON; falling back to single requests.")

    # Retry any missing or empty entries one-by-one so alignment stays exact.
    missing = [(idx, img_bytes) for idx, img_bytes in items if idx not in results]
    for idx, img_bytes in missing:
        if rpm_delay > 0:
            time.sleep(rpm_delay)
        print(f"\n[WARN] Retrying missing idx={idx} individually ...")
        text, (u_in, u_out, u_think) = request_single(
            client, types_mod, model, img_bytes,
            temperature, thinking_level, thinking_state, max_retries,
        )
        results[idx] = text
        total_in += u_in
        total_out += u_out
        total_think += u_think

    return results, (total_in, total_out, total_think)


def main() -> None:
    args = parse_args()
    root_path = Path(args.root_path).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_or_build_splits(
        root_path=root_path,
        dataset=args.dataset,
        out_dir=out_dir,
        rebuild_cache=args.rebuild_cache,
    )

    sample_dir = out_dir / "sample_plots"
    if args.save_sample_plots > 0:
        sample_dir.mkdir(parents=True, exist_ok=True)

    total_chunks_all = 0
    for name in ("train", "val", "test"):
        arr = splits[name]
        n = count_chunks(len(arr), args.seq_len, args.step)
        total_chunks_all += n
        print(
            f"Split {name:5s}: points={len(arr):7d}, channels={arr.shape[1]}, "
            f"seq_len={args.seq_len}, step={args.step}, chunks={n}"
        )
    print(f"Total chunks across train/val/test: {total_chunks_all}")

    # Save sample plots before API calls if requested (works in both dry-run and normal mode).
    saved_samples = 0
    if args.save_sample_plots > 0:
        first_split = args.splits[0]
        arr = splits[first_split]
        n_total = count_chunks(len(arr), args.seq_len, args.step)
        for idx in range(args.start_idx, min(n_total, args.start_idx + args.save_sample_plots)):
            start = idx * args.step
            end = start + args.seq_len
            img_bytes = render_window_plot(arr[start:end])
            plot_path = sample_dir / f"{args.dataset}_{first_split}_idx{idx:05d}.jpg"
            plot_path.write_bytes(img_bytes)
            saved_samples += 1
        print(f"Saved {saved_samples} sample plot(s) to {sample_dir}")

    if args.dry_run:
        print("Dry-run complete (skipped Gemini API calls).")
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "[ERROR] Missing GEMINI_API_KEY environment variable.\n"
            'Set it in PowerShell first:  $env:GEMINI_API_KEY = "YOUR_API_KEY_HERE"',
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from google import genai
        from google.genai import types as types_mod
    except ImportError:
        print(
            "[ERROR] Missing 'google-genai' package.\n"
            "Install it with:  pip install -U google-genai",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    if args.vertexai:
        print("Using Vertex AI Express Mode (vertexai=True).")
        client = genai.Client(vertexai=True, api_key=api_key)
    else:
        client = genai.Client(api_key=api_key)
    thinking_state = {"enabled": args.thinking_level != "none"}
    write_lock = threading.Lock()

    grand_in = 0
    grand_out = 0
    grand_think = 0
    grand_written = 0
    grand_words = 0

    for split_name in args.splits:
        arr = splits[split_name]
        n_total = count_chunks(len(arr), args.seq_len, args.step)
        end_idx = n_total
        if args.max_chunks is not None:
            end_idx = min(n_total, args.start_idx + args.max_chunks)
        target_indices = list(range(args.start_idx, end_idx))

        jsonl_path = out_dir / f"{split_name}_captions.jsonl"
        json_path = out_dir / f"{split_name}_captions.json"
        existing = load_existing_records(jsonl_path)
        pending = [idx for idx in target_indices if idx not in existing]

        print(
            f"\n[{split_name}] target={len(target_indices)}, "
            f"already_done={len(target_indices) - len(pending)}, pending={len(pending)}"
        )

        if pending:
            batches = [
                pending[i : i + args.batch_size]
                for i in range(0, len(pending), args.batch_size)
            ]

            def process_batch(batch_indices: List[int]) -> Tuple[List[dict], Tuple[int, int, int]]:
                items: List[Tuple[int, bytes]] = []
                spans: Dict[int, Tuple[int, int]] = {}
                for idx in batch_indices:
                    start = idx * args.step
                    end = start + args.seq_len
                    spans[idx] = (start, end)
                    items.append((idx, render_window_plot(arr[start:end])))

                captions, usage = request_batch(
                    client=client,
                    types_mod=types_mod,
                    model=args.model,
                    items=items,
                    temperature=args.temperature,
                    thinking_level=args.thinking_level,
                    thinking_state=thinking_state,
                    max_retries=args.max_retries,
                    rpm_delay=args.rpm_delay,
                )
                recs = []
                for idx in batch_indices:
                    start, end = spans[idx]
                    recs.append({
                        "idx": idx,
                        "split": split_name,
                        "start": start,
                        "end": end,
                        "text": captions[idx],
                    })
                if args.rpm_delay > 0:
                    time.sleep(args.rpm_delay)
                return recs, usage

            with jsonl_path.open("a", encoding="utf-8") as fout:
                pbar = tqdm(total=len(batches), desc=f"{args.dataset}:{split_name}", unit="batch")
                if args.workers == 1:
                    for batch_indices in batches:
                        recs, (u_in, u_out, u_think) = process_batch(batch_indices)
                        grand_in += u_in
                        grand_out += u_out
                        grand_think += u_think
                        for rec in recs:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            grand_written += 1
                            grand_words += len(rec["text"].split())
                        fout.flush()
                        pbar.update(1)
                        pbar.set_postfix(
                            in_tok=grand_in, out_tok=grand_out, think_tok=grand_think
                        )
                else:
                    with ThreadPoolExecutor(max_workers=args.workers) as executor:
                        futures = [executor.submit(process_batch, b) for b in batches]
                        for fut in as_completed(futures):
                            recs, (u_in, u_out, u_think) = fut.result()
                            with write_lock:
                                grand_in += u_in
                                grand_out += u_out
                                grand_think += u_think
                                for rec in recs:
                                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    grand_written += 1
                                    grand_words += len(rec["text"].split())
                                fout.flush()
                                pbar.update(1)
                                pbar.set_postfix(
                                    in_tok=grand_in, out_tok=grand_out, think_tok=grand_think
                                )
                pbar.close()

        ordered = export_sorted_json(jsonl_path, json_path)
        print(f"[{split_name}] Exported {len(ordered)} sorted captions -> {json_path}")

    avg_words = (grand_words / grand_written) if grand_written else 0.0
    print("\n=== SUMMARY ===")
    print(f"New captions written : {grand_written}")
    print(f"Avg words / caption  : {avg_words:.1f}")
    print(f"Prompt tokens        : {grand_in:,}")
    print(f"Candidate tokens     : {grand_out:,}")
    print(f"Thinking tokens      : {grand_think:,}")


if __name__ == "__main__":
    main()

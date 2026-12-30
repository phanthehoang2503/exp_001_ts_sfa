#!/usr/bin/env python3
"""Stage 0 Zero-Train Encoder Bake-Off for EXP-001 (SMD 28/28 raw VLM captions).

Evaluates whether replacing frozen CLIP with stronger WordPiece/BPE text encoders
(+ strictly train-only mean centering) meaningfully rescues anomaly signal on
captions/SMD/*.jsonl before spending GPU/Colab compute retraining backbones.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from raw_caption_bank import CROSSAD_SMD_ORDER, _count_lines, _load_jsonl

SEED = 42
SUBSET_6 = [
    "machine-1-1",
    "machine-1-2",
    "machine-2-1",
    "machine-1-6",
    "machine-2-8",
    "machine-3-6",
]

CANONICAL_PHRASES = {
    "A": (
        "This time series plot displays a stable trend, strong periodicity, "
        "a constant level, low variability, and no abrupt changes are clearly visible."
    ),
    "A_paraphrase": (
        "This time series plot shows regular periodic patterns, a constant level, "
        "consistent variability, and no distinct abrupt changes are visible."
    ),
    "B_up": (
        "This time series plot displays a stable trend, strong periodicity, "
        "a constant level, low variability, and an abrupt upward shift in baseline "
        "level near the 35% position."
    ),
    "B_down": (
        "This time series plot displays a stable trend, strong periodicity, "
        "a constant level, low variability, and an abrupt downward shift in baseline "
        "level near the 35% position."
    ),
}

QWEN_INSTRUCTION = (
    "Instruct: Represent the time-series dynamics, trend, periodicity, "
    "and any abrupt change or anomaly.\nQuery: "
)

NLI_HYPOTHESES = [
    "There is an abrupt change, spike, drop, or sudden shift.",
    "There are no abrupt changes or anomalies.",
    "The level or baseline shifts upward.",
    "The level or baseline shifts downward.",
    "There is a sharp transient spike or peak.",
    "The variability or volatility is high or unstable.",
    "The time series is stable with constant level and low variability.",
    "The time series shows strong regular periodicity.",
]


def resolve_smd_entities_dir() -> Path:
    candidates = [HERE / "data" / "SMD_entities"]
    if len(HERE.parents) >= 2:
        candidates.append(HERE.parents[1] / "data" / "SMD_entities")
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Could not locate SMD_entities in: {candidates}")


def load_smd_captions_and_labels(
    smd_caption_dir: Path, smd_entities_dir: Path, seed: int = SEED
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str], dict[str, dict[str, slice]]]:
    """Load strict-in captions per machine matching raw_caption_bank.py alignment exactly."""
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

    meta: dict[str, dict[str, dict[str, Any]]] = {}
    all_texts: list[str] = []
    slices: dict[str, dict[str, slice]] = {}
    pos_tr = pos_te = 0

    for m_idx, m in enumerate(CROSSAD_SMD_ORDER):
        ltr, lte = tr_lens[m], te_lens[m]
        lbl = np.loadtxt(smd_entities_dir / "test_label" / f"{m}.txt", dtype=np.int64)
        assert len(lbl) == lte, f"Label length mismatch for {m}: {len(lbl)} != {lte}"

        meta[m] = {}
        slices[m] = {}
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
            slices[m][split] = slice(off, off + len(texts))

            shuf_perm = (
                np.random.default_rng(seed + 7919 * (m_idx + 1) + split_off)
                .permutation(len(texts))
                .astype(np.int64)
            )
            entry: dict[str, Any] = {
                "starts": starts,
                "ends": ends,
                "texts": texts,
                "shuf_perm": shuf_perm,
            }
            if split == "test":
                entry["y_blk"] = np.asarray(
                    [1 if lbl[s:e].max() > 0 else 0 for s, e in zip(starts, ends)], dtype=np.int64
                )
            meta[m][split] = entry

        pos_tr += ltr
        pos_te += lte

    return meta, all_texts, slices


def l2_norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def dedup_and_sort(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Deduplicate texts and sort unique strings by length for minimal CPU padding."""
    uniq_map: dict[str, int] = {}
    raw_inv = np.empty(len(texts), dtype=np.int64)
    uniq_list: list[str] = []
    for i, t in enumerate(texts):
        idx = uniq_map.get(t)
        if idx is None:
            idx = len(uniq_list)
            uniq_map[t] = idx
            uniq_list.append(t)
        raw_inv[i] = idx

    order = np.argsort([len(t) for t in uniq_list], kind="stable")
    sorted_uniq = [uniq_list[i] for i in order]
    rank = np.empty(len(uniq_list), dtype=np.int64)
    rank[order] = np.arange(len(uniq_list), dtype=np.int64)
    inv = rank[raw_inv]
    return sorted_uniq, inv


def encode_dense_model(
    model_name: str,
    texts: list[str],
    pooling: str,
    batch_size: int,
    max_length: int,
    prefix: str = "",
    eta_abort_sec: float | None = None,
    label: str = "",
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Encode strings with deduplication + length-sorted batching on CPU float32."""
    from transformers import AutoModel, AutoTokenizer

    tag = label or model_name
    uniq_texts, inv = dedup_and_sort(texts)
    uniq_inputs = [prefix + t for t in uniq_texts] if prefix else uniq_texts
    n_uniq = len(uniq_inputs)
    print(f"\n[{tag}] Loading {model_name} (unique={n_uniq}/{len(texts)}, bs={batch_size}, max_len={max_length})...", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    load_sec = time.perf_counter() - t_load0
    print(f"[{tag}] Loaded in {load_sec:.1f}s (padding_side={tokenizer.padding_side}).", flush=True)

    out_chunks: list[np.ndarray] = []
    t_enc0 = time.perf_counter()
    last_log = 0
    try:
        with torch.inference_mode():
            # If checking ETA abort, benchmark a small representative slice first
            pos = 0
            if eta_abort_sec is not None and n_uniq > 2 * batch_size:
                # Sample median-length batch for honest ETA
                mid = n_uniq // 2
                sample_batch = uniq_inputs[mid : mid + batch_size]
                tok = tokenizer(
                    sample_batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
                )
                tb0 = time.perf_counter()
                out = model(**tok)
                _ = out.last_hidden_state
                dt_mid = time.perf_counter() - tb0
                est_total = dt_mid * (n_uniq / max(len(sample_batch), 1))
                print(
                    f"[{tag}] Benchmark median-length batch ({len(sample_batch)} seqs, len={tok['input_ids'].shape[1]}): "
                    f"{dt_mid:.2f}s -> projected total ~{est_total:.1f}s",
                    flush=True,
                )
                if est_total > eta_abort_sec:
                    print(f"[{tag}] ABORTING: projected {est_total:.1f}s > limit {eta_abort_sec:.0f}s", flush=True)
                    return None, {"aborted": True, "projected_sec": round(est_total, 1), "load_sec": round(load_sec, 1)}

            while pos < n_uniq:
                batch = uniq_inputs[pos : pos + batch_size]
                tok = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                last_h = model(**tok).last_hidden_state
                mask = tok["attention_mask"]
                if pooling == "cls":
                    emb = last_h[:, 0]
                elif pooling == "last":
                    idx = mask.sum(dim=1) - 1
                    emb = last_h[torch.arange(len(idx), device=last_h.device), idx]
                elif pooling == "mean":
                    m = mask.unsqueeze(-1).to(last_h.dtype)
                    emb = (last_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-8)
                else:
                    raise ValueError(f"Unknown pooling: {pooling}")

                emb = F.normalize(emb.float(), dim=-1)
                out_chunks.append(emb.cpu().numpy())
                pos += len(batch)
                if pos == n_uniq or pos - last_log >= 512:
                    elapsed = time.perf_counter() - t_enc0
                    rate = pos / max(elapsed, 1e-6)
                    eta = (n_uniq - pos) / max(rate, 1e-6)
                    print(f"[{tag}] encoded {pos}/{n_uniq} ({elapsed:.1f}s, {rate:.1f} uniq/s, ETA {eta:.0f}s)", flush=True)
                    last_log = pos
    finally:
        del model, tokenizer
        gc.collect()

    uniq_embs = np.concatenate(out_chunks, axis=0).astype(np.float32)
    full_embs = uniq_embs[inv]
    enc_sec = time.perf_counter() - t_enc0
    print(f"[{tag}] Done in {enc_sec:.1f}s, shape={full_embs.shape}", flush=True)
    return full_embs, {
        "aborted": False,
        "dim": int(full_embs.shape[1]),
        "unique": int(n_uniq),
        "load_sec": round(load_sec, 1),
        "encode_sec": round(enc_sec, 1),
    }


def encode_nli_struct8(
    model_name: str,
    meta: dict[str, dict[str, dict[str, Any]]],
    all_texts: list[str],
    slices: dict[str, dict[str, slice]],
    phrase_texts: list[str],
    batch_size: int = 128,
    max_length: int = 160,
    time_limit_full_sec: float = 240.0,
) -> tuple[np.ndarray | None, np.ndarray | None, list[str], dict[str, Any]]:
    """Score captions against 8 canonical NLI hypotheses using P(entail) - P(contradict)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tag = "MiniLM_NLI_struct8"
    print(f"\n[{tag}] Loading {model_name} (AutoModelForSequenceClassification)...", flush=True)
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    load_sec = time.perf_counter() - t_load0

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    entail_idx = next((i for i, lbl in id2label.items() if "entail" in lbl.lower()), None)
    contra_idx = next((i for i, lbl in id2label.items() if "contradict" in lbl.lower()), None)
    if entail_idx is None or contra_idx is None:
        del model, tokenizer
        gc.collect()
        raise RuntimeError(f"Could not find entailment/contradiction in id2label={id2label}")
    print(f"[{tag}] id2label={id2label} -> entail_idx={entail_idx}, contra_idx={contra_idx}", flush=True)

    def _score_unique(unique_list: list[str]) -> tuple[np.ndarray, float]:
        n_u = len(unique_list)
        n_h = len(NLI_HYPOTHESES)
        scores = np.empty((n_u, n_h), dtype=np.float32)
        t0 = time.perf_counter()
        pair_prems: list[str] = []
        pair_hyps: list[str] = []
        pair_coords: list[tuple[int, int]] = []
        for ui, txt in enumerate(unique_list):
            for hi, hyp in enumerate(NLI_HYPOTHESES):
                pair_prems.append(txt)
                pair_hyps.append(hyp)
                pair_coords.append((ui, hi))

        total_pairs = len(pair_prems)
        done = 0
        last_log = 0
        with torch.inference_mode():
            while done < total_pairs:
                end = min(done + batch_size, total_pairs)
                tok = tokenizer(
                    pair_prems[done:end],
                    pair_hyps[done:end],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                logits = model(**tok).logits.float()
                probs = F.softmax(logits, dim=-1)
                val = (probs[:, entail_idx] - probs[:, contra_idx]).cpu().numpy()
                for k, v in enumerate(val):
                    ui, hi = pair_coords[done + k]
                    scores[ui, hi] = v
                done = end
                if done == total_pairs or done - last_log >= 4096:
                    el = time.perf_counter() - t0
                    rate = done / max(el, 1e-6)
                    eta = (total_pairs - done) / max(rate, 1e-6)
                    print(f"[{tag}] scored {done}/{total_pairs} pairs ({el:.1f}s, {rate:.0f} pairs/s, ETA {eta:.0f}s)", flush=True)
                    last_log = done
        return scores, time.perf_counter() - t0

    try:
        # Benchmark first 256 pairs
        full_uniq, full_inv = dedup_and_sort(all_texts)
        bench_pairs_p = [full_uniq[i % len(full_uniq)] for i in range(256)]
        bench_pairs_h = [NLI_HYPOTHESES[i % len(NLI_HYPOTHESES)] for i in range(256)]
        with torch.inference_mode():
            tok = tokenizer(
                bench_pairs_p, bench_pairs_h, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            tb0 = time.perf_counter()
            _ = model(**tok).logits
            dt_bench = time.perf_counter() - tb0

        total_full_pairs = len(full_uniq) * len(NLI_HYPOTHESES)
        proj_full_sec = dt_bench * (total_full_pairs / 256.0)
        print(
            f"[{tag}] Benchmark 256 pairs: {dt_bench:.2f}s -> projected full-28 ({total_full_pairs} pairs) ~{proj_full_sec:.1f}s "
            f"(limit={time_limit_full_sec:.0f}s)",
            flush=True,
        )

        if proj_full_sec <= time_limit_full_sec:
            active_machines = list(CROSSAD_SMD_ORDER)
            u_scores, enc_sec = _score_unique(full_uniq)
            raw_all = u_scores[full_inv]
        else:
            active_machines = list(SUBSET_6)
            sub_texts: list[str] = []
            sub_map: list[tuple[int, slice]] = []
            for m in active_machines:
                for split in ("train", "test"):
                    sl = slices[m][split]
                    s0 = len(sub_texts)
                    sub_texts.extend(all_texts[sl])
                    sub_map.append((s0, sl))
            sub_uniq, sub_inv = dedup_and_sort(sub_texts)
            print(f"[{tag}] Using 6-machine subset (unique={len(sub_uniq)}, pairs={len(sub_uniq)*len(NLI_HYPOTHESES)})", flush=True)
            u_scores, enc_sec = _score_unique(sub_uniq)
            sub_arr = u_scores[sub_inv]
            raw_all = np.zeros((len(all_texts), len(NLI_HYPOTHESES)), dtype=np.float32)
            for s0, sl in sub_map:
                n = sl.stop - sl.start
                raw_all[sl] = sub_arr[s0 : s0 + n]

        phrase_scores, _ = _score_unique(phrase_texts)
    finally:
        del model, tokenizer
        gc.collect()

    return raw_all, phrase_scores, active_machines, {
        "dim": len(NLI_HYPOTHESES),
        "id2label": id2label,
        "entail_idx": int(entail_idx),
        "contra_idx": int(contra_idx),
        "projected_full_sec": round(proj_full_sec, 1),
        "active_machines": active_machines,
        "load_sec": round(load_sec, 1),
        "encode_sec": round(enc_sec, 1),
    }


def compute_geometry(tr_embs_all: np.ndarray, seed: int = 0) -> dict[str, float]:
    n = len(tr_embs_all)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, min(1000, n), replace=False)
    sub = l2_norm_np(tr_embs_all[idx])
    cos = sub @ sub.T
    off = cos[~np.eye(len(sub), dtype=bool)]
    centered = sub - sub.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    s2 = s**2
    total = float(s2.sum())
    if total <= 1e-12:
        eff_rank = 0.0
        top5_var = 0.0
    else:
        ev = s2 / total
        eff_rank = float(np.exp(-(ev * np.log(ev + 1e-12)).sum()))
        top5_var = float(ev[: min(5, len(ev))].sum())
    return {
        "mean_pairwise_cos": float(off.mean()),
        "p95_cos": float(np.percentile(off, 95)),
        "centered_eff_rank": eff_rank,
        "top5_var": top5_var,
    }


def compute_phrase_diag(phrase_embs: dict[str, np.ndarray]) -> dict[str, float]:
    a = phrase_embs["A"]
    ap = phrase_embs["A_paraphrase"]
    bu = phrase_embs["B_up"]
    bd = phrase_embs["B_down"]
    cos_same = float(np.dot(a, ap))
    cos_neg = float(np.dot(a, bu))
    cos_up_down = float(np.dot(bu, bd))
    return {
        "cos_same": cos_same,
        "cos_neg": cos_neg,
        "neg_margin": cos_same - cos_neg,
        "cos_up_down": cos_up_down,
    }


def evaluate_embeddings(
    name: str,
    per_machine_embs: dict[str, dict[str, np.ndarray]],
    meta: dict[str, dict[str, dict[str, Any]]],
    phrase_embs_raw: np.ndarray | None,
    phrase_keys: list[str],
    center: bool,
    machines: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute geometry, phrase checks, curr/past anomaly metrics, and regime continuity."""
    all_tr_for_geom: list[np.ndarray] = []
    m_rows: dict[str, dict[str, float]] = {}

    global_tr_raw = np.concatenate([per_machine_embs[m]["train"] for m in machines], axis=0)
    global_mu = global_tr_raw.mean(axis=0, keepdims=True)

    for m in machines:
        tr_e = per_machine_embs[m]["train"].astype(np.float32)
        te_e = per_machine_embs[m]["test"].astype(np.float32)
        if center:
            mu_m = tr_e.mean(axis=0, keepdims=True)
            tr_e = l2_norm_np(tr_e - mu_m)
            te_e = l2_norm_np(te_e - mu_m)
        else:
            tr_e = l2_norm_np(tr_e)
            te_e = l2_norm_np(te_e)

        all_tr_for_geom.append(tr_e)
        y_blk = meta[m]["test"]["y_blk"]
        shuf_perm = meta[m]["test"]["shuf_perm"]

        # Regime continuity on test
        if len(te_e) > 1:
            cos_adj = float((te_e[1:] * te_e[:-1]).sum(axis=-1).mean())
            cos_shuf = float((te_e[1:] * te_e[shuf_perm[:-1]]).sum(axis=-1).mean())
            reg_cont = cos_adj - cos_shuf
        else:
            reg_cont = float("nan")

        row: dict[str, float] = {"regime_continuity": reg_cont}
        if y_blk.sum() == 0 or y_blk.sum() == len(y_blk):
            m_rows[m] = row
            continue

        # 1) Centroid distance: 1 - cos(e, norm(mu_train))
        mu_dir = l2_norm_np(tr_e.mean(axis=0, keepdims=True))[0]
        score_cent = 1.0 - (te_e @ mu_dir)
        row["curr_centroid_auroc"] = float(roc_auc_score(y_blk, score_cent))
        row["curr_centroid_auprc"] = float(average_precision_score(y_blk, score_cent))

        # 2) kNN-5 cosine distance to train embeddings
        k = min(5, len(tr_e))
        sim_mat = te_e @ tr_e.T  # (N_te, N_tr)
        if k == len(tr_e):
            topk_sim = sim_mat
        else:
            topk_sim = np.partition(sim_mat, -k, axis=1)[:, -k:]
        score_knn = 1.0 - topk_sim.mean(axis=1)
        row["curr_knn5_auroc"] = float(roc_auc_score(y_blk, score_knn))
        row["curr_knn5_auprc"] = float(average_precision_score(y_blk, score_knn))

        # 3) Past block (t-1) predicting current block (t) anomaly
        if len(y_blk) > 1 and y_blk[1:].sum() > 0 and y_blk[1:].sum() < len(y_blk) - 1:
            row["past_centroid_auroc"] = float(roc_auc_score(y_blk[1:], score_cent[:-1]))
            row["past_knn5_auroc"] = float(roc_auc_score(y_blk[1:], score_knn[:-1]))

        # 4) Oracle linear probe (5-fold stratified CV on test blocks)
        n_pos = int(y_blk.sum())
        n_neg = int(len(y_blk) - n_pos)
        if n_pos >= 5 and n_neg >= 5:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            oof = np.zeros(len(y_blk), dtype=np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for tr_idx, va_idx in skf.split(te_e, y_blk):
                    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED)
                    clf.fit(te_e[tr_idx], y_blk[tr_idx])
                    oof[va_idx] = clf.predict_proba(te_e[va_idx])[:, 1]
            row["curr_linprobe_oracle_auroc"] = float(roc_auc_score(y_blk, oof))

        m_rows[m] = row

    geom = compute_geometry(np.concatenate(all_tr_for_geom, axis=0), seed=0)

    phrase_diag: dict[str, float] = {}
    if phrase_embs_raw is not None:
        pe = l2_norm_np(phrase_embs_raw - global_mu) if center else l2_norm_np(phrase_embs_raw)
        phrase_map = {k: pe[i] for i, k in enumerate(phrase_keys)}
        phrase_diag = compute_phrase_diag(phrase_map)

    metric_keys = [
        "curr_centroid_auroc",
        "curr_centroid_auprc",
        "curr_knn5_auroc",
        "curr_knn5_auprc",
        "curr_linprobe_oracle_auroc",
        "past_centroid_auroc",
        "past_knn5_auroc",
        "regime_continuity",
    ]

    def _agg(m_list: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mk in metric_keys:
            vals = [m_rows[m][mk] for m in m_list if m in m_rows and mk in m_rows[m] and np.isfinite(m_rows[m][mk])]
            out[mk] = float(np.mean(vals)) if vals else None
            out[f"{mk}_n"] = len(vals)
        return out

    agg_main = _agg(machines)
    sub_avail = [m for m in SUBSET_6 if m in machines]
    agg_sub6 = _agg(sub_avail) if sub_avail else {}

    summary = {
        "name": name,
        "centered": bool(center),
        "n_machines": len(machines),
        "dim": int(per_machine_embs[machines[0]]["train"].shape[1]),
        "geometry": geom,
        "phrases": phrase_diag,
        "metrics": agg_main,
        "metrics_sub6": agg_sub6,
    }
    return summary, m_rows


def export_best_bank(
    slug: str,
    model_id: str,
    raw_all: np.ndarray,
    meta: dict[str, dict[str, dict[str, Any]]],
    slices: dict[str, dict[str, slice]],
    out_path: Path,
    seed: int = SEED,
) -> Path:
    """Export train-centered L2-normalized bank matching raw_caption_bank.py exact schema."""
    per_machine: dict[str, dict[str, dict[str, Any]]] = {}
    for m in CROSSAD_SMD_ORDER:
        tr_raw = raw_all[slices[m]["train"]].astype(np.float32)
        te_raw = raw_all[slices[m]["test"]].astype(np.float32)
        mu_tr = tr_raw.mean(axis=0, keepdims=True)
        tr_c = l2_norm_np(tr_raw - mu_tr)
        te_c = l2_norm_np(te_raw - mu_tr)
        per_machine[m] = {
            "train": {
                "starts": meta[m]["train"]["starts"],
                "ends": meta[m]["train"]["ends"],
                "embs": torch.from_numpy(tr_c).to(torch.float16).contiguous(),
                "shuf_perm": meta[m]["train"]["shuf_perm"],
            },
            "test": {
                "starts": meta[m]["test"]["starts"],
                "ends": meta[m]["test"]["ends"],
                "embs": torch.from_numpy(te_c).to(torch.float16).contiguous(),
                "shuf_perm": meta[m]["test"]["shuf_perm"],
            },
        }

    payload: dict[str, Any] = {
        "clip_model": f"{model_id} [train-centered]",
        "is_mock_clip": False,
        "text_dim": int(raw_all.shape[1]),
        "seed": int(seed),
        "total_captions": int(len(raw_all)),
        "machines": list(CROSSAD_SMD_ORDER),
        "per_machine": per_machine,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"\nExported drop-in bank: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, dim={payload['text_dim']})", flush=True)
    return out_path


def fmt(v: float | None, nd: int = 4) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    t_start = time.perf_counter()
    smd_caption_dir = HERE / "captions" / "SMD"
    smd_entities_dir = resolve_smd_entities_dir()
    clip_bank_path = HERE / "results" / "banks" / "smd_raw_vlm_clip.pt"
    out_json = HERE / "results" / "stage0_encoder_bakeoff.json"

    print(f"Loading SMD 28/28 captions from {smd_caption_dir} & labels from {smd_entities_dir}...", flush=True)
    meta, all_texts, slices = load_smd_captions_and_labels(smd_caption_dir, smd_entities_dir, seed=SEED)
    print(f"Total strict-in captions aligned: {len(all_texts)} across {len(CROSSAD_SMD_ORDER)} machines.", flush=True)

    phrase_keys = list(CANONICAL_PHRASES.keys())
    phrase_texts = [CANONICAL_PHRASES[k] for k in phrase_keys]

    summaries: list[dict[str, Any]] = []
    per_machine_details: dict[str, dict[str, dict[str, float]]] = {}
    encoder_meta: dict[str, Any] = {}
    export_candidates: dict[str, dict[str, Any]] = {}

    def _split_dict(arr: np.ndarray, machines: list[str] = CROSSAD_SMD_ORDER) -> dict[str, dict[str, np.ndarray]]:
        return {m: {"train": arr[slices[m]["train"]], "test": arr[slices[m]["test"]]} for m in machines}

    # 1. CLIP_raw & CLIP_centered (load from existing bank)
    print("\n[CLIP] Loading cached bank...", flush=True)
    clip_bank = torch.load(clip_bank_path, map_location="cpu", weights_only=False)
    clip_pm = {
        m: {
            "train": clip_bank["per_machine"][m]["train"]["embs"].float().numpy(),
            "test": clip_bank["per_machine"][m]["test"]["embs"].float().numpy(),
        }
        for m in CROSSAD_SMD_ORDER
    }
    # Encode canonical 4 phrases with CLIP for negation sanity check
    clip_phrases_raw: np.ndarray | None = None
    try:
        from src.sfa.clip_text_encoder import CLIPTextEncoder

        clip_enc = CLIPTextEncoder(normalize=True, mock=False)
        clip_phrases_raw = clip_enc(phrase_texts).cpu().numpy().astype(np.float32)
        del clip_enc
        gc.collect()
    except Exception as exc:
        print(f"[CLIP] Skipping phrase check ({exc})", flush=True)

    for cname, do_center in (("CLIP_raw", False), ("CLIP_centered", True)):
        s, rows = evaluate_embeddings(cname, clip_pm, meta, clip_phrases_raw, phrase_keys, do_center, CROSSAD_SMD_ORDER)
        summaries.append(s)
        per_machine_details[cname] = rows
    encoder_meta["CLIP"] = {"source": str(clip_bank_path), "dim": 512}

    # 2. TFIDF_SVD64 (per-machine train-only fit)
    print("\n[TFIDF_SVD64] Computing per-machine train-fit TF-IDF + SVD...", flush=True)
    t0 = time.perf_counter()
    tfidf_pm: dict[str, dict[str, np.ndarray]] = {}
    for m in CROSSAD_SMD_ORDER:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
        x_tr = vec.fit_transform(meta[m]["train"]["texts"])
        x_te = vec.transform(meta[m]["test"]["texts"])
        n_comp = min(64, max(1, min(x_tr.shape[0], x_tr.shape[1]) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
        z_tr = l2_norm_np(svd.fit_transform(x_tr))
        z_te = l2_norm_np(svd.transform(x_te))
        tfidf_pm[m] = {"train": z_tr, "test": z_te}
    s_tf, rows_tf = evaluate_embeddings("TFIDF_SVD64", tfidf_pm, meta, None, phrase_keys, False, CROSSAD_SMD_ORDER)
    summaries.append(s_tf)
    per_machine_details["TFIDF_SVD64"] = rows_tf
    encoder_meta["TFIDF_SVD64"] = {"encode_sec": round(time.perf_counter() - t0, 2), "max_features": 500, "svd_k": 64}

    # Helper to run dense HuggingFace encoder on all_texts + phrase_texts together
    n_all = len(all_texts)
    combined_texts = all_texts + phrase_texts

    def _run_dense(slug: str, model_id: str, pooling: str, bs: int, max_len: int, prefix: str = "", eta_abort: float | None = None) -> None:
        embs_comb, info = encode_dense_model(
            model_name=model_id,
            texts=combined_texts,
            pooling=pooling,
            batch_size=bs,
            max_length=max_len,
            prefix=prefix,
            eta_abort_sec=eta_abort,
            label=slug,
        )
        encoder_meta[slug] = {"model_id": model_id, **info}
        if embs_comb is None:
            return
        embs_all = embs_comb[:n_all]
        embs_phr = embs_comb[n_all:]
        pm = _split_dict(embs_all)
        for label, do_c in ((f"{slug}_raw", False), (f"{slug}_centered", True)):
            s, rows = evaluate_embeddings(label, pm, meta, embs_phr, phrase_keys, do_c, CROSSAD_SMD_ORDER)
            summaries.append(s)
            per_machine_details[label] = rows
            if do_c:
                export_candidates[label] = {
                    "slug": slug.lower(),
                    "model_id": model_id,
                    "raw_all": embs_all,
                    "score": s["metrics"]["curr_knn5_auroc"] or -1.0,
                }

    # 3. BGE-base-en-v1.5 (WordPiece, CLS pooling)
    _run_dense("BGE_base", "BAAI/bge-base-en-v1.5", pooling="cls", bs=64, max_len=128)

    # 4. MiniLM-NLI hidden (WordPiece, mean pooling)
    _run_dense("MiniLM_NLI_hidden", "cross-encoder/nli-MiniLM2-L6-H768", pooling="mean", bs=64, max_len=128)

    # 5. Qwen3-Embedding-0.6B (BPE, instruction prefix, last non-padding token pooling)
    _run_dense(
        "Qwen3_Emb_0.6B",
        "Qwen/Qwen3-Embedding-0.6B",
        pooling="last",
        bs=32,
        max_len=160,
        prefix=QWEN_INSTRUCTION,
        eta_abort=600.0,
    )

    # 6. MiniLM-NLI struct8 (AutoModelForSequenceClassification, 8 canonical hypotheses)
    nli_all, nli_phr, nli_machines, nli_info = encode_nli_struct8(
        model_name="cross-encoder/nli-MiniLM2-L6-H768",
        meta=meta,
        all_texts=all_texts,
        slices=slices,
        phrase_texts=phrase_texts,
        batch_size=128,
        max_length=160,
        time_limit_full_sec=240.0,
    )
    encoder_meta["MiniLM_NLI_struct8"] = {"model_id": "cross-encoder/nli-MiniLM2-L6-H768", **nli_info}
    if nli_all is not None:
        pm_nli = _split_dict(nli_all, machines=nli_machines)
        for label, do_c in (("MiniLM_NLI_struct8_raw", False), ("MiniLM_NLI_struct8_centered", True)):
            s, rows = evaluate_embeddings(label, pm_nli, meta, nli_phr, phrase_keys, do_c, nli_machines)
            summaries.append(s)
            per_machine_details[label] = rows
            if do_c and len(nli_machines) == len(CROSSAD_SMD_ORDER):
                export_candidates[label] = {
                    "slug": "minilm_nli_struct8",
                    "model_id": "cross-encoder/nli-MiniLM2-L6-H768 (struct8)",
                    "raw_all": nli_all,
                    "score": s["metrics"]["curr_knn5_auroc"] or -1.0,
                }

    # Export best dense neural encoder (train-centered, excluding CLIP)
    exported_bank: str | None = None
    best_candidate_name: str | None = None
    if export_candidates:
        best_candidate_name = max(export_candidates, key=lambda k: export_candidates[k]["score"])
        cand = export_candidates[best_candidate_name]
        bank_out = HERE / "results" / "banks" / f"smd_raw_vlm_{cand['slug']}_centered.pt"
        export_best_bank(cand["slug"], cand["model_id"], cand["raw_all"], meta, slices, bank_out, seed=SEED)
        exported_bank = str(bank_out)

    # Save JSON
    result_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "seed": SEED,
        "dataset": "SMD 28/28 (strict-in block captions, 192-step)",
        "subset_6": SUBSET_6,
        "best_non_clip_centered": best_candidate_name,
        "exported_bank": exported_bank,
        "encoder_meta": encoder_meta,
        "summaries": summaries,
        "per_machine": per_machine_details,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {out_json}", flush=True)

    # Print clean Markdown table
    print("\n## Stage 0 Encoder Bake-Off (SMD 28/28)\n")
    print(
        "| Encoder | N | Dim | MeanCos | p95Cos | EffRank | NegMargin | CurrCent AUROC | CurrKNN5 AUROC | CurrKNN5 AUPRC | OracleLP AUROC | PastCent AUROC | PastKNN5 AUROC | RegCont |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        g = s["geometry"]
        p = s["phrases"]
        m = s["metrics"]
        print(
            f"| `{s['name']}` | {s['n_machines']} | {s['dim']} | "
            f"{fmt(g['mean_pairwise_cos'],3)} | {fmt(g['p95_cos'],3)} | {fmt(g['centered_eff_rank'],1)} | "
            f"{fmt(p.get('neg_margin'),3)} | {fmt(m['curr_centroid_auroc'])} | {fmt(m['curr_knn5_auroc'])} | "
            f"{fmt(m['curr_knn5_auprc'])} | {fmt(m['curr_linprobe_oracle_auroc'])} | "
            f"{fmt(m['past_centroid_auroc'])} | {fmt(m['past_knn5_auroc'])} | {fmt(m['regime_continuity'],3)} |"
        )

    if len(nli_machines) < len(CROSSAD_SMD_ORDER):
        print("\n## Apples-to-Apples 6-Machine Subset Averages\n")
        print("| Encoder | CurrCent AUROC | CurrKNN5 AUROC | PastKNN5 AUROC | RegCont |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        for s in summaries:
            ms = s["metrics_sub6"]
            print(
                f"| `{s['name']}` | {fmt(ms.get('curr_centroid_auroc'))} | {fmt(ms.get('curr_knn5_auroc'))} | "
                f"{fmt(ms.get('past_knn5_auroc'))} | {fmt(ms.get('regime_continuity'),3)} |"
            )

    print(f"\nTotal runtime: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

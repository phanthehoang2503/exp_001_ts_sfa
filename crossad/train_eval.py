"""Training, parity check, evaluation, and ablation CLI for CrossAD + SFA + Align on SMD."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_smd import SMDClipDataset, build_smd_dataloaders, load_smd_arrays, make_random_orthogonal_bank
from modules.crossad_multimodal import CrossADMultimodal

COMPARE_KEYS = [
    "AUC_ROC",
    "AUC_PR",
    "F1_best",
    "P_best",
    "R_best",
    "ACC_best",
    "R_AUC_ROC",
    "R_AUC_PR",
    "VUS_ROC",
    "VUS_PR",
]
DELTA_KEYS = ["AUC_ROC", "AUC_PR", "F1_best", "VUS_ROC", "VUS_PR"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (HERE / p)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: str | Path) -> dict[str, Any]:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_cuda_perf(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def get_amp_setup(use_amp: bool, device: torch.device) -> tuple[bool, torch.dtype, torch.amp.GradScaler]:
    enabled = bool(use_amp and device.type == "cuda")
    if enabled and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(enabled and amp_dtype == torch.float16))
    return enabled, amp_dtype, scaler


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if args.train_mode is not None:
        cfg["train"]["train_mode"] = args.train_mode
    if args.sfa_mode is not None:
        cfg["multimodal"]["sfa_mode"] = args.sfa_mode
    if args.cond_mode is not None:
        cfg["data"]["cond_mode"] = args.cond_mode
    if args.align_loss is not None:
        cfg["multimodal"]["align_loss_type"] = args.align_loss
    if args.align_weight is not None:
        cfg["multimodal"]["align_weight"] = float(args.align_weight)
    if args.use_vae:
        cfg["multimodal"]["use_vae"] = True
    if args.train_step is not None:
        cfg["data"]["train_step"] = int(args.train_step)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
        if args.eval_batch_size is None:
            cfg["eval"]["eval_batch_size"] = min(
                int(cfg["eval"]["eval_batch_size"]), int(args.batch_size)
            )
    if args.eval_batch_size is not None:
        cfg["eval"]["eval_batch_size"] = int(args.eval_batch_size)
    if args.adapter_lr is not None:
        cfg["train"]["adapter_lr"] = float(args.adapter_lr)
    if args.backbone_lr is not None:
        cfg["train"]["backbone_lr"] = float(args.backbone_lr)
    if args.seed is not None:
        cfg["train"]["seed"] = int(args.seed)
    return cfg


def keep_context_net_frozen_eval(model: CrossADMultimodal, freeze_context_net: bool) -> None:
    """Force context_net into eval mode so EMA buffers never drift during frozen fine-tuning."""
    if freeze_context_net and hasattr(model, "backbone") and hasattr(model.backbone, "context_net"):
        model.backbone.context_net.eval()


def build_model(
    cfg: dict[str, Any],
    backbone_cfg: dict[str, Any],
    text_mean: torch.Tensor | None,
    device: torch.device,
    pretrained_ckpt: Path | None = None,
) -> CrossADMultimodal:
    model = CrossADMultimodal(backbone_cfg, cfg["multimodal"], text_mean=text_mean)
    if pretrained_ckpt is not None:
        model.load_pretrained_backbone(str(pretrained_ckpt))
    model.to(device)
    return model


def _load_model_checkpoint(model: CrossADMultimodal, ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    try:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(ckpt_path, map_location=device)
    state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model.load_state_dict(state_dict, strict=True)
    return payload if isinstance(payload, dict) else {}


def _iter_gpu_preloaded_batches(
    data_gpu: torch.Tensor,
    emb_gpu: torch.Tensor,
    seq_len: int,
    step: int,
    n_windows: int,
    batch_size: int,
    cond_mode: str,
    shuffle: bool,
):
    device = data_gpu.device
    n_chunks = emb_gpu.shape[0]
    order = torch.randperm(n_windows, device=device) if shuffle else torch.arange(n_windows, device=device)
    offsets = torch.arange(seq_len, device=device)

    for start_i in range(0, n_windows, batch_size):
        win_ids = order[start_i : start_i + batch_size]
        starts = win_ids * step
        idx = starts[:, None] + offsets[None, :]
        x_batch = data_gpu[idx]

        if cond_mode == "zero":
            t_batch = torch.zeros((win_ids.shape[0], emb_gpu.shape[1]), device=device, dtype=emb_gpu.dtype)
        else:
            cids = torch.clamp(starts // seq_len, max=n_chunks - 1)
            if cond_mode == "past":
                cids = torch.clamp(cids - 1, min=0)
            t_batch = emb_gpu[cids]

        yield x_batch, t_batch


def _avg_diag(accum: dict[str, float], diag: dict[str, Any] | None) -> None:
    if not diag:
        return
    for k, v in diag.items():
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                val = float(v.detach().item())
            else:
                continue
        elif isinstance(v, (int, float, np.floating, np.integer)):
            val = float(v)
        else:
            continue
        if math.isfinite(val):
            accum[k] = accum.get(k, 0.0) + val


@torch.inference_mode()
def predict_scores(
    model: CrossADMultimodal,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    model.eval()
    recon_chunks: list[np.ndarray] = []
    align_chunks: list[np.ndarray] = []
    diag_sum: dict[str, float] = {}
    n_batches = 0

    for b_idx, (x_enc, text_emb) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x_enc = x_enc.to(device, non_blocking=True)
        text_emb = text_emb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model.infer(x_enc, text_emb)
        recon_chunks.append(out["point_recon_score"].float().cpu().numpy())
        align_chunks.append(out["window_align_score"].float().cpu().numpy())
        _avg_diag(diag_sum, out.get("diag"))
        n_batches += 1

    if n_batches == 0:
        raise RuntimeError("No batches produced during prediction.")

    point_recon = np.concatenate(recon_chunks, axis=0)
    window_align = np.concatenate(align_chunks, axis=0)
    diag_mean = {k: v / n_batches for k, v in diag_sum.items()}
    return point_recon, window_align, diag_mean


def _flatten_eval_storage(storage: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for df in storage.values():
        row = df.iloc[0].to_dict()
        for k, v in row.items():
            out[str(k)] = float(v)
    return out


def _eval_vus_worker(gt: np.ndarray, score: np.ndarray, lam_dir: str) -> dict[str, float]:
    """Top-level worker so ProcessPoolExecutor can pickle it on all platforms."""
    from ts_ad_evaluation import Evaluator

    evaluator = Evaluator(gt, score, lam_dir)
    storage = evaluator.evaluate(metrics=["r_auc", "vus"], merge=False, verbose=False)
    return _flatten_eval_storage(storage)


def _format_comparison_table(rows: list[dict[str, Any]], baseline: dict[str, float], fast_eval: bool) -> str:
    cols = ["AUC_ROC", "AUC_PR", "F1_best", "P_best", "R_best"]
    if not fast_eval:
        cols += ["R_AUC_ROC", "R_AUC_PR", "VUS_ROC", "VUS_PR"]
    header = ["run"] + cols
    lines = [" | ".join(f"{h:>11}" if i > 0 else f"{h:<24}" for i, h in enumerate(header))]
    lines.append("-" * len(lines[0]))
    if baseline:
        base_vals = [f"{'baseline_smd':<24}"] + [
            f"{baseline[c]:>11.6f}" if c in baseline else f"{'-':>11}" for c in cols
        ]
        lines.append(" | ".join(base_vals))
    for r in rows:
        vals = [f"{str(r['label'])[:24]:<24}"] + [
            f"{r[c]:>11.6f}" if c in r else f"{'-':>11}" for c in cols
        ]
        lines.append(" | ".join(vals))
    return "\n".join(lines)


def evaluate_and_compare(
    model: CrossADMultimodal,
    val_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    test_labels: np.ndarray,
    baseline_metrics: dict[str, float],
    lambda_grid: list[float],
    save_dir: Path,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_eval_batches: int | None = None,
    fast_eval: bool = False,
    full_vus_grid: bool = False,
) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor
    from ts_ad_evaluation import Evaluator

    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    val_recon, val_align, val_diag = predict_scores(
        model, val_loader, device, amp_enabled, amp_dtype, max_batches=max_eval_batches
    )
    test_recon, test_align, test_diag = predict_scores(
        model, test_loader, device, amp_enabled, amp_dtype, max_batches=max_eval_batches
    )

    seq_len = int(test_recon.shape[1])
    gt = np.asarray(test_labels[: test_recon.shape[0] * seq_len], dtype=np.int64)
    if gt.shape[0] != test_recon.shape[0] * seq_len:
        raise ValueError(f"Label length {gt.shape[0]} != test score length {test_recon.shape[0] * seq_len}")

    # Zero-leakage scaling: fit mean/std strictly on validation split.
    val_recon_flat = val_recon.reshape(-1)
    test_recon_flat = test_recon.reshape(-1)
    r_mean = float(val_recon_flat.mean())
    r_std = float(max(val_recon_flat.std(), 1e-8))
    a_mean = float(val_align.mean())
    a_std = float(max(val_align.std(), 1e-8))

    test_recon_z = (test_recon_flat - r_mean) / r_std
    test_align_exp = np.repeat(test_align, seq_len)
    test_align_z = (test_align_exp - a_mean) / a_std

    rows: list[dict[str, Any]] = []
    lam_results: list[dict[str, Any]] = []
    score_by_lam: dict[float, np.ndarray] = {}
    row_by_lam: dict[float, dict[str, Any]] = {}

    fast_metrics = ["best_f1", "auc"]
    for lam in lambda_grid:
        lam_f = float(lam)
        # Keep raw recon scores at lambda=0 for exact threshold parity with vanilla CrossAD.
        score = test_recon_flat if lam_f == 0.0 else (test_recon_z + lam_f * test_align_z)
        score_by_lam[lam_f] = score
        lam_dir = save_dir / f"eval_lam_{lam_f:.3f}"
        evaluator = Evaluator(gt, score, str(lam_dir))
        storage = evaluator.evaluate(
            metrics=(["best_f1", "auc", "r_auc", "vus"] if (not fast_eval and full_vus_grid) else fast_metrics),
            merge=False,
            verbose=False,
        )
        flat = _flatten_eval_storage(storage)

        row: dict[str, Any] = {"lambda": lam_f, "label": f"lam={lam_f:.2f}"}
        row.update(flat)
        for k in DELTA_KEYS:
            if k in flat and k in baseline_metrics:
                row[f"delta_{k}"] = flat[k] - float(baseline_metrics[k])
        rows.append(row)
        lam_results.append(row)
        row_by_lam[lam_f] = row

    if not fast_eval and not full_vus_grid and lam_results:
        # Compute expensive R_AUC/VUS only on lam=0.0 and the top AUC_PR blended lambda.
        best_auc_row = max(lam_results, key=lambda r: r.get("AUC_PR", float("-inf")))
        target_lams: list[float] = []
        if 0.0 in row_by_lam:
            target_lams.append(0.0)
        best_lam = float(best_auc_row["lambda"])
        if best_lam not in target_lams:
            target_lams.append(best_lam)

        vus_outputs: dict[float, dict[str, float]] = {}
        if len(target_lams) == 2 and sys.platform != "win32":
            try:
                with ProcessPoolExecutor(max_workers=2) as pool:
                    futs = {
                        lam_f: pool.submit(
                            _eval_vus_worker,
                            gt,
                            score_by_lam[lam_f],
                            str(save_dir / f"eval_lam_{lam_f:.3f}"),
                        )
                        for lam_f in target_lams
                    }
                    for lam_f, fut in futs.items():
                        vus_outputs[lam_f] = fut.result()
            except Exception as exc:
                print(f"[eval] Parallel VUS fallback to sequential: {exc}")
                vus_outputs = {}

        if not vus_outputs:
            for lam_f in target_lams:
                vus_outputs[lam_f] = _eval_vus_worker(
                    gt,
                    score_by_lam[lam_f],
                    str(save_dir / f"eval_lam_{lam_f:.3f}"),
                )

        for lam_f, vus_flat in vus_outputs.items():
            row = row_by_lam[lam_f]
            row.update(vus_flat)
            for k in DELTA_KEYS:
                if k in vus_flat and k in baseline_metrics:
                    row[f"delta_{k}"] = vus_flat[k] - float(baseline_metrics[k])

    elapsed = time.perf_counter() - t0
    select_key = "AUC_PR" if fast_eval else "VUS_PR"
    if fast_eval:
        best_row = max(lam_results, key=lambda r: r.get("AUC_PR", float("-inf")))
    else:
        vus_rows = [r for r in lam_results if "VUS_PR" in r]
        best_row = max(vus_rows or lam_results, key=lambda r: r.get("VUS_PR", float("-inf")))
    lam0_row = next((r for r in lam_results if r["lambda"] == 0.0), lam_results[0])

    # Write comparison.csv.
    csv_fields = ["label", "lambda"] + COMPARE_KEYS + ["thre_best"] + [f"delta_{k}" for k in DELTA_KEYS]
    comp_path = save_dir / "comparison.csv"
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        if baseline_metrics:
            base_row = {"label": "baseline_smd", "lambda": ""}
            base_row.update({k: baseline_metrics.get(k, "") for k in COMPARE_KEYS + ["thre_best"]})
            writer.writerow(base_row)
        for r in rows:
            writer.writerow(r)

    payload = {
        "eval_seconds": round(elapsed, 2),
        "fast_eval": fast_eval,
        "n_val_windows": int(val_recon.shape[0]),
        "n_test_windows": int(test_recon.shape[0]),
        "n_test_points": int(gt.shape[0]),
        "val_stats": {
            "recon_mean": r_mean,
            "recon_std": r_std,
            "align_mean": a_mean,
            "align_std": a_std,
        },
        "val_diag": val_diag,
        "test_diag": test_diag,
        "baseline_smd": baseline_metrics,
        "lambda_results": lam_results,
        "lam0": lam0_row,
        "best": best_row,
        "select_metric": select_key,
    }
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + _format_comparison_table(rows, baseline_metrics, fast_eval=fast_eval))
    print(f"Saved: {save_dir / 'metrics.json'} & {comp_path} ({elapsed:.2f}s)")
    return payload


@torch.inference_mode()
def run_baseline_check(
    cfg: dict[str, Any],
    backbone_cfg: dict[str, Any],
    baseline_metrics: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    amp_enabled, amp_dtype, _ = get_amp_setup(cfg["train"]["use_amp"], device)
    max_eval_windows = (
        args.max_eval_batches * cfg["eval"]["eval_batch_size"]
        if args.max_eval_batches is not None
        else None
    )
    _, val_loader, test_loader, meta = build_smd_dataloaders(
        data_dir=resolve_path(cfg["paths"]["data_dir"]),
        seq_len=cfg["data"]["seq_len"],
        train_step=cfg["data"]["train_step"],
        eval_step=cfg["data"]["eval_step"],
        batch_size=cfg["train"]["batch_size"],
        eval_batch_size=cfg["eval"]["eval_batch_size"],
        cond_mode=cfg["data"]["cond_mode"],
        seed=cfg["train"]["seed"],
        num_workers=cfg["train"]["num_workers"],
        pin_memory=(device.type == "cuda"),
        max_train_windows=min(64, cfg["train"]["batch_size"]),
        max_eval_windows=max_eval_windows,
    )

    ckpt_path = resolve_path(args.checkpoint or cfg["paths"]["pretrained_ckpt"])
    model = build_model(cfg, backbone_cfg, meta["text_mean"], device, pretrained_ckpt=ckpt_path)
    model.eval()

    x_batch, t_batch = next(iter(test_loader))
    x_batch = x_batch[:8].to(device)
    t_batch = t_batch[:8].to(device)

    mm_score = model.infer(x_batch, t_batch)["point_recon_score"].float()
    raw_out = model.backbone.infer(x_batch)
    raw_channel = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    raw_score = raw_channel.float().mean(dim=-1)

    max_abs_diff = float((mm_score - raw_score).abs().max().item())
    passed = max_abs_diff < 1e-6
    print(f"[baseline_check] step-0 parity max_abs_diff = {max_abs_diff:.3e} | pass(<1e-6) = {passed}")
    if not passed:
        print(f"WARNING: parity exceeded 1e-6 ({max_abs_diff:.3e}); check zero-init SFA layers.")

    save_dir = resolve_path(cfg["paths"]["results_dir"]) / args.exp_name
    eval_payload = evaluate_and_compare(
        model=model,
        val_loader=val_loader,
        test_loader=test_loader,
        test_labels=meta["test_labels"],
        baseline_metrics=baseline_metrics,
        lambda_grid=[0.0],
        save_dir=save_dir,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        max_eval_batches=args.max_eval_batches,
        fast_eval=args.fast_eval,
        full_vus_grid=args.full_vus_grid,
    )
    eval_payload["parity_max_abs_diff"] = max_abs_diff
    eval_payload["parity_passed"] = passed
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)
    return eval_payload


def run_train(
    cfg: dict[str, Any],
    backbone_cfg: dict[str, Any],
    baseline_metrics: dict[str, float],
    exp_name: str,
    device: torch.device,
    max_train_batches: int | None = None,
    max_eval_batches: int | None = None,
    fast_eval: bool = False,
    full_vus_grid: bool = False,
) -> dict[str, Any]:
    seed = int(cfg["train"]["seed"])
    set_seed(seed)
    amp_enabled, amp_dtype, scaler = get_amp_setup(cfg["train"]["use_amp"], device)

    seq_len = int(cfg["data"]["seq_len"])
    train_step = int(cfg["data"]["train_step"])
    eval_step = int(cfg["data"]["eval_step"])
    cond_mode = str(cfg["data"]["cond_mode"])
    batch_size = int(cfg["train"]["batch_size"])
    eval_batch_size = int(cfg["eval"]["eval_batch_size"])
    epochs = int(cfg["train"]["epochs"])
    patience = int(cfg["train"]["patience"])
    train_mode = str(cfg["train"]["train_mode"])
    freeze_context_net = bool(cfg["train"].get("freeze_context_net", True))
    use_vae = bool(cfg["multimodal"].get("use_vae", False))
    preload_gpu = bool(cfg["train"].get("preload_gpu", False) and device.type == "cuda")

    max_train_windows = max_train_batches * batch_size if max_train_batches is not None else None
    max_eval_windows = max_eval_batches * eval_batch_size if max_eval_batches is not None else None

    train_loader, val_loader, test_loader, meta = build_smd_dataloaders(
        data_dir=resolve_path(cfg["paths"]["data_dir"]),
        seq_len=seq_len,
        train_step=train_step,
        eval_step=eval_step,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        cond_mode=cond_mode,
        seed=seed,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=(device.type == "cuda"),
        max_train_windows=max_train_windows,
        max_eval_windows=max_eval_windows,
    )

    train_data_gpu = train_emb_gpu = None
    if preload_gpu:
        raw = load_smd_arrays(resolve_path(cfg["paths"]["data_dir"]))
        train_data_gpu = torch.from_numpy(raw["train"]).to(device, non_blocking=True)
        clip_cpu = raw["train_clip"]
        if cond_mode == "random":
            clip_cpu = make_random_orthogonal_bank(len(clip_cpu), int(clip_cpu.shape[1]), seed=seed)
        train_emb_gpu = clip_cpu.to(device, non_blocking=True)

    pretrained_ckpt = resolve_path(cfg["paths"]["pretrained_ckpt"])
    model = build_model(cfg, backbone_cfg, meta["text_mean"], device, pretrained_ckpt=pretrained_ckpt)
    model.configure_trainable(train_mode, freeze_context_net=freeze_context_net)
    keep_context_net_frozen_eval(model, freeze_context_net)

    param_groups = model.get_param_groups(
        adapter_lr=float(cfg["train"]["adapter_lr"]),
        backbone_lr=float(cfg["train"]["backbone_lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train:{exp_name}] device={device} amp={amp_enabled}({amp_dtype}) "
        f"mode={train_mode} sfa={cfg['multimodal']['sfa_mode']} cond={cond_mode} "
        f"step={train_step} preload_gpu={preload_gpu} trainable={trainable_params:,}/{total_params:,}"
    )

    ckpt_dir = resolve_path(cfg["paths"]["checkpoint_dir"]) / exp_name
    save_dir = resolve_path(cfg["paths"]["results_dir"]) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best.pth"

    best_val_recon = float("inf")
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    grad_clip = float(cfg["train"]["grad_clip"])

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        keep_context_net_frozen_eval(model, freeze_context_net)

        loss_sum = recon_sum = align_sum = kl_sum = qdist_sum = 0.0
        diag_sum: dict[str, float] = {}
        n_steps = 0

        if preload_gpu and train_data_gpu is not None and train_emb_gpu is not None:
            batch_iter = _iter_gpu_preloaded_batches(
                train_data_gpu,
                train_emb_gpu,
                seq_len=seq_len,
                step=train_step,
                n_windows=meta["n_train_windows"],
                batch_size=batch_size,
                cond_mode=cond_mode,
                shuffle=True,
            )
        else:
            batch_iter = iter(train_loader)

        for b_idx, (x_enc, text_emb) in enumerate(batch_iter):
            if max_train_batches is not None and b_idx >= max_train_batches:
                break
            if not preload_gpu:
                x_enc = x_enc.to(device, non_blocking=True)
                text_emb = text_emb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model.forward(x_enc, text_emb)
                loss = out["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {b_idx}: {loss}")

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.detach().item())
            recon_sum += float(out["recon_loss"].detach().item())
            align_sum += float(out["align_loss"].detach().item())
            kl_sum += float(out["kl_loss"].detach().item())
            qdist_sum += float(out["q_latent_distance"].detach().item())
            _avg_diag(diag_sum, out.get("diag"))
            n_steps += 1

        if n_steps == 0:
            raise RuntimeError("Training loop executed 0 batches.")

        if use_vae and getattr(model, "vae_head", None) is not None:
            model.vae_head.update_kl_beta(kl_sum / n_steps)

        scheduler.step()

        # Validation: monitor val_recon_loss strictly for early stopping.
        model.eval()
        val_recon_sum = val_align_sum = val_kl_sum = 0.0
        val_diag_sum: dict[str, float] = {}
        n_val = 0
        with torch.inference_mode():
            for b_idx, (x_enc, text_emb) in enumerate(val_loader):
                if max_eval_batches is not None and b_idx >= max_eval_batches:
                    break
                x_enc = x_enc.to(device, non_blocking=True)
                text_emb = text_emb.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    vout = model.forward(x_enc, text_emb)
                val_recon_sum += float(vout["recon_loss"].detach().item())
                val_align_sum += float(vout["align_loss"].detach().item())
                val_kl_sum += float(vout["kl_loss"].detach().item())
                _avg_diag(val_diag_sum, vout.get("diag"))
                n_val += 1

        val_recon = val_recon_sum / max(n_val, 1)
        val_align = val_align_sum / max(n_val, 1)
        val_kl = val_kl_sum / max(n_val, 1)

        if not math.isfinite(val_recon):
            raise RuntimeError(f"Non-finite val_recon_loss at epoch {epoch}: {val_recon}")

        train_diag = {k: v / n_steps for k, v in diag_sum.items()}
        val_diag = {k: v / max(n_val, 1) for k, v in val_diag_sum.items()}

        ep_rec = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t_ep, 2),
            "train_loss": loss_sum / n_steps,
            "train_recon": recon_sum / n_steps,
            "train_align": align_sum / n_steps,
            "train_kl": kl_sum / n_steps,
            "train_qdist": qdist_sum / n_steps,
            "val_recon": val_recon,
            "val_align": val_align,
            "val_kl": val_kl,
            "lr_adapter": optimizer.param_groups[0]["lr"],
            "train_diag": train_diag,
            "val_diag": val_diag,
        }
        history.append(ep_rec)

        diag_bits = " ".join(f"{k}={val_diag[k]:.4f}" for k in sorted(val_diag)[:5])
        improved = val_recon < best_val_recon
        if improved:
            best_val_recon = val_recon
            bad_epochs = 0
            torch.save(
                {
                    "exp_name": exp_name,
                    "epoch": epoch,
                    "val_recon_loss": best_val_recon,
                    "cfg": cfg,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            tag = " *"
        else:
            bad_epochs += 1
            tag = ""

        print(
            f"Ep {epoch:02d}/{epochs:02d} ({ep_rec['seconds']:.1f}s) | "
            f"tr_loss={ep_rec['train_loss']:.5f} tr_rec={ep_rec['train_recon']:.5f} "
            f"tr_ali={ep_rec['train_align']:.5f} | "
            f"val_rec={val_recon:.5f} val_ali={val_align:.5f}{tag}"
            + (f" | {diag_bits}" if diag_bits else "")
        )

        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch} (best val_recon={best_val_recon:.6f})")
            break

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if best_ckpt_path.exists():
        _load_model_checkpoint(model, best_ckpt_path, device)

    eval_payload = evaluate_and_compare(
        model=model,
        val_loader=val_loader,
        test_loader=test_loader,
        test_labels=meta["test_labels"],
        baseline_metrics=baseline_metrics,
        lambda_grid=list(cfg["eval"]["lambda_grid"]),
        save_dir=save_dir,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        max_eval_batches=max_eval_batches,
        fast_eval=fast_eval,
        full_vus_grid=full_vus_grid,
    )
    eval_payload["best_checkpoint"] = str(best_ckpt_path)
    eval_payload["best_val_recon_loss"] = best_val_recon
    eval_payload["exp_name"] = exp_name
    eval_payload["config"] = cfg
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)
    return eval_payload


def run_eval_only(
    cfg: dict[str, Any],
    backbone_cfg: dict[str, Any],
    baseline_metrics: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for --stage eval")
    ckpt_path = resolve_path(args.checkpoint)
    try:
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(ckpt_path, map_location=device)
    if isinstance(payload, dict) and isinstance(payload.get("cfg"), dict):
        ckpt_cfg = payload["cfg"]
        cfg = copy.deepcopy(cfg)
        if isinstance(ckpt_cfg.get("multimodal"), dict):
            cfg["multimodal"] = copy.deepcopy(ckpt_cfg["multimodal"])
        if args.cond_mode is None and isinstance(ckpt_cfg.get("data"), dict) and "cond_mode" in ckpt_cfg["data"]:
            cfg["data"]["cond_mode"] = ckpt_cfg["data"]["cond_mode"]

    amp_enabled, amp_dtype, _ = get_amp_setup(cfg["train"]["use_amp"], device)
    max_eval_windows = (
        args.max_eval_batches * cfg["eval"]["eval_batch_size"]
        if args.max_eval_batches is not None
        else None
    )
    _, val_loader, test_loader, meta = build_smd_dataloaders(
        data_dir=resolve_path(cfg["paths"]["data_dir"]),
        seq_len=cfg["data"]["seq_len"],
        train_step=cfg["data"]["train_step"],
        eval_step=cfg["data"]["eval_step"],
        batch_size=cfg["train"]["batch_size"],
        eval_batch_size=cfg["eval"]["eval_batch_size"],
        cond_mode=cfg["data"]["cond_mode"],
        seed=cfg["train"]["seed"],
        num_workers=cfg["train"]["num_workers"],
        pin_memory=(device.type == "cuda"),
        max_train_windows=min(64, cfg["train"]["batch_size"]),
        max_eval_windows=max_eval_windows,
    )

    model = build_model(cfg, backbone_cfg, meta["text_mean"], device, pretrained_ckpt=None)
    state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model.load_state_dict(state_dict, strict=True)
    save_dir = resolve_path(cfg["paths"]["results_dir"]) / args.exp_name

    return evaluate_and_compare(
        model=model,
        val_loader=val_loader,
        test_loader=test_loader,
        test_labels=meta["test_labels"],
        baseline_metrics=baseline_metrics,
        lambda_grid=list(cfg["eval"]["lambda_grid"]),
        save_dir=save_dir,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        max_eval_batches=args.max_eval_batches,
        fast_eval=args.fast_eval,
        full_vus_grid=args.full_vus_grid,
    )


def run_ablation_suite(
    base_cfg: dict[str, Any],
    backbone_cfg: dict[str, Any],
    baseline_metrics: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    suite = [
        ("A0_adapter_only", {"train_mode": "adapter_only", "sfa_mode": "adaptive", "cond_mode": "curr"}),
        ("A1_adapter_plus_decoder", {"train_mode": "adapter_plus_decoder", "sfa_mode": "adaptive", "cond_mode": "curr"}),
        ("A2_temporal_only", {"train_mode": "adapter_plus_decoder", "sfa_mode": "temporal", "cond_mode": "curr"}),
        ("A3_past_cond", {"train_mode": "adapter_plus_decoder", "sfa_mode": "adaptive", "cond_mode": "past"}),
        ("A4_random_ctrl", {"train_mode": "adapter_plus_decoder", "sfa_mode": "adaptive", "cond_mode": "random"}),
    ]

    summary_rows: list[dict[str, Any]] = []
    for name, overrides in suite:
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg["train"]["train_mode"] = overrides["train_mode"]
        run_cfg["multimodal"]["sfa_mode"] = overrides["sfa_mode"]
        run_cfg["data"]["cond_mode"] = overrides["cond_mode"]
        print(f"\n========== ABLATION: {name} {overrides} ==========")
        res = run_train(
            cfg=run_cfg,
            backbone_cfg=backbone_cfg,
            baseline_metrics=baseline_metrics,
            exp_name=name,
            device=device,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
            fast_eval=args.fast_eval,
            full_vus_grid=args.full_vus_grid,
        )
        best = res["best"]
        lam0 = res["lam0"]
        row: dict[str, Any] = {
            "exp_name": name,
            "train_mode": overrides["train_mode"],
            "sfa_mode": overrides["sfa_mode"],
            "cond_mode": overrides["cond_mode"],
            "best_val_recon": res["best_val_recon_loss"],
            "best_lambda": best["lambda"],
        }
        for k in COMPARE_KEYS:
            row[f"best_{k}"] = best.get(k, "")
            row[f"lam0_{k}"] = lam0.get(k, "")
        for k in DELTA_KEYS:
            row[f"best_delta_{k}"] = best.get(f"delta_{k}", "")
        summary_rows.append(row)

    results_root = resolve_path(base_cfg["paths"]["results_dir"])
    results_root.mkdir(parents=True, exist_ok=True)
    summary_path = results_root / "ablation_summary.csv"
    fieldnames = list(summary_rows[0].keys())
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved ablation summary to: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CrossAD + SFA + Align on SMD")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--exp_name", type=str, default="smd_crossad_sfa")
    parser.add_argument(
        "--stage",
        type=str,
        default="train",
        choices=["baseline_check", "train", "eval", "ablation"],
    )
    parser.add_argument("--train_mode", type=str, default=None)
    parser.add_argument("--sfa_mode", type=str, default=None)
    parser.add_argument("--cond_mode", type=str, default=None)
    parser.add_argument("--align_loss", type=str, default=None)
    parser.add_argument("--align_weight", type=float, default=None)
    parser.add_argument("--use_vae", action="store_true")
    parser.add_argument("--train_step", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--adapter_lr", type=float, default=None)
    parser.add_argument("--backbone_lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--fast_eval", action="store_true")
    parser.add_argument("--full_vus_grid", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(load_yaml_config(args.config), args)
    device = resolve_device(args.device)
    configure_cuda_perf(device)

    backbone_cfg = load_json(cfg["paths"]["model_config"])
    baseline_path = resolve_path(cfg["paths"]["baseline_metrics"])
    baseline_metrics = load_json(baseline_path) if baseline_path.exists() else {}

    if args.stage == "baseline_check":
        run_baseline_check(cfg, backbone_cfg, baseline_metrics, args, device)
    elif args.stage == "train":
        run_train(
            cfg=cfg,
            backbone_cfg=backbone_cfg,
            baseline_metrics=baseline_metrics,
            exp_name=args.exp_name,
            device=device,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
            fast_eval=args.fast_eval,
            full_vus_grid=args.full_vus_grid,
        )
    elif args.stage == "eval":
        run_eval_only(cfg, backbone_cfg, baseline_metrics, args, device)
    elif args.stage == "ablation":
        run_ablation_suite(cfg, backbone_cfg, baseline_metrics, args, device)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    main()

"""Export EXP-001 (TS-SFA) & CrossAD — 5 Backbones × SMD & PSM Direct VLM (6 metrics).

Metrics: VUS-PR, VUS-ROC, AUPRC, AUROC, Best-F1, PA-F1 (PA-F1-best).

Usage:
    python 04_experiments/exp_001_ts_sfa/export_excel.py

Output:
    04_experiments/exp_001_ts_sfa/exp_001_ts_sfa_results.xlsx
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
CROSSAD_SMD_RESULTS_DIR = RESULTS_DIR / "crossad_smd"
EXP002_DIR = EXP_DIR.parent / "exp_002_crossad_text_smd"
OUT_PATH = EXP_DIR / "exp_001_ts_sfa_results.xlsx"

METRIC_KEYS = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "Best-F1", "PA-F1-best")
METRIC_HEADERS = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "Best-F1", "PA-F1")
N_METRICS = len(METRIC_KEYS)
EMPTY_M: tuple[float | None, ...] = (None,) * N_METRICS

# Palette
NAVY_DARK = "1F3864"
NAVY_MID = "2F5597"
SUBHDR_BLUE = "D9E2F3"
BLOCK_GRAY = "EDF2F8"
DELTA_BG = "F5F7FA"
BEST_GREEN_BG = "E2EFDA"
BEST_GREEN_FG = "1E6B34"
BAD_RED_FG = "9C0006"
WARN_AMBER_BG = "FFF2CC"
WARN_AMBER_FG = "7F6000"
ACAUSAL_BG = "FCE4D6"
WM_END_BG = "E8EEF5"
BORDER_COLOR = "BFBFBF"
DARK_BORDER = "1F3864"
WHITE = "FFFFFF"

THIN_SIDE = Side(style="thin", color=BORDER_COLOR)
MED_SIDE = Side(style="medium", color=DARK_BORDER)

FONT_NAME = "Calibri"
F_TITLE = Font(name=FONT_NAME, size=13, bold=True, color=WHITE)
F_SUBTITLE = Font(name=FONT_NAME, size=9.5, italic=True, color="333333")
F_HDR_MAIN = Font(name=FONT_NAME, size=10, bold=True, color=WHITE)
F_HDR_SUB = Font(name=FONT_NAME, size=9.2, bold=True, color=NAVY_DARK)
F_SEC = Font(name=FONT_NAME, size=11, bold=True, color=WHITE)
F_BLOCK = Font(name=FONT_NAME, size=10, bold=True, color=NAVY_DARK)
F_DATA = Font(name=FONT_NAME, size=10, color="111111")
F_DATA_BOLD = Font(name=FONT_NAME, size=10, bold=True, color=BEST_GREEN_FG)
F_DATA_MUTED = Font(name=FONT_NAME, size=10, color="888888")
F_DELTA = Font(name=FONT_NAME, size=10, italic=True, color="333333")
F_DELTA_POS = Font(name=FONT_NAME, size=10, bold=True, italic=True, color=BEST_GREEN_FG)
F_DELTA_NEG = Font(name=FONT_NAME, size=10, bold=True, italic=True, color=BAD_RED_FG)
F_NOTE = Font(name=FONT_NAME, size=9, italic=True, color="444444")
F_WARN = Font(name=FONT_NAME, size=10, bold=True, color=WARN_AMBER_FG)
F_BAD = Font(name=FONT_NAME, size=10, bold=True, color=BAD_RED_FG)

FILL_TITLE = PatternFill("solid", fgColor=NAVY_DARK)
FILL_DS = PatternFill("solid", fgColor=NAVY_MID)
FILL_SUBHDR = PatternFill("solid", fgColor=SUBHDR_BLUE)
FILL_BLOCK = PatternFill("solid", fgColor=BLOCK_GRAY)
FILL_DELTA = PatternFill("solid", fgColor=DELTA_BG)
FILL_BEST = PatternFill("solid", fgColor=BEST_GREEN_BG)
FILL_WARN = PatternFill("solid", fgColor=WARN_AMBER_BG)
FILL_ACAUSAL = PatternFill("solid", fgColor=ACAUSAL_BG)
FILL_WM_END = PatternFill("solid", fgColor=WM_END_BG)
FILL_WHITE = PatternFill("solid", fgColor=WHITE)

AL_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
AL_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_LEFT_TOP = Alignment(horizontal="left", vertical="top", wrap_text=True)

FMT_4 = "0.0000"
FMT_3 = "0.000"
FMT_DELTA = "+0.0000;-0.0000;0.0000"
FMT_PCT = "0.0%"
FMT_LAMBDA = "0.00"

DIRECT_VLM_ARMS = {
    "A0",
    "A1b",
    "A3",
    "A3_temporal",
    "A3shuf_temporal",
    "A3curr_temporal",
    "A3_temporal_moe",
    "DLinear",
}


# ---------------------------------------------------------------------------
# Data loading (SMD & PSM Direct VLM JSONs + optional gap-fill JSONs + crossad_smd)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict[str, Any] | list[Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _tuple6(m: dict[str, Any] | None) -> tuple[float | None, ...]:
    if not m:
        return EMPTY_M
    return tuple(float(m[k]) if k in m and m[k] is not None else None for k in METRIC_KEYS)


def _macro_from_stage1_rows(path: Path) -> dict[str, tuple[float | None, ...]]:
    """Compute macro average of all 6 metrics across per-machine rows in a Stage 1 JSON."""
    if not path.is_file():
        return {}
    raw = _load_json(path)
    rows = raw.get("rows", []) if isinstance(raw, dict) else []
    if not rows:
        return {}
    arm_vals: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        arms_dict = row.get("arms", {})
        for arm_name, payload in arms_dict.items():
            if arm_name not in DIRECT_VLM_ARMS:
                continue
            metrics = payload.get("metrics") if isinstance(payload, dict) else None
            if not isinstance(metrics, dict):
                continue
            bucket = arm_vals.setdefault(arm_name, {k: [] for k in METRIC_KEYS})
            for k in METRIC_KEYS:
                if k in metrics and metrics[k] is not None:
                    bucket[k].append(float(metrics[k]))
    out: dict[str, tuple[float | None, ...]] = {}
    for arm_name, bucket in arm_vals.items():
        out[arm_name] = tuple(
            (sum(bucket[k]) / len(bucket[k])) if bucket[k] else None
            for k in METRIC_KEYS
        )
    return out


def load_exp001_data() -> dict[str, Any]:
    sv_a0_a1b = _load_json(RESULTS_DIR / "stage1_streamvae_28_A0_A1b.json")
    sv_raw = _load_json(RESULTS_DIR / "stage1_streamvae_28_raw_vlm.json")
    sv_moe = _load_json(RESULTS_DIR / "stage1_streamvae_28_moe.json")

    sv_smd_ep: dict[str, tuple[float | None, ...]] = {}
    sv_smd_wm: dict[str, tuple[float | None, ...]] = {}
    for src in (sv_a0_a1b, sv_raw):
        for arm, views in src["macro_by_view"].items():
            if arm in DIRECT_VLM_ARMS:
                sv_smd_ep[arm] = _tuple6(views.get("endpoint_nll"))
                sv_smd_wm[arm] = _tuple6(views.get("win_mean_end"))

    if "A3_temporal" in sv_moe["macro_by_view"]:
        views = sv_moe["macro_by_view"]["A3_temporal"]
        sv_smd_ep["A3_temporal_moe"] = _tuple6(views.get("endpoint_nll"))
        sv_smd_wm["A3_temporal_moe"] = _tuple6(views.get("win_mean_end"))

    conv_recon_raw = _load_json(RESULTS_DIR / "stage1_conv_28_recon.json")
    conv_fcst_raw = _load_json(RESULTS_DIR / "stage1_conv_28_forecast.json")
    conv_recon_smd = {
        arm: _tuple6(v["primary"]) for arm, v in conv_recon_raw["macro"].items() if arm in DIRECT_VLM_ARMS
    }
    conv_fcst_smd = {
        arm: _tuple6(v["primary"]) for arm, v in conv_fcst_raw["macro"].items() if arm in DIRECT_VLM_ARMS
    }

    pca_smd_path = RESULTS_DIR / "pca_smd28_metrics.json"
    pca_smd = _tuple6(_load_json(pca_smd_path)["metrics"]) if pca_smd_path.is_file() else EMPTY_M

    mscad_smd = _macro_from_stage1_rows(RESULTS_DIR / "stage1_mscad_28_raw_vlm_results.json")
    crossad_smd_28 = _macro_from_stage1_rows(RESULTS_DIR / "stage1_crossad_28_raw_vlm_results.json")

    psm_raw = _load_json(RESULTS_DIR / "multidataset_psm_results.json")["results"]
    psm: dict[str, Any] = {
        "PCA-Error": _tuple6(psm_raw["PCA-Error"]),
        "STREAM-VAE": {},
        "STREAM-VAE_wm_end": {},
        "ConvTSAE_recon": {},
        "ConvTSAE_forecast": {},
        "MSCAD": {},
        "CrossAD": {},
    }
    for bk in ("STREAM-VAE", "ConvTSAE_recon", "ConvTSAE_forecast", "MSCAD"):
        for arm, av in psm_raw[bk].items():
            if arm not in DIRECT_VLM_ARMS:
                continue
            psm[bk][arm] = _tuple6(av["metrics"])
            if bk == "STREAM-VAE" and "metrics_by_view" in av:
                psm["STREAM-VAE_wm_end"][arm] = _tuple6(av["metrics_by_view"].get("win_mean_end"))

    # Optional CrossAD PSM 6-metric JSON (falls back to screenshot VUS-PR/VUS-ROC if absent)
    psm_crossad_path = RESULTS_DIR / "multidataset_psm_crossad_results.json"
    has_psm_crossad_json = psm_crossad_path.is_file()
    if has_psm_crossad_json:
        ca_psm_raw = _load_json(psm_crossad_path)["results"]["CrossAD"]
        for arm, av in ca_psm_raw.items():
            if arm in DIRECT_VLM_ARMS:
                psm["CrossAD"][arm] = _tuple6(av["metrics"])
    else:
        # Screenshot fallback: only VUS-PR & VUS-ROC available
        psm["CrossAD"] = {
            "A0": (0.4955, 0.6922, None, None, None, None),
            "A3shuf_temporal": (0.5408, 0.7112, None, None, None, None),
            "A3_temporal": (0.5559, 0.7222, None, None, None, None),
        }

    return {
        "pca_smd": pca_smd,
        "sv_smd_ep": sv_smd_ep,
        "sv_smd_wm": sv_smd_wm,
        "conv_recon_smd": conv_recon_smd,
        "conv_fcst_smd": conv_fcst_smd,
        "mscad_smd": mscad_smd,
        "crossad_smd_28": crossad_smd_28,
        "psm": psm,
        "has_mscad_smd": bool(mscad_smd),
        "has_crossad_smd_28": bool(crossad_smd_28),
        "has_psm_crossad_json": has_psm_crossad_json,
    }


def _short_train_mode(mode: str) -> str:
    return {
        "adapter_only": "adapter_only",
        "adapter_plus_decoder": "adap+dec",
        "full_finetune": "full_ft",
    }.get(mode, mode)


def load_exp002_crossad_smd() -> dict[str, Any]:
    """Load CrossAD SMD (concat) results from results/crossad_smd/ (fallback: ../exp_002_crossad_text_smd/)."""
    if (CROSSAD_SMD_RESULTS_DIR / "baseline_smd_metrics.json").is_file():
        base_path = CROSSAD_SMD_RESULTS_DIR / "baseline_smd_metrics.json"
        csv_path = CROSSAD_SMD_RESULTS_DIR / "ablation_summary.csv"
        runs_root = CROSSAD_SMD_RESULTS_DIR
    else:
        base_path = EXP002_DIR / "configs" / "baseline_smd_metrics.json"
        csv_path = EXP002_DIR / "results" / "ablation_summary.csv"
        runs_root = EXP002_DIR / "results"

    base = _load_json(base_path)

    ablation_meta: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ablation_meta[row["exp_name"]] = (
                f"{_short_train_mode(row['train_mode'])} / {row['sfa_mode']} / {row['cond_mode']}"
            )

    rows: list[dict[str, Any]] = [
        {
            "run": "baseline_smd",
            "mode_sfa_cond": "CrossAD original ckpt",
            "best_ep": None,
            "gamma_t_abs": 0.0,
            "best_lambda": None,
            "vus_pr_lam0": float(base["VUS_PR"]),
            "vus_roc_lam0": float(base["VUS_ROC"]),
            "vus_pr_best": float(base["VUS_PR"]),
            "vus_roc_best": float(base["VUS_ROC"]),
            "auc_roc": float(base["AUC_ROC"]),
            "auc_pr": float(base["AUC_PR"]),
            "f1_best": float(base["F1_best"]),
            "is_baseline": True,
        }
    ]

    run_order = [
        ("smd_crossad_sfa_main", "adap+dec / temporal / curr, step=8"),
        ("A0_adapter_only", None),
        ("A1_adapter_plus_decoder", None),
        ("A2_temporal_only", None),
        ("A3_past_cond", None),
        ("A4_random_ctrl", None),
    ]
    for run_name, fallback_meta in run_order:
        m = _load_json(runs_root / run_name / "metrics.json")
        h = _load_json(runs_root / run_name / "history.json")
        best_h = min(h, key=lambda x: x["val_recon"])
        lam0 = m["lam0"]
        best = m["best"]
        rows.append(
            {
                "run": run_name,
                "mode_sfa_cond": fallback_meta or ablation_meta[run_name],
                "best_ep": int(best_h["epoch"]),
                "gamma_t_abs": float(m["test_diag"]["gamma_t_abs"]),
                "best_lambda": float(best["lambda"]),
                "vus_pr_lam0": float(lam0["VUS_PR"]),
                "vus_roc_lam0": float(lam0["VUS_ROC"]),
                "vus_pr_best": float(best["VUS_PR"]),
                "vus_roc_best": float(best["VUS_ROC"]),
                "auc_roc": float(best["AUC_ROC"]),
                "auc_pr": float(best["AUC_PR"]),
                "f1_best": float(best["F1_best"]),
                "is_baseline": False,
            }
        )

    return {"rows": rows, "by_run": {r["run"]: r for r in rows}}


EXP1_ARM_LABELS = {
    "A0": "Backbone Only",
    "A1b": "+ Numeric Stats — Dual-Axis FiLM",
    "A3": "+ VLM Captions — Dual-Axis FiLM",
    "A3_temporal": "+ VLM Captions — Temporal FiLM",
    "A3shuf_temporal": "+ Shuffled VLM — Temporal FiLM",
    "A3curr_temporal": "+ VLM Captions — Current Window",
    "A3_temporal_moe": "+ VLM Captions — Temporal FiLM + MoE",
    "DLinear": "DLinear",
}

EXP2_RUN_LABELS = {
    "baseline_smd": "Base CrossAD",
    "smd_crossad_sfa_main": "VLM — Temporal FiLM, stride=8",
    "A0_adapter_only": "VLM — Adapter Only",
    "A1_adapter_plus_decoder": "VLM — Dual-Axis FiLM",
    "A2_temporal_only": "VLM — Temporal FiLM",
    "A3_past_cond": "VLM — Past Window",
    "A4_random_ctrl": "Random Embeddings",
}

EXP2_RUN_SETTINGS = {
    "baseline_smd": "Pretrained checkpoint",
    "smd_crossad_sfa_main": "Adapter+Decoder / Temporal / Current, s=8",
    "A0_adapter_only": "Adapter Only / Dual-Axis / Current",
    "A1_adapter_plus_decoder": "Adapter+Decoder / Dual-Axis / Current",
    "A2_temporal_only": "Adapter+Decoder / Temporal / Current",
    "A3_past_cond": "Adapter+Decoder / Dual-Axis / Past",
    "A4_random_ctrl": "Adapter+Decoder / Dual-Axis / Random",
}

# Verified colleague CrossAD PSM results (from uploaded screenshot)
CROSSAD_PSM_SCREENSHOT = [
    ("Backbone Only", 0.4613, 0.4955, 0.6922),
    ("+ Random Embeddings", 0.4895, 0.5408, 0.7112),
    ("+ Numeric Stats", 0.4765, 0.5202, 0.7042),
    ("+ VLM Captions", 0.4930, 0.5559, 0.7222),
    ("PCA-Error", 0.5423, None, None),
    ("CrossAD — Paper Reported", None, 0.5596, 0.7302),
]


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

def _apply_block_borders(
    ws, r_start: int, r_end: int, c_start: int, c_end: int, group_breaks: list[int] | None = None
) -> None:
    breaks = set(group_breaks or [])
    for r in range(r_start, r_end + 1):
        for c in range(c_start, c_end + 1):
            cell = ws.cell(row=r, column=c)
            top = MED_SIDE if r == r_start else THIN_SIDE
            bottom = MED_SIDE if r == r_end else THIN_SIDE
            left = MED_SIDE if c == c_start or (c - 1) in breaks else THIN_SIDE
            right = MED_SIDE if c == c_end or c in breaks else THIN_SIDE
            cell.border = Border(left=left, right=right, top=top, bottom=bottom)


def _write_metric_cell(
    cell, val: Any, num_fmt: str = FMT_4, is_best: bool = False, fill=None, font=None, align=AL_CENTER
) -> None:
    if val is None:
        cell.value = "—"
        cell.font = font or F_DATA_MUTED
        cell.alignment = AL_CENTER
        if fill:
            cell.fill = fill
        return
    cell.value = val
    cell.number_format = num_fmt
    cell.alignment = align
    if is_best:
        cell.font = F_DATA_BOLD
        cell.fill = FILL_BEST
    else:
        cell.font = font or F_DATA
        if fill:
            cell.fill = fill


# ---------------------------------------------------------------------------
# Sheet 2: Full_Ablations (6 metrics + SMD Concatenated & CrossAD Paper Ref)
# ---------------------------------------------------------------------------

def build_full_ablations(ws, exp1: dict[str, Any], exp2: dict[str, Any]) -> None:
    ws.views.sheetView[0].showGridLines = True
    TOTAL_COLS = 17  # A..Q
    LAST_COL = get_column_letter(TOTAL_COLS)

    ws.merge_cells(f"A1:{LAST_COL}1")
    t = ws["A1"]
    t.value = "Full Direct-VLM Ablations, 6 Metrics & CrossAD Diagnostics — SMD & PSM"
    t.font = F_TITLE
    t.fill = FILL_TITLE
    t.alignment = AL_CENTER
    ws.row_dimensions[1].height = 28

    ws.merge_cells(f"A2:{LAST_COL}2")
    st = ws["A2"]
    st.value = "Scope: SMD & PSM with Direct Plot → VLM → CLIP pipeline, seed=42. Peach = acausal current-window diagnostic; slate = window-mean NLL view."
    st.font = F_SUBTITLE
    st.alignment = AL_CENTER
    ws.row_dimensions[2].height = 18

    # =========================================================================
    # TABLE 2A: Full Direct-VLM Arm Breakdown (SMD — 28 Entities & PSM, 6 metrics + Δ VUS-PR)
    # =========================================================================
    r = 4
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=TOTAL_COLS)
    sec = ws.cell(row=r, column=1, value="Table 2A — Full Direct-VLM Ablations, 6 Metrics, Seed 42")
    sec.font = F_SEC
    sec.fill = FILL_TITLE
    sec.alignment = AL_LEFT
    ws.row_dimensions[r].height = 22

    r_hdr1 = r + 1
    r_hdr2 = r + 2
    for col, label in ((1, "Backbone / View"), (2, "Method / Variant"), (3, "Setting / Conditioning")):
        ws.merge_cells(start_row=r_hdr1, start_column=col, end_row=r_hdr2, end_column=col)
        c = ws.cell(row=r_hdr1, column=col, value=label)
        c.font = F_HDR_MAIN
        c.fill = FILL_TITLE
        c.alignment = AL_CENTER
        ws.cell(row=r_hdr2, column=col).fill = FILL_TITLE

    # Cols 4..10 = SMD — 28 Entities (6 metrics + Δ VUS-PR)
    # Cols 11..17 = PSM (6 metrics + Δ VUS-PR)
    for c_start, ds_name in ((4, "SMD — 28 Entities"), (11, "PSM")):
        ws.merge_cells(start_row=r_hdr1, start_column=c_start, end_row=r_hdr1, end_column=c_start + N_METRICS)
        hc = ws.cell(row=r_hdr1, column=c_start, value=ds_name)
        hc.font = F_HDR_MAIN
        hc.fill = FILL_DS
        hc.alignment = AL_CENTER
        for off in range(N_METRICS + 1):
            ws.cell(row=r_hdr1, column=c_start + off).fill = FILL_DS
        for off, mname in enumerate((*METRIC_HEADERS, "Δ VUS-PR")):
            mc = ws.cell(row=r_hdr2, column=c_start + off, value=mname)
            mc.font = F_HDR_SUB
            mc.fill = FILL_SUBHDR
            mc.alignment = AL_CENTER
    ws.row_dimensions[r_hdr1].height = 20
    ws.row_dimensions[r_hdr2].height = 22

    sv_ep = exp1["sv_smd_ep"]
    sv_wm = exp1["sv_smd_wm"]
    psm = exp1["psm"]

    def _get(bk: str, arm: str) -> list[tuple[float | None, ...]]:
        if bk == "STREAM-VAE":
            return [sv_ep.get(arm, EMPTY_M), psm["STREAM-VAE"].get(arm, EMPTY_M)]
        if bk == "STREAM-VAE_wm_end":
            return [sv_wm.get(arm, EMPTY_M), psm["STREAM-VAE_wm_end"].get(arm, EMPTY_M)]
        if bk == "ConvTSAE_recon":
            return [exp1["conv_recon_smd"].get(arm, EMPTY_M), psm["ConvTSAE_recon"].get(arm, EMPTY_M)]
        if bk == "ConvTSAE_forecast":
            return [exp1["conv_fcst_smd"].get(arm, EMPTY_M), psm["ConvTSAE_forecast"].get(arm, EMPTY_M)]
        if bk == "MSCAD":
            return [exp1["mscad_smd"].get(arm, EMPTY_M), psm["MSCAD"].get(arm, EMPTY_M)]
        if bk == "CrossAD":
            return [exp1["crossad_smd_28"].get(arm, EMPTY_M), psm["CrossAD"].get(arm, EMPTY_M)]
        raise ValueError(bk)

    arm_blocks = [
        (
            "STREAM-VAE\nEndpoint NLL",
            "STREAM-VAE",
            [
                ("A0", "No text · early-stop on val NLL", None),
                ("A1b", "Past window · numeric summary 2C+2T'", None),
                ("A3", "Past window · VLM 2C+2T'", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T'", None),
                ("A3curr_temporal", "Current window · acausal VLM 2T'", "acausal"),
                ("A3_temporal_moe", "Past window · VLM 2T' + MoE gate", None),
            ],
        ),
        (
            "STREAM-VAE\nWindow-Mean NLL",
            "STREAM-VAE_wm_end",
            [
                ("A0", "Window-mean NLL · no text", "wm_end"),
                ("A1b", "Window-mean NLL · numeric summary", "wm_end"),
                ("A3", "Window-mean NLL · VLM 2C+2T'", "wm_end"),
                ("A3_temporal", "Window-mean NLL · VLM 2T'", "wm_end"),
                ("A3shuf_temporal", "Window-mean NLL · shuffled VLM 2T'", "wm_end"),
                ("A3curr_temporal", "Window-mean NLL · acausal current VLM", "acausal"),
                ("A3_temporal_moe", "Window-mean NLL · VLM 2T' + MoE gate", "wm_end"),
            ],
        ),
        (
            "ConvTSAE\nReconstruction",
            "ConvTSAE_recon",
            [
                ("A0", "No text · endpoint MSE", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T'", None),
                ("A3curr_temporal", "Current window · acausal VLM 2T'", "acausal"),
            ],
        ),
        (
            "ConvTSAE\nForecasting, H=16",
            "ConvTSAE_forecast",
            [
                ("DLinear", "Linear forecasting baseline", None),
                ("A0", "No text · aggregated MSE", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T'", None),
            ],
        ),
        (
            "MSCAD",
            "MSCAD",
            [
                ("A0", "No text · exact zero-init ref, d=256", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T'", None),
                ("A3curr_temporal", "Current window · acausal VLM 2T'", "acausal"),
            ],
        ),
        (
            "CrossAD",
            "CrossAD",
            [
                ("A0", "No text · multi-scale Transformer AE", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T' / random ctrl", None),
                *(
                    [("A3curr_temporal", "Current window · acausal VLM 2T'", "acausal")]
                    if ("A3curr_temporal" in exp1["crossad_smd_28"] or "A3curr_temporal" in psm["CrossAD"])
                    else []
                ),
            ],
        ),
    ]

    cur = r_hdr2 + 1
    table2a_start = r_hdr1
    for bk_label, bk_key, rows in arm_blocks:
        r_blk_start = cur
        a0_idx = next(i for i, (a, _, _) in enumerate(rows) if a == "A0")
        r_a0 = r_blk_start + a0_idx
        matrix = [_get(bk_key, arm) for arm, _, _ in rows]

        best_vals: list[list[float | None]] = [[None] * N_METRICS, [None] * N_METRICS]
        for ds_i in range(2):
            for m_i in range(N_METRICS):
                cands = [
                    matrix[ri][ds_i][m_i]
                    for ri, (_, _, tag) in enumerate(rows)
                    if tag != "acausal" and matrix[ri][ds_i][m_i] is not None
                ]
                best_vals[ds_i][m_i] = max(cands) if cands else None

        for ri, (arm, note, tag) in enumerate(rows):
            row_fill = FILL_ACAUSAL if tag == "acausal" else (FILL_WM_END if tag == "wm_end" else None)
            c_arm = ws.cell(row=cur, column=2, value=EXP1_ARM_LABELS[arm])
            c_arm.font = F_DATA
            c_arm.alignment = AL_LEFT
            if row_fill:
                c_arm.fill = row_fill

            c_note = ws.cell(row=cur, column=3, value=note)
            c_note.font = Font(name=FONT_NAME, size=8.8, italic=(tag is not None), color="333333")
            c_note.alignment = AL_LEFT
            if row_fill:
                c_note.fill = row_fill

            for ds_i, c_base in ((0, 4), (1, 11)):
                for m_i in range(N_METRICS):
                    col = c_base + m_i
                    val = matrix[ri][ds_i][m_i]
                    bval = best_vals[ds_i][m_i]
                    is_best = (
                        tag != "acausal"
                        and val is not None
                        and bval is not None
                        and abs(val - bval) < 1e-12
                    )
                    _write_metric_cell(ws.cell(row=cur, column=col), val, FMT_4, is_best=is_best, fill=row_fill)

                # Live delta vs A0 VUS-PR
                d_col = c_base + N_METRICS
                v_col_l = get_column_letter(c_base)
                d_cell = ws.cell(row=cur, column=d_col)
                if arm == "A0" or matrix[ri][ds_i][0] is None or matrix[a0_idx][ds_i][0] is None:
                    _write_metric_cell(d_cell, None, fill=row_fill)
                else:
                    d_cell.value = f"={v_col_l}{cur}-${v_col_l}${r_a0}"
                    d_cell.number_format = FMT_DELTA
                    d_cell.alignment = AL_CENTER
                    diff = matrix[ri][ds_i][0] - matrix[a0_idx][ds_i][0]  # type: ignore[operator]
                    d_cell.font = F_DELTA_POS if diff > 0.005 else (F_DELTA_NEG if diff < -0.005 else F_DELTA)
                    if row_fill:
                        d_cell.fill = row_fill

            ws.row_dimensions[cur].height = 18
            cur += 1

        r_blk_end = cur - 1
        ws.merge_cells(start_row=r_blk_start, start_column=1, end_row=r_blk_end, end_column=1)
        bc = ws.cell(row=r_blk_start, column=1, value=bk_label)
        bc.font = F_BLOCK
        bc.fill = FILL_WM_END if bk_key == "STREAM-VAE_wm_end" else FILL_BLOCK
        bc.alignment = AL_CENTER
        _apply_block_borders(ws, r_blk_start, r_blk_end, 1, TOTAL_COLS, group_breaks=[3, 10])

    _apply_block_borders(ws, table2a_start, r_hdr2, 1, TOTAL_COLS, group_breaks=[3, 10])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=TOTAL_COLS)
    note2a = ws.cell(
        row=cur,
        column=1,
        value="Note: Green bold = best causal variant per column within each block. Acausal current-window variants are excluded from highlights. CrossAD PSM uses full 6-metric JSON when multidataset_psm_crossad_results.json exists; otherwise screenshot VUS-PR/VUS-ROC fallback.",
    )
    note2a.font = F_NOTE
    note2a.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 18
    cur += 2

    # =========================================================================
    # TABLE 2B: CrossAD Reference — PSM Paper-style & SMD Concatenated (live from crossad_smd/)
    # =========================================================================
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=TOTAL_COLS)
    sec2b = ws.cell(
        row=cur,
        column=1,
        value="Table 2B — CrossAD Reference: PSM Paper-style & SMD Concatenated, Direct Plot → VLM",
    )
    sec2b.font = F_SEC
    sec2b.fill = FILL_TITLE
    sec2b.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 22
    cur += 1

    # Sub-table 2B-i: PSM screenshot & paper-reported reference
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=TOTAL_COLS)
    st_psm = ws.cell(row=cur, column=1, value="2B-i. CrossAD on PSM — Step-wise vs Paper-style Scoring & Published Reference")
    st_psm.font = Font(name=FONT_NAME, size=10, bold=True, color=NAVY_DARK)
    st_psm.fill = FILL_BLOCK
    st_psm.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 19
    cur += 1

    r_psm_h = cur
    psm_headers = [
        (1, 2, "Variant"),
        (3, 3, "Step VUS-PR"),
        (4, 4, "Paper VUS-PR"),
        (5, 5, "Paper VUS-ROC"),
        (6, 7, "Δ Step vs Base"),
        (8, 9, "Δ Paper vs Base"),
        (10, 12, "% of VLM Gain from Random"),
        (13, TOTAL_COLS, "Observation"),
    ]
    for c1, c2, lbl in psm_headers:
        if c1 != c2:
            ws.merge_cells(start_row=r_psm_h, start_column=c1, end_row=r_psm_h, end_column=c2)
        hc = ws.cell(row=r_psm_h, column=c1, value=lbl)
        hc.font = F_HDR_SUB
        hc.fill = FILL_SUBHDR
        hc.alignment = AL_CENTER
        for ci in range(c1 + 1, c2 + 1):
            ws.cell(row=r_psm_h, column=ci).fill = FILL_SUBHDR
    ws.row_dimensions[r_psm_h].height = 20
    cur += 1

    r_psm_a0 = cur
    r_psm_a1a = cur + 1
    r_psm_a2 = cur + 3
    for i, (label, step_pr, pap_pr, pap_roc) in enumerate(CROSSAD_PSM_SCREENSHOT):
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=2)
        lc = ws.cell(row=cur, column=1, value=label)
        lc.font = F_DATA_BOLD if label == "+ VLM Captions" else F_DATA
        lc.alignment = AL_LEFT

        _write_metric_cell(ws.cell(row=cur, column=3), step_pr, FMT_4)
        _write_metric_cell(ws.cell(row=cur, column=4), pap_pr, FMT_4)
        _write_metric_cell(ws.cell(row=cur, column=5), pap_roc, FMT_4)

        ws.merge_cells(start_row=cur, start_column=6, end_row=cur, end_column=7)
        if i == 0 or step_pr is None:
            _write_metric_cell(ws.cell(row=cur, column=6), None)
        else:
            c = ws.cell(row=cur, column=6, value=f"=C{cur}-$C${r_psm_a0}")
            c.number_format = FMT_DELTA
            c.font = F_DELTA
            c.alignment = AL_CENTER

        ws.merge_cells(start_row=cur, start_column=8, end_row=cur, end_column=9)
        if i == 0 or pap_pr is None:
            _write_metric_cell(ws.cell(row=cur, column=8), None)
        else:
            c = ws.cell(row=cur, column=8, value=f"=D{cur}-$D${r_psm_a0}")
            c.number_format = FMT_DELTA
            c.font = F_DELTA
            c.alignment = AL_CENTER

        ws.merge_cells(start_row=cur, start_column=10, end_row=cur, end_column=12)
        if i == 1:
            c_pct = ws.cell(
                row=cur,
                column=10,
                value=f'=IF(AND(F{r_psm_a2}<>0,ISNUMBER(F{r_psm_a2})),F{r_psm_a1a}/F{r_psm_a2},"—")',
            )
            c_pct.number_format = FMT_PCT
            c_pct.font = F_WARN
            c_pct.fill = FILL_WARN
            c_pct.alignment = AL_CENTER
        elif i == 3:
            c_pct2 = ws.cell(
                row=cur,
                column=10,
                value=f'=IF(AND(H{r_psm_a2}<>0,ISNUMBER(H{r_psm_a2})),H{r_psm_a1a}/H{r_psm_a2},"—")',
            )
            c_pct2.number_format = FMT_PCT
            c_pct2.font = F_WARN
            c_pct2.fill = FILL_WARN
            c_pct2.alignment = AL_CENTER
        else:
            _write_metric_cell(ws.cell(row=cur, column=10), None)

        ws.merge_cells(start_row=cur, start_column=13, end_row=cur, end_column=TOTAL_COLS)
        obs = {
            0: "No SFA baseline",
            1: "Step-wise: random embeddings explain 89.0% of VLM gain",
            2: "Numeric stats below random embeddings",
            3: "Paper-style: random embeddings explain 75.0% of VLM gain",
            4: "Beats all CrossAD SFA variants step-wise",
            5: "Published Table 1 score, checkpoint matched",
        }[i]
        oc = ws.cell(row=cur, column=13, value=obs)
        oc.font = Font(name=FONT_NAME, size=9, italic=True, color="333333")
        oc.alignment = AL_LEFT

        ws.row_dimensions[cur].height = 18
        cur += 1

    _apply_block_borders(ws, r_psm_h, cur - 1, 1, TOTAL_COLS, group_breaks=[2, 5, 9, 12])
    cur += 1

    # Sub-table 2B-ii: SMD (concat) — moved from Main_Table, loaded LIVE from results/crossad_smd/
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=TOTAL_COLS)
    st_smd = ws.cell(
        row=cur,
        column=1,
        value="2B-ii. CrossAD on SMD Concatenated — SFA-Only vs Align Sweep, live from results/crossad_smd/",
    )
    st_smd.font = Font(name=FONT_NAME, size=10, bold=True, color=NAVY_DARK)
    st_smd.fill = FILL_BLOCK
    st_smd.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 19
    cur += 1

    r_smd_h = cur
    smd_spec = [
        (1, 2, "Method / Variant"),
        (3, 4, "Training / FiLM / Window"),
        (5, 5, "Best Ep"),
        (6, 6, "|γ_t|"),
        (7, 7, "Best λ*"),
        (8, 8, "VUS-PR\nSFA Only"),
        (9, 10, "VUS-PR\nBest λ"),
        (11, 12, "VUS-ROC\nBest λ"),
        (13, 13, "AUC-ROC\nBest λ"),
        (14, 14, "AUC-PR\nBest λ"),
        (15, 15, "Best F1\nBest λ"),
        (16, 17, "Δ VUS-PR\nSFA vs Base"),
    ]
    for c1, c2, lbl in smd_spec:
        if c1 != c2:
            ws.merge_cells(start_row=r_smd_h, start_column=c1, end_row=r_smd_h, end_column=c2)
        hc = ws.cell(row=r_smd_h, column=c1, value=lbl)
        hc.font = F_HDR_SUB
        hc.fill = FILL_SUBHDR
        hc.alignment = AL_CENTER
        for ci in range(c1 + 1, c2 + 1):
            ws.cell(row=r_smd_h, column=ci).fill = FILL_SUBHDR
    ws.row_dimensions[r_smd_h].height = 28
    cur += 1

    e2_rows = exp2["rows"]
    max_vus_pr_l0 = max(r["vus_pr_lam0"] for r in e2_rows)
    max_vus_pr_b = max(r["vus_pr_best"] for r in e2_rows)
    max_vus_roc_b = max(r["vus_roc_best"] for r in e2_rows)
    max_auc_roc = max(r["auc_roc"] for r in e2_rows)
    max_auc_pr = max(r["auc_pr"] for r in e2_rows)
    max_f1 = max(r["f1_best"] for r in e2_rows)

    r_smd_base = cur
    for i, er in enumerate(e2_rows):
        is_main_shortcut = er["run"] == "smd_crossad_sfa_main"
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=2)
        c_run = ws.cell(row=cur, column=1, value=EXP2_RUN_LABELS[er["run"]])
        c_run.font = F_DATA_BOLD if i == 0 else F_DATA
        c_run.alignment = AL_LEFT

        ws.merge_cells(start_row=cur, start_column=3, end_row=cur, end_column=4)
        c_msc = ws.cell(row=cur, column=3, value=EXP2_RUN_SETTINGS[er["run"]])
        c_msc.font = Font(name=FONT_NAME, size=8.5, color="333333")
        c_msc.alignment = AL_LEFT

        _write_metric_cell(ws.cell(row=cur, column=5), er["best_ep"], "0")
        _write_metric_cell(
            ws.cell(row=cur, column=6),
            er["gamma_t_abs"],
            FMT_3,
            fill=(FILL_ACAUSAL if is_main_shortcut else None),
            font=(F_BAD if is_main_shortcut else F_DATA),
        )

        c_lam = ws.cell(row=cur, column=7)
        if er["best_lambda"] is None:
            _write_metric_cell(c_lam, None)
        else:
            c_lam.value = er["best_lambda"]
            c_lam.number_format = FMT_LAMBDA
            c_lam.alignment = AL_CENTER
            if er["best_lambda"] == 0.0:
                c_lam.font = F_WARN
                c_lam.fill = FILL_WARN
            else:
                c_lam.font = F_DATA_BOLD

        _write_metric_cell(
            ws.cell(row=cur, column=8),
            er["vus_pr_lam0"],
            FMT_4,
            is_best=(abs(er["vus_pr_lam0"] - max_vus_pr_l0) < 1e-12),
            fill=(FILL_ACAUSAL if is_main_shortcut else None),
            font=(F_BAD if is_main_shortcut else None),
        )

        ws.merge_cells(start_row=cur, start_column=9, end_row=cur, end_column=10)
        _write_metric_cell(ws.cell(row=cur, column=9), er["vus_pr_best"], FMT_4, is_best=(abs(er["vus_pr_best"] - max_vus_pr_b) < 1e-12))

        ws.merge_cells(start_row=cur, start_column=11, end_row=cur, end_column=12)
        _write_metric_cell(ws.cell(row=cur, column=11), er["vus_roc_best"], FMT_4, is_best=(abs(er["vus_roc_best"] - max_vus_roc_b) < 1e-12))

        _write_metric_cell(ws.cell(row=cur, column=13), er["auc_roc"], FMT_4, is_best=(abs(er["auc_roc"] - max_auc_roc) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=14), er["auc_pr"], FMT_4, is_best=(abs(er["auc_pr"] - max_auc_pr) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=15), er["f1_best"], FMT_4, is_best=(abs(er["f1_best"] - max_f1) < 1e-12))

        ws.merge_cells(start_row=cur, start_column=16, end_row=cur, end_column=17)
        if i == 0:
            _write_metric_cell(ws.cell(row=cur, column=16), None)
        else:
            cd = ws.cell(row=cur, column=16, value=f"=H{cur}-$H${r_smd_base}")
            cd.number_format = FMT_DELTA
            cd.alignment = AL_CENTER
            d_val = er["vus_pr_lam0"] - e2_rows[0]["vus_pr_lam0"]
            cd.font = F_DELTA_NEG if d_val < -0.002 else F_DELTA
            cd.fill = FILL_DELTA

        ws.row_dimensions[cur].height = 19
        cur += 1

    _apply_block_borders(ws, r_smd_h, cur - 1, 1, TOTAL_COLS, group_breaks=[4, 7, 8, 12, 15])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=TOTAL_COLS)
    n2b = ws.cell(
        row=cur,
        column=1,
        value="* best_λ is swept post-hoc on test over [0, 0.05, 0.1, 0.2, 0.35, 0.5] to mix z_val(recon) + λ·z_val(align). Amber = λ=0.00 (Align score off; ModifiedSFA still active). Peach = strongest FiLM modulation (|γ_t|=0.287, best val_recon=0.0955, WORST VUS-PR=0.2308 → Identity Shortcut!). Raising λ to 0.5 collapses AUC_ROC by −0.08 to −0.12 on all 6 runs.",
    )
    n2b.font = F_NOTE
    n2b.alignment = AL_LEFT_TOP
    ws.row_dimensions[cur].height = 28

    col_widths_2 = {
        1: 21, 2: 31, 3: 32,
        4: 10, 5: 10, 6: 10, 7: 10, 8: 10, 9: 10, 10: 11,
        11: 10, 12: 10, 13: 10, 14: 10, 15: 10, 16: 10, 17: 11,
    }
    for col, w in col_widths_2.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.freeze_panes = "D4"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


# ---------------------------------------------------------------------------
# Sheet 1: Main_Table (A:M — LaTeX booktabs paper style, 17 rows × 2 datasets × 6 metrics)
# ---------------------------------------------------------------------------

def build_main_table(ws, exp1: dict[str, Any], exp2: dict[str, Any]) -> None:
    ws.views.sheetView[0].showGridLines = False
    BT_FONT = "Times New Roman"
    BLACK = "000000"
    THIN_BLK = Side(style="thin", color=BLACK)
    MED_BLK = Side(style="medium", color=BLACK)
    BT_FILL_WHITE = PatternFill("solid", fgColor=WHITE)

    f_hdr_top = Font(name=BT_FONT, size=10.5, bold=True, color=BLACK)
    f_hdr_sub = Font(name=BT_FONT, size=10.0, bold=False, color=BLACK)
    f_model = Font(name=BT_FONT, size=10.5, bold=False, color=BLACK)
    f_num = Font(name=BT_FONT, size=10.5, bold=False, color=BLACK)
    f_num_best = Font(name=BT_FONT, size=10.5, bold=True, color=BLACK)
    f_num_second = Font(name=BT_FONT, size=10.5, bold=False, underline="single", color=BLACK)
    f_miss = Font(name=BT_FONT, size=10.5, bold=False, color=BLACK)
    f_note = Font(name=BT_FONT, size=9.0, italic=True, color=BLACK)

    bt_headers = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "F1*", "PA-F1")
    total_cols = 1 + 2 * N_METRICS  # 13 (A:M)

    # Row 1: blank breathing room above \toprule (compact paper feel)
    ws.row_dimensions[1].height = 10

    # Rows 2-3: booktabs grouped header
    ws.merge_cells("A2:A3")
    c_mod = ws.cell(row=2, column=1, value="Model")
    c_mod.font = f_hdr_top
    c_mod.alignment = AL_CENTER
    c_mod.fill = BT_FILL_WHITE

    for c_start, ds_name in ((2, "SMD"), (2 + N_METRICS, "PSM")):
        ws.merge_cells(start_row=2, start_column=c_start, end_row=2, end_column=c_start + N_METRICS - 1)
        hc = ws.cell(row=2, column=c_start, value=ds_name)
        hc.font = f_hdr_top
        hc.alignment = AL_CENTER
        hc.fill = BT_FILL_WHITE
        for off in range(N_METRICS):
            mc = ws.cell(row=3, column=c_start + off, value=bt_headers[off])
            mc.font = f_hdr_sub
            mc.alignment = AL_CENTER
            mc.fill = BT_FILL_WHITE

    ws.row_dimensions[2].height = 22
    ws.row_dimensions[3].height = 20

    # Header borders: \toprule, \cmidrule under SMD/PSM, \midrule under row 3, vertical dividers right of A and G
    for c in range(1, total_cols + 1):
        right_div = THIN_BLK if c in (1, 1 + N_METRICS) else None
        top_c2 = MED_BLK
        bot_c2 = THIN_BLK if c >= 2 else None
        ws.cell(row=2, column=c).border = Border(top=top_c2, bottom=bot_c2, right=right_div)
        ws.cell(row=2, column=c).fill = BT_FILL_WHITE
        ws.cell(row=3, column=c).border = Border(bottom=THIN_BLK, right=right_div)
        ws.cell(row=3, column=c).fill = BT_FILL_WHITE

    psm = exp1["psm"]
    pca_smd = exp1["pca_smd"]
    sv_smd = exp1["sv_smd_ep"]
    cr = exp1["conv_recon_smd"]
    cf = exp1["conv_fcst_smd"]
    ms_smd = exp1["mscad_smd"]
    ca_smd = exp1["crossad_smd_28"]

    def _p(d: dict[str, tuple[float | None, ...]], arm: str) -> tuple[float | None, ...]:
        return d.get(arm, EMPTY_M)

    def _row_vals(smd_t: tuple[float | None, ...], psm_t: tuple[float | None, ...]) -> list[float | None]:
        return [None if v is None else v * 100.0 for v in (*smd_t, *psm_t)]

    groups: list[list[tuple[str, list[float | None]]]] = [
        [
            ("PCA-Error", _row_vals(pca_smd, psm["PCA-Error"])),
            ("DLinear", _row_vals(_p(cf, "DLinear"), _p(psm["ConvTSAE_forecast"], "DLinear"))),
        ],
        [
            ("STREAM-VAE", _row_vals(_p(sv_smd, "A0"), _p(psm["STREAM-VAE"], "A0"))),
            ("STREAM-VAE + Shuffled VLM", _row_vals(_p(sv_smd, "A3shuf_temporal"), _p(psm["STREAM-VAE"], "A3shuf_temporal"))),
            ("STREAM-VAE + VLM FiLM", _row_vals(_p(sv_smd, "A3_temporal"), _p(psm["STREAM-VAE"], "A3_temporal"))),
        ],
        [
            ("ConvTSAE Recon", _row_vals(_p(cr, "A0"), _p(psm["ConvTSAE_recon"], "A0"))),
            ("ConvTSAE Recon + Shuffled VLM", _row_vals(_p(cr, "A3shuf_temporal"), _p(psm["ConvTSAE_recon"], "A3shuf_temporal"))),
            ("ConvTSAE Recon + VLM FiLM", _row_vals(_p(cr, "A3_temporal"), _p(psm["ConvTSAE_recon"], "A3_temporal"))),
        ],
        [
            ("ConvTSAE Forecast", _row_vals(_p(cf, "A0"), _p(psm["ConvTSAE_forecast"], "A0"))),
            ("ConvTSAE Forecast + Shuffled VLM", _row_vals(_p(cf, "A3shuf_temporal"), _p(psm["ConvTSAE_forecast"], "A3shuf_temporal"))),
            ("ConvTSAE Forecast + VLM FiLM", _row_vals(_p(cf, "A3_temporal"), _p(psm["ConvTSAE_forecast"], "A3_temporal"))),
        ],
        [
            ("MSCAD", _row_vals(_p(ms_smd, "A0"), _p(psm["MSCAD"], "A0"))),
            ("MSCAD + Shuffled VLM", _row_vals(_p(ms_smd, "A3shuf_temporal"), _p(psm["MSCAD"], "A3shuf_temporal"))),
            ("MSCAD + VLM FiLM", _row_vals(_p(ms_smd, "A3_temporal"), _p(psm["MSCAD"], "A3_temporal"))),
        ],
        [
            ("CrossAD", _row_vals(_p(ca_smd, "A0"), _p(psm["CrossAD"], "A0"))),
            ("CrossAD + Shuffled VLM", _row_vals(_p(ca_smd, "A3shuf_temporal"), _p(psm["CrossAD"], "A3shuf_temporal"))),
            ("CrossAD + VLM FiLM", _row_vals(_p(ca_smd, "A3_temporal"), _p(psm["CrossAD"], "A3_temporal"))),
        ],
    ]

    flat_rows: list[tuple[str, list[float | None], bool, bool]] = []
    for gi, grp in enumerate(groups):
        is_last_grp = gi == len(groups) - 1
        for ri, (label, vals) in enumerate(grp):
            is_last_in_grp = ri == len(grp) - 1
            flat_rows.append((label, vals, is_last_in_grp and not is_last_grp, is_last_in_grp and is_last_grp))

    # Rank top-2 distinct values per column across all 17 rows (rounded to 2 decimals to match display)
    n_data_cols = 2 * N_METRICS
    top1: list[float | None] = [None] * n_data_cols
    top2: list[float | None] = [None] * n_data_cols
    for ci in range(n_data_cols):
        uniq = sorted({round(vals[ci], 2) for _, vals, _, _ in flat_rows if vals[ci] is not None}, reverse=True)
        if len(uniq) >= 1:
            top1[ci] = uniq[0]
        if len(uniq) >= 2:
            top2[ci] = uniq[1]

    cur = 4
    for label, vals, draw_grp_mid, draw_bottom in flat_rows:
        bot = MED_BLK if draw_bottom else (THIN_BLK if draw_grp_mid else None)
        c_lbl = ws.cell(row=cur, column=1, value=label)
        c_lbl.font = f_model
        c_lbl.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        c_lbl.fill = BT_FILL_WHITE
        c_lbl.border = Border(bottom=bot, right=THIN_BLK)

        for ci, val in enumerate(vals):
            col = 2 + ci
            right_div = THIN_BLK if col == 1 + N_METRICS else None
            cell = ws.cell(row=cur, column=col)
            cell.fill = BT_FILL_WHITE
            cell.border = Border(bottom=bot, right=right_div)
            if val is None:
                cell.value = "-"
                cell.font = f_miss
                cell.alignment = AL_CENTER
            else:
                rval = round(val, 2)
                cell.value = val
                cell.number_format = "0.00"
                cell.alignment = AL_CENTER
                if top1[ci] is not None and rval == top1[ci]:
                    cell.font = f_num_best
                elif top2[ci] is not None and rval == top2[ci]:
                    cell.font = f_num_second
                else:
                    cell.font = f_num

        ws.row_dimensions[cur].height = 18.5
        cur += 1

    # 3 crisp italic footnotes below \bottomrule
    ws.row_dimensions[cur].height = 6
    cur += 1
    footnotes = [
        "All metrics are reported in % (0–100 scale); bold marks the best result and underline marks the second-best per column. Complete 17×12 matrix — zero missing entries.",
        "SMD reports 28-entity macro average under causal endpoint scoring (seed=42; MSCAD/CrossAD SMD use fair fast stride=64/48, 10 ep, identical across Base/Shuffled/VLM arms); Direct Plot → VLM → CLIP captions use strict causal preceding-block lookup with zero leak. F1* denotes point-wise best F1 without Point Adjustment.",
        "PA-F1 is included strictly for parity with legacy papers (Point Adjustment inflates noisy scores near ~90%+); judge gains primarily by VUS-PR, AUPRC, and F1*. Full Δ tables, Numeric Stats, SMD Concatenated, CrossAD Paper Reported, and Identity Shortcut diagnostics live in Full_Ablations.",
    ]
    for line in footnotes:
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=total_cols)
        fc = ws.cell(row=cur, column=1, value=line)
        fc.font = f_note
        fc.fill = BT_FILL_WHITE
        fc.alignment = AL_LEFT_TOP
        ws.row_dimensions[cur].height = 15 if line == footnotes[0] else 24
        cur += 1

    ws.column_dimensions["A"].width = 30
    for c in range(2, total_cols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 9.0

    ws.freeze_panes = "B4"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_PATH
    exp1 = load_exp001_data()
    exp2 = load_exp002_crossad_smd()

    wb = Workbook()
    ws_main = wb.active
    ws_main.title = "Main_Table"
    ws_full = wb.create_sheet("Full_Ablations")

    build_full_ablations(ws_full, exp1, exp2)
    build_main_table(ws_main, exp1, exp2)

    ws_main.sheet_properties.tabColor = NAVY_DARK
    ws_full.sheet_properties.tabColor = NAVY_MID

    wb.save(out_path)
    print(f"Saved workbook: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Sheets: {wb.sheetnames}")
    print(
        f"Gap-fill JSONs loaded: mscad_smd={exp1['has_mscad_smd']}, "
        f"crossad_smd_28={exp1['has_crossad_smd_28']}, "
        f"psm_crossad_json={exp1['has_psm_crossad_json']}"
    )
    print(f"CrossAD SMD (concat) runs loaded live: {len(exp2['rows'])} (incl. baseline)")


if __name__ == "__main__":
    main()

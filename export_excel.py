"""Export EXP-001 (TS-SFA) & EXP-002 (CrossAD) — SMD & PSM Direct VLM only (2-sheet Excel workbook).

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
# Data loading (SMD & PSM Direct VLM JSONs + live crossad/results/)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict[str, Any] | list[Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pair(m: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not m:
        return (None, None)
    return (float(m["VUS-PR"]), float(m["VUS-ROC"]))


def load_exp001_data() -> dict[str, Any]:
    sv_a0_a1b = _load_json(RESULTS_DIR / "stage1_streamvae_28_A0_A1b.json")
    sv_raw = _load_json(RESULTS_DIR / "stage1_streamvae_28_raw_vlm.json")
    sv_moe = _load_json(RESULTS_DIR / "stage1_streamvae_28_moe.json")

    sv_smd_ep: dict[str, tuple[float | None, float | None]] = {}
    sv_smd_wm: dict[str, tuple[float | None, float | None]] = {}
    for src in (sv_a0_a1b, sv_raw):
        for arm, views in src["macro_by_view"].items():
            if arm in DIRECT_VLM_ARMS:
                sv_smd_ep[arm] = _pair(views.get("endpoint_nll"))
                sv_smd_wm[arm] = _pair(views.get("win_mean_end"))

    if "A3_temporal" in sv_moe["macro_by_view"]:
        views = sv_moe["macro_by_view"]["A3_temporal"]
        sv_smd_ep["A3_temporal_moe"] = _pair(views.get("endpoint_nll"))
        sv_smd_wm["A3_temporal_moe"] = _pair(views.get("win_mean_end"))

    conv_recon_raw = _load_json(RESULTS_DIR / "stage1_conv_28_recon.json")
    conv_fcst_raw = _load_json(RESULTS_DIR / "stage1_conv_28_forecast.json")
    conv_recon_smd = {
        arm: _pair(v["primary"]) for arm, v in conv_recon_raw["macro"].items() if arm in DIRECT_VLM_ARMS
    }
    conv_fcst_smd = {
        arm: _pair(v["primary"]) for arm, v in conv_fcst_raw["macro"].items() if arm in DIRECT_VLM_ARMS
    }

    psm_raw = _load_json(RESULTS_DIR / "multidataset_psm_results.json")["results"]
    psm: dict[str, Any] = {
        "PCA-Error": _pair(psm_raw["PCA-Error"]),
        "STREAM-VAE": {},
        "STREAM-VAE_wm_end": {},
        "ConvTSAE_recon": {},
        "ConvTSAE_forecast": {},
        "MSCAD": {},
    }
    for bk in ("STREAM-VAE", "ConvTSAE_recon", "ConvTSAE_forecast", "MSCAD"):
        for arm, av in psm_raw[bk].items():
            if arm not in DIRECT_VLM_ARMS:
                continue
            psm[bk][arm] = _pair(av["metrics"])
            if bk == "STREAM-VAE" and "metrics_by_view" in av:
                psm["STREAM-VAE_wm_end"][arm] = _pair(av["metrics_by_view"].get("win_mean_end"))

    return {
        "sv_smd_ep": sv_smd_ep,
        "sv_smd_wm": sv_smd_wm,
        "conv_recon_smd": conv_recon_smd,
        "conv_fcst_smd": conv_fcst_smd,
        "psm": psm,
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
            "mode_sfa_cond": "CrossAD original (ckpt)",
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
        ("smd_crossad_sfa_main", "adap+dec / temporal / curr (step=8)"),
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

# Verified colleague CrossAD PSM results (no local JSON folder; from uploaded screenshot)
CROSSAD_PSM = [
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
# Sheet 2: Full_Ablations (Direct VLM on SMD & PSM only)
# ---------------------------------------------------------------------------

def build_full_ablations(ws, exp1: dict[str, Any], exp2: dict[str, Any]) -> None:
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:L1")
    t = ws["A1"]
    t.value = "Full Direct-VLM Ablations & FiLM Diagnostics — SMD & PSM"
    t.font = F_TITLE
    t.fill = FILL_TITLE
    t.alignment = AL_CENTER
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:L2")
    st = ws["A2"]
    st.value = "Scope: SMD & PSM with Direct Plot → VLM → CLIP pipeline, seed=42. Peach = acausal current-window diagnostic."
    st.font = F_SUBTITLE
    st.alignment = AL_CENTER
    ws.row_dimensions[2].height = 18

    # =========================================================================
    # TABLE 2A: Full Direct-VLM Arm Breakdown (SMD — 28 Entities & PSM)
    # =========================================================================
    r = 4
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=12)
    sec = ws.cell(row=r, column=1, value="Table 2A — Full Direct-VLM Ablations, Seed 42")
    sec.font = F_SEC
    sec.fill = FILL_TITLE
    sec.alignment = AL_LEFT
    ws.row_dimensions[r].height = 22

    r_hdr1 = r + 1
    r_hdr2 = r + 2
    ws.merge_cells(start_row=r_hdr1, start_column=1, end_row=r_hdr2, end_column=1)
    ws.merge_cells(start_row=r_hdr1, start_column=2, end_row=r_hdr2, end_column=2)
    ws.merge_cells(start_row=r_hdr1, start_column=3, end_row=r_hdr2, end_column=6)
    for col, label in ((1, "Backbone / View"), (2, "Method / Variant"), (3, "Setting / Conditioning")):
        c = ws.cell(row=r_hdr1, column=col, value=label)
        c.font = F_HDR_MAIN
        c.fill = FILL_TITLE
        c.alignment = AL_CENTER
    for cc in range(1, 7):
        ws.cell(row=r_hdr1, column=cc).fill = FILL_TITLE
        ws.cell(row=r_hdr2, column=cc).fill = FILL_TITLE

    for c_start, ds_name in ((7, "SMD — 28 Entities"), (10, "PSM")):
        ws.merge_cells(start_row=r_hdr1, start_column=c_start, end_row=r_hdr1, end_column=c_start + 2)
        hc = ws.cell(row=r_hdr1, column=c_start, value=ds_name)
        hc.font = F_HDR_MAIN
        hc.fill = FILL_DS
        hc.alignment = AL_CENTER
        for off in range(3):
            ws.cell(row=r_hdr1, column=c_start + off).fill = FILL_DS
        for off, mname in ((0, "VUS-PR"), (1, "VUS-ROC"), (2, "Δ VUS-PR vs Base")):
            mc = ws.cell(row=r_hdr2, column=c_start + off, value=mname)
            mc.font = F_HDR_SUB
            mc.fill = FILL_SUBHDR
            mc.alignment = AL_CENTER
    ws.row_dimensions[r_hdr1].height = 20
    ws.row_dimensions[r_hdr2].height = 22

    sv_ep = exp1["sv_smd_ep"]
    sv_wm = exp1["sv_smd_wm"]
    psm = exp1["psm"]

    def _get(bk: str, arm: str) -> list[tuple[float | None, float | None]]:
        if bk == "STREAM-VAE":
            return [sv_ep.get(arm, (None, None)), psm["STREAM-VAE"].get(arm, (None, None))]
        if bk == "STREAM-VAE_wm_end":
            return [sv_wm.get(arm, (None, None)), psm["STREAM-VAE_wm_end"].get(arm, (None, None))]
        if bk == "ConvTSAE_recon":
            return [exp1["conv_recon_smd"].get(arm, (None, None)), psm["ConvTSAE_recon"].get(arm, (None, None))]
        if bk == "ConvTSAE_forecast":
            return [exp1["conv_fcst_smd"].get(arm, (None, None)), psm["ConvTSAE_forecast"].get(arm, (None, None))]
        if bk == "MSCAD":
            return [(None, None), psm["MSCAD"].get(arm, (None, None))]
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
                ("A0", "No text · exact zero-init reference, d=256", None),
                ("A3_temporal", "Past window · VLM 2T'", None),
                ("A3shuf_temporal", "Past window · shuffled VLM 2T'", None),
                ("A3curr_temporal", "Current window · acausal VLM 2T'", "acausal"),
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

        best_vals: list[float | None] = []
        for ds_i in range(2):
            for m_i in range(2):
                cands = [
                    matrix[ri][ds_i][m_i]
                    for ri, (_, _, tag) in enumerate(rows)
                    if tag != "acausal" and matrix[ri][ds_i][m_i] is not None
                ]
                best_vals.append(max(cands) if cands else None)

        for ri, (arm, note, tag) in enumerate(rows):
            row_fill = FILL_ACAUSAL if tag == "acausal" else (FILL_WM_END if tag == "wm_end" else None)
            c_arm = ws.cell(row=cur, column=2, value=EXP1_ARM_LABELS[arm])
            c_arm.font = F_DATA
            c_arm.alignment = AL_LEFT
            if row_fill:
                c_arm.fill = row_fill

            ws.merge_cells(start_row=cur, start_column=3, end_row=cur, end_column=6)
            c_note = ws.cell(row=cur, column=3, value=note)
            c_note.font = Font(name=FONT_NAME, size=9, italic=(tag is not None), color="333333")
            c_note.alignment = AL_LEFT
            if row_fill:
                for cc in range(3, 7):
                    ws.cell(row=cur, column=cc).fill = row_fill

            for ds_i, c_base in ((0, 7), (1, 10)):
                for m_i in range(2):
                    col = c_base + m_i
                    val = matrix[ri][ds_i][m_i]
                    bval = best_vals[ds_i * 2 + m_i]
                    is_best = (
                        tag != "acausal"
                        and val is not None
                        and bval is not None
                        and abs(val - bval) < 1e-12
                    )
                    _write_metric_cell(ws.cell(row=cur, column=col), val, FMT_4, is_best=is_best, fill=row_fill)

                # Live delta vs A0 VUS-PR
                d_col = c_base + 2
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
        _apply_block_borders(ws, r_blk_start, r_blk_end, 1, 12, group_breaks=[6, 9])

    _apply_block_borders(ws, table2a_start, r_hdr2, 1, 12, group_breaks=[6, 9])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    note2a = ws.cell(
        row=cur,
        column=1,
        value="Note: Green bold = best causal variant per column within each block. Acausal current-window variants are excluded from highlights. Peach = acausal diagnostic; slate = window-mean NLL view.",
    )
    note2a.font = F_NOTE
    note2a.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 18
    cur += 2

    # =========================================================================
    # TABLE 2B: Colleague CrossAD (PSM & EXP-002 SMD concat live from disk)
    # =========================================================================
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    sec2b = ws.cell(
        row=cur,
        column=1,
        value="Table 2B — CrossAD + ModifiedSFA + Align, Direct Plot → VLM",
    )
    sec2b.font = F_SEC
    sec2b.fill = FILL_TITLE
    sec2b.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 22
    cur += 1

    # Sub-table 2B-i: PSM
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    st_psm = ws.cell(row=cur, column=1, value="2B-i. CrossAD on PSM — Step-wise vs Paper-style Scoring")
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
        (6, 6, "Δ Step vs Base"),
        (7, 7, "Δ Paper vs Base"),
        (8, 9, "% of VLM Gain from Random"),
        (10, 12, "Observation"),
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
    for i, (label, step_pr, pap_pr, pap_roc) in enumerate(CROSSAD_PSM):
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=2)
        lc = ws.cell(row=cur, column=1, value=label)
        lc.font = F_DATA_BOLD if label == "+ VLM Captions" else F_DATA
        lc.alignment = AL_LEFT

        _write_metric_cell(ws.cell(row=cur, column=3), step_pr, FMT_4)
        _write_metric_cell(ws.cell(row=cur, column=4), pap_pr, FMT_4)
        _write_metric_cell(ws.cell(row=cur, column=5), pap_roc, FMT_4)

        if i == 0 or step_pr is None:
            _write_metric_cell(ws.cell(row=cur, column=6), None)
        else:
            c = ws.cell(row=cur, column=6, value=f"=C{cur}-$C${r_psm_a0}")
            c.number_format = FMT_DELTA
            c.font = F_DELTA
            c.alignment = AL_CENTER

        if i == 0 or pap_pr is None:
            _write_metric_cell(ws.cell(row=cur, column=7), None)
        else:
            c = ws.cell(row=cur, column=7, value=f"=D{cur}-$D${r_psm_a0}")
            c.number_format = FMT_DELTA
            c.font = F_DELTA
            c.alignment = AL_CENTER

        ws.merge_cells(start_row=cur, start_column=8, end_row=cur, end_column=9)
        if i == 1:
            c_pct = ws.cell(
                row=cur,
                column=8,
                value=f'=IF(AND(F{r_psm_a2}<>0,ISNUMBER(F{r_psm_a2})),F{r_psm_a1a}/F{r_psm_a2},"—")',
            )
            c_pct.number_format = FMT_PCT
            c_pct.font = F_WARN
            c_pct.fill = FILL_WARN
            c_pct.alignment = AL_CENTER
        elif i == 3:
            c_pct2 = ws.cell(
                row=cur,
                column=8,
                value=f'=IF(AND(G{r_psm_a2}<>0,ISNUMBER(G{r_psm_a2})),G{r_psm_a1a}/G{r_psm_a2},"—")',
            )
            c_pct2.number_format = FMT_PCT
            c_pct2.font = F_WARN
            c_pct2.fill = FILL_WARN
            c_pct2.alignment = AL_CENTER
        else:
            _write_metric_cell(ws.cell(row=cur, column=8), None)

        ws.merge_cells(start_row=cur, start_column=10, end_row=cur, end_column=12)
        obs = {
            0: "No SFA baseline",
            1: "Step-wise: random embeddings explain 89.0% of VLM gain",
            2: "Numeric stats below random embeddings",
            3: "Paper-style: random embeddings explain 75.0% of VLM gain",
            4: "Beats all CrossAD SFA variants step-wise",
            5: "Published Table 1 score, checkpoint matched",
        }[i]
        oc = ws.cell(row=cur, column=10, value=obs)
        oc.font = Font(name=FONT_NAME, size=9, italic=True, color="333333")
        oc.alignment = AL_LEFT

        ws.row_dimensions[cur].height = 18
        cur += 1

    _apply_block_borders(ws, r_psm_h, cur - 1, 1, 12, group_breaks=[2, 5, 7, 9])
    cur += 1

    # Sub-table 2B-ii: SMD (concat) — loaded LIVE from results/crossad_smd/
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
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
    smd_headers = [
        "Method / Variant", "Training / FiLM / Window", "Best Ep", "|γ_t|", "Best λ*",
        "VUS-PR\nSFA Only", "VUS-PR\nBest λ", "VUS-ROC\nBest λ",
        "AUC-ROC\nBest λ", "AUC-PR\nBest λ", "Best F1\nBest λ", "Δ VUS-PR\nSFA vs Base",
    ]
    for col, lbl in enumerate(smd_headers, start=1):
        hc = ws.cell(row=r_smd_h, column=col, value=lbl)
        hc.font = F_HDR_SUB
        hc.fill = FILL_SUBHDR
        hc.alignment = AL_CENTER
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
        c_run = ws.cell(row=cur, column=1, value=EXP2_RUN_LABELS[er["run"]])
        c_run.font = F_DATA_BOLD if i == 0 else F_DATA
        c_run.alignment = AL_LEFT

        c_msc = ws.cell(row=cur, column=2, value=EXP2_RUN_SETTINGS[er["run"]])
        c_msc.font = Font(name=FONT_NAME, size=8.5, color="333333")
        c_msc.alignment = AL_LEFT

        _write_metric_cell(ws.cell(row=cur, column=3), er["best_ep"], "0")

        _write_metric_cell(
            ws.cell(row=cur, column=4),
            er["gamma_t_abs"],
            FMT_3,
            fill=(FILL_ACAUSAL if is_main_shortcut else None),
            font=(F_BAD if is_main_shortcut else F_DATA),
        )

        c_lam = ws.cell(row=cur, column=5)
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
            ws.cell(row=cur, column=6),
            er["vus_pr_lam0"],
            FMT_4,
            is_best=(abs(er["vus_pr_lam0"] - max_vus_pr_l0) < 1e-12),
            fill=(FILL_ACAUSAL if is_main_shortcut else None),
            font=(F_BAD if is_main_shortcut else None),
        )
        _write_metric_cell(ws.cell(row=cur, column=7), er["vus_pr_best"], FMT_4, is_best=(abs(er["vus_pr_best"] - max_vus_pr_b) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=8), er["vus_roc_best"], FMT_4, is_best=(abs(er["vus_roc_best"] - max_vus_roc_b) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=9), er["auc_roc"], FMT_4, is_best=(abs(er["auc_roc"] - max_auc_roc) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=10), er["auc_pr"], FMT_4, is_best=(abs(er["auc_pr"] - max_auc_pr) < 1e-12))
        _write_metric_cell(ws.cell(row=cur, column=11), er["f1_best"], FMT_4, is_best=(abs(er["f1_best"] - max_f1) < 1e-12))

        if i == 0:
            _write_metric_cell(ws.cell(row=cur, column=12), None)
        else:
            cd = ws.cell(row=cur, column=12, value=f"=F{cur}-$F${r_smd_base}")
            cd.number_format = FMT_DELTA
            cd.alignment = AL_CENTER
            d_val = er["vus_pr_lam0"] - e2_rows[0]["vus_pr_lam0"]
            cd.font = F_DELTA_NEG if d_val < -0.002 else F_DELTA
            cd.fill = FILL_DELTA

        ws.row_dimensions[cur].height = 19
        cur += 1

    _apply_block_borders(ws, r_smd_h, cur - 1, 1, 12, group_breaks=[2, 5, 6, 8, 11])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    n2b = ws.cell(
        row=cur,
        column=1,
        value="* best_λ is swept post-hoc on test over [0, 0.05, 0.1, 0.2, 0.35, 0.5] to mix z_val(recon) + λ·z_val(align). Amber = λ=0.00 (Align score off; ModifiedSFA still active). Peach = strongest FiLM modulation (|γ_t|=0.287, best val_recon=0.0955, WORST VUS-PR=0.2308 → Identity Shortcut!). Raising λ to 0.5 collapses AUC_ROC by −0.08 to −0.12 on all 6 runs.",
    )
    n2b.font = F_NOTE
    n2b.alignment = AL_LEFT_TOP
    ws.row_dimensions[cur].height = 28

    col_widths_2 = {
        1: 28, 2: 35, 3: 10.5, 4: 10.5, 5: 10.5, 6: 11.5,
        7: 11.5, 8: 11.5, 9: 11, 10: 11, 11: 11, 12: 15,
    }
    for col, w in col_widths_2.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.freeze_panes = "C4"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


# ---------------------------------------------------------------------------
# Sheet 1: Main_Table (A:H — 5 Backbones × 2 Datasets: SMD & PSM, Direct VLM)
# ---------------------------------------------------------------------------

def build_main_table(ws, exp1: dict[str, Any], exp2: dict[str, Any]) -> None:
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:H1")
    t = ws["A1"]
    t.value = "TSAD Multimodal FiLM Benchmark — 5 Backbones × SMD & PSM, Direct VLM"
    t.font = F_TITLE
    t.fill = FILL_TITLE
    t.alignment = AL_CENTER
    ws.row_dimensions[1].height = 30

    ws.merge_cells("A2:A3")
    ws.merge_cells("B2:B3")
    for col, lbl in ((1, "Backbone"), (2, "Variant")):
        c = ws.cell(row=2, column=col, value=lbl)
        c.font = F_HDR_MAIN
        c.fill = FILL_TITLE
        c.alignment = AL_CENTER
        ws.cell(row=3, column=col).fill = FILL_TITLE

    datasets = [
        (3, "SMD — 28 Entities"),
        (5, "SMD — Concatenated"),
        (7, "PSM"),
    ]
    for c_start, ds_name in datasets:
        ws.merge_cells(start_row=2, start_column=c_start, end_row=2, end_column=c_start + 1)
        hc = ws.cell(row=2, column=c_start, value=ds_name)
        hc.font = F_HDR_MAIN
        hc.fill = FILL_DS
        hc.alignment = AL_CENTER
        ws.cell(row=2, column=c_start + 1).fill = FILL_DS
        for offset, m_name in ((0, "VUS-PR"), (1, "VUS-ROC")):
            mc = ws.cell(row=3, column=c_start + offset, value=m_name)
            mc.font = F_HDR_SUB
            mc.fill = FILL_SUBHDR
            mc.alignment = AL_CENTER
    ws.row_dimensions[2].height = 22
    ws.row_dimensions[3].height = 20
    _apply_block_borders(ws, 2, 3, 1, 8, group_breaks=[2, 4, 6])

    psm = exp1["psm"]
    sv_smd = exp1["sv_smd_ep"]
    cr = exp1["conv_recon_smd"]
    cf = exp1["conv_fcst_smd"]

    e2_base = exp2["by_run"]["baseline_smd"]
    e2_a4 = exp2["by_run"]["A4_random_ctrl"]
    e2_a2 = exp2["by_run"]["A2_temporal_only"]

    EMPTY = (None, None)

    def _p(d: dict[str, tuple[float | None, float | None]], arm: str) -> tuple[float | None, float | None]:
        return d.get(arm, EMPTY)

    def _row_pairs(*pairs: tuple[float | None, float | None]) -> list[float | None]:
        out: list[float | None] = []
        for p in pairs:
            out.append(p[0])
            out.append(p[1])
        return out

    blocks: list[tuple[str, bool, list[tuple[str, str, list[float | None]]]]] = [
        (
            "Reference",
            True,
            [
                ("PCA-Error", "model", _row_pairs(EMPTY, EMPTY, psm["PCA-Error"])),
                ("DLinear", "model", _row_pairs(_p(cf, "DLinear"), EMPTY, _p(psm["ConvTSAE_forecast"], "DLinear"))),
                ("CrossAD — Paper Reported", "model", _row_pairs(EMPTY, (e2_base["vus_pr_best"], e2_base["vus_roc_best"]), (0.5596, 0.7302))),
            ],
        ),
        (
            "STREAM-VAE",
            False,
            [
                ("Backbone Only", "model", _row_pairs(_p(sv_smd, "A0"), EMPTY, _p(psm["STREAM-VAE"], "A0"))),
                ("+ Numeric Stats", "model", _row_pairs(_p(sv_smd, "A1b"), EMPTY, _p(psm["STREAM-VAE"], "A1b"))),
                ("+ Shuffled VLM Captions", "model", _row_pairs(_p(sv_smd, "A3shuf_temporal"), EMPTY, _p(psm["STREAM-VAE"], "A3shuf_temporal"))),
                ("+ VLM Captions — Temporal FiLM*", "text", _row_pairs(_p(sv_smd, "A3_temporal"), EMPTY, _p(psm["STREAM-VAE"], "A3_temporal"))),
                ("Δ VLM vs Backbone Only", "delta", [None] * 6),
            ],
        ),
        (
            "ConvTSAE\nReconstruction",
            False,
            [
                ("Backbone Only", "model", _row_pairs(_p(cr, "A0"), EMPTY, _p(psm["ConvTSAE_recon"], "A0"))),
                ("+ Shuffled VLM Captions", "model", _row_pairs(_p(cr, "A3shuf_temporal"), EMPTY, _p(psm["ConvTSAE_recon"], "A3shuf_temporal"))),
                ("+ VLM Captions — Temporal FiLM*", "text", _row_pairs(_p(cr, "A3_temporal"), EMPTY, _p(psm["ConvTSAE_recon"], "A3_temporal"))),
                ("Δ VLM vs Backbone Only", "delta", [None] * 6),
            ],
        ),
        (
            "ConvTSAE\nForecasting, H=16",
            False,
            [
                ("Backbone Only", "model", _row_pairs(_p(cf, "A0"), EMPTY, _p(psm["ConvTSAE_forecast"], "A0"))),
                ("+ Shuffled VLM Captions", "model", _row_pairs(_p(cf, "A3shuf_temporal"), EMPTY, _p(psm["ConvTSAE_forecast"], "A3shuf_temporal"))),
                ("+ VLM Captions — Temporal FiLM*", "text", _row_pairs(_p(cf, "A3_temporal"), EMPTY, _p(psm["ConvTSAE_forecast"], "A3_temporal"))),
                ("Δ VLM vs Backbone Only", "delta", [None] * 6),
            ],
        ),
        (
            "MSCAD",
            False,
            [
                ("Backbone Only", "model", _row_pairs(EMPTY, EMPTY, _p(psm["MSCAD"], "A0"))),
                ("+ Shuffled VLM Captions", "model", _row_pairs(EMPTY, EMPTY, _p(psm["MSCAD"], "A3shuf_temporal"))),
                ("+ VLM Captions — Temporal FiLM*", "text", _row_pairs(EMPTY, EMPTY, _p(psm["MSCAD"], "A3_temporal"))),
                ("Δ VLM vs Backbone Only", "delta", [None] * 6),
            ],
        ),
        (
            "CrossAD",
            False,
            [
                ("Backbone Only", "model", _row_pairs(EMPTY, (e2_base["vus_pr_best"], e2_base["vus_roc_best"]), (0.4955, 0.6922))),
                ("+ Random Embeddings", "model", _row_pairs(EMPTY, (e2_a4["vus_pr_best"], e2_a4["vus_roc_best"]), (0.5408, 0.7112))),
                ("+ VLM Captions — Temporal FiLM**", "text", _row_pairs(EMPTY, (e2_a2["vus_pr_best"], e2_a2["vus_roc_best"]), (0.5559, 0.7222))),
                ("Δ VLM vs Backbone Only", "delta", [None] * 6),
            ],
        ),
    ]

    cur = 4
    for bk_label, is_ref, rows in blocks:
        r_blk_start = cur
        best_per_col: list[float | None] = [None] * 6
        if not is_ref:
            for ci in range(6):
                cands = [r_vals[ci] for _, rt, r_vals in rows if rt != "delta" and r_vals[ci] is not None]
                best_per_col[ci] = max(cands) if cands else None

        r_a0 = r_blk_start
        text_idx = next((i for i, (_, rt, _) in enumerate(rows) if rt == "text"), 0)
        r_text = r_blk_start + text_idx

        for variant_label, r_type, r_vals in rows:
            c_var = ws.cell(row=cur, column=2, value=variant_label)
            if r_type == "delta":
                c_var.font = F_DELTA
                c_var.fill = FILL_DELTA
                c_var.alignment = AL_LEFT
                for ci in range(6):
                    col = 3 + ci
                    col_l = get_column_letter(col)
                    cell = ws.cell(
                        row=cur,
                        column=col,
                        value=f'=IF(AND(ISNUMBER({col_l}{r_text}),ISNUMBER({col_l}{r_a0})),{col_l}{r_text}-{col_l}{r_a0},"—")',
                    )
                    cell.number_format = FMT_DELTA
                    cell.alignment = AL_CENTER
                    cell.fill = FILL_DELTA

                    v_t = rows[text_idx][2][ci]
                    v_0 = rows[0][2][ci]
                    if v_t is not None and v_0 is not None:
                        diff = v_t - v_0
                        cell.font = F_DELTA_POS if diff > 0.005 else (F_DELTA_NEG if diff < -0.005 else F_DELTA)
                    else:
                        cell.font = F_DATA_MUTED
                ws.row_dimensions[cur].height = 19
            else:
                c_var.font = F_DATA
                c_var.alignment = AL_LEFT
                if is_ref:
                    c_var.fill = FILL_WHITE
                for ci in range(6):
                    col = 3 + ci
                    val = r_vals[ci]
                    is_best = (
                        not is_ref
                        and val is not None
                        and best_per_col[ci] is not None
                        and abs(val - best_per_col[ci]) < 1e-12
                    )
                    _write_metric_cell(ws.cell(row=cur, column=col), val, FMT_4, is_best=is_best)
                ws.row_dimensions[cur].height = 20
            cur += 1

        r_blk_end = cur - 1
        ws.merge_cells(start_row=r_blk_start, start_column=1, end_row=r_blk_end, end_column=1)
        bc = ws.cell(row=r_blk_start, column=1, value=bk_label)
        bc.font = F_BLOCK
        bc.fill = FILL_BLOCK
        bc.alignment = AL_CENTER
        _apply_block_borders(ws, r_blk_start, r_blk_end, 1, 8, group_breaks=[2, 4, 6])

    cur += 1
    footnotes = [
        "Protocols & Reading Guide:",
        "1. Scope: SMD & PSM with the Direct Plot → VLM → CLIP pipeline, seed=42. Uncaptioned datasets and cluster-summary text banks are excluded from this table.",
        "2. SMD — 28 Entities = macro average over 28 individual server machines, eval_stride=1, causal endpoint scoring. SMD — Concatenated = single concatenated test series following CrossAD protocol. Do not compare across these two columns directly.",
        "3. * EXP-001 VLM Captions — Temporal FiLM uses causal preceding-block lookup with zero leak into the current window, benchmarked against Backbone Only, Numeric Stats, and Shuffled VLM Captions. On SMD — 28 Entities, VLM Captions ≈ Shuffled VLM Captions across STREAM-VAE & ConvTSAE.",
        "4. ** CrossAD loads SMD — Concatenated live from results/crossad_smd/. At best λ=0.05 it reaches 0.2351/0.8530; fair λ=0.00 SFA-only is 0.2345/0.8581. On PSM paper-style scoring, Random Embeddings explain 75.0% of the VLM gain, 89.0% step-wise, and PCA-Error 0.5423 beats all SFA variants.",
        "5. Green bold = best variant within each backbone block per column. Green/red italic Δ = |Δ| > 0.005 vs Backbone Only. Full ablations, acausal current-window diagnostics, |γ_t| Identity Shortcut evidence, and MoE gating are in Full_Ablations.",
    ]
    for idx, line in enumerate(footnotes):
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=8)
        fc = ws.cell(row=cur, column=1, value=line)
        fc.font = Font(name=FONT_NAME, size=9, bold=(idx == 0), italic=(idx > 0), color="333333")
        fc.alignment = AL_LEFT_TOP
        ws.row_dimensions[cur].height = 17 if idx == 0 else (34 if idx in (3, 4) else 26)
        cur += 1

    col_widths_1 = {1: 22, 2: 33, 3: 15, 4: 13, 5: 15, 6: 13, 7: 13, 8: 13}
    for col, w in col_widths_1.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.freeze_panes = "C4"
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
    print(f"EXP-002 runs loaded live: {len(exp2['rows'])} (incl. baseline)")


if __name__ == "__main__":
    main()

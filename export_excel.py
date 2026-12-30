"""Export EXP-001 (TS-SFA) + EXP-002 (Colleague CrossAD SMD) + CrossAD PSM into a clean 2-sheet Excel workbook.

Usage:
    python 04_experiments/exp_001_ts_sfa/export_excel.py

Output:
    04_experiments/exp_001_ts_sfa/exp_001_ts_sfa_results.xlsx
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
EXP002_DIR = (
    EXP_DIR / "crossad"
    if (EXP_DIR / "crossad" / "results").is_dir()
    else EXP_DIR.parent / "exp_002_crossad_text_smd"
)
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


# ---------------------------------------------------------------------------
# Data loading (100% from JSON/CSV for EXP-001 & EXP-002; verified PSM table)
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
    sv_a2 = _load_json(RESULTS_DIR / "stage1_streamvae_28_shared_A2.json")
    sv_raw = _load_json(RESULTS_DIR / "stage1_streamvae_28_raw_vlm.json")
    sv_moe = _load_json(RESULTS_DIR / "stage1_streamvae_28_moe.json")
    sv_s43 = _load_json(RESULTS_DIR / "stage1_streamvae_28_seed43.json")
    sv_s44 = _load_json(RESULTS_DIR / "stage1_streamvae_28_seed44.json")

    sv_smd_s42_ep: dict[str, tuple[float | None, float | None]] = {}
    sv_smd_s42_wm: dict[str, tuple[float | None, float | None]] = {}
    for src in (sv_a0_a1b, sv_a2, sv_raw):
        for arm, views in src["macro_by_view"].items():
            sv_smd_s42_ep[arm] = _pair(views.get("endpoint_nll"))
            sv_smd_s42_wm[arm] = _pair(views.get("win_mean_end"))
    for arm, views in sv_moe["macro_by_view"].items():
        sv_smd_s42_ep[f"{arm}_moe"] = _pair(views.get("endpoint_nll"))
        sv_smd_s42_wm[f"{arm}_moe"] = _pair(views.get("win_mean_end"))

    sv_smd_seeds: dict[int, dict[str, tuple[float | None, float | None]]] = {
        42: {
            "A0": sv_smd_s42_ep["A0"],
            "A1a_temporal": sv_smd_s42_ep["A1a_temporal"],
            "A2_temporal": sv_smd_s42_ep["A2_temporal"],
        },
        43: {
            arm: _pair(sv_s43["macro_by_view"][arm]["endpoint_nll"])
            for arm in ("A0", "A1a_temporal", "A2_temporal")
        },
        44: {
            arm: _pair(sv_s44["macro_by_view"][arm]["endpoint_nll"])
            for arm in ("A0", "A1a_temporal", "A2_temporal")
        },
    }

    conv_recon_raw = _load_json(RESULTS_DIR / "stage1_conv_28_recon.json")
    conv_fcst_raw = _load_json(RESULTS_DIR / "stage1_conv_28_forecast.json")
    conv_recon_smd = {arm: _pair(v["primary"]) for arm, v in conv_recon_raw["macro"].items()}
    conv_fcst_smd = {arm: _pair(v["primary"]) for arm, v in conv_fcst_raw["macro"].items()}

    md: dict[str, dict[str, Any]] = {}
    for ds, fn in (
        ("PSM", "multidataset_psm_results.json"),
        ("MSL", "multidataset_msl_results.json"),
        ("SMAP", "multidataset_smap_results.json"),
    ):
        raw = _load_json(RESULTS_DIR / fn)["results"]
        entry: dict[str, Any] = {
            "PCA-Error": _pair(raw["PCA-Error"]),
            "STREAM-VAE": {},
            "STREAM-VAE_wm_end": {},
            "ConvTSAE_recon": {},
            "ConvTSAE_forecast": {},
            "MSCAD": {},
        }
        for bk in ("STREAM-VAE", "ConvTSAE_recon", "ConvTSAE_forecast", "MSCAD"):
            for arm, av in raw[bk].items():
                entry[bk][arm] = _pair(av["metrics"])
                if bk == "STREAM-VAE" and "metrics_by_view" in av:
                    entry["STREAM-VAE_wm_end"][arm] = _pair(av["metrics_by_view"].get("win_mean_end"))
        md[ds] = entry

    return {
        "sv_smd_s42_ep": sv_smd_s42_ep,
        "sv_smd_s42_wm": sv_smd_s42_wm,
        "sv_smd_seeds": sv_smd_seeds,
        "conv_recon_smd": conv_recon_smd,
        "conv_fcst_smd": conv_fcst_smd,
        "md": md,
    }


def _short_train_mode(mode: str) -> str:
    return {
        "adapter_only": "adapter_only",
        "adapter_plus_decoder": "adap+dec",
        "full_finetune": "full_ft",
    }.get(mode, mode)


def load_exp002_crossad_smd() -> dict[str, Any]:
    """Load CrossAD SMD (concat) results from crossad/ (fallback: ../exp_002_crossad_text_smd/)."""
    base = _load_json(EXP002_DIR / "configs" / "baseline_smd_metrics.json")

    ablation_meta: dict[str, str] = {}
    csv_path = EXP002_DIR / "results" / "ablation_summary.csv"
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
            "r_auc_pr": float(base["R_AUC_PR"]),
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
        m = _load_json(EXP002_DIR / "results" / run_name / "metrics.json")
        h = _load_json(EXP002_DIR / "results" / run_name / "history.json")
        best_h = min(h, key=lambda x: x["val_recon"])
        lam0 = m["lam0"]
        best = m["best"]
        meta = fallback_meta or ablation_meta[run_name]
        rows.append(
            {
                "run": run_name,
                "mode_sfa_cond": meta,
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
                "r_auc_pr": float(best["R_AUC_PR"]),
                "is_baseline": False,
            }
        )

    by_run = {r["run"]: r for r in rows}
    return {"baseline": base, "rows": rows, "by_run": by_run}


# Verified colleague CrossAD PSM results (no local JSON folder; from uploaded screenshot)
CROSSAD_PSM = [
    # (label, step_vus_pr, paper_vus_pr, paper_vus_roc)
    ("A0, no text", 0.4613, 0.4955, 0.6922),
    ("A1a, random vector", 0.4895, 0.5408, 0.7112),
    ("A1b, stats vector", 0.4765, 0.5202, 0.7042),
    ("A2, real text (Direct VLM)", 0.4930, 0.5559, 0.7222),
    ("PCA-Error (ref)", 0.5423, None, None),
    ("CrossAD Paper (Table 1)", None, 0.5596, 0.7302),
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


def _mean_3seed(
    sv_smd_seeds: dict[int, dict[str, tuple[float | None, float | None]]], arm: str, idx: int
) -> float:
    vals = [sv_smd_seeds[s][arm][idx] for s in (42, 43, 44)]
    assert all(v is not None for v in vals)
    return sum(vals) / len(vals)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Sheet 2: Full_Ablations (A:L aligned cleanly across all 3 tables)
# ---------------------------------------------------------------------------

def build_full_ablations(ws, exp1: dict[str, Any], exp2: dict[str, Any]) -> dict[str, str]:
    ws.views.sheetView[0].showGridLines = True

    # Title banner (A1:L1)
    ws.merge_cells("A1:L1")
    t = ws["A1"]
    t.value = "EXP-001 (TS-SFA) & EXP-002 (CrossAD SMD) — Full Ablation Breakdown, 3-Seed Stats & FiLM Diagnostics"
    t.font = F_TITLE
    t.fill = FILL_TITLE
    t.alignment = AL_CENTER
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:L2")
    st = ws["A2"]
    st.value = "EXP-001 tests K=64 Cluster (A2_*) & Direct TS→VLM→Text (A3_*); EXP-002 uses Direct TS→VLM→Text (per-chunk L=192 CLIP). Peach = acausal [curr] / Identity Shortcut diagnostic."
    st.font = F_SUBTITLE
    st.alignment = AL_CENTER
    ws.row_dimensions[2].height = 18

    # =========================================================================
    # TABLE 2A: Full Arm Breakdown (Our Team, EXP-001) — A4:L...
    # =========================================================================
    r = 4
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=12)
    sec = ws.cell(row=r, column=1, value="Table 2A — Full Arm Breakdown (Our Team, EXP-001, seed=42 unless noted)")
    sec.font = F_SEC
    sec.fill = FILL_TITLE
    sec.alignment = AL_LEFT
    ws.row_dimensions[r].height = 22

    r_hdr1 = r + 1
    r_hdr2 = r + 2
    ws.merge_cells(start_row=r_hdr1, start_column=1, end_row=r_hdr2, end_column=1)
    ws.merge_cells(start_row=r_hdr1, start_column=2, end_row=r_hdr2, end_column=2)
    ws.merge_cells(start_row=r_hdr1, start_column=3, end_row=r_hdr2, end_column=4)
    for col, label in ((1, "Backbone / View"), (2, "Arm"), (3, "Cond / Text Pipeline / Note")):
        c = ws.cell(row=r_hdr1, column=col, value=label)
        c.font = F_HDR_MAIN
        c.fill = FILL_TITLE
        c.alignment = AL_CENTER
        ws.cell(row=r_hdr2, column=col).fill = FILL_TITLE
    ws.cell(row=r_hdr1, column=4).fill = FILL_TITLE
    ws.cell(row=r_hdr2, column=4).fill = FILL_TITLE

    for c_start, ds_name in ((5, "SMD (28m)"), (7, "PSM"), (9, "MSL"), (11, "SMAP")):
        ws.merge_cells(start_row=r_hdr1, start_column=c_start, end_row=r_hdr1, end_column=c_start + 1)
        hc = ws.cell(row=r_hdr1, column=c_start, value=ds_name)
        hc.font = F_HDR_MAIN
        hc.fill = FILL_DS
        hc.alignment = AL_CENTER
        ws.cell(row=r_hdr1, column=c_start + 1).fill = FILL_DS
        for offset, mname in ((0, "VUS-PR"), (1, "VUS-ROC")):
            mc = ws.cell(row=r_hdr2, column=c_start + offset, value=mname)
            mc.font = F_HDR_SUB
            mc.fill = FILL_SUBHDR
            mc.alignment = AL_CENTER
    ws.row_dimensions[r_hdr1].height = 20
    ws.row_dimensions[r_hdr2].height = 19

    sv_ep = exp1["sv_smd_s42_ep"]
    sv_wm = exp1["sv_smd_s42_wm"]
    md = exp1["md"]

    def _get(bk: str, arm: str) -> list[tuple[float | None, float | None]]:
        if bk == "STREAM-VAE":
            return [
                sv_ep.get(arm, (None, None)),
                md["PSM"]["STREAM-VAE"].get(arm, (None, None)),
                md["MSL"]["STREAM-VAE"].get(arm, (None, None)),
                md["SMAP"]["STREAM-VAE"].get(arm, (None, None)),
            ]
        if bk == "STREAM-VAE_wm_end":
            return [
                sv_wm.get(arm, (None, None)),
                md["PSM"]["STREAM-VAE_wm_end"].get(arm, (None, None)),
                md["MSL"]["STREAM-VAE_wm_end"].get(arm, (None, None)),
                md["SMAP"]["STREAM-VAE_wm_end"].get(arm, (None, None)),
            ]
        if bk == "ConvTSAE_recon":
            return [
                exp1["conv_recon_smd"].get(arm, (None, None)),
                md["PSM"]["ConvTSAE_recon"].get(arm, (None, None)),
                md["MSL"]["ConvTSAE_recon"].get(arm, (None, None)),
                md["SMAP"]["ConvTSAE_recon"].get(arm, (None, None)),
            ]
        if bk == "ConvTSAE_forecast":
            return [
                exp1["conv_fcst_smd"].get(arm, (None, None)),
                md["PSM"]["ConvTSAE_forecast"].get(arm, (None, None)),
                md["MSL"]["ConvTSAE_forecast"].get(arm, (None, None)),
                md["SMAP"]["ConvTSAE_forecast"].get(arm, (None, None)),
            ]
        if bk == "MSCAD":
            return [
                (None, None),
                md["PSM"]["MSCAD"].get(arm, (None, None)),
                md["MSL"]["MSCAD"].get(arm, (None, None)),
                md["SMAP"]["MSCAD"].get(arm, (None, None)),
            ]
        raise ValueError(bk)

    arm_blocks = [
        (
            "STREAM-VAE\n(endpoint_nll, s42)",
            "STREAM-VAE",
            [
                ("A0", "no text (es=val_nll)", None),
                ("A1a_temporal", "past / random 2T' control", None),
                ("A1b", "past / stats 2C+2T' control", None),
                ("A2", "past / K=64 Cluster 2C+2T'", None),
                ("A2_temporal", "past / K=64 Cluster 2T'", None),
                ("A2_temporal_moe", "past / K=64 Cluster 2T' + MoE gate", None),
                ("A3", "past / Direct VLM 2C+2T'", None),
                ("A3_temporal", "past / Direct VLM 2T'", None),
                ("A3shuf_temporal", "past / shuffled Direct VLM 2T'", None),
                ("A3curr_temporal", "acausal [curr] / Direct VLM 2T'", "acausal"),
                ("A3_temporal_moe", "past / Direct VLM 2T' + MoE gate", None),
            ],
        ),
        (
            "STREAM-VAE\n[win_mean_end]",
            "STREAM-VAE_wm_end",
            [
                ("A0", "win_mean_end / no text", "wm_end"),
                ("A1a_temporal", "win_mean_end / random 2T'", "wm_end"),
                ("A1b", "win_mean_end / stats", "wm_end"),
                ("A2", "win_mean_end / K=64 2C+2T'", "wm_end"),
                ("A2_temporal", "win_mean_end / K=64 2T'", "wm_end"),
                ("A2_temporal_moe", "win_mean_end / K=64 2T' + MoE", "wm_end"),
                ("A3", "win_mean_end / Direct VLM 2C+2T'", "wm_end"),
                ("A3_temporal", "win_mean_end / Direct VLM 2T'", "wm_end"),
                ("A3shuf_temporal", "win_mean_end / shuffled VLM", "wm_end"),
                ("A3curr_temporal", "win_mean_end / acausal [curr]", "acausal"),
                ("A3_temporal_moe", "win_mean_end / Direct VLM + MoE", "wm_end"),
            ],
        ),
        (
            "ConvTSAE (Recon)\n(endpoint_mse, s42)",
            "ConvTSAE_recon",
            [
                ("A0", "no text", None),
                ("A1a_temporal", "past / random 2T' control", None),
                ("A2_temporal", "past / K=64 Cluster 2T'", None),
                ("A3_temporal", "past / Direct VLM 2T'", None),
                ("A3shuf_temporal", "past / shuffled Direct VLM 2T'", None),
                ("A3curr_temporal", "acausal [curr] / Direct VLM 2T'", "acausal"),
            ],
        ),
        (
            "ConvTSAE (Forecast)\n(H=16, agg, s42)",
            "ConvTSAE_forecast",
            [
                ("DLinear", "baseline (no SFA)", None),
                ("A0", "no text", None),
                ("A1a_temporal", "past / random 2T' control", None),
                ("A2_temporal", "past / K=64 Cluster 2T'", None),
                ("A3_temporal", "past / Direct VLM 2T'", None),
                ("A3shuf_temporal", "past / shuffled Direct VLM 2T'", None),
            ],
        ),
        (
            "MSCAD\n(d_model=256, s42)",
            "MSCAD",
            [
                ("A0", "no text (exact zero-init ref)", None),
                ("A1a_temporal", "past / random 2T' control", None),
                ("A2_temporal", "past / K=64 Cluster 2T'", None),
                ("A3_temporal", "past / Direct VLM 2T'", None),
                ("A3shuf_temporal", "past / shuffled Direct VLM 2T'", None),
                ("A3curr_temporal", "acausal [curr] / Direct VLM 2T'", "acausal"),
            ],
        ),
    ]

    cur = r_hdr2 + 1
    table2a_start = r_hdr1
    for bk_label, bk_key, rows in arm_blocks:
        r_blk_start = cur
        matrix = [_get(bk_key, arm) for arm, _, _ in rows]
        best_vals: list[float | None] = []
        for ds_i in range(4):
            for m_i in range(2):
                cands = [
                    matrix[ri][ds_i][m_i]
                    for ri, (_, _, tag) in enumerate(rows)
                    if tag != "acausal" and matrix[ri][ds_i][m_i] is not None
                ]
                best_vals.append(max(cands) if cands else None)  # type: ignore[type-var]

        for ri, (arm, note, tag) in enumerate(rows):
            row_fill = FILL_ACAUSAL if tag == "acausal" else (FILL_WM_END if tag == "wm_end" else None)
            c_arm = ws.cell(row=cur, column=2, value=arm)
            c_arm.font = F_DATA
            c_arm.alignment = AL_LEFT
            if row_fill:
                c_arm.fill = row_fill

            ws.merge_cells(start_row=cur, start_column=3, end_row=cur, end_column=4)
            c_note = ws.cell(row=cur, column=3, value=note)
            c_note.font = Font(name=FONT_NAME, size=9, italic=(tag is not None), color="333333")
            c_note.alignment = AL_LEFT
            if row_fill:
                c_note.fill = row_fill
                ws.cell(row=cur, column=4).fill = row_fill

            for ds_i in range(4):
                for m_i in range(2):
                    col = 5 + ds_i * 2 + m_i
                    val = matrix[ri][ds_i][m_i]
                    bval = best_vals[ds_i * 2 + m_i]
                    is_best = (
                        tag != "acausal"
                        and val is not None
                        and bval is not None
                        and abs(val - bval) < 1e-12
                    )
                    _write_metric_cell(
                        ws.cell(row=cur, column=col),
                        val,
                        FMT_4,
                        is_best=is_best,
                        fill=row_fill,
                    )
            ws.row_dimensions[cur].height = 17.5
            cur += 1

        r_blk_end = cur - 1
        ws.merge_cells(start_row=r_blk_start, start_column=1, end_row=r_blk_end, end_column=1)
        bc = ws.cell(row=r_blk_start, column=1, value=bk_label)
        bc.font = F_BLOCK
        bc.fill = FILL_WM_END if bk_key == "STREAM-VAE_wm_end" else FILL_BLOCK
        bc.alignment = AL_CENTER
        _apply_block_borders(ws, r_blk_start, r_blk_end, 1, 12, group_breaks=[4, 6, 8, 10])

    _apply_block_borders(ws, table2a_start, r_hdr2, 1, 12, group_breaks=[4, 6, 8, 10])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    note2a = ws.cell(
        row=cur,
        column=1,
        value="Note: Green bold = best causal arm per column within each block (acausal [curr] excluded from highlights). Peach = acausal diagnostic; slate = STREAM-VAE win_mean_end view (SMAP A2_t=0.1976, MSL A2_t_moe=0.1813).",
    )
    note2a.font = F_NOTE
    note2a.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 18
    cur += 2

    # =========================================================================
    # TABLE 2B: STREAM-VAE 3-Seed Breakdown on SMD (28m) — linked by Main_Table
    # =========================================================================
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    sec2b = ws.cell(
        row=cur,
        column=1,
        value="Table 2B — STREAM-VAE 3-Seed Breakdown on SMD (28m, endpoint_nll, es_mode=val_nll)",
    )
    sec2b.font = F_SEC
    sec2b.fill = FILL_TITLE
    sec2b.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 22
    cur += 1

    r2b_h1 = cur
    r2b_h2 = cur + 1
    ws.merge_cells(start_row=r2b_h1, start_column=1, end_row=r2b_h2, end_column=1)
    ws.merge_cells(start_row=r2b_h1, start_column=2, end_row=r2b_h2, end_column=2)
    ws.merge_cells(start_row=r2b_h1, start_column=3, end_row=r2b_h2, end_column=4)
    for col, lbl in ((1, "Metric"), (2, "Arm"), (3, "Note")):
        c = ws.cell(row=r2b_h1, column=col, value=lbl)
        c.font = F_HDR_MAIN
        c.fill = FILL_TITLE
        c.alignment = AL_CENTER
        ws.cell(row=r2b_h2, column=col).fill = FILL_TITLE
    ws.cell(row=r2b_h1, column=4).fill = FILL_TITLE
    ws.cell(row=r2b_h2, column=4).fill = FILL_TITLE

    ws.merge_cells(start_row=r2b_h1, start_column=5, end_row=r2b_h1, end_column=7)
    ws.cell(row=r2b_h1, column=5, value="Per-Seed Scores").font = F_HDR_MAIN
    ws.cell(row=r2b_h1, column=5).fill = FILL_DS
    ws.cell(row=r2b_h1, column=5).alignment = AL_CENTER
    for c_i in (6, 7):
        ws.cell(row=r2b_h1, column=c_i).fill = FILL_DS

    ws.merge_cells(start_row=r2b_h1, start_column=8, end_row=r2b_h1, end_column=11)
    ws.cell(row=r2b_h1, column=8, value="Summary (Live Formulas)").font = F_HDR_MAIN
    ws.cell(row=r2b_h1, column=8).fill = FILL_DS
    ws.cell(row=r2b_h1, column=8).alignment = AL_CENTER
    for c_i in (9, 10, 11):
        ws.cell(row=r2b_h1, column=c_i).fill = FILL_DS

    ws.cell(row=r2b_h1, column=12, value="Ref").font = F_HDR_MAIN
    ws.cell(row=r2b_h1, column=12).fill = FILL_DS
    ws.cell(row=r2b_h1, column=12).alignment = AL_CENTER

    for col, lbl in (
        (5, "Seed 42"), (6, "Seed 43"), (7, "Seed 44"),
        (8, "Mean"), (9, "Std"), (10, "Δ vs A0"), (11, "Δ vs A1a_t"),
        (12, "Wilcoxon p"),
    ):
        sc = ws.cell(row=r2b_h2, column=col, value=lbl)
        sc.font = F_HDR_SUB
        sc.fill = FILL_SUBHDR
        sc.alignment = AL_CENTER
    ws.row_dimensions[r2b_h1].height = 20
    ws.row_dimensions[r2b_h2].height = 19
    _apply_block_borders(ws, r2b_h1, r2b_h2, 1, 12, group_breaks=[4, 7, 11])

    seed_refs: dict[str, str] = {}
    sv_seeds = exp1["sv_smd_seeds"]
    cur = r2b_h2 + 1
    for m_idx, m_name in ((0, "VUS-PR"), (1, "VUS-ROC")):
        r_m_start = cur
        a0_mean_cell = f"H{cur}"
        a1a_mean_cell = f"H{cur + 1}"
        means = {arm: _mean_3seed(sv_seeds, arm, m_idx) for arm in ("A0", "A1a_temporal", "A2_temporal")}
        best_mean = max(means.values())

        for arm, note, wp in (
            ("A0", "No text (es=val_nll; +0.0116 vs upstream 0.4081)" if m_idx == 0 else "No text (es=val_nll)", "—"),
            ("A1a_temporal", "Random 2T' control", "—"),
            ("A2_temporal", "K=64 Cluster Gemini→CLIP 2T'", "0.66 vs A0; 0.26 vs A1a_t" if m_idx == 0 else "—"),
        ):
            ws.cell(row=cur, column=2, value=arm).font = F_DATA
            ws.cell(row=cur, column=2).alignment = AL_LEFT
            ws.merge_cells(start_row=cur, start_column=3, end_row=cur, end_column=4)
            ws.cell(row=cur, column=3, value=note).font = Font(name=FONT_NAME, size=9, color="333333")
            ws.cell(row=cur, column=3).alignment = AL_LEFT

            for si, seed in enumerate((42, 43, 44)):
                _write_metric_cell(ws.cell(row=cur, column=5 + si), sv_seeds[seed][arm][m_idx], FMT_4)

            is_best = abs(means[arm] - best_mean) < 1e-12
            c_mean = ws.cell(row=cur, column=8, value=f"=AVERAGE(E{cur}:G{cur})")
            c_mean.number_format = FMT_4
            c_mean.alignment = AL_CENTER
            c_mean.font = F_DATA_BOLD if is_best else F_DATA
            if is_best:
                c_mean.fill = FILL_BEST

            c_std = ws.cell(row=cur, column=9, value=f"=STDEV(E{cur}:G{cur})")
            c_std.number_format = FMT_4
            c_std.alignment = AL_CENTER
            c_std.font = F_DATA

            if arm == "A0":
                _write_metric_cell(ws.cell(row=cur, column=10), None)
                _write_metric_cell(ws.cell(row=cur, column=11), None)
            elif arm == "A1a_temporal":
                c_d0 = ws.cell(row=cur, column=10, value=f"=H{cur}-{a0_mean_cell}")
                c_d0.number_format = FMT_DELTA
                c_d0.font = F_DELTA
                c_d0.alignment = AL_CENTER
                _write_metric_cell(ws.cell(row=cur, column=11), None)
            else:
                c_d0 = ws.cell(row=cur, column=10, value=f"=H{cur}-{a0_mean_cell}")
                c_d0.number_format = FMT_DELTA
                c_d0.font = F_DELTA
                c_d0.alignment = AL_CENTER
                c_d1 = ws.cell(row=cur, column=11, value=f"=H{cur}-{a1a_mean_cell}")
                c_d1.number_format = FMT_DELTA
                c_d1.font = F_DELTA
                c_d1.alignment = AL_CENTER

            c_wp = ws.cell(row=cur, column=12, value=wp)
            c_wp.font = Font(name=FONT_NAME, size=9, color="444444")
            c_wp.alignment = AL_CENTER

            seed_refs[f"{arm}_{m_name}"] = f"Full_Ablations!$H${cur}"
            ws.row_dimensions[cur].height = (
                28 if (m_idx == 0 and arm == "A0") else (25 if arm == "A2_temporal" else 20)
            )
            cur += 1

        r_m_end = cur - 1
        ws.merge_cells(start_row=r_m_start, start_column=1, end_row=r_m_end, end_column=1)
        mc = ws.cell(row=r_m_start, column=1, value=m_name)
        mc.font = F_BLOCK
        mc.fill = FILL_BLOCK
        mc.alignment = AL_CENTER
        _apply_block_borders(ws, r_m_start, r_m_end, 1, 12, group_breaks=[4, 7, 11])

    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    n2b = ws.cell(
        row=cur,
        column=1,
        value="Note: Main_Table links STREAM-VAE SMD (28m) cells for A0, A1a_t, and A2_t directly to Table 2B's live AVERAGE formulas (column H). Upstream STREAM-VAE ES baseline = 0.4081 VUS-PR.",
    )
    n2b.font = F_NOTE
    n2b.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 18
    cur += 2

    # =========================================================================
    # TABLE 2C: Colleague CrossAD (PSM & EXP-002 SMD concat loaded from disk)
    # =========================================================================
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    sec2c = ws.cell(
        row=cur,
        column=1,
        value="Table 2C — Colleague Independent CrossAD + ModifiedSFA + Align (Direct TS→VLM→Text)",
    )
    sec2c.font = F_SEC
    sec2c.fill = FILL_TITLE
    sec2c.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 22
    cur += 1

    # Sub-table 2C-i: PSM
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    st_psm = ws.cell(row=cur, column=1, value="2C-i. CrossAD on PSM (step-wise vs paper-style scoring, verified from colleague screenshot)")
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
        (6, 6, "Δ Step vs A0"),
        (7, 7, "Δ Paper vs A0"),
        (8, 9, "% of A2 Gain from A1a"),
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
        lc.font = F_DATA_BOLD if label.startswith("A2") else F_DATA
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
            0: "Baseline (no SFA)",
            1: "Step-wise: A1a random explains 89.0% of A2 gain",
            2: "Stats control < random",
            3: "Paper-style: A1a random explains 75.0% of A2 gain",
            4: "Beats all CrossAD SFA step-wise!",
            5: "Published paper number (ckpt matched)",
        }[i]
        oc = ws.cell(row=cur, column=10, value=obs)
        oc.font = Font(name=FONT_NAME, size=9, italic=True, color="333333")
        oc.alignment = AL_LEFT

        ws.row_dimensions[cur].height = 18
        cur += 1

    _apply_block_borders(ws, r_psm_h, cur - 1, 1, 12, group_breaks=[2, 5, 7, 9])
    cur += 1

    # Sub-table 2C-ii: SMD (concat) — loaded LIVE from crossad/results/
    ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
    st_smd = ws.cell(
        row=cur,
        column=1,
        value="2C-ii. EXP-002 CrossAD on SMD (concat, live from disk) — λ=0.00 disables Align score (ModifiedSFA stays active!)",
    )
    st_smd.font = Font(name=FONT_NAME, size=10, bold=True, color=NAVY_DARK)
    st_smd.fill = FILL_BLOCK
    st_smd.alignment = AL_LEFT
    ws.row_dimensions[cur].height = 19
    cur += 1

    r_smd_h = cur
    smd_headers = [
        "Run", "Mode / SFA / Cond", "best_ep", "|γ_t|", "best_λ*",
        "VUS_PR\n(λ=0, SFA)", "VUS_PR\n(best_λ)", "VUS_ROC\n(best_λ)",
        "AUC_ROC\n(best_λ)", "AUC_PR\n(best_λ)", "F1_best\n(best_λ)", "ΔVUS_PR\n(λ=0 vs base)",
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
        c_run = ws.cell(row=cur, column=1, value=er["run"])
        c_run.font = F_DATA_BOLD if i == 0 else F_DATA
        c_run.alignment = AL_LEFT

        c_msc = ws.cell(row=cur, column=2, value=er["mode_sfa_cond"])
        c_msc.font = Font(name=FONT_NAME, size=8.5, color="333333")
        c_msc.alignment = AL_LEFT

        _write_metric_cell(ws.cell(row=cur, column=3), er["best_ep"], "0")

        c_gt = ws.cell(row=cur, column=4)
        _write_metric_cell(
            c_gt,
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
    n2c = ws.cell(
        row=cur,
        column=1,
        value="* best_λ is swept post-hoc on test over [0, 0.05, 0.1, 0.2, 0.35, 0.5] to mix z_val(recon) + λ·z_val(align). Amber = λ=0.00 (Align score off; ModifiedSFA still active). Peach = smd_crossad_sfa_main (strongest FiLM |γ_t|=0.287, best val_recon=0.0955, WORST VUS-PR=0.2308 → Identity Shortcut!). Raising λ to 0.5 collapses AUC_ROC by −0.08 to −0.12 on all 6 runs.",
    )
    n2c.font = F_NOTE
    n2c.alignment = AL_LEFT_TOP
    ws.row_dimensions[cur].height = 28

    col_widths_2 = {
        1: 26, 2: 27, 3: 10.5, 4: 10.5, 5: 10.5, 6: 11.5,
        7: 11.5, 8: 11.5, 9: 11, 10: 11, 11: 11, 12: 15,
    }
    for col, w in col_widths_2.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.freeze_panes = "C4"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    return seed_refs


# ---------------------------------------------------------------------------
# Sheet 1: Main_Table (exact Table-1 format, separating K=64 vs Direct VLM)
# ---------------------------------------------------------------------------

def build_main_table(ws, exp1: dict[str, Any], exp2: dict[str, Any], seed_refs: dict[str, str]) -> None:
    ws.views.sheetView[0].showGridLines = True

    ws.merge_cells("A1:L1")
    t = ws["A1"]
    t.value = "EXP-001 (TS-SFA) & EXP-002 (CrossAD) — Main Comparison Table (5 Backbones × 4 Datasets, 2 Text Pipelines)"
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
        (3, "SMD (28m)"),
        (5, "SMD (concat)"),
        (7, "PSM"),
        (9, "MSL"),
        (11, "SMAP"),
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
    _apply_block_borders(ws, 2, 3, 1, 12, group_breaks=[2, 4, 6, 8, 10])

    md = exp1["md"]
    sv_s42 = exp1["sv_smd_s42_ep"]
    sv_seeds = exp1["sv_smd_seeds"]
    cr = exp1["conv_recon_smd"]
    cf = exp1["conv_fcst_smd"]

    e2_base = exp2["by_run"]["baseline_smd"]
    e2_a4 = exp2["by_run"]["A4_random_ctrl"]
    e2_a2 = exp2["by_run"]["A2_temporal_only"]

    EMPTY = (None, None)

    def _num(pair: tuple[float | None, float | None], idx: int) -> tuple[float | None, float | None]:
        v = pair[idx]
        return (v, v)

    def _sv_3seed_pair(arm: str) -> list[tuple[Any, float | None]]:
        return [
            (f"={seed_refs[f'{arm}_VUS-PR']}", _mean_3seed(sv_seeds, arm, 0)),
            (f"={seed_refs[f'{arm}_VUS-ROC']}", _mean_3seed(sv_seeds, arm, 1)),
        ]

    def _row_pairs(*pairs: tuple[float | None, float | None]) -> list[tuple[Any, float | None]]:
        out: list[tuple[Any, float | None]] = []
        for p in pairs:
            out.append(_num(p, 0))
            out.append(_num(p, 1))
        return out

    def _p(d: dict[str, tuple[float | None, float | None]], arm: str) -> tuple[float | None, float | None]:
        return d.get(arm, (None, None))

    # Each row: (variant_label, row_type ['model'|'text_a2'|'text_a3'|'delta'], cells_list_of_10)
    blocks: list[tuple[str, bool, list[tuple[str, str, list[tuple[Any, float | None]]]]]] = [
        (
            "Reference",
            True,
            [
                ("PCA-Error", "model", _row_pairs((None, None), (None, None), md["PSM"]["PCA-Error"], md["MSL"]["PCA-Error"], md["SMAP"]["PCA-Error"])),
                ("DLinear (Forecast)", "model", _row_pairs(cf["DLinear"], (None, None), md["PSM"]["ConvTSAE_forecast"]["DLinear"], md["MSL"]["ConvTSAE_forecast"]["DLinear"], md["SMAP"]["ConvTSAE_forecast"]["DLinear"])),
                ("CrossAD Paper (Table 1)", "model", _row_pairs((None, None), (e2_base["vus_pr_best"], e2_base["vus_roc_best"]), (0.5596, 0.7302), (None, None), (None, None))),
            ],
        ),
        (
            "STREAM-VAE\n(Our Team)",
            False,
            [
                ("A0 (No-Text)", "model", _sv_3seed_pair("A0") + _row_pairs((None, None), _p(md["PSM"]["STREAM-VAE"], "A0"), _p(md["MSL"]["STREAM-VAE"], "A0"), _p(md["SMAP"]["STREAM-VAE"], "A0"))),
                ("Control (A1a random)", "model", _sv_3seed_pair("A1a_temporal") + _row_pairs((None, None), (None, None), _p(md["MSL"]["STREAM-VAE"], "A1a_temporal"), _p(md["SMAP"]["STREAM-VAE"], "A1a_temporal"))),
                ("Control (A1b stats)", "model", _row_pairs(_p(sv_s42, "A1b"), (None, None), _p(md["PSM"]["STREAM-VAE"], "A1b"), _p(md["MSL"]["STREAM-VAE"], "A1b"), _p(md["SMAP"]["STREAM-VAE"], "A1b"))),
                ("+ Text (K=64 Cluster, A2_t)*", "text", _sv_3seed_pair("A2_temporal") + _row_pairs((None, None), (None, None), _p(md["MSL"]["STREAM-VAE"], "A2_temporal"), _p(md["SMAP"]["STREAM-VAE"], "A2_temporal"))),
                ("+ Text (Direct VLM, A3_t)*", "text", _row_pairs(_p(sv_s42, "A3_temporal"), (None, None), _p(md["PSM"]["STREAM-VAE"], "A3_temporal"), (None, None), (None, None))),
                ("Δ (Best Text − A0)", "delta", [EMPTY] * 10),
            ],
        ),
        (
            "ConvTSAE (Recon)\n(Our Team)",
            False,
            [
                ("A0 (No-Text)", "model", _row_pairs(_p(cr, "A0"), (None, None), _p(md["PSM"]["ConvTSAE_recon"], "A0"), _p(md["MSL"]["ConvTSAE_recon"], "A0"), _p(md["SMAP"]["ConvTSAE_recon"], "A0"))),
                ("Control (A1a_t / A3shuf_t)", "model", _row_pairs(_p(cr, "A3shuf_temporal"), (None, None), _p(md["PSM"]["ConvTSAE_recon"], "A3shuf_temporal"), _p(md["MSL"]["ConvTSAE_recon"], "A1a_temporal"), _p(md["SMAP"]["ConvTSAE_recon"], "A1a_temporal"))),
                ("+ Text (K=64 Cluster, A2_t)*", "text", _row_pairs(_p(cr, "A2_temporal"), (None, None), (None, None), _p(md["MSL"]["ConvTSAE_recon"], "A2_temporal"), _p(md["SMAP"]["ConvTSAE_recon"], "A2_temporal"))),
                ("+ Text (Direct VLM, A3_t)*", "text", _row_pairs(_p(cr, "A3_temporal"), (None, None), _p(md["PSM"]["ConvTSAE_recon"], "A3_temporal"), (None, None), (None, None))),
                ("Δ (Best Text − A0)", "delta", [EMPTY] * 10),
            ],
        ),
        (
            "ConvTSAE (Forecast)\n(Our Team, H=16)",
            False,
            [
                ("A0 (No-Text)", "model", _row_pairs(_p(cf, "A0"), (None, None), _p(md["PSM"]["ConvTSAE_forecast"], "A0"), _p(md["MSL"]["ConvTSAE_forecast"], "A0"), _p(md["SMAP"]["ConvTSAE_forecast"], "A0"))),
                ("Control (A1a_t / A3shuf_t)", "model", _row_pairs(_p(cf, "A3shuf_temporal"), (None, None), _p(md["PSM"]["ConvTSAE_forecast"], "A3shuf_temporal"), _p(md["MSL"]["ConvTSAE_forecast"], "A1a_temporal"), _p(md["SMAP"]["ConvTSAE_forecast"], "A1a_temporal"))),
                ("+ Text (K=64 Cluster, A2_t)*", "text", _row_pairs(_p(cf, "A2_temporal"), (None, None), (None, None), _p(md["MSL"]["ConvTSAE_forecast"], "A2_temporal"), _p(md["SMAP"]["ConvTSAE_forecast"], "A2_temporal"))),
                ("+ Text (Direct VLM, A3_t)*", "text", _row_pairs(_p(cf, "A3_temporal"), (None, None), _p(md["PSM"]["ConvTSAE_forecast"], "A3_temporal"), (None, None), (None, None))),
                ("Δ (Best Text − A0)", "delta", [EMPTY] * 10),
            ],
        ),
        (
            "MSCAD\n(Our Team, d=256)",
            False,
            [
                ("A0 (No-Text)", "model", _row_pairs((None, None), (None, None), _p(md["PSM"]["MSCAD"], "A0"), _p(md["MSL"]["MSCAD"], "A0"), _p(md["SMAP"]["MSCAD"], "A0"))),
                ("Control (A1a_t / A3shuf_t)", "model", _row_pairs((None, None), (None, None), _p(md["PSM"]["MSCAD"], "A3shuf_temporal"), _p(md["MSL"]["MSCAD"], "A1a_temporal"), _p(md["SMAP"]["MSCAD"], "A1a_temporal"))),
                ("+ Text (K=64 Cluster, A2_t)*", "text", _row_pairs((None, None), (None, None), (None, None), _p(md["MSL"]["MSCAD"], "A2_temporal"), _p(md["SMAP"]["MSCAD"], "A2_temporal"))),
                ("+ Text (Direct VLM, A3_t)*", "text", _row_pairs((None, None), (None, None), _p(md["PSM"]["MSCAD"], "A3_temporal"), (None, None), (None, None))),
                ("Δ (Best Text − A0)", "delta", [EMPTY] * 10),
            ],
        ),
        (
            "CrossAD\n(Colleague, EXP-002)",
            False,
            [
                ("A0 (Baseline)", "model", _row_pairs((None, None), (e2_base["vus_pr_best"], e2_base["vus_roc_best"]), (0.4955, 0.6922), (None, None), (None, None))),
                ("Control (A1a / A4 random)", "model", _row_pairs((None, None), (e2_a4["vus_pr_best"], e2_a4["vus_roc_best"]), (0.5408, 0.7112), (None, None), (None, None))),
                ("+ Text (Direct VLM, A2)**", "text", _row_pairs((None, None), (e2_a2["vus_pr_best"], e2_a2["vus_roc_best"]), (0.5559, 0.7222), (None, None), (None, None))),
                ("Δ (Text − A0)", "delta", [EMPTY] * 10),
            ],
        ),
    ]

    cur = 4
    for bk_label, is_ref, rows in blocks:
        r_blk_start = cur
        best_per_col: list[float | None] = [None] * 10
        if not is_ref:
            for ci in range(10):
                cands = [
                    r_cells[ci][1]
                    for _, r_type, r_cells in rows
                    if r_type != "delta" and r_cells[ci][1] is not None
                ]
                best_per_col[ci] = max(cands) if cands else None

        r_a0 = r_blk_start
        text_row_offsets = [idx for idx, (_, rt, _) in enumerate(rows) if rt == "text"]
        r_text_start = r_blk_start + text_row_offsets[0] if text_row_offsets else r_blk_start
        r_text_end = r_blk_start + text_row_offsets[-1] if text_row_offsets else r_blk_start

        for variant_label, r_type, r_cells in rows:
            c_var = ws.cell(row=cur, column=2, value=variant_label)
            if r_type == "delta":
                c_var.font = F_DELTA
                c_var.fill = FILL_DELTA
                c_var.alignment = AL_LEFT
                for ci in range(10):
                    col = 3 + ci
                    col_l = get_column_letter(col)
                    if r_text_start == r_text_end:
                        formula = f'=IF(AND(ISNUMBER({col_l}{r_text_start}),ISNUMBER({col_l}{r_a0})),{col_l}{r_text_start}-{col_l}{r_a0},"—")'
                    else:
                        formula = f'=IF(AND(COUNT({col_l}{r_text_start}:{col_l}{r_text_end})>0,ISNUMBER({col_l}{r_a0})),MAX({col_l}{r_text_start}:{col_l}{r_text_end})-{col_l}{r_a0},"—")'
                    cell = ws.cell(row=cur, column=col, value=formula)
                    cell.number_format = FMT_DELTA
                    cell.alignment = AL_CENTER
                    cell.fill = FILL_DELTA

                    text_vals = [
                        rows[off][2][ci][1]
                        for off in text_row_offsets
                        if rows[off][2][ci][1] is not None
                    ]
                    v_a0 = rows[0][2][ci][1]
                    if text_vals and v_a0 is not None:
                        diff = max(text_vals) - v_a0
                        cell.font = F_DELTA_POS if diff > 0.005 else (F_DELTA_NEG if diff < -0.005 else F_DELTA)
                    else:
                        cell.font = F_DATA_MUTED
                ws.row_dimensions[cur].height = 19
            else:
                c_var.font = F_DATA
                c_var.alignment = AL_LEFT
                if is_ref:
                    c_var.fill = FILL_WHITE
                for ci in range(10):
                    col = 3 + ci
                    disp_val, num_val = r_cells[ci]
                    is_best = (
                        not is_ref
                        and num_val is not None
                        and best_per_col[ci] is not None
                        and abs(num_val - best_per_col[ci]) < 1e-12
                    )
                    _write_metric_cell(ws.cell(row=cur, column=col), disp_val, FMT_4, is_best=is_best)
                ws.row_dimensions[cur].height = 19.5
            cur += 1

        r_blk_end = cur - 1
        ws.merge_cells(start_row=r_blk_start, start_column=1, end_row=r_blk_end, end_column=1)
        bc = ws.cell(row=r_blk_start, column=1, value=bk_label)
        bc.font = F_BLOCK
        bc.fill = FILL_BLOCK
        bc.alignment = AL_CENTER
        _apply_block_borders(ws, r_blk_start, r_blk_end, 1, 12, group_breaks=[2, 4, 6, 8, 10])

    # Footnotes block
    cur += 1
    footnotes = [
        "Protocols & Reading Guide:",
        "1. SMD (28m) = macro average over 28 individual SMD machines (eval_stride=1, causal endpoint scoring). SMD (concat) = single concatenated SMD test series (EXP-002 / CrossAD protocol) — NEVER compare directly across these two columns.",
        "2. * Two text pipelines separated explicitly: K=64 Cluster (A2_t: stats→Gemini→CLIP centroids, used on SMD 28m/MSL/SMAP) vs Direct TS→VLM→Text (A3_t & CrossAD: per-window VLM captions→CLIP, used on SMD/PSM). Neither beats A0 + Control consistently. STREAM-VAE SMD (28m) A0, A1a_t, A2_t are 3-seed means [42,43,44] linked live from Full_Ablations Table 2B.",
        "3. ** CrossAD (Colleague, EXP-002 Direct VLM): SMD (concat) loads live from crossad/results/ (A2_temporal_only at best_λ=0.05 gives 0.2351/0.8530; fair λ=0.00 SFA-only = 0.2345/0.8581). Note: λ weights the auxiliary TextTSAlign score (z_val(recon)+λ·z_val(align)) swept post-hoc on test; λ=0.00 turns OFF Align while ModifiedSFA stays active (4/6 runs chose λ=0.00). PSM shows paper-style VUS-PR/VUS-ROC (A1a random explains 75.0% of A2 gain; step-wise 89.0%, and PCA-Error 0.5423 beats all SFA).",
        "4. Green bold = best model row within each backbone block per column. Green/red italic Δ = |Δ| > 0.005 vs A0. Full 11-arm ablations, acausal [curr] diagnostics, |γ_t| Identity Shortcut evidence, MoE gating, and STREAM-VAE [win_mean_end] bright spots (SMAP 0.1976, MSL 0.1813) are in Sheet 2 (Full_Ablations).",
    ]
    for idx, line in enumerate(footnotes):
        ws.merge_cells(start_row=cur, start_column=1, end_row=cur, end_column=12)
        fc = ws.cell(row=cur, column=1, value=line)
        fc.font = Font(name=FONT_NAME, size=9, bold=(idx == 0), italic=(idx > 0), color="333333")
        fc.alignment = AL_LEFT_TOP
        ws.row_dimensions[cur].height = 17 if idx == 0 else (36 if idx == 3 else (28 if idx == 2 else 22))
        cur += 1

    col_widths_1 = {
        1: 21, 2: 29,
        3: 11.5, 4: 11.5,
        5: 11.5, 6: 11.5,
        7: 11.5, 8: 11.5,
        9: 11.5, 10: 11.5,
        11: 11.5, 12: 11.5,
    }
    for col, w in col_widths_1.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    ws.freeze_panes = "C4"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1


def main() -> None:
    import sys

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_PATH
    exp1 = load_exp001_data()
    exp2 = load_exp002_crossad_smd()

    wb = Workbook()
    ws_main = wb.active
    ws_main.title = "Main_Table"
    ws_full = wb.create_sheet("Full_Ablations")

    seed_refs = build_full_ablations(ws_full, exp1, exp2)
    build_main_table(ws_main, exp1, exp2, seed_refs)

    ws_main.sheet_properties.tabColor = NAVY_DARK
    ws_full.sheet_properties.tabColor = NAVY_MID

    wb.save(out_path)
    print(f"Saved workbook: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Sheets: {wb.sheetnames}")
    print(f"EXP-002 runs loaded live: {len(exp2['rows'])} (incl. baseline)")
    print(f"Linked 3-seed cells: {seed_refs}")


if __name__ == "__main__":
    main()

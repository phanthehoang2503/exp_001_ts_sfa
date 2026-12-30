#!/usr/bin/env python3
"""Generate paper-ready PSM ablation review workbook comparing CLIP+FiLM, BGE+xattn, and Gaussian noise.

Reads local verified JSONs in results/:
  - multidataset_psm_results.json
  - multidataset_psm_crossad_results.json
  - multidataset_psm_bge_xattn.json
  - multidataset_psm_gauss_noise.json
  - stage0_encoder_bakeoff.json

Output:
  04_experiments/exp_001_ts_sfa/exp_001_psm_ablation_review.xlsx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"
OUT_PATH = EXP_DIR / "exp_001_psm_ablation_review.xlsx"

METRIC_KEYS = ("VUS-PR", "VUS-ROC", "AUPRC", "AUROC", "Best-F1", "PA-F1-best")
METRIC_LABELS = ("VUS-PR (%)", "VUS-ROC (%)", "AUPRC (%)", "AUROC (%)", "Best-F1 (%)", "PA-F1 (%)")

# Palette
NAVY = "1F3864"
BLUE_MID = "2F5597"
SUBHDR = "D9E2F3"
BLOCK_BG = "EDF2F8"
GREEN_BG = "E2EFDA"
GREEN_FG = "1E6B34"
RED_BG = "FCE4D6"
RED_FG = "9C0006"
AMBER_BG = "FFF2CC"
AMBER_FG = "7F6000"
GRAY_BG = "F5F7FA"
BORDER_HEX = "BFBFBF"
WHITE = "FFFFFF"

THIN = Side(style="thin", color=BORDER_HEX)
MED = Side(style="medium", color=NAVY)
BORDER_GRID = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
BORDER_HDR = Border(left=THIN, right=THIN, top=MED, bottom=MED)

FN = "Calibri"
F_TITLE = Font(name=FN, size=13, bold=True, color=WHITE)
F_SUB = Font(name=FN, size=9.5, italic=True, color="333333")
F_HDR = Font(name=FN, size=10, bold=True, color=WHITE)
F_SUBHDR = Font(name=FN, size=9.5, bold=True, color=NAVY)
F_BLK = Font(name=FN, size=10, bold=True, color=NAVY)
F_DATA = Font(name=FN, size=10, color="111111")
F_BEST = Font(name=FN, size=10, bold=True, color=GREEN_FG)
F_POS = Font(name=FN, size=10, bold=True, color=GREEN_FG)
F_NEG = Font(name=FN, size=10, bold=True, color=RED_FG)
F_WARN = Font(name=FN, size=9.5, bold=True, color=AMBER_FG)
F_MUTED = Font(name=FN, size=9.5, italic=True, color="666666")
F_BOLD = Font(name=FN, size=10, bold=True, color="111111")

FILL_NAVY = PatternFill("solid", fgColor=NAVY)
FILL_BLUE = PatternFill("solid", fgColor=BLUE_MID)
FILL_SUBHDR = PatternFill("solid", fgColor=SUBHDR)
FILL_BLK = PatternFill("solid", fgColor=BLOCK_BG)
FILL_BEST = PatternFill("solid", fgColor=GREEN_BG)
FILL_RED = PatternFill("solid", fgColor=RED_BG)
FILL_WARN = PatternFill("solid", fgColor=AMBER_BG)
FILL_GRAY = PatternFill("solid", fgColor=GRAY_BG)
FILL_WHITE = PatternFill("solid", fgColor=WHITE)

AL_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
AL_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_R = Alignment(horizontal="right", vertical="center")


def _load(name: str) -> dict[str, Any]:
    p = RES_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing required JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _pct(entry: dict[str, Any] | None, key: str) -> float | None:
    if not entry:
        return None
    m = entry.get("metrics", entry) if isinstance(entry, dict) else None
    if not isinstance(m, dict):
        return None
    v = m.get(key)
    return None if v is None else round(float(v) * 100.0, 2)


def _diag(entry: dict[str, Any] | None, key: str, fallback: str | None = None) -> float | None:
    if not entry or not isinstance(entry, dict):
        return None
    dg = entry.get("diag") or {}
    v = dg.get(key)
    if v is None and fallback:
        v = dg.get(fallback)
    return None if v is None else round(float(v), 4)


def _auto_widths(ws, widths: dict[int, float]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w


def _banner(ws, max_col: int, title: str, subtitle: str) -> int:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    c1 = ws.cell(1, 1, title)
    c1.font = F_TITLE
    c1.fill = FILL_NAVY
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
    c2 = ws.cell(2, 1, subtitle)
    c2.font = F_SUB
    c2.fill = FILL_GRAY
    c2.alignment = Alignment(horizontal="left", vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 20
    return 4


def _build_psm_comparison(
    wb: Workbook,
    clip_res: dict[str, Any],
    bge_res: dict[str, Any],
    gauss_res: dict[str, Any],
) -> None:
    ws = wb.active
    ws.title = "PSM_Comparison"
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "Backbone",
        "Encoder / Source",
        "Fusion",
        "Arm",
        "Causal?",
        *METRIC_LABELS,
        "Δ VUS-PR vs A0",
        "Δ VUS-PR vs Shuf",
        "delta_rms",
        "attn_ent",
        "Notes / Verdict",
    ]
    n_col = len(headers)
    r = _banner(
        ws,
        n_col,
        "EXP-001 PSM Ablation Audit — CLIP+FiLM vs BGE+xattn vs Gaussian Noise",
        "All metrics in % (higher is better). seed=42, train=(132481,25), test=(87841,25), pos_rate=27.76%. Δ columns use live Excel formulas.",
    )

    for j, h in enumerate(headers, 1):
        c = ws.cell(r, j, h)
        c.font = F_HDR
        c.fill = FILL_BLUE
        c.alignment = AL_C
        c.border = BORDER_HDR
    ws.row_dimensions[r].height = 28
    ws.freeze_panes = f"E{r+1}"
    r += 1

    # Reference PCA-Error row
    pca = bge_res.get("PCA-Error") or clip_res.get("PCA-Error")
    ws.cell(r, 1, "Reference").font = F_BLK
    ws.cell(r, 2, "PCA-Error").font = F_BLK
    ws.cell(r, 3, "None").font = F_DATA
    ws.cell(r, 4, "Baseline").font = F_DATA
    ws.cell(r, 5, "Yes").font = F_DATA
    for idx, mk in enumerate(METRIC_KEYS):
        cell = ws.cell(r, 6 + idx, _pct(pca, mk))
        cell.number_format = "0.00"
        cell.alignment = AL_C
        cell.font = F_BOLD if mk == "VUS-PR" else F_DATA
    ws.cell(r, 16, "0-train linear baseline").alignment = AL_L
    ws.cell(r, 16).font = F_MUTED
    for j in range(1, n_col + 1):
        c = ws.cell(r, j)
        c.fill = FILL_BLK
        c.border = BORDER_GRID
        if j <= 5:
            c.alignment = AL_C if j == 5 else AL_L
    ws.row_dimensions[r].height = 20
    r += 1

    backbones = ["STREAM-VAE", "ConvTSAE_recon", "ConvTSAE_forecast", "MSCAD", "CrossAD"]
    for bb in backbones:
        # Optional DLinear reference row inside ConvTSAE_forecast
        rows_spec: list[tuple[str, str, str, str, dict[str, Any] | None, str, str]] = []
        if bb == "ConvTSAE_forecast" and clip_res.get(bb, {}).get("DLinear"):
            rows_spec.append(("Numeric", "None", "DLinear", "Yes", clip_res[bb]["DLinear"], "ref", "PA-F1 trap ref"))

        # CLIP + FiLM block
        c_arms = clip_res.get(bb, {})
        for arm_k, lbl, causal, grp, note in [
            ("A0", "A0 (base)", "Yes", "clip_a0", "CLIP run base"),
            ("A3_temporal", "A3 (VLM)", "Yes", "clip_vlm", "CLIP+FiLM causal"),
            ("A3shuf_temporal", "A3shuf", "Yes", "clip_shuf", "CLIP+FiLM shuffled"),
            ("A3curr_temporal", "A3curr", "No", "clip_curr", "Acausal diag"),
        ]:
            if arm_k in c_arms:
                rows_spec.append(("CLIP-512", "FiLM-t", lbl, causal, c_arms[arm_k], grp, note))

        # BGE + xattn block
        b_arms = bge_res.get(bb, {})
        for arm_k, lbl, causal, grp, note in [
            ("A0", "A0 (base)", "Yes", "bge_a0", "BGE run base"),
            ("A3_xattn", "A3 (VLM)", "Yes", "bge_vlm", "BGE+xattn causal"),
            ("A3shuf_xattn", "A3shuf", "Yes", "bge_shuf", "BGE+xattn shuffled"),
            ("A3curr_xattn", "A3curr", "No", "bge_curr", "Acausal diag"),
        ]:
            if arm_k in b_arms:
                rows_spec.append(("BGE-768", "xattn", lbl, causal, b_arms[arm_k], grp, note))

        # Gaussian noise block
        g_arms = gauss_res.get(bb, {})
        for arm_k, enc_lbl, fus_lbl, lbl, grp, note in [
            ("Gauss_iso_xattn", "Gauss-Iso", "xattn", "Noise-iso", "g_iso_x", "Pure noise, cos≈0.00"),
            ("Gauss_cone_xattn", "Gauss-Cone", "xattn", "Noise-cone", "g_cone_x", "Cone noise, cos≈0.77"),
            ("Gauss_iso_temporal", "Gauss-Iso", "FiLM-t", "Noise-iso", "g_iso_f", "Pure noise FiLM"),
        ]:
            if arm_k in g_arms:
                rows_spec.append((enc_lbl, fus_lbl, lbl, "Yes", g_arms[arm_k], grp, note))

        # Record row indices for live delta formulas (anchored per encoder/fusion group)
        start_r = r
        row_map: dict[str, int] = {}
        vus_vals: list[tuple[int, float]] = []
        for idx_row, (enc_lbl, fus_lbl, arm_lbl, causal, entry, grp, note) in enumerate(rows_spec):
            row_map[grp] = r
            v = _pct(entry, "VUS-PR")
            if v is not None:
                vus_vals.append((r, v))
            r += 1

        # Rewind and write rows with live formulas
        r = start_r
        best_vus = max((v for _, v in vus_vals), default=None)
        for enc_lbl, fus_lbl, arm_lbl, causal, entry, grp, note in rows_spec:
            ws.cell(r, 1, bb).font = F_BLK
            ws.cell(r, 2, enc_lbl).font = F_DATA
            ws.cell(r, 3, fus_lbl).font = F_DATA
            ws.cell(r, 4, arm_lbl).font = F_DATA
            ws.cell(r, 5, causal).font = F_WARN if causal == "No" else F_DATA
            ws.cell(r, 5).alignment = AL_C

            row_fill = FILL_RED if causal == "No" else (FILL_WARN if grp.startswith("g_") else FILL_WHITE)

            for j, mk in enumerate(METRIC_KEYS):
                val = _pct(entry, mk)
                c = ws.cell(r, 6 + j, val)
                c.number_format = "0.00"
                c.alignment = AL_C
                if mk == "VUS-PR" and best_vus is not None and val == best_vus:
                    c.font = F_BEST
                    c.fill = FILL_BEST
                else:
                    c.font = F_DATA
                    c.fill = row_fill

            # Live Δ formulas against matching A0 and Shuf
            if grp.startswith("clip_"):
                a0_r = row_map.get("clip_a0")
                sh_r = row_map.get("clip_shuf")
            elif grp == "g_iso_f":
                a0_r = row_map.get("clip_a0")
                sh_r = row_map.get("clip_shuf")
            else:
                a0_r = row_map.get("bge_a0")
                sh_r = row_map.get("bge_shuf")

            c_da0 = ws.cell(r, 12, f"=F{r}-F{a0_r}" if a0_r and a0_r != r and grp != "ref" else (0.0 if a0_r == r else None))
            c_dsh = ws.cell(r, 13, f"=F{r}-F{sh_r}" if sh_r and sh_r != r and grp != "ref" else (0.0 if sh_r == r else None))
            for cd in (c_da0, c_dsh):
                cd.number_format = "+0.00;-0.00;0.00"
                cd.alignment = AL_C
                cd.fill = row_fill
                cd.font = F_DATA

            dr = _diag(entry, "delta_rms", "gamma_t_abs") if entry else None
            en = _diag(entry, "attn_ent", "alpha_mean") if entry else None
            cd1 = ws.cell(r, 14, dr)
            cd1.number_format = "0.0000"
            cd1.alignment = AL_C
            cd1.fill = row_fill
            cd1.font = F_DATA
            cd2 = ws.cell(r, 15, en)
            cd2.number_format = "0.000"
            cd2.alignment = AL_C
            cd2.fill = row_fill
            cd2.font = F_DATA

            cn = ws.cell(r, 16, note)
            cn.font = F_MUTED
            cn.alignment = AL_L
            cn.fill = row_fill

            for j in range(1, 6):
                cc = ws.cell(r, j)
                cc.fill = row_fill
                if j != 5:
                    cc.alignment = AL_L
            for j in range(1, n_col + 1):
                ws.cell(r, j).border = BORDER_GRID
            ws.row_dimensions[r].height = 19
            r += 1

        # Blank separator row
        ws.row_dimensions[r].height = 8
        r += 1

    _auto_widths(
        ws,
        {
            1: 19, 2: 13, 3: 9, 4: 13, 5: 8,
            6: 11, 7: 12, 8: 11, 9: 11, 10: 11, 11: 10,
            12: 13, 13: 13, 14: 10, 15: 9, 16: 24,
        },
    )


def _build_gaussian_summary(
    wb: Workbook,
    clip_res: dict[str, Any],
    bge_res: dict[str, Any],
    gauss_res: dict[str, Any],
) -> None:
    ws = wb.create_sheet("Gaussian_vs_Text_Summary")
    ws.views.sheetView[0].showGridLines = True

    cols = [
        "Backbone",
        "A0 (BGE run)",
        "CLIP+FiLM VLM",
        "CLIP+FiLM Shuf",
        "BGE+xattn VLM",
        "BGE+xattn Shuf",
        "Gauss_iso xattn",
        "Gauss_cone xattn",
        "Gauss_iso FiLM",
        "Best Non-Text",
        "BGE VLM - Best Non-Text",
        "VLM Wins?",
    ]
    n_col = len(cols)
    r = _banner(
        ws,
        n_col,
        "Executive Summary: Does Real Text Beat Shuffled Text or Pure Gaussian Noise on PSM?",
        "Top table: VUS-PR (%). Bottom table: AUPRC (%). Live Excel formulas compute Best Non-Text = MAX(A0, Shuf, Gauss_*), Δ, and win check.",
    )

    backbones = ["STREAM-VAE", "ConvTSAE_recon", "ConvTSAE_forecast", "MSCAD", "CrossAD"]
    for table_title, mk in [("Table A — VUS-PR (%)", "VUS-PR"), ("Table B — AUPRC (%)", "AUPRC")]:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=n_col)
        ct = ws.cell(r, 1, table_title)
        ct.font = F_SUBHDR
        ct.fill = FILL_SUBHDR
        ct.alignment = AL_L
        ws.row_dimensions[r].height = 22
        r += 1

        for j, h in enumerate(cols, 1):
            c = ws.cell(r, j, h)
            c.font = F_HDR
            c.fill = FILL_BLUE
            c.alignment = AL_C
            c.border = BORDER_HDR
        ws.row_dimensions[r].height = 28
        r += 1

        first_data_r = r
        for bb in backbones:
            ca = clip_res.get(bb, {})
            ba = bge_res.get(bb, {})
            ga = gauss_res.get(bb, {})
            vals = [
                _pct(ba.get("A0"), mk),
                _pct(ca.get("A3_temporal"), mk),
                _pct(ca.get("A3shuf_temporal"), mk),
                _pct(ba.get("A3_xattn"), mk),
                _pct(ba.get("A3shuf_xattn"), mk),
                _pct(ga.get("Gauss_iso_xattn"), mk),
                _pct(ga.get("Gauss_cone_xattn"), mk),
                _pct(ga.get("Gauss_iso_temporal"), mk),
            ]
            c0 = ws.cell(r, 1, bb)
            c0.font = F_BLK
            c0.alignment = AL_L
            c0.fill = FILL_WHITE
            c0.border = BORDER_GRID

            for j, v in enumerate(vals, 2):
                c = ws.cell(r, j, v)
                c.number_format = "0.00"
                c.alignment = AL_C
                c.font = F_DATA
                c.fill = FILL_WARN if j in (7, 8, 9) and v is not None else FILL_WHITE
                c.border = BORDER_GRID

            # Live formulas
            c_best = ws.cell(r, 10, f"=MAX(B{r},D{r},F{r}:I{r})")
            c_best.number_format = "0.00"
            c_best.alignment = AL_C
            c_best.font = F_BOLD
            c_best.fill = FILL_GRAY
            c_best.border = BORDER_GRID

            c_diff = ws.cell(r, 11, f"=E{r}-J{r}")
            c_diff.number_format = "+0.00;-0.00;0.00"
            c_diff.alignment = AL_C
            c_diff.font = F_BOLD
            c_diff.fill = FILL_WHITE
            c_diff.border = BORDER_GRID

            c_win = ws.cell(r, 12, f'=IF(E{r}>J{r},"YES","NO")')
            c_win.alignment = AL_C
            c_win.font = F_BOLD
            c_win.fill = FILL_RED
            c_win.border = BORDER_GRID
            ws.row_dimensions[r].height = 20
            r += 1

        last_data_r = r - 1
        # Average row (live formula)
        ws.cell(r, 1, "Macro Mean").font = F_BLK
        ws.cell(r, 1).alignment = AL_L
        ws.cell(r, 1).fill = FILL_BLK
        ws.cell(r, 1).border = BORDER_HDR
        for j in range(2, 12):
            col_l = get_column_letter(j)
            c = ws.cell(r, j, f"=AVERAGE({col_l}{first_data_r}:{col_l}{last_data_r})")
            c.number_format = "+0.00;-0.00;0.00" if j == 11 else "0.00"
            c.alignment = AL_C
            c.font = F_BOLD
            c.fill = FILL_BLK
            c.border = BORDER_HDR
        cw = ws.cell(r, 12, f'=COUNTIF(L{first_data_r}:L{last_data_r},"YES")&" / "&COUNTA(A{first_data_r}:A{last_data_r})')
        cw.alignment = AL_C
        cw.font = F_BOLD
        cw.fill = FILL_BLK
        cw.border = BORDER_HDR
        ws.row_dimensions[r].height = 22
        r += 2

    _auto_widths(ws, {1: 19, 2: 12, 3: 13, 4: 13, 5: 13, 6: 13, 7: 14, 8: 15, 9: 13, 10: 13, 11: 18, 12: 11})


def _build_stage0_sheet(wb: Workbook, s0: dict[str, Any]) -> None:
    ws = wb.create_sheet("Stage0_Encoder_Bakeoff")
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "Encoder", "N", "Dim", "MeanCos", "p95Cos", "EffRank", "Top5Var", "NegMargin",
        "CurrCent AUROC", "CurrKNN5 AUROC", "CurrKNN5 AUPRC", "OracleLP AUROC",
        "PastCent AUROC", "PastKNN5 AUROC", "RegCont",
    ]
    r = _banner(
        ws,
        len(headers),
        "Stage 0 Zero-Train Encoder Bake-Off — SMD 28/28 Raw VLM Captions (7,323 blocks)",
        "Geometry (train-only), negation sanity check (NegMargin = cos(same) - cos(neg)), current-block anomaly ceiling, and causal past→curr signal.",
    )
    for j, h in enumerate(headers, 1):
        c = ws.cell(r, j, h)
        c.font = F_HDR
        c.fill = FILL_BLUE
        c.alignment = AL_C
        c.border = BORDER_HDR
    ws.row_dimensions[r].height = 28
    ws.freeze_panes = f"B{r+1}"
    r += 1

    summaries = s0.get("summaries", [])
    best_knn = max((s["metrics"].get("curr_knn5_auroc") or -1 for s in summaries if s["n_machines"] == 28), default=-1)
    for s in summaries:
        g = s["geometry"]
        p = s.get("phrases") or {}
        m = s["metrics"]
        vals = [
            s["name"], s["n_machines"], s["dim"],
            g.get("mean_pairwise_cos"), g.get("p95_cos"), g.get("centered_eff_rank"), g.get("top5_var"),
            p.get("neg_margin"),
            m.get("curr_centroid_auroc"), m.get("curr_knn5_auroc"), m.get("curr_knn5_auprc"),
            m.get("curr_linprobe_oracle_auroc"), m.get("past_centroid_auroc"), m.get("past_knn5_auroc"),
            m.get("regime_continuity"),
        ]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j, v)
            c.border = BORDER_GRID
            if j == 1:
                c.font = F_BLK
                c.alignment = AL_L
            elif j in (2, 3):
                c.font = F_DATA
                c.alignment = AL_C
            else:
                c.alignment = AL_C
                c.number_format = "0.0" if j == 6 else ("0.000" if j in (4, 5, 7, 8, 15) else "0.0000")
                if j == 10 and s["n_machines"] == 28 and v == best_knn:
                    c.font = F_BEST
                    c.fill = FILL_BEST
                else:
                    c.font = F_DATA
        ws.row_dimensions[r].height = 19
        r += 1

    # Apples-to-apples 6-machine block
    r += 1
    sub_hdrs = ["Encoder (6-machine subset)", "CurrCent AUROC", "CurrKNN5 AUROC", "PastKNN5 AUROC", "RegCont"]
    for j, h in enumerate(sub_hdrs, 1):
        c = ws.cell(r, j, h)
        c.font = F_SUBHDR
        c.fill = FILL_SUBHDR
        c.alignment = AL_C
        c.border = BORDER_HDR
    ws.row_dimensions[r].height = 22
    r += 1
    for s in summaries:
        ms = s.get("metrics_sub6") or {}
        row_v = [s["name"], ms.get("curr_centroid_auroc"), ms.get("curr_knn5_auroc"), ms.get("past_knn5_auroc"), ms.get("regime_continuity")]
        for j, v in enumerate(row_v, 1):
            c = ws.cell(r, j, v)
            c.border = BORDER_GRID
            c.font = F_BLK if j == 1 else F_DATA
            c.alignment = AL_L if j == 1 else AL_C
            if j > 1:
                c.number_format = "0.000" if j == 5 else "0.0000"
        ws.row_dimensions[r].height = 19
        r += 1

    _auto_widths(
        ws,
        {1: 27, 2: 5, 3: 6, 4: 9, 5: 8, 6: 9, 7: 9, 8: 10, 9: 14, 10: 14, 11: 14, 12: 14, 13: 14, 14: 14, 15: 9},
    )


def _build_audit_notes(
    wb: Workbook,
    clip_path: str,
    bge_path: str,
    gauss_path: str,
    gauss_j: dict[str, Any],
) -> None:
    ws = wb.create_sheet("Audit_Notes")
    ws.views.sheetView[0].showGridLines = True
    r = _banner(
        ws,
        2,
        "Audit Provenance & Scientific Conclusions",
        "Complete trace of input JSONs, Gaussian control geometry, and key takeaways from EXP-001 PSM encoder/fusion/noise ablations.",
    )
    items = [
        ("Repository Commit", "exp_001_ts_sfa @ main 7fb7853 (Colab NVIDIA L4, bf16 AMP, seed=42)"),
        ("Dataset", "PSM — train=(132481, 25), test=(87841, 25), pos_rate=27.76%, 1,147 strict-in VLM caption blocks"),
        ("CLIP+FiLM Source JSONs", f"{clip_path} + multidataset_psm_crossad_results.json"),
        ("BGE+xattn Source JSON", bge_path),
        ("Gaussian Noise JSON", gauss_path),
        ("BGE Train Mean Cosine", f"{gauss_j.get('bge_train_mean_cos', 0.0):.4f} (matched by Gauss_cone)"),
        ("Gaussian Controls", "Gauss_iso (768d unit-sphere white noise, mean_cos≈0.00) | Gauss_cone (train μ+σ matched, mean_cos≈0.77, zero text semantics)"),
        ("Key Finding 1 (Encoder)", "Stage 0 SMD 28/28: BGE_base_raw beat CLIP_raw on curr kNN-5 AUROC (0.6884 vs 0.6357) and AUPRC (0.2952 vs 0.2257, +31%). Centering hurt kNN-5 on every dense encoder."),
        ("Key Finding 2 (Negation)", "MiniLM-NLI solved negation (NegMargin +0.239/+0.635 vs CLIP -0.016) yet scored worse because amplifying 'abrupt change' exposes VLM's 63.5% normal false positives."),
        ("Key Finding 3 (Fusion)", "On PSM, BGE+xattn beat max(A0, Shuf) on 0/5 backbones. Less destructive than CLIP+FiLM only because residual cross-attention can mute uninformative text (CrossAD d_rms=0.0177)."),
        ("Key Finding 4 (Gaussian)", "See Gaussian_vs_Text_Summary sheet for direct comparison between real text embeddings and pure isotropic/cone Gaussian noise across STREAM-VAE, ConvTSAE, and MSCAD."),
    ]
    ws.cell(r, 1, "Item").font = F_HDR
    ws.cell(r, 1).fill = FILL_BLUE
    ws.cell(r, 1).alignment = AL_C
    ws.cell(r, 1).border = BORDER_HDR
    ws.cell(r, 2, "Detail").font = F_HDR
    ws.cell(r, 2).fill = FILL_BLUE
    ws.cell(r, 2).alignment = AL_C
    ws.cell(r, 2).border = BORDER_HDR
    r += 1
    for k, v in items:
        ck = ws.cell(r, 1, k)
        cv = ws.cell(r, 2, v)
        ck.font = F_BLK
        ck.alignment = AL_L
        ck.fill = FILL_GRAY
        ck.border = BORDER_GRID
        cv.font = F_DATA
        cv.alignment = AL_L
        cv.fill = FILL_WHITE
        cv.border = BORDER_GRID
        ws.row_dimensions[r].height = 24
        r += 1
    _auto_widths(ws, {1: 28, 2: 96})


def main() -> None:
    clip_j = _load("multidataset_psm_results.json")
    clip_ca_j = _load("multidataset_psm_crossad_results.json")
    bge_j = _load("multidataset_psm_bge_xattn.json")
    gauss_j = _load("multidataset_psm_gauss_noise.json")
    s0_j = _load("stage0_encoder_bakeoff.json")

    clip_res = dict(clip_j["results"])
    clip_res.update(clip_ca_j["results"])
    bge_res = dict(bge_j["results"])
    gauss_res = dict(gauss_j["results"])

    wb = Workbook()
    _build_psm_comparison(wb, clip_res, bge_res, gauss_res)
    _build_gaussian_summary(wb, clip_res, bge_res, gauss_res)
    _build_stage0_sheet(wb, s0_j)
    _build_audit_notes(
        wb,
        "multidataset_psm_results.json",
        "multidataset_psm_bge_xattn.json",
        "multidataset_psm_gauss_noise.json",
        gauss_j,
    )

    wb.save(OUT_PATH)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, sheets={wb.sheetnames})")


if __name__ == "__main__":
    main()

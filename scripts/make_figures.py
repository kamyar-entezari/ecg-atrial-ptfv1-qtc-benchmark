from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch, Rectangle
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import precision_recall_curve, roc_curve

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import models_tabular as mt
import protocol as proto

# Okabe-Ito colorblind-safe palette (light journal theme)
OI = {
    "ink": "#0F172A",
    "slate": "#475569",
    "muted": "#64748B",
    "light": "#CBD5E1",
    "grid": "#E2E8F0",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
}

FEATURE_LABELS = {
    "ptfv1_neg_amp_uv": "PTFV1 Neg. Amp (µV)",
    "ptfv1_area_uv_ms": "PTFV1 Area (µV·ms)",
    "age_clean": "Age (years)",
    "ptfv1_classic_uv_ms": "PTFV1 Classic (µV·ms)",
    "p_wave_dispersion_ms": "P-Wave Dispersion (ms)",
    "p_dur_global_ms": "Global P Duration (ms)",
    "qtc_hodges_ms": "QTc Hodges (ms)",
    "qrs_dur_ms": "QRS Duration (ms)",
    "p_amp_II_uv": "Lead II P Amp (µV)",
    "pr_interval_ms": "PR Interval (ms)",
    "hr_bpm": "Heart Rate (bpm)",
    "cornell_uv": "Cornell Voltage (µV)",
    "sokolow_lyon_uv": "Sokolow–Lyon (µV)",
    "peguero_uv": "Peguero–Lo Presti (µV)",
    "p_dur_II_ms": "Lead II P Duration (ms)",
    "p_macruz_index": "Macruz Index",
    "ptfv1_neg_dur_ms": "PTFV1 Neg. Dur (ms)",
    "median_rr_ms": "Median RR (ms)",
    "tpe_ms": "Tp–e Interval (ms)",
    "sex": "Sex (1=Female)",
    "pr_segment_ms": "PR Segment (ms)",
    "p_dur_II_dwt_ms": "Lead II P Dur. DWT (ms)",
    "qt_global_ms": "Global QT (ms)",
    "tpe_global_ms": "Global Tp–e (ms)",
    "tpe_V5_ms": "Lead V5 Tp–e (ms)",
    "tpe_V2_ms": "Lead V2 Tp–e (ms)",
}


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.edgecolor": OI["slate"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": OI["ink"],
            "ytick.color": OI["ink"],
            "svg.fonttype": "path",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_both(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_stem.with_suffix(".png")
    svg_p = out_stem.with_suffix(".svg")
    fig.savefig(png_p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_p, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"  Saved -> {png_p.name} (300 DPI) + {svg_p.name}", flush=True)


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, single rater: ICC(2,1)."""
    v = np.isfinite(x) & np.isfinite(y)
    mat = np.column_stack([x[v], y[v]]).astype(np.float64)
    n, k = mat.shape
    if n < 3:
        return np.nan
    gm = mat.mean()
    row_m = mat.mean(axis=1, keepdims=True)
    col_m = mat.mean(axis=0, keepdims=True)
    ssr = k * np.sum((row_m - gm) ** 2)
    ssc = n * np.sum((col_m - gm) ** 2)
    sse = np.sum((mat - row_m - col_m + gm) ** 2)
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + (k / n) * (msc - mse)
    return float((msr - mse) / denom) if denom > 0 else np.nan


def find_ref_cols(df_b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Robustly locate 12SL unmasked PTFV1 negprod and QTc Hodges in Track B."""
    # 1) 12SL PTFV1 negprod (uV*ms)
    if "12sl_ptfv1_negprod_uv_ms" in df_b.columns:
        ref_ptf = pd.to_numeric(df_b["12sl_ptfv1_negprod_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)
        ptf_src = "12SL negprod"
    else:
        amp_c = next((c for c in ("ref_12sl_P-_Amp_V1", "ref_12sl_Pneg_Amp_V1") if c in df_b.columns), None)
        dur_c = next((c for c in ("ref_12sl_P-_Dur_V1", "ref_12sl_Pneg_Dur_V1") if c in df_b.columns), None)
        if amp_c and dur_c:
            a = np.abs(pd.to_numeric(df_b[amp_c], errors="coerce").to_numpy(dtype=np.float64))
            d = pd.to_numeric(df_b[dur_c], errors="coerce").to_numpy(dtype=np.float64)
            if np.nanmedian(a[a > 0]) < 2.0:
                a = a * 1000.0  # mV -> uV
            if np.nanmedian(d[d > 0]) < 1.0:
                d = d * 1000.0  # s -> ms
            ref_ptf = a * d
            ptf_src = f"12SL |{amp_c.replace('ref_12sl_', '')}|×{dur_c.replace('ref_12sl_', '')}"
        else:
            ref_ptf = np.full(len(df_b), np.nan)
            ptf_src = "12SL (missing)"

    # 2) 12SL QTc Hodges (ms)
    if "12sl_qtc_hodges_ms" in df_b.columns:
        ref_qtc = pd.to_numeric(df_b["12sl_qtc_hodges_ms"], errors="coerce").to_numpy(dtype=np.float64)
        qtc_src = "12SL Hodges"
    elif {"ref_12sl_QT_Int_Global", "ref_12sl_HR_Ventr_Global"}.issubset(df_b.columns):
        qt = pd.to_numeric(df_b["ref_12sl_QT_Int_Global"], errors="coerce").to_numpy(dtype=np.float64)
        hr = pd.to_numeric(df_b["ref_12sl_HR_Ventr_Global"], errors="coerce").to_numpy(dtype=np.float64)
        if np.nanmedian(qt) < 2.0:
            qt = qt * 1000.0
        ref_qtc = qt + 1.75 * (hr - 60.0)
        qtc_src = "12SL Hodges (derived)"
    else:
        ref_qtc = np.full(len(df_b), np.nan)
        qtc_src = "12SL QTc (missing)"

    return ref_ptf, ref_qtc, ptf_src, qtc_src


def _find_terminal_neg_span(sig_v1: np.ndarray, p_on: int, p_off: int, qrs_on: int, target_dur_ms: float) -> tuple[int, int]:
    """Locate the terminal negative P-wave span inside V1 for accurate hatching."""
    p0 = int(np.clip(p_on, 0, len(sig_v1) - 1))
    p1 = int(np.clip(min(p_off, qrs_on) if qrs_on > p_on else p_off, p0 + 1, len(sig_v1)))
    seg = sig_v1[p0:p1]
    neg = seg < 0.0
    if not np.any(neg):
        return p0, p0
    runs: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(neg):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((p0 + start, p0 + i))
            start = None
    if start is not None:
        runs.append((p0 + start, p0 + len(neg)))
    if not runs:
        return p0, p0
    if np.isfinite(target_dur_ms) and target_dur_ms > 0:
        target_s = target_dur_ms / 2.0
        # Prefer the run whose length closely matches stored ptfv1_neg_dur_ms (biasing later runs on ties)
        best = min(runs, key=lambda r: (abs((r[1] - r[0]) - target_s), -(r[1])))
        return best
    return runs[-1]


def make_fig1(
    df_f110: pd.DataFrame,
    beats_all: np.ndarray,
    lead_names: list[str],
    pre_samples: int,
    xai_npz: Any,
    out_stem: Path,
) -> None:
    """
    Fig 1: Two aligned vertical columns (Normal vs. real LAO/LAE+ patient from Folds 1-8 OOF):
      Top    : Lead II median beat (global P_on/P_off & QTc Hodges reference)
      Middle : Zoomed Lead V1 P-wave ROI [-350, -14] ms with hatched terminal negative phase
      Bottom : d1_mt Integrated Gradients |IG_V1| heatmap strip (0 uV baseline, strictly OOF!)
    """
    setup_rc()
    idx_ii = lead_names.index("II")
    idx_v1 = lead_names.index("V1")

    x_rows = xai_npz["xai_global_rows"].astype(np.int64)
    x_ig = xai_npz["xai_ig"]  # [N_xai, 12, 168]
    g_to_xpos = {int(g): i for i, g in enumerate(x_rows)}

    # Filter strictly to Folds 1-8 inside xai_global_rows (zero Fold 10 cherry-picking!)
    df_x = df_f110.iloc[x_rows].copy()
    df_x["_gidx"] = x_rows
    df_x = df_x.loc[df_x["strat_fold"].isin(range(1, 9))].copy()

    # Select LAO/LAE+ case: prefer ecg_id 14399 (Step 5 clean biphasic hero) if in F1-8 XAI cache
    pos_cand = df_x.loc[
        (df_x["y_primary"] == 1)
        & (df_x["p_wave_valid"] == 1)
        & (df_x["ptfv1_classic_uv_ms"] >= 5000)
        & (df_x["ptfv1_neg_dur_ms"] >= 36)
        & (df_x["ptfv1_neg_amp_uv"] >= 80)
        & (df_x["qtc_hodges_ms"].notna())
    ].copy()
    if 14399 in set(pos_cand["ecg_id"].astype(int).tolist()):
        pos_row = pos_cand.loc[pos_cand["ecg_id"] == 14399].iloc[0]
    else:
        # Cleanest biphasic LAO/LAE+ with low noise and crisp terminal V1 negativity
        pos_cand["_score"] = pos_cand["beat_resid_uv_V1"].fillna(99.0)
        pos_row = pos_cand.sort_values("_score").iloc[0]

    # Select Normal control: sinus, no LAO/LAE, LVH, BBB, MI, STTC, low residual noise, PTFV1 < 2200
    neg_cand = df_x.loc[
        (df_x["y_primary"] == 0)
        & (df_x["is_lvh_rvh"] == 0)
        & (df_x["is_bbb"] == 0)
        & (df_x["y_aux_mi"] == 0)
        & (df_x.get("y_aux_sttc", 0) == 0)
        & (df_x["p_wave_valid"] == 1)
        & (df_x["ptfv1_classic_uv_ms"].between(400, 2200))
        & (df_x["p_dur_global_ms"].between(86, 118))
        & (df_x["qtc_hodges_ms"].between(375, 420))
    ].copy()
    neg_row = neg_cand.sort_values("beat_resid_uv_V1").iloc[0]

    cases = [
        ("A. Normal Control (Sinus, LAO/LAE−)", neg_row, OI["blue"]),
        ("B. Left Atrial Abnormality (LAO/LAE+)", pos_row, OI["vermilion"]),
    ]

    t_full = (np.arange(beats_all.shape[2]) - pre_samples) * 2.0  # [-350, +600] ms
    t_roi = t_full[:168]  # [-350, -16] ms

    # Shared V1 y-limits (extra top headroom so callout box clears the positive P-wave crest)
    g_neg, g_pos = int(neg_row["_gidx"]), int(pos_row["_gidx"])
    v1_stack = np.concatenate([beats_all[g_neg, idx_v1, :168], beats_all[g_pos, idx_v1, :168]])
    v1_lo = float(v1_stack.min()) - 42.0
    v1_hi = float(v1_stack.max()) + 75.0

    # Shared Lead II y-limits
    ii_stack = np.concatenate([beats_all[g_neg, idx_ii, :440], beats_all[g_pos, idx_ii, :440]])
    ii_lo = float(ii_stack.min()) - 90.0
    ii_hi = float(ii_stack.max()) + 120.0

    fig = plt.figure(figsize=(11.6, 5.75), dpi=300, facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.15, 1.38, 0.34], hspace=0.22, wspace=0.17)

    ig_cmap = plt.get_cmap("magma_r")
    cbar_ax = None

    for col_i, (title, row, accent) in enumerate(cases):
        g = int(row["_gidx"])
        eid = int(row["ecg_id"])
        sig_ii = beats_all[g, idx_ii, :]
        sig_v1 = beats_all[g, idx_v1, :]
        p_on = int(round(float(row["p_on_idx"])))
        p_off = int(round(float(row["p_off_idx"])))
        qrs_on = int(round(float(row["qrs_on_idx"])))
        qtc_h = float(row["qtc_hodges_ms"])
        p_dur = float(row["p_dur_global_ms"])
        d_neg = float(row["ptfv1_neg_dur_ms"])
        a_neg = float(row["ptfv1_neg_amp_uv"])
        ptfv1 = float(row["ptfv1_classic_uv_ms"])
        t_end_val = row.get("t_end_idx", np.nan)
        if not np.isfinite(pd.to_numeric(t_end_val, errors="coerce")):
            qt_ms = pd.to_numeric(row.get("qt_global_ms", np.nan), errors="coerce")
            t_end_idx = int(round(qrs_on + qt_ms / 2.0)) if np.isfinite(qt_ms) else None
        else:
            t_end_idx = int(round(float(t_end_val)))

        # --- Row 0: Lead II (Global P_on/P_off & QTc reference) ---
        ax_ii = fig.add_subplot(gs[0, col_i])
        ax_ii.axvspan(t_roi[0], t_roi[-1], color=OI["sky"], alpha=0.12, lw=0)
        ax_ii.axhline(0, color=OI["light"], lw=0.8, ls=":")
        ax_ii.plot(t_full[:440], sig_ii[:440], color=OI["ink"], lw=1.45)
        ax_ii.axvline((p_on - pre_samples) * 2.0, color=OI["blue"], ls="--", lw=1.05, label="P_on / P_off")
        ax_ii.axvline((p_off - pre_samples) * 2.0, color=OI["blue"], ls="--", lw=1.05)
        ax_ii.axvline((qrs_on - pre_samples) * 2.0, color=OI["vermilion"], ls=":", lw=1.15, label="QRS_on")
        if t_end_idx is not None and 0 <= t_end_idx < 440:
            ax_ii.axvline((t_end_idx - pre_samples) * 2.0, color=OI["green"], ls="-.", lw=1.1, label="T_end")
        ax_ii.set_xlim(-350, 520)
        ax_ii.set_ylim(ii_lo, ii_hi)
        ax_ii.set_title(f"{title}\necg_id={eid}  |  Age={int(row['age_clean'])}, {'F' if int(row['sex'])==1 else 'M'}", color=accent, pad=6)
        ax_ii.set_ylabel("Lead II (µV)" if col_i == 0 else "")
        ax_ii.text(
            0.98, 0.89,
            f"P dur = {p_dur:.0f} ms   |   QTc (Hodges) = {qtc_h:.1f} ms",
            transform=ax_ii.transAxes, ha="right", va="top", fontsize=7.6, color=OI["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OI["light"], alpha=0.95),
            zorder=6,
        )
        ax_ii.text(
            -185, ii_hi - 35, "Zoomed V1 ROI",
            fontsize=6.8, color=OI["blue"], ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
            zorder=6,
        )
        ax_ii.tick_params(labelbottom=True, labelsize=7.4)
        ax_ii.grid(alpha=0.18, color=OI["grid"])
        if col_i == 0:
            ax_ii.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor=OI["light"], ncol=3)

        # --- Row 1: Zoomed Lead V1 P-wave ---
        ax_v1 = fig.add_subplot(gs[1, col_i])
        ax_v1.axhline(0, color=OI["muted"], lw=0.9, ls=":")
        # Shade early-QRS onset overlap inside [qrs_on, 168]
        if qrs_on < 168:
            ax_v1.axvspan((qrs_on - pre_samples) * 2.0, t_roi[-1], color=OI["purple"], alpha=0.13, label="Early QRS [QRS_on, −14 ms]")
        ax_v1.plot(t_roi, sig_v1[:168], color=OI["ink"], lw=2.0, zorder=4)

        ns, ne = _find_terminal_neg_span(sig_v1, p_on, p_off, qrs_on, d_neg)
        if ne > ns:
            t_seg = t_roi[ns:ne]
            s_seg = sig_v1[ns:ne]
            ax_v1.fill_between(
                t_seg, s_seg, 0.0, where=(s_seg <= 0.0),
                facecolor=OI["vermilion"], alpha=0.24, hatch="///",
                edgecolor=OI["vermilion"], linewidth=0.9, zorder=3,
                label="Terminal neg. P (V1)",
            )
            # Annotate D_neg bracket and A_neg arrow cleanly
            neg_idx_min = ns + int(np.argmin(s_seg))
            t_min = t_roi[neg_idx_min]
            y_min = float(sig_v1[neg_idx_min])
            y_br = min(y_min - 14.0, v1_lo + 30.0)
            ax_v1.annotate("", xy=(t_seg[0], y_br), xytext=(t_seg[-1], y_br), arrowprops=dict(arrowstyle="<->", color=OI["vermilion"], lw=1.2), zorder=5)
            ax_v1.annotate("", xy=(t_min, y_min), xytext=(t_min, 0.0), arrowprops=dict(arrowstyle="<->", color=OI["blue"], lw=1.15), zorder=5)

        ax_v1.axvline((p_on - pre_samples) * 2.0, color=OI["blue"], ls="--", lw=1.05, zorder=2)
        ax_v1.axvline((p_off - pre_samples) * 2.0, color=OI["blue"], ls="--", lw=1.05, zorder=2)
        ax_v1.axvline((qrs_on - pre_samples) * 2.0, color=OI["vermilion"], ls=":", lw=1.15, zorder=2)
        ax_v1.set_xlim(t_roi[0], t_roi[-1])
        ax_v1.set_ylim(v1_lo, v1_hi)
        ax_v1.set_ylabel("Lead V1 (µV)" if col_i == 0 else "")
        ax_v1.tick_params(labelbottom=False)
        ax_v1.grid(alpha=0.18, color=OI["grid"])

        # Crisp biophysical metrics callout (plain text for PTFV1 avoids LaTeX space after comma)
        ax_v1.text(
            0.025, 0.96,
            f"$D_{{\\mathrm{{neg}}}} = {d_neg:.0f}$ ms\n"
            f"$A_{{\\mathrm{{neg}}}} = {a_neg:.1f}$ µV\n"
            f"PTFV1 = {ptfv1:,.0f} µV·ms",
            transform=ax_v1.transAxes, ha="left", va="top",
            fontsize=7.3, linespacing=1.22, color=OI["ink"],
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=accent, lw=1.15, alpha=0.96),
            zorder=6,
        )
        # Legend placed in empty upper-right space so D_neg arrow is completely clear
        if col_i == 1:
            ax_v1.legend(
                loc="upper right", bbox_to_anchor=(0.90, 0.96),
                fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95, edgecolor=OI["light"],
            )

        # --- Row 2: Integrated Gradients |IG_V1| Heatmap Strip (d1_mt OOF) ---
        ax_ig = fig.add_subplot(gs[2, col_i], sharex=ax_v1)
        ig_v1 = np.abs(x_ig[g_to_xpos[g], idx_v1, :168])
        ig_norm = ig_v1 / max(float(ig_v1.max()), 1e-12)
        im = ax_ig.imshow(ig_norm[None, :], aspect="auto", cmap=ig_cmap, vmin=0.0, vmax=1.0, extent=[t_roi[0], t_roi[-1], 0, 1], origin="lower")
        ax_ig.axvline((p_on - pre_samples) * 2.0, color="white", ls="--", lw=0.9, alpha=0.85)
        ax_ig.axvline((p_off - pre_samples) * 2.0, color="white", ls="--", lw=0.9, alpha=0.85)
        ax_ig.axvline((qrs_on - pre_samples) * 2.0, color="#56B4E9", ls=":", lw=1.05, alpha=0.95)
        # Compute share of |IG_V1| on terminal negative P-wave for this exact patient
        p_end_eff = min(p_off, qrs_on) if qrs_on > p_on else p_off
        p_sl_sig = sig_v1[p_on:p_end_eff]
        p_sl_ig = ig_v1[p_on:p_end_eff]
        neg_share = 100.0 * float(p_sl_ig[p_sl_sig < 0.0].sum()) / max(float(ig_v1.sum()), 1e-12)
        ax_ig.set_yticks([])
        ax_ig.set_ylabel("|IG|\nV1" if col_i == 0 else "", fontsize=7.6)
        ax_ig.set_xlabel("Time relative to R-peak (ms)")
        ax_ig.set_title(
            f"d1_mt OOF Integrated Gradients (0 µV baseline) — P term.(−) mass: {neg_share:.1f}%",
            fontsize=7.3, fontweight="normal", color=OI["slate"], pad=2.5,
        )
        cbar_ax = im

    # Subtle colorbar for IG strip on the far right
    cax = fig.add_axes([0.915, 0.115, 0.011, 0.088])
    cb = fig.colorbar(cbar_ax, cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["0", "Max"])
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Rel. |IG|", fontsize=6.8)

    fig.suptitle(
        "500 Hz Median-Beat Anatomy: Lead II Reference, V1 PTFV1 Extraction & d1_mt Neural Attribution (Folds 1–8 OOF)",
        y=0.985, fontsize=10.5, fontweight="bold", color=OI["ink"],
    )
    save_both(fig, out_stem)


def make_fig2(df_cv: pd.DataFrame, df_b_cv: pd.DataFrame, out_stem: Path) -> None:
    """
    Fig 2:
      (A) Bland-Altman: Self PTFV1 vs. 12SL unmasked negprod (Folds 1-8)
      (B) Bland-Altman: Self QTc Hodges vs. 12SL (Folds 1-8)
      (C) Horizontal Violin + Box distribution of PTFV1 (Normal vs LAO/LAE+) w/ 4000 & 5000 dashed lines
    """
    setup_rc()
    ref_ptf, ref_qtc, ptf_src, qtc_src = find_ref_cols(df_b_cv)
    self_ptf = pd.to_numeric(df_cv["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)
    self_qtc = pd.to_numeric(df_cv["qtc_hodges_ms"], errors="coerce").to_numpy(dtype=np.float64)
    y_cv = df_cv["y_primary"].astype(int).to_numpy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.65), dpi=300, facecolor="white")

    def _ba_panel(ax, self_v, ref_v, title, unit, xlim_q, ref_lbl):
        m = np.isfinite(self_v) & np.isfinite(ref_v)
        sv, rv, yv = self_v[m], ref_v[m], y_cv[m]
        mean_v = 0.5 * (sv + rv)
        diff = sv - rv
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
        r_p, _ = pearsonr(sv, rv)
        rho, _ = spearmanr(sv, rv)
        icc = icc_2_1(sv, rv)
        mae = float(np.mean(np.abs(diff)))

        neg_m = yv == 0
        pos_m = yv == 1
        ax.scatter(mean_v[neg_m], diff[neg_m], s=4.5, alpha=0.14, color=OI["blue"], rasterized=True, label="LAO/LAE−")
        ax.scatter(mean_v[pos_m], diff[pos_m], s=11.0, alpha=0.62, color=OI["vermilion"], rasterized=True, label="LAO/LAE+")
        ax.axhline(bias, color=OI["ink"], lw=1.6, ls="-", label=f"Bias: {bias:+.1f}")
        ax.axhline(hi, color=OI["vermilion"], lw=1.2, ls="--", label=f"±1.96 SD")
        ax.axhline(lo, color=OI["vermilion"], lw=1.2, ls="--")
        ax.axhline(0, color=OI["light"], lw=0.8, ls=":")

        xl = np.quantile(mean_v, xlim_q)
        ax.set_xlim(xl[0], xl[1])
        ypad = 0.14 * (hi - lo)
        ax.set_ylim(lo - ypad * 1.4, hi + ypad * 3.6)
        ax.set_xlabel(f"Mean of Self & {ref_lbl} ({unit})")
        ax.set_ylabel(f"Difference: Self − {ref_lbl} ({unit})")
        ax.set_title(title, pad=6)
        ax.grid(alpha=0.18, color=OI["grid"])
        ax.text(
            0.97, 0.96,
            f"n = {int(m.sum()):,}\n"
            f"r = {r_p:.3f} | ρ = {rho:.3f}\n"
            f"ICC(2,1) = {icc:.3f}\n"
            f"MAE = {mae:.1f} {unit}\n"
            f"Bias = {bias:+.1f} {unit}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=OI["ink"], alpha=0.98, zorder=8,
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=OI["light"], alpha=0.95),
        )
        ax.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=OI["light"])
        print(f"  Fig2 {title}: n={int(m.sum())}, r={r_p:.3f}, rho={rho:.3f}, ICC={icc:.3f}, MAE={mae:.1f}, bias={bias:+.1f}")

    _ba_panel(ax1, self_ptf, ref_ptf, "A. PTFV1 Agreement vs. PTB-XL+ (12SL)", "µV·ms", [0.0, 0.99], "12SL")
    _ba_panel(ax2, self_qtc, ref_qtc, "B. QTc Hodges Agreement vs. PTB-XL+ (12SL)", "ms", [0.005, 0.995], "12SL")

    # Panel C: Horizontal Violin + Box for PTFV1 (Normal vs LAO/LAE+) with VERTICAL 4000 & 5000 dashed lines!
    v_n = self_ptf[(y_cv == 0) & np.isfinite(self_ptf)]
    v_p = self_ptf[(y_cv == 1) & np.isfinite(self_ptf)]
    cap_x = float(np.quantile(np.concatenate([v_n, v_p]), 0.992))
    data_clip = [np.clip(v_n, 0, cap_x), np.clip(v_p, 0, cap_x)]

    vp = ax3.violinplot(data_clip, positions=[0, 1], vert=False, widths=0.70, showmeans=False, showextrema=False, showmedians=False)
    for body, col in zip(vp["bodies"], [OI["blue"], OI["vermilion"]]):
        body.set_facecolor(col)
        body.set_alpha(0.32)
        body.set_edgecolor(col)
        body.set_linewidth(1.1)

    bp = ax3.boxplot(
        data_clip, positions=[0, 1], vert=False, widths=0.21, patch_artist=True,
        showfliers=False, medianprops=dict(color="white", lw=1.8),
        whiskerprops=dict(color=OI["ink"], lw=1.0), capprops=dict(color=OI["ink"], lw=1.0),
    )
    for patch, col in zip(bp["boxes"], [OI["blue"], OI["vermilion"]]):
        patch.set_facecolor(col)
        patch.set_edgecolor(OI["ink"])
        patch.set_linewidth(0.8)

    ax3.axvline(4000, color=OI["orange"], ls="--", lw=1.8, zorder=5)
    ax3.axvline(5000, color=OI["ink"], ls="--", lw=1.8, zorder=5)
    ax3.text(
        3820, 1.47, "4,000", ha="right", va="bottom",
        fontsize=7.3, fontweight="bold", color=OI["orange"],
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
    )
    ax3.text(
        5180, 1.47, "5,000", ha="left", va="bottom",
        fontsize=7.3, fontweight="bold", color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
    )

    med_n, med_p = float(np.median(v_n)), float(np.median(v_p))
    f4_n, f4_p = 100.0 * float((v_n > 4000).mean()), 100.0 * float((v_p > 4000).mean())
    f5_n, f5_p = 100.0 * float((v_n > 5000).mean()), 100.0 * float((v_p > 5000).mean())
    ax3.text(
        0.97, 0.05,
        f"Median: {med_n:,.0f} vs {med_p:,.0f} ({med_p/med_n:.2f}×)\n"
        f">4,000: {f4_n:.1f}% (neg) | {f4_p:.1f}% (pos)\n"
        f">5,000: {f5_n:.1f}% (neg) | {f5_p:.1f}% (pos)",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=7.1, color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=OI["light"], alpha=0.95),
    )
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels([f"Normal / LAO−\n(n={len(v_n):,})", f"LAO/LAE+\n(n={len(v_p):,})"], fontsize=8.0)
    ax3.set_xlim(0, cap_x)
    ax3.set_ylim(-0.55, 1.62)
    ax3.set_xlabel("PTFV1 classic (µV·ms, pre-P baseline)")
    ax3.set_title("C. PTFV1 Distribution & Clinical Cutoffs", pad=6)
    ax3.grid(axis="x", alpha=0.18, color=OI["grid"])

    fig.tight_layout(w_pad=1.6)
    save_both(fig, out_stem)


def make_fig3(
    df_f110: pd.DataFrame,
    cache_preds: Any,
    art_dir: Path,
    out_stem: Path,
) -> None:
    """
    Fig 3:
      (A) Fold 10 Locked Test ROC w/ PTFV1>4000/>5000 markers, AUROC [95% CI] & DeLong p-values
      (B) Fold 10 Precision-Recall Curve w/ AUPRC & Platt Calibration annotation
      (C) FS4 XGBoost OOF SHAP Beeswarm (Top 14 interpretable features)
    """
    setup_rc()
    sum_df = pd.read_csv(art_dir / "final_fold10_summary_y_primary.csv").set_index("model")
    dl_df = pd.read_csv(art_dir / "final_delong_tests.csv")
    dl_f10 = dl_df.loc[dl_df["partition"] == "Fold_10"]

    df_f10 = df_f110.loc[df_f110["strat_fold"] == 10].reset_index(drop=True)
    y_f10 = df_f10["y_primary"].astype(int).to_numpy()
    prev = float(y_f10.mean())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.95), dpi=300, facecolor="white")

    specs = [
        ("PTFV1_cont", "PTFV1 cont.", OI["muted"], "--", 1.5),
        ("FS4_LogReg_Spline", "FS4 LogReg_Spline", OI["sky"], "-", 1.6),
        ("FS4_XGBoost", "FS4 XGBoost", OI["orange"], "-", 1.8),
        ("D4_Hybrid_LogReg_Logit", "D4 Hybrid ★ (pre-reg)", OI["blue"], "-", 2.3),
        ("d1_mt", "D1_MT (500 Hz ROI)", OI["green"], "-", 2.3),
        ("FS5_LogReg_Spline", "FS5 PTB-XL+ Ceil.", OI["vermilion"], ":", 1.9),
    ]

    for key, lbl, col, ls, lw in specs:
        sc = cache_preds[f"f10__{key}"]
        mv = np.isfinite(sc)
        fpr, tpr, _ = roc_curve(y_f10[mv], sc[mv])
        r = sum_df.loc[key]
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: {r['f10_auroc']:.3f} [{r['f10_auroc_lo']:.2f}–{r['f10_auroc_hi']:.2f}]")
        prec, rec, _ = precision_recall_curve(y_f10[mv], sc[mv])
        ax2.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{lbl}: AP={r['f10_auprc']:.3f}")

    # Fixed clinical cutoffs on Fold 10 ROC
    ptf_f10 = cache_preds["f10__PTFV1_cont"]
    mv_p = np.isfinite(ptf_f10)
    for thr, mk, col, nm in [(4000.0, "D", OI["purple"], "PTFV1>4000"), (5000.0, "s", OI["ink"], "PTFV1>5000")]:
        pred = ptf_f10[mv_p] > thr
        yt = y_f10[mv_p]
        tpr_pt = float((pred & (yt == 1)).sum() / max((yt == 1).sum(), 1))
        fpr_pt = float((pred & (yt == 0)).sum() / max((yt == 0).sum(), 1))
        ax1.scatter([fpr_pt], [tpr_pt], marker=mk, s=58, color=col, edgecolor="white", linewidth=0.8, zorder=6, label=f"{nm} ({1-fpr_pt:.2f}/{tpr_pt:.2f} Sp/Se)")

    def _get_p(ma, mb):
        hit = dl_f10.loc[(dl_f10["model_a"] == ma) & (dl_f10["model_b"] == mb)]
        return f"{float(hit.iloc[0]['p_value']):.1e}" if len(hit) else "—"

    ax1.plot([0, 1], [0, 1], color=OI["light"], ls=":", lw=1.0)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.03)
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("A. Locked Fold 10 ROC (N=1,352, n+=23)", pad=6)
    ax1.legend(loc="lower right", fontsize=6.45, frameon=True, facecolor="white", edgecolor=OI["light"])
    ax1.text(
        0.025, 0.96,
        f"Paired DeLong (Fold 10):\n"
        f"• D4 Hybrid vs PTFV1: p={_get_p('D4_Hybrid_LogReg_Logit','PTFV1_cont')}\n"
        f"• D1_MT vs PTFV1: p={_get_p('d1_mt','PTFV1_cont')}\n"
        f"• D1_MT vs D4 Hybrid: p={_get_p('D4_Hybrid_LogReg_Logit','d1_mt')}",
        transform=ax1.transAxes, ha="left", va="top", fontsize=6.45, color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=OI["light"], alpha=0.95),
    )
    ax1.grid(alpha=0.18, color=OI["grid"])

    # Panel B: Precision-Recall Curve (Fold 10) + Calibration summary box
    ax2.axhline(prev, color=OI["light"], ls=":", lw=1.1, label=f"Prevalence ({prev*100:.2f}%)")
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0.0, 0.42)
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("B. Locked Fold 10 Precision–Recall (AUPRC)", pad=6)
    ax2.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", edgecolor=OI["light"])
    ax2.text(
        0.03, 0.96,
        f"Fold 9 Platt Cal. (Fold 10):\n"
        f"• D1_MT: Brier {sum_df.loc['d1_mt','f10_brier_platt']:.4f}, slope {sum_df.loc['d1_mt','f10_cal_slope']:.2f}\n"
        f"• D4 Hybrid: Brier {sum_df.loc['D4_Hybrid_LogReg_Logit','f10_brier_platt']:.4f}, slope {sum_df.loc['D4_Hybrid_LogReg_Logit','f10_cal_slope']:.2f}\n"
        f"• FS4 XGB: Brier {sum_df.loc['FS4_XGBoost','f10_brier_platt']:.4f}, slope {sum_df.loc['FS4_XGBoost','f10_cal_slope']:.2f}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=6.5, color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=OI["light"], alpha=0.95),
    )
    ax2.grid(alpha=0.18, color=OI["grid"])

    # Panel C: SHAP Beeswarm (FS4_XGBoost OOF, top 14 features, colorblind-safe Blue->Gray->Vermilion)
    sx = cache_preds["shap_oof__FS4_XGBoost"]
    xd = cache_preds["xdisp__FS4_XGBoost"]
    cols = list(mt.FS4_COLS)
    m_abs = np.mean(np.abs(sx), axis=0)
    top_idx = np.argsort(m_abs)[-14:]
    rng = np.random.default_rng(42)
    n_sub = min(1400, len(sx))
    sel = rng.choice(len(sx), size=n_sub, replace=False)

    cmap_cb = mcolors.LinearSegmentedColormap.from_list("oi_div", [OI["blue"], "#CBD5E1", OI["vermilion"]])
    sc_last = None
    for ri, fi in enumerate(top_idx):
        sv = sx[sel, fi]
        fv = xd[sel, fi].astype(np.float64)
        qlo, qhi = np.nanquantile(fv, [0.02, 0.98])
        fn = np.clip((fv - qlo) / max(qhi - qlo, 1e-6), 0.0, 1.0)
        fn = np.where(np.isfinite(fn), fn, 0.5)
        jit = rng.uniform(-0.27, 0.27, size=n_sub)
        sc_last = ax3.scatter(sv, ri + jit, c=fn, cmap=cmap_cb, vmin=0, vmax=1, s=4.8, alpha=0.65, rasterized=True)

    ax3.axvline(0.0, color=OI["ink"], lw=0.9, ls="--")
    ax3.set_yticks(np.arange(len(top_idx)))
    ax3.set_yticklabels([FEATURE_LABELS.get(cols[i], cols[i]) for i in top_idx], fontsize=7.6)
    ax3.set_xlabel("SHAP value (log-odds impact, F1–8 OOF)")
    ax3.set_title("C. FS4 XGBoost SHAP Beeswarm (Top 14)", pad=6)
    ax3.grid(axis="x", alpha=0.18, color=OI["grid"])
    if sc_last is not None:
        cb = fig.colorbar(sc_last, ax=ax3, fraction=0.04, pad=0.02)
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=7.0)
        cb.set_label("Feature value", fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, out_stem)


def main() -> None:
    print("=" * 72)
    print("STEP 10: GENERATING PUBLICATION KEY FIGURES (300 DPI PNG + SVG)")
    print("=" * 72)
    cfg = proto.load_config(REPO_ROOT / "configs" / "config.yaml")
    art_dir = REPO_ROOT / "artifacts"
    fig_dir = REPO_ROOT / "figures"
    cache_dir = REPO_ROOT / "data" / "processed" / "final_eval_cache"

    # Load Track A & Track B solely for cached figure rendering (zero retraining!)
    df_a_f110 = mt.add_track_a_derived_features(
        proto.load_track(cfg, "A", include_test=True, unlock_reason="Step 10 figure generation from cached artifacts")
    )
    df_b_raw = proto.load_track(cfg, "B", include_test=False)
    df_b_f19, _ = mt.build_fs5_frame(df_b_raw)

    coh_path = REPO_ROOT / "data" / "processed" / Path(cfg["paths"]["cohort_primary_out"]).name
    coh_head = pd.read_csv(coh_path, nrows=1)
    keep_c = [c for c in ("ecg_id", "diagnostic_classes_ge50") if c in coh_head.columns]
    if len(keep_c) == 2:
        coh = pd.read_csv(coh_path, usecols=keep_c, low_memory=False)
        coh["y_aux_sttc"] = coh["diagnostic_classes_ge50"].astype(str).str.contains("STTC", na=False).astype(int)
        df_a_f110 = df_a_f110.merge(coh[["ecg_id", "y_aux_sttc"]], on="ecg_id", how="left")
        df_a_f110["y_aux_sttc"] = df_a_f110["y_aux_sttc"].fillna(0).astype(int)

    bz = np.load(REPO_ROOT / "data" / "processed" / "beats_500hz.npz", allow_pickle=False)
    id_to_bidx = {int(eid): i for i, eid in enumerate(bz["ecg_ids"].astype(np.int64))}
    row_idx = np.array([id_to_bidx[int(eid)] for eid in df_a_f110["ecg_id"].to_numpy()], dtype=np.int64)
    beats_f110 = bz["beats"][row_idx].astype(np.float32)
    lead_names = [str(x).strip().upper() for x in bz["lead_names"]]
    pre_samples = int(bz["pre_samples"])

    xai_npz = np.load(cache_dir / "d1_mt_xai_y_primary.npz")
    cache_preds = np.load(cache_dir / "final_fold10_preds_y_primary.npz")

    df_cv = df_a_f110.loc[df_a_f110["strat_fold"].isin(range(1, 9))].reset_index(drop=True)
    df_b_cv = df_b_f19.loc[df_b_f19["strat_fold"].isin(range(1, 9))].reset_index(drop=True)
    assert np.array_equal(df_cv["ecg_id"].to_numpy(), df_b_cv["ecg_id"].to_numpy()), "Track A/B F1-8 misalignment!"

    make_fig1(df_a_f110, beats_f110, lead_names, pre_samples, xai_npz, fig_dir / "fig1_v1_ptfv1_anatomy")
    make_fig2(df_cv, df_b_cv, fig_dir / "fig2_ptbxl_plus_agreement")
    make_fig3(df_a_f110, cache_preds, art_dir, fig_dir / "fig3_benchmark_roc_shap")
    print("DONE -> All 3 figures saved in figures/ (PNG 300 DPI + SVG).")


if __name__ == "__main__":
    main()
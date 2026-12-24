from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import f as f_dist
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent

LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SEARCH_KEYWORDS = (
    "ecg",
    "id",
    "ptf",
    "p_dur",
    "pdur",
    "p_amp",
    "pamp",
    "p_neg",
    "p_pos",
    "p_area",
    "p_on",
    "p_off",
    "p'",
    "pr",
    "pq",
    "qrs",
    "qt",
    "qtc",
    "rr",
    "hr",
    "rate",
    "v1",
    "v5",
    "v6",
    "sokol",
    "sv1",
    "rv5",
    "rv6",
)


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_track_a(cfg: dict[str, Any]) -> pd.DataFrame:
    feat_path = resolve_path(cfg["paths"]["features_self_out"])
    if feat_path.exists():
        df = pd.read_parquet(feat_path)
    else:
        csv_fallback = feat_path.with_suffix(".csv")
        if not csv_fallback.exists():
            raise FileNotFoundError(f"Missing Track A features file: {feat_path}")
        df = pd.read_csv(csv_fallback)
    df["ecg_id"] = pd.to_numeric(df["ecg_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["ecg_id"]).copy()
    df["ecg_id"] = df["ecg_id"].astype(np.int64)
    if df["ecg_id"].duplicated().any():
        raise ValueError(f"Duplicate ecg_id found in Track A: {int(df['ecg_id'].duplicated().sum())}")
    return df


def load_cohort_noise_flags(cfg: dict[str, Any]) -> pd.DataFrame:
    coh_path = resolve_path(cfg["paths"]["processed_dir"]) / cfg["paths"]["cohort_primary_out"]
    if not coh_path.exists():
        return pd.DataFrame(columns=["ecg_id", "is_stark_or_noisy"])
    coh = pd.read_csv(coh_path, usecols=lambda c: c in {"ecg_id", "static_noise", "baseline_drift"})
    coh["ecg_id"] = pd.to_numeric(coh["ecg_id"], errors="coerce").astype("Int64")
    coh = coh.dropna(subset=["ecg_id"]).copy()
    coh["ecg_id"] = coh["ecg_id"].astype(np.int64)
    sn = coh.get("static_noise", pd.Series("", index=coh.index)).fillna("").astype(str).str.upper()
    bd = coh.get("baseline_drift", pd.Series("", index=coh.index)).fillna("").astype(str).str.upper()
    coh["is_stark_or_noisy"] = (sn.str.contains("STARK|NOISY") | bd.str.contains("STARK")).astype(int)
    return coh[["ecg_id", "is_stark_or_noisy"]].drop_duplicates(subset=["ecg_id"])


def inspect_ptbxl_plus(cfg: dict[str, Any]) -> None:
    ag_cfg = cfg["agreement"]
    plus_dir = resolve_path(ag_cfg["ptbxl_plus_dir"])
    print("=" * 78)
    print("STEP 5A: PTB-XL+ FILE, COLUMN, UNIT & OVERLAP DISCOVERY")
    print("=" * 78)
    print(f"Scanning directory: {plus_dir}")

    if not plus_dir.exists():
        print(f"[ERROR] Directory not found: {plus_dir}")
        print("Place extracted PTB-XL+ v1.0.1 files under data/raw/ptbxl_plus/ and re-run --inspect.")
        return

    csv_files = sorted(plus_dir.rglob("*.csv"))
    tsv_files = sorted(plus_dir.rglob("*.tsv"))
    zip_files = sorted(plus_dir.rglob("*.zip"))
    print(f"Found: {len(csv_files)} CSV | {len(tsv_files)} TSV | {len(zip_files)} ZIP")
    if zip_files:
        print("ZIP files found (extract before --run):", [str(p.relative_to(plus_dir)) for p in zip_files])
    if not csv_files:
        print("[WARNING] No CSV files found under ptbxl_plus_dir.")
        return

    track_a = load_track_a(cfg)
    a_ids_all = set(track_a["ecg_id"].tolist())
    a_ids_f18 = set(track_a.loc[track_a["strat_fold"].isin(range(1, 9)), "ecg_id"].tolist())
    a_ids_f9 = set(track_a.loc[track_a["strat_fold"] == 9, "ecg_id"].tolist())
    a_ids_f10 = set(track_a.loc[track_a["strat_fold"] == 10, "ecg_id"].tolist())
    print(
        f"Track A ecg_id counts -> all={len(a_ids_all):,} | F1-8={len(a_ids_f18):,} "
        f"| F9={len(a_ids_f9):,} | F10={len(a_ids_f10):,}"
    )

    for p in csv_files:
        rel = p.relative_to(plus_dir)
        size_mb = p.stat().st_size / (1024 * 1024)
        print("\n" + "-" * 78)
        print(f"FILE: {rel} ({size_mb:.2f} MB)")
        try:
            head_df = pd.read_csv(p, nrows=5, low_memory=False)
        except Exception as exc:
            print(f"  [READ ERROR] {exc}")
            continue

        cols = head_df.columns.tolist()
        print(f"  Shape preview: {head_df.shape[1]} columns")
        print(f"  df.columns.tolist():\n  {cols}")

        id_cands = [c for c in cols if c.lower() in ("ecg_id", "id", "record_id", "filename", "patient_id")]
        if "ecg_id" in [c.lower() for c in cols]:
            id_col = next(c for c in cols if c.lower() == "ecg_id")
            try:
                id_ser = pd.read_csv(p, usecols=[id_col])[id_col]
                id_num = pd.to_numeric(id_ser, errors="coerce").dropna().astype(np.int64)
                n_dup = int(id_num.duplicated().sum())
                ids = set(id_num.tolist())
                print(
                    f"  ID '{id_col}': rows={len(id_ser):,}, unique={len(ids):,}, dups={n_dup:,} | "
                    f"overlap Track A: all={len(ids & a_ids_all):,}, F1-8={len(ids & a_ids_f18):,}, "
                    f"F9={len(ids & a_ids_f9):,}, F10={len(ids & a_ids_f10):,}"
                )
            except Exception as exc:
                print(f"  [ID CHECK ERROR] {exc}")
        elif id_cands:
            print(f"  Candidate ID columns (non-standard name): {id_cands}")

        matched_cols = [c for c in cols if any(kw in c.lower() for kw in SEARCH_KEYWORDS)]
        if matched_cols:
            print(f"  Keyword-matched cols ({len(matched_cols)}): {matched_cols[:60]}")
            if len(matched_cols) > 60:
                print(f"    ... (+{len(matched_cols) - 60} more)")

        # Read small sample (500 rows) strictly for unit/sentinel hints on key matched columns
        unit_probe_cols = [c for c in matched_cols if c.lower() not in ("ecg_id", "patient_id", "id")][:35]
        if unit_probe_cols and size_mb < 300:
            try:
                s_df = pd.read_csv(p, usecols=unit_probe_cols, nrows=500, low_memory=False)
                hint_rows = []
                for c in unit_probe_cols:
                    ser = pd.to_numeric(s_df[c], errors="coerce").dropna()
                    if ser.empty:
                        continue
                    hint_rows.append(
                        {
                            "col": c,
                            "non_null_500": int(ser.size),
                            "min": round(float(ser.min()), 3),
                            "p50": round(float(ser.median()), 3),
                            "p95": round(float(ser.quantile(0.95)), 3),
                            "max": round(float(ser.max()), 3),
                        }
                    )
                if hint_rows:
                    print("  Sample numeric summary (first 500 rows — check units & sentinels!):")
                    print(pd.DataFrame(hint_rows).to_string(index=False))
            except Exception as exc:
                print(f"  [UNIT PROBE ERROR] {exc}")

    print("\n" + "=" * 78)
    print("Paste the relevant FILE + df.columns.tolist() + sample summary to finalize")
    print("configs/config.yaml -> agreement.sources & agreement.comparisons.")
    print("=" * 78)


def load_reference_source(src_name: str, src_cfg: dict[str, Any], plus_dir: Path) -> pd.DataFrame:
    csv_path = plus_dir / str(src_cfg["csv_path"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Reference source '{src_name}' missing CSV: {csv_path}")
    id_col = str(src_cfg.get("id_col", "ecg_id"))
    df = pd.read_csv(csv_path, low_memory=False)
    if id_col not in df.columns:
        raise KeyError(f"Source '{src_name}' missing id_col='{id_col}'. Available: {df.columns.tolist()[:20]}")
    df = df.copy()
    df["ecg_id"] = pd.to_numeric(df[id_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=["ecg_id"]).copy()
    df["ecg_id"] = df["ecg_id"].astype(np.int64)
    n_dups = int(df["ecg_id"].duplicated().sum())
    if n_dups > 0:
        raise ValueError(
            f"Source '{src_name}' has {n_dups} duplicate ecg_id rows. Resolve duplicates before agreement/Track B."
        )
    return df


def compute_reference_series(ref_df: pd.DataFrame, comp: dict[str, Any]) -> tuple[pd.Series, dict[str, Any]]:
    mode = str(comp["mode"]).strip().lower()
    meta: dict[str, Any] = {"mode": mode, "n_zero_imputed": 0, "n_sentinel_masked": 0}

    def _num(col_name: str) -> pd.Series:
        if col_name not in ref_df.columns:
            raise KeyError(
                f"Comparison '{comp['name']}' missing column '{col_name}' in source '{comp['source']}'."
            )
        return pd.to_numeric(ref_df[col_name], errors="coerce")

    if mode == "direct":
        s = _num(str(comp["ref_col"])) * float(comp.get("scale", 1.0))
        if bool(comp.get("abs_value", False)):
            s = s.abs()
        meta["formula"] = f"{comp['ref_col']} * {comp.get('scale', 1.0)}" + (" (abs)" if comp.get("abs_value") else "")

    elif mode == "product_abs":
        amp_raw = _num(str(comp["amp_col"]))
        dur_raw = _num(str(comp["dur_col"]))
        amp = (amp_raw * float(comp.get("amp_scale", 1.0))).abs()
        dur = (dur_raw * float(comp.get("dur_scale", 1.0))).abs()
        s = amp * dur
        present_col = comp.get("zero_if_p_present_col")
        if present_col:
            p_present = _num(str(present_col)).notna() & (_num(str(present_col)) != 0)
            impute_mask = s.isna() & p_present
            meta["n_zero_imputed"] = int(impute_mask.sum())
            s = s.mask(impute_mask, 0.0)
        meta["formula"] = (
            f"|{comp['amp_col']}*{comp.get('amp_scale', 1.0)}| * |{comp['dur_col']}*{comp.get('dur_scale', 1.0)}|"
        )

    elif mode == "hodges_from_qt_hr":
        qt_ms = _num(str(comp["qt_col"])) * float(comp.get("qt_scale", 1.0))
        if comp.get("hr_col"):
            hr_bpm = _num(str(comp["hr_col"])) * float(comp.get("hr_scale", 1.0))
        elif comp.get("rr_col"):
            rr_sec = _num(str(comp["rr_col"])) * float(comp.get("rr_scale", 1.0))
            hr_bpm = 60.0 / rr_sec.where(rr_sec > 0.2)
        else:
            raise ValueError(f"Comparison '{comp['name']}' needs hr_col or rr_col for hodges_from_qt_hr.")
        s = qt_ms + 1.75 * (hr_bpm - 60.0)
        meta["formula"] = "ref_QT_ms + 1.75 * (ref_HR_bpm - 60)"

    elif mode == "sokolow_lyon":
        scale = float(comp.get("scale", 1.0))
        sv1 = (_num(str(comp["sv1_col"])) * scale).abs()
        rv5 = (_num(str(comp["rv5_col"])) * scale).clip(lower=0.0)
        rv6 = (_num(str(comp["rv6_col"])) * scale).clip(lower=0.0)
        s = sv1 + np.maximum(rv5, rv6)
        meta["formula"] = f"|{comp['sv1_col']}| + max({comp['rv5_col']}, {comp['rv6_col']}) * {scale}"

    else:
        raise ValueError(f"Unsupported comparison mode '{mode}' in '{comp['name']}'.")

    bounds = comp.get("ref_bounds")
    if bounds and len(bounds) == 2:
        lo, hi = float(bounds[0]), float(bounds[1])
        bad_mask = s.notna() & ((s < lo) | (s > hi))
        meta["n_sentinel_masked"] = int(bad_mask.sum())
        s = s.mask(bad_mask, np.nan)

    s.index = ref_df["ecg_id"].values
    return s, meta


def compute_icc(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """
    Two-way random effects ICC(2,1) (absolute agreement, single measurement; Shrout & Fleiss 1979)
    and ICC(3,1) (consistency, single measurement) for k=2 paired raters.
    """
    n = int(x.size)
    k = 2
    if n < 3:
        return {"icc21": float("nan"), "icc21_lo": float("nan"), "icc21_hi": float("nan"), "icc31": float("nan")}

    mat = np.column_stack((x, y)).astype(np.float64)
    grand = float(np.mean(mat))
    row_m = np.mean(mat, axis=1)
    col_m = np.mean(mat, axis=0)

    ss_r = k * float(np.sum((row_m - grand) ** 2))
    ss_c = n * float(np.sum((col_m - grand) ** 2))
    ss_t = float(np.sum((mat - grand) ** 2))
    ss_e = max(0.0, ss_t - ss_r - ss_c)

    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))

    denom_21 = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    denom_31 = ms_r + (k - 1) * ms_e
    if denom_21 <= 1e-15 or denom_31 <= 1e-15:
        return {"icc21": float("nan"), "icc21_lo": float("nan"), "icc21_hi": float("nan"), "icc31": float("nan")}

    icc21 = float((ms_r - ms_e) / denom_21)
    icc31 = float((ms_r - ms_e) / denom_31)

    if ms_e <= 1e-15:
        ci_lo = ci_hi = float(np.clip(icc21, -1.0, 1.0))
    elif -0.999 < icc21 < 0.999:
        fj = ms_c / ms_e
        a = (k * icc21) / (n * (1.0 - icc21))
        b = 1.0 + (k * icc21 * (n - 1)) / (n * (1.0 - icc21))
        v_num = (a * fj + b) ** 2
        v_den = ((a * fj) ** 2) / (k - 1) + (b ** 2) / ((n - 1) * (k - 1))
        v = max(1.0, v_num / max(v_den, 1e-15))
        f_l = float(f_dist.ppf(1.0 - alpha / 2.0, n - 1, v))
        f_u = float(f_dist.ppf(1.0 - alpha / 2.0, v, n - 1))
        den_l = f_l * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
        den_u = k * ms_c + (k * n - k - n) * ms_e + n * f_u * ms_r
        ci_lo = float((n * (ms_r - f_l * ms_e)) / den_l) if abs(den_l) > 1e-15 else float("nan")
        ci_hi = float((n * (f_u * ms_r - ms_e)) / den_u) if abs(den_u) > 1e-15 else float("nan")
        ci_lo = float(np.clip(ci_lo, -1.0, 1.0)) if math.isfinite(ci_lo) else float("nan")
        ci_hi = float(np.clip(ci_hi, -1.0, 1.0)) if math.isfinite(ci_hi) else float("nan")
    else:
        ci_lo = ci_hi = float("nan")

    return {"icc21": icc21, "icc21_lo": ci_lo, "icc21_hi": ci_hi, "icc31": icc31}


def cohen_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    n = int(a.size)
    if n == 0:
        return float("nan")
    p_o = float(np.mean(a == b))
    p_a = float(np.mean(a == 1))
    p_b = float(np.mean(b == 1))
    p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    if 1.0 - p_e <= 1e-12:
        return float("nan")
    return float((p_o - p_e) / (1.0 - p_e))


def compute_pair_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute Pearson r, Spearman rho, MAE, RMSE, Bland-Altman (self - ref), non-parametric LoA & ICC(2,1)."""
    n = int(x.size)
    if n < 10:
        return {"n": n, "status": "INSUFFICIENT_N"}

    diff = x - y
    avg = 0.5 * (x + y)
    sd_x = float(np.std(x, ddof=1))
    sd_y = float(np.std(y, ddof=1))
    r_val = float(pearsonr(x, y)[0]) if (sd_x > 1e-12 and sd_y > 1e-12) else float("nan")
    rho_val = float(spearmanr(x, y)[0]) if (sd_x > 1e-12 and sd_y > 1e-12) else float("nan")

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_lo = bias - 1.96 * sd_diff
    loa_hi = bias + 1.96 * sd_diff
    bias_ci = 1.96 * sd_diff / math.sqrt(n)
    loa_ci = 1.96 * math.sqrt(3.0 * (sd_diff ** 2) / n)

    med_diff = float(np.median(diff))
    iqr_diff = float(np.percentile(diff, 75) - np.percentile(diff, 25))
    emp_lo = float(np.percentile(diff, 2.5))
    emp_hi = float(np.percentile(diff, 97.5))

    sd_avg = float(np.std(avg, ddof=1))
    if sd_avg > 1e-12 and sd_diff > 1e-12:
        prop_r = float(pearsonr(avg, diff)[0])
        prop_slope = float(np.polyfit(avg, diff, 1)[0])
    else:
        prop_r = float("nan")
        prop_slope = float("nan")

    icc_info = compute_icc(x, y)

    med_x = float(np.median(x))
    med_y = float(np.median(y))
    warnings_list: list[str] = []
    if math.isfinite(r_val) and r_val < -0.1:
        warnings_list.append("NEGATIVE_R_CHECK_SIGN")
    if abs(med_y) > 1e-6:
        ratio = abs(med_x / med_y)
        if ratio > 5.0 or ratio < 0.2:
            warnings_list.append(f"SCALE_MISMATCH_RATIO_{ratio:.2f}_CHECK_UNITS")

    return {
        "n": n,
        "status": "OK",
        "self_median": round(med_x, 3),
        "ref_median": round(med_y, 3),
        "pearson_r": round(r_val, 4) if math.isfinite(r_val) else np.nan,
        "spearman_rho": round(rho_val, 4) if math.isfinite(rho_val) else np.nan,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "bias_self_minus_ref": round(bias, 3),
        "bias_ci95_half": round(bias_ci, 3),
        "sd_diff": round(sd_diff, 3),
        "loa_low_95": round(loa_lo, 3),
        "loa_high_95": round(loa_hi, 3),
        "loa_ci95_half": round(loa_ci, 3),
        "median_diff": round(med_diff, 3),
        "iqr_diff": round(iqr_diff, 3),
        "emp_loa_p025": round(emp_lo, 3),
        "emp_loa_p975": round(emp_hi, 3),
        "prop_bias_r": round(prop_r, 4) if math.isfinite(prop_r) else np.nan,
        "prop_bias_slope": round(prop_slope, 4) if math.isfinite(prop_slope) else np.nan,
        "icc_2_1": round(icc_info["icc21"], 4) if math.isfinite(icc_info["icc21"]) else np.nan,
        "icc_2_1_ci_low": round(icc_info["icc21_lo"], 4) if math.isfinite(icc_info["icc21_lo"]) else np.nan,
        "icc_2_1_ci_high": round(icc_info["icc21_hi"], 4) if math.isfinite(icc_info["icc21_hi"]) else np.nan,
        "icc_3_1_consistency": round(icc_info["icc31"], 4) if math.isfinite(icc_info["icc31"]) else np.nan,
        "warnings": "|".join(warnings_list),
    }


def _zero_beat_pre_p(beat: np.ndarray, p_on_idx: int) -> np.ndarray:
    """Reapply the exact Step 4 pre-P baseline subtraction so y=0 uV matches extracted PTFV1."""
    if p_on_idx >= 10:
        r0 = max(0, p_on_idx - 25)
        r1 = max(r0 + 4, p_on_idx - 4)
        base = np.median(beat[:, r0:r1], axis=1, keepdims=True)
    else:
        base = np.median(beat[:, :16], axis=1, keepdims=True)
    return beat - base


def _find_v1_terminal_neg_span(v: np.ndarray, dt_ms: float) -> dict[str, Any] | None:
    """Mirror Step 4 extract_v1_p_phase terminal span logic for exact hero-figure annotation."""
    n = int(v.size)
    if n < 3 or not np.isfinite(v).all():
        return None
    end_i = -1
    max_tail_gap = min(10, max(3, n // 4))
    scan_i = n - 1
    while scan_i >= max(0, n // 2):
        if v[scan_i] < 0.0:
            cand_start = scan_i
            while cand_start > 0 and v[cand_start - 1] < 0.0:
                cand_start -= 1
            seg_len = scan_i - cand_start + 1
            post_max = float(np.max(v[scan_i + 1 :])) if scan_i < n - 1 else 0.0
            gap_to_end = (n - 1) - scan_i
            if seg_len >= 3 and gap_to_end <= max_tail_gap and post_max < 15.0:
                end_i = scan_i
                break
            scan_i = cand_start - 1
        else:
            scan_i -= 1
    if end_i == -1:
        return None
    start_i = end_i
    while start_i > 0 and v[start_i - 1] < 0.0:
        start_i -= 1
    if start_i > 0 and v[start_i - 1] >= 0.0:
        denom = v[start_i - 1] - v[start_i]
        start_f = (start_i - 1) + (v[start_i - 1] / denom if denom > 1e-12 else 0.5)
    else:
        start_f = float(start_i)
    if end_i < n - 1 and v[end_i + 1] >= 0.0:
        denom = v[end_i + 1] - v[end_i]
        end_f = end_i + ((-v[end_i]) / denom if denom > 1e-12 else 0.5)
    else:
        end_f = float(end_i)

    neg_abs = np.abs(v[start_i : end_i + 1])
    min_rel = int(np.argmin(v[start_i : end_i + 1]))
    min_i = start_i + min_rel
    ts = np.concatenate(([start_f], np.arange(start_i, end_i + 1, dtype=np.float64), [end_f])) * dt_ms
    ys = np.concatenate(([0.0], neg_abs, [0.0]))
    area = float(0.5 * np.sum((ys[:-1] + ys[1:]) * np.maximum(0.0, ts[1:] - ts[:-1])))
    return {
        "start_f": start_f,
        "end_f": end_f,
        "start_i": start_i,
        "end_i": end_i,
        "min_i": min_i,
        "neg_dur_ms": (end_f - start_f) * dt_ms,
        "neg_amp_uv": float(np.max(neg_abs)),
        "classic": (end_f - start_f) * dt_ms * float(np.max(neg_abs)),
        "area": area,
    }


def plot_outliers_grid(
    comp_name: str,
    audit_group: str,
    top_df: pd.DataFrame,
    beats_npz: dict[str, np.ndarray],
    id_to_row: dict[int, int],
    lead_to_idx: dict[str, int],
    out_path: Path,
    unit: str,
) -> None:
    n_plots = len(top_df)
    if n_plots == 0:
        return
    cols = 2
    rows = int(math.ceil(n_plots / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 3.1 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()
    fs = int(beats_npz["fs"])
    pre_s = int(beats_npz["pre_samples"])
    dt_ms = 1000.0 / fs
    t_ms = (np.arange(beats_npz["beats"].shape[2]) - pre_s) * dt_ms

    for ax_i, rec in enumerate(top_df.to_dict(orient="records")):
        ax = axes_flat[ax_i]
        eid = int(rec["ecg_id"])
        if eid not in id_to_row:
            ax.text(0.5, 0.5, f"ecg_id={eid}\n(missing in beats npz)", ha="center", va="center")
            continue
        bidx = id_to_row[eid]
        p_on = int(beats_npz["p_on_idx"][bidx])
        p_off = int(beats_npz["p_off_idx"][bidx])
        qrs_on = int(beats_npz["qrs_on_idx"][bidx])
        qrs_off = int(beats_npz["qrs_off_idx"][bidx])
        t_pk = int(beats_npz["t_peak_idx"][bidx])
        t_end = int(beats_npz["t_end_idx"][bidx])
        dwt_pon_ii = int(beats_npz["dwt_p_on_II_idx"][bidx])
        dwt_poff_ii = int(beats_npz["dwt_p_off_II_idx"][bidx])
        dwt_toff_ii = int(beats_npz["dwt_t_off_II_idx"][bidx])
        dwt_toff_v5 = int(beats_npz["dwt_t_off_V5_idx"][bidx])

        beat = _zero_beat_pre_p(beats_npz["beats"][bidx].astype(np.float64), p_on)
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")

        if audit_group == "atrial":
            wmask = (t_ms >= -330) & (t_ms <= 90)
            v1 = beat[lead_to_idx["V1"], wmask]
            ii = beat[lead_to_idx["II"], wmask]
            tw = t_ms[wmask]
            ax.plot(tw, ii, color="#64748b", lw=1.0, alpha=0.75, label="II")
            ax.plot(tw, v1, color="#0f172a", lw=1.4, label="V1")
            if 0 <= p_on < p_off < beat.shape[1]:
                t_p = (np.arange(p_on, p_off + 1) - pre_s) * dt_ms
                v1_p = beat[lead_to_idx["V1"], p_on : p_off + 1]
                ax.fill_between(t_p, 0, np.clip(v1_p, None, 0), color="#ef4444", alpha=0.25)
                ax.axvline((p_on - pre_s) * dt_ms, color="#0284c7", lw=1.1, ls="--", label="P_on/off (G)")
                ax.axvline((p_off - pre_s) * dt_ms, color="#0284c7", lw=1.1, ls="--")
            ax.axvline((qrs_on - pre_s) * dt_ms, color="#16a34a", lw=1.0, ls="--", label="QRS_on")
            if dwt_pon_ii >= 0:
                ax.axvline((dwt_pon_ii - pre_s) * dt_ms, color="#f59e0b", lw=0.9, ls=":", label="DWT II")
            if dwt_poff_ii >= 0:
                ax.axvline((dwt_poff_ii - pre_s) * dt_ms, color="#f59e0b", lw=0.9, ls=":")
            # Focus y-range on atrial zone rather than QRS spike
            p_zone = np.concatenate((v1[tw <= -45], ii[tw <= -45]))
            if p_zone.size > 5:
                ylim = max(120.0, float(np.percentile(np.abs(p_zone), 98)) * 1.45)
                ax.set_ylim(-ylim, ylim)
        else:
            wmask = (t_ms >= -240) & (t_ms <= 560)
            tw = t_ms[wmask]
            ax.plot(tw, beat[lead_to_idx["II"], wmask], color="#0f172a", lw=1.25, label="II")
            ax.plot(tw, beat[lead_to_idx["V5"], wmask], color="#0284c7", lw=1.05, alpha=0.85, label="V5")
            ax.axvline((qrs_on - pre_s) * dt_ms, color="#16a34a", lw=1.0, ls="--", label="QRS_on")
            ax.axvline((qrs_off - pre_s) * dt_ms, color="#64748b", lw=0.9, ls="--")
            if t_pk >= 0:
                ax.axvline((t_pk - pre_s) * dt_ms, color="#8b5cf6", lw=0.9, ls=":", label="T_pk")
            if t_end >= 0:
                ax.axvline((t_end - pre_s) * dt_ms, color="#ef4444", lw=1.2, ls="--", label="T_end (tan)")
            if dwt_toff_ii >= 0:
                ax.axvline((dwt_toff_ii - pre_s) * dt_ms, color="#f59e0b", lw=1.0, ls=":", label="DWT T_off")
            if dwt_toff_v5 >= 0:
                ax.axvline((dwt_toff_v5 - pre_s) * dt_ms, color="#ea580c", lw=0.8, ls=":")

        flags = []
        if int(rec.get("is_bbb", 0)) == 1:
            flags.append("BBB")
        if int(rec.get("is_lvh_rvh", 0)) == 1:
            flags.append("LVH/RVH")
        if int(rec.get("is_stark_or_noisy", 0)) == 1:
            flags.append("STARK/NOISY")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        ax.set_title(
            f"ecg_id={eid} (F{int(rec['strat_fold'])}){flag_str} | "
            f"self={rec['self_val']:.1f}, ref={rec['ref_val']:.1f}, diff={rec['diff']:+.1f} {unit}",
            fontsize=8.7,
        )
        ax.set_xlabel("Time relative to R-peak (ms)", fontsize=7.5)
        ax.set_ylabel("uV", fontsize=7.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.2)
        if ax_i == 0:
            ax.legend(fontsize=6.5, loc="upper right", ncol=2, framealpha=0.85)

    for ax in axes_flat[n_plots:]:
        ax.axis("off")

    fig.suptitle(f"Top-{n_plots} Outlier Audit (Folds 1-8 only): {comp_name}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hero_figure(
    merged_primary: pd.DataFrame,
    hero_comp: dict[str, Any],
    hero_stats: dict[str, Any],
    beats_npz: dict[str, np.ndarray],
    id_to_row: dict[int, int],
    lead_to_idx: dict[str, int],
    out_path: Path,
) -> int | None:
    """Two-panel light-background README hero: annotated V1 PTFV1 beat + Bland-Altman/ICC."""
    fs = int(beats_npz["fs"])
    pre_s = int(beats_npz["pre_samples"])
    dt_ms = 1000.0 / fs

    # Pick a representative clean biphasic LAO/LAE+ case from Folds 1-8 (closest to 7400 uV*ms)
    cand = merged_primary.loc[
        (merged_primary["y_primary"] == 1)
        & (merged_primary["p_wave_valid"] == 1)
        & (merged_primary.get("is_biphasic_V1", 0) == 1)
        & (merged_primary.get("is_bbb", 0) == 0)
        & (merged_primary.get("beat_resid_uv_V1", 99.0) <= 12.0)
        & (merged_primary["ptfv1_classic_uv_ms"].between(5000.0, 9500.0))
    ].copy()
    if cand.empty:
        cand = merged_primary.loc[
            (merged_primary["p_wave_valid"] == 1)
            & (merged_primary["ptfv1_classic_uv_ms"].between(4500.0, 9500.0))
        ].copy()
    if cand.empty:
        return None
    cand["dist"] = (cand["ptfv1_classic_uv_ms"] - 7400.0).abs()
    chosen = cand.sort_values("dist").iloc[0]
    eid = int(chosen["ecg_id"])
    bidx = id_to_row[eid]

    p_on = int(beats_npz["p_on_idx"][bidx])
    p_off = int(beats_npz["p_off_idx"][bidx])
    qrs_on = int(beats_npz["qrs_on_idx"][bidx])
    beat = _zero_beat_pre_p(beats_npz["beats"][bidx].astype(np.float64), p_on)

    t_ms = (np.arange(beat.shape[1]) - pre_s) * dt_ms
    t_pon = (p_on - pre_s) * dt_ms
    t_poff = (p_off - pre_s) * dt_ms
    t_qon = (qrs_on - pre_s) * dt_ms

    # Expand left x-limit dynamically so P_on line and label stay well inside the frame
    x_lo = max(float(t_ms[0]), min(-270.0, t_pon - 28.0))
    x_hi = 15.0
    wmask = (t_ms >= x_lo) & (t_ms <= 20.0)
    tw = t_ms[wmask]
    v1_w = beat[lead_to_idx["V1"], wmask]
    ii_w = beat[lead_to_idx["II"], wmask]
    v1_p = beat[lead_to_idx["V1"], p_on : p_off + 1]
    span = _find_v1_terminal_neg_span(v1_p, dt_ms)

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=220, facecolor="white")

    # Compute y-limits first so labels and info box sit cleanly clear of curves & legend
    y_lim_lo = min(-185.0, float(np.min(v1_w[tw <= -35.0])) * 1.95)
    y_lim_hi = max(185.0, float(np.max(ii_w[tw <= -35.0])) * 1.48)
    y_lbl = y_lim_hi - 0.19 * (y_lim_hi - y_lim_lo)
    lbl_bg = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90)

    # Panel A: Annotated Lead V1 Median Beat
    ax1.axhline(0.0, color="#94a3b8", lw=1.0, ls="-", alpha=0.8, zorder=1)
    ax1.plot(tw, ii_w, color="#94a3b8", lw=1.1, ls="--", alpha=0.72, label="Lead II (context)", zorder=3)
    ax1.plot(tw, v1_w, color="#0f172a", lw=2.0, label="Lead V1 median beat", zorder=4)
    ax1.axvline(t_pon, color="#0284c7", lw=1.2, ls="--", zorder=2)
    ax1.axvline(t_poff, color="#0284c7", lw=1.2, ls="--", zorder=2)
    ax1.axvline(t_qon, color="#16a34a", lw=1.1, ls=":", zorder=2)

    ax1.text(t_pon + 3, y_lbl, "P_on", fontsize=7.5, color="#0284c7", ha="left", va="bottom", fontweight="bold", bbox=lbl_bg, zorder=6)
    ax1.text(t_poff, y_lbl, "P_off", fontsize=7.5, color="#0284c7", ha="center", va="bottom", fontweight="bold", bbox=lbl_bg, zorder=6)
    ax1.text(t_qon + 3, y_lbl, "QRS_on", fontsize=7.2, color="#16a34a", ha="left", va="bottom", bbox=lbl_bg, zorder=6)

    if span is not None:
        t_start = (p_on + span["start_f"] - pre_s) * dt_ms
        t_end = (p_on + span["end_f"] - pre_s) * dt_ms
        t_min = (p_on + span["min_i"] - pre_s) * dt_ms
        y_min = float(v1_p[span["min_i"]])
        ts_fill = (p_on + np.concatenate(([span["start_f"]], np.arange(span["start_i"], span["end_i"] + 1), [span["end_f"]])) - pre_s) * dt_ms
        ys_fill = np.concatenate(([0.0], v1_p[span["start_i"] : span["end_i"] + 1], [0.0]))
        ax1.fill_between(ts_fill, ys_fill, 0.0, color="#ef4444", alpha=0.25, hatch="///", edgecolor="#dc2626", lw=0.6, zorder=2)

        ax1.annotate(
            "",
            xy=(t_end, 16),
            xytext=(t_start, 16),
            arrowprops=dict(arrowstyle="<->", color="#b91c1c", lw=1.3),
            zorder=5,
        )
        ax1.text(
            0.5 * (t_start + t_end),
            26,
            f"D = {span['neg_dur_ms']:.1f} ms",
            fontsize=7.8,
            color="#b91c1c",
            ha="center",
            va="bottom",
            fontweight="bold",
            bbox=lbl_bg,
            zorder=6,
        )
        ax1.annotate(
            "",
            xy=(t_min, y_min),
            xytext=(t_min, 0.0),
            arrowprops=dict(arrowstyle="<->", color="#b91c1c", lw=1.3),
            zorder=5,
        )
        ax1.text(
            t_min,
            0.40 * y_min,
            f"A = {span['neg_amp_uv']:.1f} µV",
            fontsize=7.6,
            color="#b91c1c",
            ha="center",
            va="center",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#fecaca", lw=0.7, alpha=0.96),
            zorder=7,
        )
        box_txt = (
            f"PTFV1 classic: {chosen['ptfv1_classic_uv_ms']:.0f} µV·ms\n"
            f"PTFV1 area:    {chosen['ptfv1_area_uv_ms']:.0f} µV·ms\n"
            f"P duration:    {chosen['p_dur_global_ms']:.0f} ms\n"
            f"ecg_id {eid} (Fold {int(chosen['strat_fold'])}, LAO/LAE+)"
        )
        ax1.text(
            0.025,
            0.035,
            box_txt,
            transform=ax1.transAxes,
            fontsize=7.4,
            family="monospace",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9, alpha=0.97),
            zorder=6,
        )

    ax1.set_ylim(y_lim_lo, y_lim_hi)
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_xlabel("Time relative to R-peak (ms)", fontsize=9.5)
    ax1.set_ylabel("Amplitude (µV, pre-P baseline = 0)", fontsize=9.5)
    ax1.set_title("A. Annotated Lead V1 Median Beat (500 Hz)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94, edgecolor="#cbd5e1")
    ax1.grid(alpha=0.22)

    # Panel B: Bland-Altman & ICC(2,1)
    x = merged_primary["self_hero"].to_numpy(dtype=np.float64)
    y = merged_primary["ref_hero"].to_numpy(dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    avg = 0.5 * (x + y)
    diff = x - y
    unit = str(hero_comp.get("unit", "")).replace("uV*ms", "µV·ms").replace("uV", "µV")
    bias = hero_stats["bias_self_minus_ref"]
    loa_lo = hero_stats["loa_low_95"]
    loa_hi = hero_stats["loa_high_95"]

    ax2.scatter(avg, diff, s=7, alpha=0.20, color="#0284c7", linewidths=0, rasterized=True, zorder=2)
    ax2.axhline(0.0, color="#94a3b8", lw=0.9, ls=":", zorder=1)
    ax2.axhline(bias, color="#0f172a", lw=1.6, ls="-", label=f"Bias = {bias:+.1f} {unit}", zorder=3)
    ax2.axhline(loa_hi, color="#dc2626", lw=1.3, ls="--", label=f"+1.96 SD = {loa_hi:+.1f} {unit}", zorder=3)
    ax2.axhline(loa_lo, color="#dc2626", lw=1.3, ls="--", label=f"-1.96 SD = {loa_lo:+.1f} {unit}", zorder=3)

    # Trim extreme 0.3% visual outliers purely for axis readability (stats remain full n)
    y_lo, y_hi = np.percentile(diff, [0.3, 99.7])
    x_lo_b, x_hi_b = np.percentile(avg, [0.3, 99.7])
    pad_y = max(10.0, 0.20 * (y_hi - y_lo))
    ax2.set_ylim(min(y_lo, loa_lo) - pad_y, max(y_hi, loa_hi) + pad_y)
    ax2.set_xlim(x_lo_b, x_hi_b)

    stat_txt = (
        f"n = {hero_stats['n']:,} (Folds 1-8)\n"
        f"r = {hero_stats['pearson_r']:.3f} | rho = {hero_stats['spearman_rho']:.3f}\n"
        f"ICC(2,1) = {hero_stats['icc_2_1']:.3f} | MAE = {hero_stats['mae']:.1f} {unit}"
    )
    ax2.text(
        0.03,
        0.96,
        stat_txt,
        transform=ax2.transAxes,
        fontsize=7.7,
        family="monospace",
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9, alpha=0.96),
        zorder=6,
    )
    ax2.set_xlabel(f"Mean of self and {hero_comp['source'].upper()} ({unit})", fontsize=9.5)
    ax2.set_ylabel(f"Difference: self - ref ({unit})", fontsize=9.5)
    ax2.set_title(f"B. Bland-Altman Agreement: {hero_comp['name']}", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.94, edgecolor="#cbd5e1")
    ax2.grid(alpha=0.22)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return eid

def run_agreement(cfg: dict[str, Any]) -> None:
    ag_cfg = cfg["agreement"]
    sources_cfg = ag_cfg.get("sources") or {}
    comparisons = ag_cfg.get("comparisons") or []

    if not sources_cfg or not comparisons:
        raise ValueError(
            "agreement.sources and agreement.comparisons are empty in configs/config.yaml. "
            "Run `python src/agreement.py --inspect` first and populate exact verified column names."
        )

    plus_dir = resolve_path(ag_cfg["ptbxl_plus_dir"])
    primary_folds = [int(f) for f in ag_cfg.get("primary_folds", list(range(1, 9)))]
    top_k = int(ag_cfg.get("top_k_outliers", 10))
    outlier_dir = resolve_path(ag_cfg.get("outlier_dir", "artifacts/outliers"))
    table_out = resolve_path(cfg["paths"]["agreement_table_out"])
    audit_out = resolve_path(cfg["paths"]["agreement_audit_out"])
    outliers_csv_out = resolve_path(cfg["paths"]["agreement_outliers_csv_out"])
    track_b_out = resolve_path(cfg["paths"]["track_b_out"])
    hero_out = resolve_path(cfg["paths"]["hero_figure_out"])

    print("=" * 78)
    print("STEP 5B: PTB-XL+ AGREEMENT ANALYSIS, OUTLIER AUDIT & TRACK B EXPORT")
    print("=" * 78)

    track_a = load_track_a(cfg)
    noise_flags = load_cohort_noise_flags(cfg)
    track_a = track_a.merge(noise_flags, on="ecg_id", how="left")
    track_a["is_stark_or_noisy"] = track_a["is_stark_or_noisy"].fillna(0).astype(int)

    loaded_sources: dict[str, pd.DataFrame] = {}
    for sname, scfg in sources_cfg.items():
        if not bool(scfg.get("enabled", True)):
            continue
        ref_df = load_reference_source(sname, scfg, plus_dir)
        loaded_sources[sname] = ref_df
        overlap_f18 = int(ref_df["ecg_id"].isin(track_a.loc[track_a["strat_fold"].isin(primary_folds), "ecg_id"]).sum())
        print(f"Loaded source '{sname}': {len(ref_df):,} rows | overlap Folds {primary_folds}={overlap_f18:,}")

    # Export strictly separated Track B feature table (metadata/labels + ref_* ONLY; NO Track A ECG features)
    tb_sources = [s for s in ag_cfg.get("track_b_sources", []) if s in loaded_sources]
    if tb_sources:
        meta_cols = [
            c
            for c in (
                "ecg_id",
                "patient_id",
                "strat_fold",
                "age_clean",
                "sex",
                "y_primary",
                "y_primary_100",
                "y_aux_lvh",
                "y_aux_mi",
                "y_structural_remodeling",
                "is_bbb",
                "is_incomplete_bbb",
                "is_lvh_rvh",
                "quality_ok_strict",
            )
            if c in track_a.columns
        ]
        track_b = track_a[meta_cols].copy()
        for sname in tb_sources:
            rdf = loaded_sources[sname].copy()
            id_col = str(sources_cfg[sname].get("id_col", "ecg_id"))
            drop_cols = {id_col, "ecg_id"}
            feat_cols = [c for c in rdf.columns if c not in drop_cols]
            renamed = {c: f"ref_{sname}_{c}" for c in feat_cols}
            rdf_sel = rdf[["ecg_id"] + feat_cols].rename(columns=renamed)
            track_b = track_b.merge(rdf_sel, on="ecg_id", how="left", validate="1:1")
        track_b_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            track_b.to_parquet(track_b_out, index=False)
        except ImportError:
            track_b_out = track_b_out.with_suffix(".csv")
            track_b.to_csv(track_b_out, index=False, encoding="utf-8")
        print(f"Saved Track B (isolated reference table): {track_b_out} | shape={track_b.shape}")

    # Load median beats once for outlier audit + hero figure
    beats_path = resolve_path(cfg["paths"]["beats_npz_out"])
    beats_raw = np.load(beats_path)
    beats_npz = {k: beats_raw[k] for k in beats_raw.files}
    beats_raw.close()
    id_to_row = {int(eid): idx for idx, eid in enumerate(beats_npz["ecg_ids"].tolist())}
    lead_names = [str(l).strip().upper() for l in beats_npz["lead_names"].tolist()]
    lead_to_idx = {l: i for i, l in enumerate(lead_names)}

    metrics_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []
    cutoff_summary: list[dict[str, Any]] = []
    hero_target_name = str(ag_cfg.get("hero_comparison_name", "")).strip()
    hero_bundle: tuple[pd.DataFrame, dict[str, Any], dict[str, Any]] | None = None

    print("\n--- AGREEMENT METRICS (PRIMARY: STRAT_FOLD 1-8 ONLY) ---")
    for comp in comparisons:
        sname = str(comp["source"])
        if sname not in loaded_sources:
            print(f"[SKIP] '{comp['name']}': source '{sname}' not loaded/enabled.")
            continue
        self_col = str(comp["self_col"])
        if self_col not in track_a.columns:
            raise KeyError(f"Track A missing self_col='{self_col}' for '{comp['name']}'.")

        ref_ser, ref_meta = compute_reference_series(loaded_sources[sname], comp)
        unit = str(comp.get("unit", ""))

        # Build aligned table (never mixes across ecg_ids)
        m = track_a.copy()
        m["self_val"] = pd.to_numeric(m[self_col], errors="coerce")
        if comp.get("self_valid_col"):
            m = m.loc[m[str(comp["self_valid_col"])].astype(int) == 1].copy()
        m["ref_val"] = m["ecg_id"].map(ref_ser)
        m = m.loc[m["self_val"].notna() & m["ref_val"].notna()].copy()
        m["diff"] = m["self_val"] - m["ref_val"]
        m["abs_diff"] = m["diff"].abs()

        # Primary descriptive evaluation: Folds 1-8 (keeps Fold 10 untouched for outlier inspection)
        m_f18 = m.loc[m["strat_fold"].isin(primary_folds)].copy()
        stats_f18 = compute_pair_metrics(
            m_f18["self_val"].to_numpy(dtype=np.float64),
            m_f18["ref_val"].to_numpy(dtype=np.float64),
        )
        row_out = {
            "comparison": comp["name"],
            "source": sname,
            "self_col": self_col,
            "unit": unit,
            "partition": f"Folds_{min(primary_folds)}-{max(primary_folds)}",
            "ref_formula": ref_meta["formula"],
            "n_zero_imputed": ref_meta["n_zero_imputed"],
            "n_sentinel_masked": ref_meta["n_sentinel_masked"],
            **stats_f18,
        }
        metrics_rows.append(row_out)

        if stats_f18["status"] == "OK":
            warn_s = f"  [WARN: {stats_f18['warnings']}]" if stats_f18["warnings"] else ""
            print(
                f"  {comp['name']:30s} | n={stats_f18['n']:5d} | r={stats_f18['pearson_r']:+.3f} "
                f"| rho={stats_f18['spearman_rho']:+.3f} | ICC(2,1)={stats_f18['icc_2_1']:.3f} "
                f"| MAE={stats_f18['mae']:7.2f} | bias={stats_f18['bias_self_minus_ref']:+8.2f} "
                f"[{stats_f18['loa_low_95']:+.1f}, {stats_f18['loa_high_95']:+.1f}] {unit}{warn_s}"
            )

        # Optional separate descriptive row for Fold 9
        if bool(ag_cfg.get("report_fold9_separately", True)):
            m_f9 = m.loc[m["strat_fold"] == 9]
            if len(m_f9) >= 10:
                s9 = compute_pair_metrics(
                    m_f9["self_val"].to_numpy(dtype=np.float64),
                    m_f9["ref_val"].to_numpy(dtype=np.float64),
                )
                metrics_rows.append(
                    {
                        "comparison": comp["name"],
                        "source": sname,
                        "self_col": self_col,
                        "unit": unit,
                        "partition": "Fold_9_Val",
                        "ref_formula": ref_meta["formula"],
                        "n_zero_imputed": ref_meta["n_zero_imputed"],
                        "n_sentinel_masked": ref_meta["n_sentinel_masked"],
                        **s9,
                    }
                )

        # Clinical cutoff agreement (Cohen's kappa) on Folds 1-8
        for ct in comp.get("cutoff_tests", []):
            thr_s = float(ct["self_ge"])
            thr_r = float(ct["ref_ge"])
            a_bin = (m_f18["self_val"].to_numpy() >= thr_s).astype(int)
            b_bin = (m_f18["ref_val"].to_numpy() >= thr_r).astype(int)
            cutoff_summary.append(
                {
                    "comparison": comp["name"],
                    "cutoff": str(ct["name"]),
                    "n": int(len(m_f18)),
                    "self_pos": int(a_bin.sum()),
                    "ref_pos": int(b_bin.sum()),
                    "pct_agree": round(100.0 * float(np.mean(a_bin == b_bin)), 2),
                    "cohen_kappa": round(cohen_kappa_binary(a_bin, b_bin), 4),
                }
            )

        # Outlier audit strictly on Folds 1-8
        if bool(comp.get("plot_outliers", False)) and len(m_f18) > 0:
            top_df = m_f18.sort_values("abs_diff", ascending=False).head(top_k).copy()
            audit_group = str(comp.get("audit_group", "atrial")).strip().lower()
            safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(comp["name"]))
            out_png = outlier_dir / f"outliers_{safe_name}.png"
            plot_outliers_grid(
                comp_name=str(comp["name"]),
                audit_group=audit_group,
                top_df=top_df,
                beats_npz=beats_npz,
                id_to_row=id_to_row,
                lead_to_idx=lead_to_idx,
                out_path=out_png,
                unit=unit,
            )
            for rank_i, rec in enumerate(top_df.to_dict(orient="records"), start=1):
                outlier_rows.append(
                    {
                        "comparison": comp["name"],
                        "rank": rank_i,
                        "ecg_id": int(rec["ecg_id"]),
                        "strat_fold": int(rec["strat_fold"]),
                        "self_val": round(float(rec["self_val"]), 3),
                        "ref_val": round(float(rec["ref_val"]), 3),
                        "diff_self_minus_ref": round(float(rec["diff"]), 3),
                        "unit": unit,
                        "y_primary": int(rec.get("y_primary", -1)),
                        "is_bbb": int(rec.get("is_bbb", 0)),
                        "is_lvh_rvh": int(rec.get("is_lvh_rvh", 0)),
                        "is_stark_or_noisy": int(rec.get("is_stark_or_noisy", 0)),
                        "rpeak_source": rec.get("rpeak_source", ""),
                        "beat_resid_uv_V1": rec.get("beat_resid_uv_V1", np.nan),
                        "n_beats_used": rec.get("n_beats_used", np.nan),
                        "dwt_ok_V1": rec.get("dwt_ok_V1", np.nan),
                    }
                )

        if stats_f18["status"] == "OK" and (hero_target_name == comp["name"] or (not hero_target_name and hero_bundle is None)):
            mh = m_f18.copy()
            mh["self_hero"] = mh["self_val"]
            mh["ref_hero"] = mh["ref_val"]
            hero_bundle = (mh, comp, stats_f18)

    # Save tables & audit JSON
    metrics_df = pd.DataFrame(metrics_rows)
    table_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(table_out, index=False, encoding="utf-8")

    if outlier_rows:
        pd.DataFrame(outlier_rows).to_csv(outliers_csv_out, index=False, encoding="utf-8")

    if cutoff_summary:
        print("\n--- CLINICAL CUTOFF AGREEMENT (FOLDS 1-8) ---")
        print(pd.DataFrame(cutoff_summary).to_string(index=False))

    hero_eid = None
    if hero_bundle is not None:
        mh, hcomp, hstats = hero_bundle
        hero_eid = plot_hero_figure(mh, hcomp, hstats, beats_npz, id_to_row, lead_to_idx, hero_out)
        print(f"\nSaved README hero figure: {hero_out} (panel A ecg_id={hero_eid}, panel B={hcomp['name']})")

    audit = {
        "primary_folds": primary_folds,
        "top_k_outliers": top_k,
        "sources_loaded": list(loaded_sources.keys()),
        "track_b_sources": tb_sources,
        "cutoff_agreement_f18": cutoff_summary,
        "hero_ecg_id": hero_eid,
        "hero_comparison": hero_bundle[1]["name"] if hero_bundle is not None else None,
        "note": "Outlier audit strictly restricted to Folds 1-8 to keep Fold 10 locked.",
    }
    with audit_out.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  Agreement table : {table_out}")
    print(f"  Agreement audit : {audit_out}")
    if outlier_rows:
        print(f"  Outlier CSV     : {outliers_csv_out}")
        print(f"  Outlier plots   : {outlier_dir}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: Agreement analysis against PTB-XL+, outlier audit, and Track B export.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "config.yaml"), help="Path to config.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true", help="Step 5A: discover PTB-XL+ files, exact column names, units & overlaps.")
    group.add_argument("--run", action="store_true", help="Step 5B: run full agreement metrics, outlier audit, Track B export & hero plot.")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    if args.inspect:
        inspect_ptbxl_plus(cfg)
    else:
        run_agreement(cfg)


if __name__ == "__main__":
    main()
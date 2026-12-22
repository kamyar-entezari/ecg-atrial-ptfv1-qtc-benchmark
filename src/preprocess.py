from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import neurokit2 as nk
import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb
import yaml
from scipy.signal import butter, iirnotch, medfilt, sosfiltfilt, tf2sos

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_LEAD_COUNT = 12

# Worker-local state initialized once per process to avoid recomputing filter coefficients
_WORKER_STATE: dict[str, Any] = {}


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


def ms_to_odd_samples(ms: float, fs: int) -> int:
    n = int(round(ms * fs / 1000.0))
    n = max(n, 3)
    return n if n % 2 == 1 else n + 1


def _build_worker_state(cfg: dict[str, Any]) -> dict[str, Any]:
    pp = cfg["preprocess"]
    qc = pp["qc"]
    fs = int(pp["expected_fs"])
    target_leads = [str(x).strip().upper() for x in pp["target_leads"]]
    lead_to_idx = {lead: i for i, lead in enumerate(target_leads)}

    sos_hp = butter(
        int(pp["hp_order"]),
        float(pp["hp_cutoff_hz"]),
        btype="highpass",
        fs=fs,
        output="sos",
    )
    sos_lp40 = butter(
        int(pp["meas_lp_order"]),
        float(pp["meas_lp_cutoff_hz"]),
        btype="lowpass",
        fs=fs,
        output="sos",
    )
    sos_bp_rpeak = butter(
        int(pp["rpeak_bp_order"]),
        [float(pp["rpeak_bp_low_hz"]), float(pp["rpeak_bp_high_hz"])],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    b_notch, a_notch = iirnotch(
        w0=float(pp["notch_freq_hz"]),
        Q=float(pp["notch_q"]),
        fs=fs,
    )
    sos_notch = tf2sos(b_notch, a_notch)

    return {
        "ptbxl_dir": str(resolve_path(cfg["paths"]["ptbxl_dir"])),
        "fs": fs,
        "expected_len": int(round(float(pp["expected_duration_sec"]) * fs)),
        "target_leads": target_leads,
        "lead_to_idx": lead_to_idx,
        "baseline_method": str(pp["baseline_method"]).strip().lower(),
        "w1": ms_to_odd_samples(float(pp["median_stage1_ms"]), fs),
        "w2": ms_to_odd_samples(float(pp["median_stage2_ms"]), fs),
        "sos_hp": sos_hp,
        "sos_lp40": sos_lp40,
        "apply_notch_in_meas": bool(pp.get("apply_notch_in_measurement", False)),
        "sos_bp_rpeak": sos_bp_rpeak,
        "sos_notch": sos_notch,
        "rpeak_method": str(pp.get("rpeak_method", "neurokit")).strip().lower(),
        "use_rms_fallback": bool(pp.get("use_rms_fallback", True)),
        "rms_indices": [lead_to_idx[str(l).strip().upper()] for l in pp.get("rms_leads", [])],
        "qc_leads": [str(l).strip().upper() for l in qc["leads"]],
        "flatline_std_uv": float(qc["flatline_std_uv"]),
        "max_abs_uv": float(qc["max_abs_uv"]),
        "min_valid_beats": int(qc["min_valid_beats"]),
        "rr_tol": float(qc["rr_tolerance_frac"]),
        "hr_min_bpm": float(qc["hr_min_bpm"]),
        "hr_max_bpm": float(qc["hr_max_bpm"]),
        "beat_pre_samples": int(round(float(qc["beat_pre_ms"]) * fs / 1000.0)),
        "beat_post_ms": float(qc["beat_post_ms"]),
    }


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = _build_worker_state(cfg)


def load_ecg_uv(
    record_path: Path,
    target_leads: list[str],
    expected_fs: int,
    expected_len: int,
) -> tuple[np.ndarray | None, dict[str, Any], list[str]]:
    """
    Read a WFDB record, verify sampling rate and length, dynamically map lead order
    from fields['sig_name'], and convert mV -> uV. Returns shape (12, T) in float64.
    """
    p_str = str(record_path)
    if p_str.lower().endswith((".dat", ".hea")):
        p_str = p_str[:-4]

    meta: dict[str, Any] = {
        "orig_fs": np.nan,
        "orig_len": np.nan,
        "orig_sig_order": "",
        "source_unit": "",
    }
    try:
        signals, fields = wfdb.rdsamp(p_str)
    except Exception as exc:
        meta["io_error"] = repr(exc)
        return None, meta, ["READ_ERROR"]

    fs = float(fields.get("fs", np.nan))
    sig_names = [str(s).strip().upper() for s in fields.get("sig_name", [])]
    units_raw = fields.get("units", [])
    if isinstance(units_raw, str):
        units = [units_raw] * signals.shape[1]
    else:
        units = [str(u).strip() for u in units_raw]

    meta["orig_fs"] = fs
    meta["orig_len"] = int(signals.shape[0])
    meta["orig_sig_order"] = "|".join(sig_names)
    meta["source_unit"] = "|".join(sorted(set(units)))

    reasons: list[str] = []
    if math.isnan(fs) or int(round(fs)) != expected_fs:
        reasons.append("BAD_SAMPLING_RATE")
    if signals.ndim != 2 or signals.shape[1] != len(units):
        reasons.append("BAD_SIGNAL_SHAPE")
        return None, meta, reasons
    if signals.shape[0] != expected_len:
        reasons.append("BAD_LENGTH")

    lead_map = {name: idx for idx, name in enumerate(sig_names)}
    missing = [lead for lead in target_leads if lead not in lead_map]
    if missing:
        reasons.append("MISSING_LEADS")
        meta["missing_leads"] = "|".join(missing)
        return None, meta, reasons

    if reasons:
        return None, meta, reasons

    signals_uv = signals.astype(np.float64, copy=True)
    for col_i, unit in enumerate(units):
        u = unit.lower()
        if u == "mv":
            signals_uv[:, col_i] *= 1000.0
        elif u in ("uv", "μv", "µv"):
            pass
        else:
            reasons.append("UNKNOWN_UNIT")
            meta["unknown_unit"] = unit
            return None, meta, reasons

    ordered_indices = [lead_map[lead] for lead in target_leads]
    sig_ct = np.ascontiguousarray(signals_uv[:, ordered_indices].T, dtype=np.float64)

    if not np.isfinite(sig_ct).all():
        reasons.append("RAW_NON_FINITE")
        return None, meta, reasons

    return sig_ct, meta, []


def remove_baseline_two_stage_median(
    sig_ct: np.ndarray,
    w1: int,
    w2: int,
) -> np.ndarray:
    """
    Zero-phase two-stage median filter baseline wander removal:
      Stage 1 (200 ms -> 101 samples @ 500 Hz): attenuates QRS and T complexes.
      Stage 2 (600 ms -> 301 samples @ 500 Hz): estimates smooth respiratory baseline.
    Edge-padding avoids artificial zero-pad distortion at record boundaries.
    """
    n_leads, n_samples = sig_ct.shape
    pad1 = w1 // 2
    pad2 = w2 // 2
    out = np.empty_like(sig_ct, dtype=np.float64)

    for i in range(n_leads):
        x = sig_ct[i]
        x_p1 = np.pad(x, pad_width=pad1, mode="edge")
        b1 = medfilt(x_p1, kernel_size=w1)[pad1 : pad1 + n_samples]
        b1_p2 = np.pad(b1, pad_width=pad2, mode="edge")
        baseline = medfilt(b1_p2, kernel_size=w2)[pad2 : pad2 + n_samples]
        out[i] = x - baseline

    return out


def detect_rpeaks_1d(sig_1d: np.ndarray, fs: int, method: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(sig_1d, sampling_rate=fs, method=method)
    raw_peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.float64)
    raw_peaks = raw_peaks[np.isfinite(raw_peaks)]
    if raw_peaks.size == 0:
        return np.empty(0, dtype=np.int32)
    peaks = np.round(raw_peaks).astype(np.int32)
    peaks = peaks[(peaks >= 0) & (peaks < sig_1d.shape[0])]
    return np.unique(peaks)


def compute_beat_metrics(
    r_peaks: np.ndarray,
    fs: int,
    n_samples: int,
    rr_tol: float,
    beat_pre_samples: int,
    beat_post_ms: float,
) -> dict[str, Any]:
    n_total = int(r_peaks.size)
    if n_total < 2:
        return {
            "n_rpeaks_total": n_total,
            "n_beats_rr_ok": 0,
            "n_beats_window_ok": 0,
            "median_rr_ms": np.nan,
            "hr_bpm": np.nan,
        }

    rr_ms = np.diff(r_peaks) * (1000.0 / fs)
    median_rr_ms = float(np.median(rr_ms))
    hr_bpm = (60000.0 / median_rr_ms) if median_rr_ms > 0 else np.nan
    rr_lo = (1.0 - rr_tol) * median_rr_ms
    rr_hi = (1.0 + rr_tol) * median_rr_ms

    post_win_ms = min(beat_post_ms, 0.8 * median_rr_ms)
    post_win_samples = int(round(post_win_ms * fs / 1000.0))

    n_rr_ok = 0
    n_win_ok = 0
    for i in range(n_total):
        prev_ok = True if i == 0 else (rr_lo <= rr_ms[i - 1] <= rr_hi)
        next_ok = True if i == n_total - 1 else (rr_lo <= rr_ms[i] <= rr_hi)
        if prev_ok and next_ok:
            n_rr_ok += 1
            p = int(r_peaks[i])
            if p >= beat_pre_samples and (p + post_win_samples) < n_samples:
                n_win_ok += 1

    return {
        "n_rpeaks_total": n_total,
        "n_beats_rr_ok": n_rr_ok,
        "n_beats_window_ok": n_win_ok,
        "median_rr_ms": round(median_rr_ms, 2),
        "hr_bpm": round(hr_bpm, 2) if not math.isnan(hr_bpm) else np.nan,
    }


def process_one_record(task: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    st = _WORKER_STATE
    fs = st["fs"]
    lead_to_idx = st["lead_to_idx"]
    record_path = Path(st["ptbxl_dir"]) / str(task["filename_hr"])

    row_out: dict[str, Any] = dict(task)
    row_out.update(
        {
            "qc_pass": False,
            "qc_fail_reasons": "",
            "primary_fail_reason": "",
            "baseline_method": st["baseline_method"],
            "rpeak_source": "",
            "n_rpeaks_total": 0,
            "n_beats_rr_ok": 0,
            "n_beats_window_ok": 0,
            "median_rr_ms": np.nan,
            "hr_bpm": np.nan,
            "p2p_II_clean_uv": np.nan,
            "orig_fs": np.nan,
            "orig_len": np.nan,
            "orig_sig_order": "",
            "source_unit": "",
        }
    )
    for lead in st["qc_leads"]:
        row_out[f"raw_std_uv_{lead}"] = np.nan
        row_out[f"raw_max_abs_uv_{lead}"] = np.nan
        row_out[f"std_uv_{lead}"] = np.nan
        row_out[f"max_abs_uv_{lead}"] = np.nan

    # 1. Load WFDB record in physical uV with dynamic lead mapping
    sig_ct, io_meta, io_reasons = load_ecg_uv(
        record_path=record_path,
        target_leads=st["target_leads"],
        expected_fs=fs,
        expected_len=st["expected_len"],
    )
    row_out["orig_fs"] = io_meta.get("orig_fs", np.nan)
    row_out["orig_len"] = io_meta.get("orig_len", np.nan)
    row_out["orig_sig_order"] = io_meta.get("orig_sig_order", "")
    row_out["source_unit"] = io_meta.get("source_unit", "")

    if sig_ct is None:
        row_out["qc_fail_reasons"] = "|".join(io_reasons)
        row_out["primary_fail_reason"] = io_reasons[0]
        return row_out, None, None

    # 2. Branch A (Measurement signal: baseline removal + 40 Hz low-pass; NO z-score / min-max)
    if st["baseline_method"] == "median_two_stage":
        sig_bl = remove_baseline_two_stage_median(sig_ct, st["w1"], st["w2"])
    elif st["baseline_method"] == "butter_highpass":
        sig_bl = sosfiltfilt(st["sos_hp"], sig_ct, axis=-1)
    else:
        raise ValueError(f"Unsupported baseline_method: {st['baseline_method']}")

    clean_ct = sosfiltfilt(st["sos_lp40"], sig_bl, axis=-1)
    if st["apply_notch_in_meas"]:
        clean_ct = sosfiltfilt(st["sos_notch"], clean_ct, axis=-1)

    if not np.isfinite(clean_ct).all():
        row_out["qc_fail_reasons"] = "FILTER_NON_FINITE"
        row_out["primary_fail_reason"] = "FILTER_NON_FINITE"
        return row_out, None, None

    # 3. Lead-level amplitude & flatline QC on II, V1, V5
    reasons: list[str] = []
    for lead in st["qc_leads"]:
        idx = lead_to_idx[lead]
        raw_lead = sig_ct[idx]
        cln_lead = clean_ct[idx]

        raw_std = float(np.std(raw_lead))
        raw_max_abs = float(np.max(np.abs(raw_lead)))
        cln_std = float(np.std(cln_lead))
        cln_max_abs = float(np.max(np.abs(cln_lead)))

        row_out[f"raw_std_uv_{lead}"] = round(raw_std, 2)
        row_out[f"raw_max_abs_uv_{lead}"] = round(raw_max_abs, 2)
        row_out[f"std_uv_{lead}"] = round(cln_std, 2)
        row_out[f"max_abs_uv_{lead}"] = round(cln_max_abs, 2)

        if cln_std < st["flatline_std_uv"]:
            reasons.append(f"FLATLINE_{lead}")
        if cln_max_abs > st["max_abs_uv"]:
            reasons.append(f"EXTREME_AMP_{lead}")

    ii_cln = clean_ct[lead_to_idx["II"]]
    row_out["p2p_II_clean_uv"] = round(float(np.max(ii_cln) - np.min(ii_cln)), 2)

    # 4. Branch B (Temporary 0.5-100 Hz + 50 Hz notch strictly for R-peak detection)
    bp_ct = sosfiltfilt(st["sos_bp_rpeak"], sig_ct, axis=-1)
    rpeak_ct = sosfiltfilt(st["sos_notch"], bp_ct, axis=-1)

    r_peaks = np.empty(0, dtype=np.int32)
    metrics = compute_beat_metrics(
        r_peaks, fs, st["expected_len"], st["rr_tol"], st["beat_pre_samples"], st["beat_post_ms"]
    )
    rpeak_source = "FAILED"
    detect_error = False

    try:
        r_peaks_ii = detect_rpeaks_1d(rpeak_ct[lead_to_idx["II"]], fs, st["rpeak_method"])
        metrics_ii = compute_beat_metrics(
            r_peaks_ii, fs, st["expected_len"], st["rr_tol"], st["beat_pre_samples"], st["beat_post_ms"]
        )
        r_peaks = r_peaks_ii
        metrics = metrics_ii
        rpeak_source = "II"
    except Exception:
        detect_error = True

    if (metrics["n_beats_rr_ok"] < st["min_valid_beats"]) and st["use_rms_fallback"] and st["rms_indices"]:
        try:
            rms_1d = np.sqrt(np.mean(rpeak_ct[st["rms_indices"]] ** 2, axis=0))
            r_peaks_rms = detect_rpeaks_1d(rms_1d, fs, st["rpeak_method"])
            metrics_rms = compute_beat_metrics(
                r_peaks_rms, fs, st["expected_len"], st["rr_tol"], st["beat_pre_samples"], st["beat_post_ms"]
            )
            if metrics_rms["n_beats_rr_ok"] > metrics["n_beats_rr_ok"]:
                r_peaks = r_peaks_rms
                metrics = metrics_rms
                rpeak_source = "RMS_FALLBACK"
                detect_error = False
        except Exception:
            if rpeak_source == "FAILED":
                detect_error = True

    row_out["rpeak_source"] = rpeak_source
    row_out.update(metrics)

    if detect_error and rpeak_source == "FAILED":
        reasons.append("RPEAK_DETECT_ERROR")
    else:
        hr_bpm = metrics["hr_bpm"]
        if metrics["n_rpeaks_total"] < st["min_valid_beats"]:
            reasons.append("TOO_FEW_RPEAKS")
        elif metrics["n_beats_rr_ok"] < st["min_valid_beats"]:
            reasons.append("TOO_FEW_VALID_BEATS")
        if (not math.isnan(hr_bpm)) and (hr_bpm < st["hr_min_bpm"] or hr_bpm > st["hr_max_bpm"]):
            reasons.append("IMPLAUSIBLE_HR")

    qc_pass = len(reasons) == 0
    row_out["qc_pass"] = qc_pass
    row_out["qc_fail_reasons"] = "|".join(reasons)
    row_out["primary_fail_reason"] = reasons[0] if reasons else ""

    if qc_pass:
        return row_out, clean_ct.astype(np.float32), r_peaks.astype(np.int32)
    return row_out, None, None


def run_preprocess(cfg: dict[str, Any], limit: int = 0, workers_override: int | None = None, save_smoke: bool = False) -> None:
    paths_cfg = cfg["paths"]
    pp_cfg = cfg["preprocess"]

    processed_dir = resolve_path(paths_cfg["processed_dir"])
    artifacts_dir = resolve_path(paths_cfg["artifacts_dir"])
    cohort_path = processed_dir / paths_cfg["cohort_primary_out"]
    clean_dir = resolve_path(paths_cfg["clean_signals_dir"])
    rpeaks_out = resolve_path(paths_cfg["rpeaks_npz_out"])
    qc_csv_out = resolve_path(paths_cfg["preprocess_qc_out"])
    summary_csv_out = resolve_path(paths_cfg["preprocess_summary_out"])
    audit_json_out = resolve_path(paths_cfg["preprocess_audit_out"])

    if not cohort_path.exists():
        raise FileNotFoundError(f"Missing cohort file from Step 2: {cohort_path}")

    df = pd.read_csv(cohort_path)
    required_cols = {"ecg_id", "patient_id", "strat_fold", "filename_hr"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Cohort CSV missing required columns: {missing_cols}")

    is_smoke = limit > 0
    if is_smoke:
        df = df.head(limit).copy()

    n_workers = int(workers_override if workers_override is not None else pp_cfg.get("max_workers", 4))
    n_workers = max(1, min(n_workers, os.cpu_count() or 1))
    save_signals = bool(pp_cfg.get("save_clean_signals", True)) and ((not is_smoke) or save_smoke)
    save_tables = (not is_smoke) or save_smoke

    keep_cols = [
        c
        for c in (
            "ecg_id",
            "patient_id",
            "strat_fold",
            "filename_hr",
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
        if c in df.columns
    ]

    print("=" * 72)
    print("STEP 3: 500 HZ ECG PREPROCESSING & AUTOMATED SIGNAL QC")
    print("=" * 72)
    print(f"Cohort input    : {cohort_path} ({len(df):,} records)")
    print(f"Baseline method : {pp_cfg['baseline_method']}")
    print(f"Branch A (meas) : baseline + LP {pp_cfg['meas_lp_cutoff_hz']} Hz (order {pp_cfg['meas_lp_order']}), notch={pp_cfg.get('apply_notch_in_measurement', False)}, units=uV (NO z-score)")
    print(f"Branch B (R-pk) : BP {pp_cfg['rpeak_bp_low_hz']}-{pp_cfg['rpeak_bp_high_hz']} Hz + notch {pp_cfg['notch_freq_hz']} Hz (Q={pp_cfg['notch_q']})")
    print(f"Workers         : {n_workers} | Save outputs: {save_tables} (signals={save_signals})")
    if is_smoke and not save_smoke:
        print("[SMOKE TEST] Running subset only; production files will NOT be overwritten.")

    if save_signals:
        clean_dir.mkdir(parents=True, exist_ok=True)
    if save_tables:
        processed_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.perf_counter()
    all_qc_rows: list[dict[str, Any]] = []
    rpeaks_dict: dict[str, np.ndarray] = {}

    folds = sorted(df["strat_fold"].dropna().astype(int).unique().tolist())

    if n_workers == 1:
        _init_worker(cfg)

    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg,)) if n_workers > 1 else None
    
    pbar = tqdm(total=len(df), desc="Preprocess 500Hz", unit="ecg")
    try:
        for fold in folds:
            t_fold = time.perf_counter()
            sub = df.loc[df["strat_fold"].astype(int) == fold]
            tasks = sub[keep_cols].to_dict(orient="records")

            pbar.set_postfix(fold=fold)
            if executor is not None:
                iterator = executor.map(process_one_record, tasks, chunksize=16)
            else:
                iterator = (process_one_record(t) for t in tasks)

            results = []
            for res in iterator:
                results.append(res)
                pbar.update(1)

            fold_signals: list[np.ndarray] = []
            fold_file_name = f"fold_{fold:02d}.npy"
            n_pass_fold = 0

            for qc_row, sig_f32, r_peaks_i32 in results:
                if qc_row["qc_pass"] and sig_f32 is not None and r_peaks_i32 is not None:
                    qc_row["clean_array_file"] = fold_file_name if save_signals else ""
                    qc_row["clean_row_idx"] = n_pass_fold if save_signals else -1
                    if save_signals:
                        fold_signals.append(sig_f32)
                        rpeaks_dict[str(int(qc_row["ecg_id"]))] = r_peaks_i32
                    n_pass_fold += 1
                else:
                    qc_row["clean_array_file"] = ""
                    qc_row["clean_row_idx"] = -1
                all_qc_rows.append(qc_row)

            if save_signals:
                if fold_signals:
                    arr = np.stack(fold_signals, axis=0)  # (N_pass_fold, 12, 5000) float32 in uV
                else:
                    arr = np.empty((0, EXPECTED_LEAD_COUNT, int(round(float(pp_cfg["expected_duration_sec"]) * int(pp_cfg["expected_fs"])))), dtype=np.float32)
                np.save(clean_dir / fold_file_name, arr)
                del arr
            del fold_signals, results

            elapsed_f = time.perf_counter() - t_fold
            tqdm.write(
                f"  Fold {fold:2d}: processed={len(tasks):4d} | pass={n_pass_fold:4d} "
                f"| fail={len(tasks) - n_pass_fold:3d} | time={elapsed_f:5.1f}s"
            )
    finally:
        pbar.close()
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed_total = time.perf_counter() - t0_all
    qc_df = pd.DataFrame(all_qc_rows)

    n_total = int(len(qc_df))
    n_pass = int(qc_df["qc_pass"].sum())
    n_fail = n_total - n_pass
    pass_df = qc_df.loc[qc_df["qc_pass"]].copy()

    print("\n--- PREPROCESSING QC SUMMARY ---")
    print(f"Total processed : {n_total:,} in {elapsed_total:.1f}s ({elapsed_total / max(n_total, 1) * 1000:.1f} ms/record wall)")
    print(f"QC pass         : {n_pass:,} ({100.0 * n_pass / max(n_total, 1):.2f}%)")
    print(f"QC fail         : {n_fail:,} ({100.0 * n_fail / max(n_total, 1):.2f}%)")

    if is_smoke:
        est_full_sec = (elapsed_total / max(n_total, 1)) * 13603
        print(f"Projected 13,603-record runtime at {n_workers} worker(s): ~{est_full_sec / 60:.1f} min")
        show_cols = [
            c
            for c in (
                "ecg_id",
                "qc_pass",
                "qc_fail_reasons",
                "source_unit",
                "std_uv_II",
                "max_abs_uv_V1",
                "p2p_II_clean_uv",
                "n_beats_rr_ok",
                "hr_bpm",
                "rpeak_source",
            )
            if c in qc_df.columns
        ]
        print("\nSmoke sample preview:")
        print(qc_df[show_cols].to_string(index=False))

    # Count individual reason codes (a record can carry multiple reasons)
    reason_counts: dict[str, int] = {}
    for s in qc_df.loc[~qc_df["qc_pass"], "qc_fail_reasons"]:
        for tok in str(s).split("|"):
            if tok:
                reason_counts[tok] = reason_counts.get(tok, 0) + 1
    reason_counts_sorted = dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if reason_counts_sorted:
        print("\nFail reason occurrences (multi-label per record):")
        for k, v in reason_counts_sorted.items():
            print(f"  {k:24s}: {v:,}")

    rpeak_src_counts = qc_df["rpeak_source"].value_counts(dropna=False).to_dict()
    print(f"\nR-peak source counts: {rpeak_src_counts}")

    # Unit sanity check (guards against accidental mV or z-score normalization)
    unit_check: dict[str, Any] = {}
    if len(pass_df) > 0:
        p2p = pass_df["p2p_II_clean_uv"].dropna()
        unit_check = {
            "source_units_seen": pass_df["source_unit"].value_counts().to_dict(),
            "p2p_II_clean_uv_percentiles": {
                "p05": round(float(p2p.quantile(0.05)), 2),
                "p50": round(float(p2p.quantile(0.50)), 2),
                "p95": round(float(p2p.quantile(0.95)), 2),
            },
            "std_uv_V1_median": round(float(pass_df["std_uv_V1"].median()), 2),
            "hr_bpm_median": round(float(pass_df["hr_bpm"].median()), 2),
            "n_beats_rr_ok_median": round(float(pass_df["n_beats_rr_ok"].median()), 2),
            "n_beats_window_ok_lt6": int((pass_df["n_beats_window_ok"] < 6).sum()),
        }
        print(f"Unit sanity check (Lead II clean p2p uV): {unit_check['p2p_II_clean_uv_percentiles']}")
        if unit_check["p2p_II_clean_uv_percentiles"]["p50"] < 20.0:
            print("[WARNING] Median Lead II p2p amplitude < 20 uV! Verify signals are in uV, not mV or z-scored.")

    # Per-fold retention summary (including target retention)
    summary_rows: list[dict[str, Any]] = []
    for fold in folds:
        sf = qc_df.loc[qc_df["strat_fold"].astype(int) == fold]
        sp = sf.loc[sf["qc_pass"]]
        summary_rows.append(
            {
                "strat_fold": fold,
                "n_in": int(len(sf)),
                "n_pass": int(len(sp)),
                "n_fail": int(len(sf) - len(sp)),
                "pass_pct": round(100.0 * len(sp) / max(len(sf), 1), 2),
                "y_primary_in": int(sf["y_primary"].sum()) if "y_primary" in sf.columns else -1,
                "y_primary_pass": int(sp["y_primary"].sum()) if "y_primary" in sp.columns else -1,
                "y_aux_lvh_pass": int(sp["y_aux_lvh"].sum()) if "y_aux_lvh" in sp.columns else -1,
                "y_aux_mi_pass": int(sp["y_aux_mi"].sum()) if "y_aux_mi" in sp.columns else -1,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    total_row = {
        "strat_fold": "TOTAL",
        "n_in": int(summary_df["n_in"].sum()),
        "n_pass": int(summary_df["n_pass"].sum()),
        "n_fail": int(summary_df["n_fail"].sum()),
        "pass_pct": round(100.0 * summary_df["n_pass"].sum() / max(summary_df["n_in"].sum(), 1), 2),
        "y_primary_in": int(summary_df["y_primary_in"].sum()) if "y_primary" in qc_df.columns else -1,
        "y_primary_pass": int(summary_df["y_primary_pass"].sum()) if "y_primary" in qc_df.columns else -1,
        "y_aux_lvh_pass": int(summary_df["y_aux_lvh_pass"].sum()) if "y_aux_lvh" in qc_df.columns else -1,
        "y_aux_mi_pass": int(summary_df["y_aux_mi_pass"].sum()) if "y_aux_mi" in qc_df.columns else -1,
    }
    summary_df = pd.concat([summary_df, pd.DataFrame([total_row])], ignore_index=True)

    print("\n--- RETENTION BY STRAT_FOLD ---")
    print(summary_df.to_string(index=False))

    if save_tables:
        qc_df.to_csv(qc_csv_out, index=False, encoding="utf-8")
        summary_df.to_csv(summary_csv_out, index=False, encoding="utf-8")
        if save_signals:
            np.savez(rpeaks_out, **rpeaks_dict)

        audit = {
            "config_snapshot": pp_cfg,
            "elapsed_sec": round(elapsed_total, 2),
            "workers": n_workers,
            "totals": {
                "n_in": n_total,
                "n_pass": n_pass,
                "n_fail": n_fail,
                "pass_pct": round(100.0 * n_pass / max(n_total, 1), 2),
                "y_primary_in": int(qc_df["y_primary"].sum()) if "y_primary" in qc_df.columns else None,
                "y_primary_pass": int(pass_df["y_primary"].sum()) if "y_primary" in pass_df.columns else None,
            },
            "reason_counts_multilabel": reason_counts_sorted,
            "rpeak_source_counts": {str(k): int(v) for k, v in rpeak_src_counts.items()},
            "unit_sanity": unit_check,
        }
        with audit_json_out.open("w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False, default=json_default)

        print("\n--- SAVED OUTPUTS ---")
        if save_signals:
            print(f"  Clean signals (uV, float32, shape [N,12,5000]) : {clean_dir}")
            print(f"  R-peak indices (Branch B)                     : {rpeaks_out}")
        print(f"  Full QC table                                 : {qc_csv_out}")
        print(f"  Fold summary CSV                              : {summary_csv_out}")
        print(f"  Audit JSON                                    : {audit_json_out}")

    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 500 Hz PTB-XL ECGs with two-branch filtering and QC.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional record limit for quick smoke test (does not overwrite production outputs unless --save-smoke is set).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override max_workers from config.yaml.",
    )
    parser.add_argument(
        "--save-smoke",
        action="store_true",
        help="Allow writing output files even when --limit > 0.",
    )
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    run_preprocess(cfg, limit=args.limit, workers_override=args.workers, save_smoke=args.save_smoke)


if __name__ == "__main__":
    main()
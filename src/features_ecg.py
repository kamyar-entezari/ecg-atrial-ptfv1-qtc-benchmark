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
import yaml
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# Per-worker state (caches memory-mapped fold array to avoid duplicating ~300 MB across workers)
_WORKER_STATE: dict[str, Any] = {}
_WORKER_MMAP_PATH: str | None = None
_WORKER_MMAP_ARR: np.ndarray | None = None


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


def smooth_boxcar(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.copy()
    kernel = np.ones(win, dtype=np.float64) / float(win)
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, kernel, mode="valid")[: x.shape[0]]


def trapz_area(y: np.ndarray, dx: float) -> float:
    if y.size < 2:
        return 0.0
    return float(_TRAPZ(y, dx=dx))


def find_quietest_window(sig_mat: np.ndarray, lo: int, hi: int, win: int) -> tuple[int, int]:
    """Return [start, end) of the flattest segment (minimum RMS slope) in sig_mat[:, lo:hi]."""
    n_tot = sig_mat.shape[1]
    lo = max(0, min(lo, n_tot - 2))
    hi = max(lo + 2, min(hi, n_tot))
    if hi - lo <= win:
        return lo, hi

    diffs = np.diff(sig_mat[:, lo:hi], axis=1)
    energy = np.mean(diffs ** 2, axis=0)
    win_d = max(1, win - 1)
    if energy.size <= win_d:
        return lo, hi
    c = np.convolve(energy, np.ones(win_d, dtype=np.float64), mode="valid")
    best_idx = int(np.argmin(c))
    if not math.isfinite(float(c[best_idx])):
        return lo, min(hi, lo + win)
    best_s = lo + best_idx
    return best_s, best_s + win


def compute_hexaxial_axis_deg(area_i: float, area_avf: float) -> float:
    """Frontal-plane electrical axis in degrees using standard Einthoven scaling."""
    if not (math.isfinite(area_i) and math.isfinite(area_avf)):
        return float("nan")
    if abs(area_i) < 1e-6 and abs(area_avf) < 1e-6:
        return float("nan")
    vy = (2.0 / math.sqrt(3.0)) * area_avf
    return float(math.degrees(math.atan2(vy, area_i)))


def compute_qtc_formulas(qt_ms: float, rr_sec: float, hr_bpm: float) -> dict[str, float]:
    """Compute Hodges (primary), Fridericia, Bazett, and Framingham QTc in ms."""
    if not (math.isfinite(qt_ms) and math.isfinite(rr_sec) and rr_sec > 0.2 and math.isfinite(hr_bpm)):
        return {
            "hodges": float("nan"),
            "fridericia": float("nan"),
            "bazett": float("nan"),
            "framingham": float("nan"),
        }
    return {
        "hodges": qt_ms + 1.75 * (hr_bpm - 60.0),
        "fridericia": qt_ms / (rr_sec ** (1.0 / 3.0)),
        "bazett": qt_ms / math.sqrt(rr_sec),
        "framingham": qt_ms + 154.0 * (1.0 - rr_sec),
    }


def extract_median_beat(
    sig_ct: np.ndarray,
    r_peaks: np.ndarray,
    median_rr_ms: float,
    fs: int,
    indep_idx: list[int],
    v1_idx: int,
    pre_s: int,
    post_s: int,
    rr_tol: float,
    min_left_s: int,
    corr_min: float,
    min_beats_after_corr: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    Build a lag-aligned 12-lead median beat of shape (12, pre_s + post_s + 1) in physical uV.
    Rejects ectopic/premature beats (RR outside +-rr_tol of median_rr_ms) and discordant QRS shapes.
    """
    n_leads, n_samples = sig_ct.shape
    beat_len = pre_s + post_s + 1
    dt_ms = 1000.0 / fs

    if r_peaks.size < 2:
        return None, {
            "n_beats_candidates": 0,
            "n_beats_used": 0,
            "beat_resid_uv_V1": np.nan,
            "beat_qrs_corr_med": np.nan,
        }

    rr_ms = np.diff(r_peaks) * dt_ms
    med_rr = float(median_rr_ms) if (math.isfinite(median_rr_ms) and median_rr_ms > 0) else float(np.median(rr_ms))
    rr_samp = med_rr * fs / 1000.0
    rr_lo = (1.0 - rr_tol) * med_rr
    rr_hi = (1.0 + rr_tol) * med_rr
    min_right_s = min(int(round(0.80 * rr_samp)), int(round(0.50 * fs)))

    candidates: list[int] = []
    for i in range(r_peaks.size):
        prev_ok = True if i == 0 else (rr_lo <= rr_ms[i - 1] <= rr_hi)
        next_ok = True if i == r_peaks.size - 1 else (rr_lo <= rr_ms[i] <= rr_hi)
        if not (prev_ok and next_ok):
            continue
        p = int(r_peaks[i])
        if p >= min_left_s and (p + min_right_s) < n_samples:
            candidates.append(p)

    # Relax boundary guard slightly if too few candidates survive
    if len(candidates) < min_beats_after_corr:
        candidates = [
            int(p)
            for p in r_peaks
            if int(p) >= int(round(0.22 * fs)) and (int(p) + int(round(0.35 * fs))) < n_samples
        ]

    if len(candidates) < 2:
        return None, {
            "n_beats_candidates": len(candidates),
            "n_beats_used": 0,
            "beat_resid_uv_V1": np.nan,
            "beat_qrs_corr_med": np.nan,
        }

    def _slice_beat(peak_idx: int) -> np.ndarray:
        arr = np.full((n_leads, beat_len), np.nan, dtype=np.float64)
        s0 = peak_idx - pre_s
        s1 = peak_idx + post_s + 1
        src0 = max(0, s0)
        src1 = min(n_samples, s1)
        dst0 = src0 - s0
        dst1 = dst0 + (src1 - src0)
        if src1 > src0:
            arr[:, dst0:dst1] = sig_ct[:, src0:src1]
        return arr

    # Pass 1: initial median template for +-20 ms QRS cross-correlation alignment
    init_stack = np.stack([_slice_beat(p) for p in candidates], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        init_med = np.nanmedian(init_stack, axis=0)

    # Pass 0: re-center if single-lead R-peak detection locked onto a P-wave/small deflection
    # (8-lead spatial velocity peak >=60 ms from t=0 and >=4.0x the [-50,+50 ms] center peak).
    sv_lo = max(0, pre_s - min(int(round(0.200 * fs)), int(round(0.45 * rr_samp))))
    sv_hi = min(beat_len - 1, pre_s + min(int(round(0.220 * fs)), int(round(0.45 * rr_samp))))
    c_lo = max(sv_lo, pre_s - int(round(0.050 * fs)))
    c_hi = min(sv_hi, pre_s + int(round(0.050 * fs)) + 1)
    if sv_hi > sv_lo + 10 and c_hi > c_lo + 2:
        med_raw8 = init_med[indep_idx]
        d8 = np.diff(med_raw8, axis=1)
        d8_ok = np.all(np.isfinite(d8), axis=0)
        sv_8 = np.where(d8_ok, np.sqrt(np.mean(np.nan_to_num(d8, nan=0.0) ** 2, axis=0)), 0.0)
        sv_win = sv_8[sv_lo:sv_hi]
        sv_ctr = float(np.max(sv_8[c_lo:c_hi]))
        sv_pk_rel = int(np.argmax(sv_win))
        sv_pk_idx = sv_lo + sv_pk_rel
        sv_pk_val = float(sv_win[sv_pk_rel])
        if abs(sv_pk_idx - pre_s) * dt_ms >= 60.0 and sv_pk_val >= 4.0 * max(sv_ctr, 1e-6):
            snap_half = int(round(0.030 * fs))
            s_lo = max(0, sv_pk_idx - snap_half)
            s_hi = min(beat_len, sv_pk_idx + snap_half + 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                col_med = np.nan_to_num(np.nanmedian(med_raw8, axis=1, keepdims=True), nan=0.0)
            seg = med_raw8[:, s_lo:s_hi]
            seg_ok = np.all(np.isfinite(seg), axis=0)
            if np.any(seg_ok):
                rms_win = np.where(
                    seg_ok,
                    np.sqrt(np.mean((np.nan_to_num(seg, nan=0.0) - col_med) ** 2, axis=0)),
                    -1.0,
                )
                shift = (s_lo + int(np.argmax(rms_win))) - pre_s
            else:
                shift = sv_pk_idx - pre_s
            new_cands = [
                p + shift
                for p in candidates
                if (p + shift) >= int(round(0.22 * fs))
                and (p + shift + int(round(0.35 * fs))) < n_samples
            ]
            if len(new_cands) >= 2:
                candidates = new_cands
                init_stack = np.stack([_slice_beat(p) for p in candidates], axis=0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    init_med = np.nanmedian(init_stack, axis=0)

    q_half = int(round(0.040 * fs))
    max_lag = int(round(0.020 * fs))
    q0 = pre_s - q_half
    q1 = pre_s + q_half + 1
    tmpl = np.nan_to_num(init_med[indep_idx, q0:q1].ravel(), nan=0.0)
    tmpl_c = tmpl - tmpl.mean()
    tmpl_norm = float(np.linalg.norm(tmpl_c))

    shifted_beats: list[np.ndarray] = []
    corrs: list[float] = []
    for p in candidates:
        best_lag = 0
        best_corr = -2.0
        if tmpl_norm > 1e-6:
            for lag in range(-max_lag, max_lag + 1):
                pl = p + lag
                if pl - q_half < 0 or pl + q_half + 1 > n_samples:
                    continue
                seg = sig_ct[indep_idx, pl - q_half : pl + q_half + 1].ravel()
                seg_c = seg - seg.mean()
                sn = float(np.linalg.norm(seg_c))
                if sn < 1e-6:
                    continue
                r = float(np.dot(seg_c, tmpl_c) / (sn * tmpl_norm))
                if r > best_corr:
                    best_corr = r
                    best_lag = lag
        shifted_beats.append(_slice_beat(p + best_lag))
        corrs.append(best_corr if best_corr > -1.5 else 0.0)

    corrs_arr = np.asarray(corrs, dtype=np.float64)
    keep_idx = np.where(corrs_arr >= corr_min)[0]
    if keep_idx.size < min_beats_after_corr:
        keep_idx = np.argsort(-corrs_arr)[: min(len(candidates), max(min_beats_after_corr, 2))]

    kept_stack = np.stack([shifted_beats[i] for i in keep_idx], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med_beat = np.nanmedian(kept_stack, axis=0)

    # Edge-fill any column that is all-NaN across kept beats (rare boundary case)
    if not np.isfinite(med_beat).all():
        valid_cols = np.where(np.isfinite(med_beat).all(axis=0))[0]
        if valid_cols.size == 0:
            return None, {
                "n_beats_candidates": len(candidates),
                "n_beats_used": 0,
                "beat_resid_uv_V1": np.nan,
                "beat_qrs_corr_med": np.nan,
            }
        first_v, last_v = int(valid_cols[0]), int(valid_cols[-1])
        if first_v > 0:
            med_beat[:, :first_v] = med_beat[:, first_v : first_v + 1]
        if last_v < beat_len - 1:
            med_beat[:, last_v + 1 :] = med_beat[:, last_v : last_v + 1]

    # Residual atrial-zone noise across aligned beats in V1 ([-250 ms, -50 ms])
    a0 = max(0, pre_s - int(round(0.250 * fs)))
    a1 = max(a0 + 10, pre_s - int(round(0.050 * fs)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resid = kept_stack[:, v1_idx, a0:a1] - med_beat[v1_idx, a0:a1][None, :]
        beat_resid_v1 = float(np.nanmedian(np.nanstd(resid, axis=1)))

    return med_beat, {
        "n_beats_candidates": len(candidates),
        "n_beats_used": int(keep_idx.size),
        "beat_resid_uv_V1": round(beat_resid_v1, 2) if math.isfinite(beat_resid_v1) else np.nan,
        "beat_qrs_corr_med": round(float(np.median(corrs_arr[keep_idx])), 4),
    }


def _pick_dwt_in_window(
    raw_list: Any,
    offset: int,
    win_lo: int,
    win_hi: int,
    ref_idx: float,
) -> int:
    if raw_list is None:
        return -1
    arr = np.asarray(raw_list, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -1
    rel = np.round(arr).astype(np.int32) - offset
    valid = rel[(rel >= win_lo) & (rel <= win_hi)]
    if valid.size == 0:
        return -1
    return int(valid[int(np.argmin(np.abs(valid - ref_idx)))])


def delineate_lead_dwt(
    sig_1d: np.ndarray,
    fs: int,
    pre_s: int,
    rr_samp: float,
    gap_samples: int,
    ramp_samples: int,
) -> dict[str, int]:
    """
    Run neurokit2.ecg_delineate(..., method='dwt') on a 5x smoothly tiled median beat
    to eliminate short-segment boundary artifacts, then extract the center beat (k=2) fiducials.
    """
    beat_len = int(sig_1d.shape[0])
    out = {
        "p_on": -1,
        "p_peak": -1,
        "p_off": -1,
        "qrs_on": -1,
        "s_peak": -1,
        "qrs_off": -1,
        "t_peak": -1,
        "t_off": -1,
    }
    ramp = max(2, min(ramp_samples, gap_samples // 3))
    flat_len = max(2, gap_samples - 2 * ramp)
    ramp_down = np.linspace(float(sig_1d[-1]), 0.0, ramp, endpoint=False)
    flat = np.zeros(flat_len, dtype=np.float64)
    ramp_up = np.linspace(0.0, float(sig_1d[0]), ramp, endpoint=False)
    cycle = np.concatenate((sig_1d, ramp_down, flat, ramp_up))
    stride = int(cycle.shape[0])
    tiled = np.tile(cycle, 5)
    rpeaks_tiled = [k * stride + pre_s for k in range(5)]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(tiled, rpeaks=rpeaks_tiled, sampling_rate=fs, method="dwt")
    except Exception:
        return out

    c0 = 2 * stride
    t_cap = min(beat_len - 1, int(pre_s + min(300.0, 0.80 * rr_samp)))
    p_on = _pick_dwt_in_window(waves.get("ECG_P_Onsets"), c0, max(0, pre_s - 150), max(1, pre_s - 20), pre_s - 90)
    p_peak = _pick_dwt_in_window(waves.get("ECG_P_Peaks"), c0, max(0, pre_s - 140), max(1, pre_s - 18), pre_s - 65)
    p_off = _pick_dwt_in_window(waves.get("ECG_P_Offsets"), c0, max(0, pre_s - 115), max(1, pre_s - 5), pre_s - 40)
    qrs_on = _pick_dwt_in_window(waves.get("ECG_R_Onsets"), c0, max(0, pre_s - 65), max(1, pre_s - 2), pre_s - 22)
    s_peak = _pick_dwt_in_window(waves.get("ECG_S_Peaks"), c0, min(beat_len - 1, pre_s + 2), min(beat_len - 1, pre_s + 65), pre_s + 18)
    qrs_off = _pick_dwt_in_window(waves.get("ECG_R_Offsets"), c0, min(beat_len - 1, pre_s + 5), min(beat_len - 1, pre_s + 75), pre_s + 25)
    t_peak = _pick_dwt_in_window(waves.get("ECG_T_Peaks"), c0, min(beat_len - 1, pre_s + 40), t_cap, pre_s + 125)
    t_off = _pick_dwt_in_window(waves.get("ECG_T_Offsets"), c0, min(beat_len - 1, pre_s + 70), t_cap, pre_s + 180)

    out.update(
        {
            "p_on": p_on,
            "p_peak": p_peak,
            "p_off": p_off,
            "qrs_on": qrs_on,
            "s_peak": s_peak,
            "qrs_off": qrs_off,
            "t_peak": t_peak,
            "t_off": t_off,
        }
    )
    return out


def extract_v1_p_phase(v: np.ndarray, dt_ms: float) -> dict[str, float]:
    """
    Compute classic PTFV1 (nonnegative magnitude, uV*ms), trapezoidal negative area (uV*ms),
    clinical cutoffs (4000 / 5000 uV*ms), positive phase, and exact zero-crossing downward slope.
    Purely positive P waves explicitly return 0.0 (not NaN) for PTFV1 and its flags.
    """
    n = int(v.size)
    if n < 3 or not np.isfinite(v).all():
        return {
            "neg_dur_ms": float("nan"),
            "neg_amp_uv": float("nan"),
            "classic_uv_ms": float("nan"),
            "area_uv_ms": float("nan"),
            "gt_4000": float("nan"),
            "gt_5000": float("nan"),
            "pos_amp_uv": float("nan"),
            "pos_dur_ms": float("nan"),
            "pos_area_uv_ms": float("nan"),
            "neg_onset_frac": float("nan"),
            "zc_slope_uv_ms": float("nan"),
            "biphasic": float("nan"),
        }

    # Find the last negative deflection (>= 3 samples / 6 ms) in the terminal portion of [p_on, p_off].
    # Allows up to 20 ms (10 samples) of near-zero tail if p_off slightly trails the crossing,
    # while rejecting early dips followed by a positive deflection >= 15 uV.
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
        pos_mask = v > 0.0
        pos_amp = float(np.max(v)) if np.any(pos_mask) else 0.0
        pos_dur = float(np.sum(pos_mask) * dt_ms)
        pos_area = trapz_area(np.clip(v, 0.0, None), dt_ms)
        return {
            "neg_dur_ms": 0.0,
            "neg_amp_uv": 0.0,
            "classic_uv_ms": 0.0,
            "area_uv_ms": 0.0,
            "gt_4000": 0.0,
            "gt_5000": 0.0,
            "pos_amp_uv": pos_amp,
            "pos_dur_ms": pos_dur,
            "pos_area_uv_ms": pos_area,
            "neg_onset_frac": 1.0,
            "zc_slope_uv_ms": float("nan"),
            "biphasic": 0.0,
        }

    start_i = end_i
    while start_i > 0 and v[start_i - 1] < 0.0:
        start_i -= 1

    # Linearly interpolated baseline crossings for sub-sample precision at 500 Hz
    if start_i > 0 and v[start_i - 1] >= 0.0:
        denom = v[start_i - 1] - v[start_i]
        start_f = (start_i - 1) + (v[start_i - 1] / denom if denom > 1e-12 else 0.5)
        zc_slope = float((v[start_i] - v[start_i - 1]) / dt_ms)
    else:
        start_f = float(start_i)
        zc_slope = float("nan")

    if end_i < n - 1 and v[end_i + 1] >= 0.0:
        denom = v[end_i + 1] - v[end_i]
        end_f = end_i + ((-v[end_i]) / denom if denom > 1e-12 else 0.5)
    else:
        end_f = float(end_i)

    neg_dur_ms = max(0.0, (end_f - start_f) * dt_ms)
    neg_abs = np.abs(v[start_i : end_i + 1])
    neg_amp_uv = float(np.max(neg_abs))
    classic_uv_ms = neg_dur_ms * neg_amp_uv

    ts = np.concatenate(([start_f], np.arange(start_i, end_i + 1, dtype=np.float64), [end_f])) * dt_ms
    ys = np.concatenate(([0.0], neg_abs, [0.0]))
    area_uv_ms = float(0.5 * np.sum((ys[:-1] + ys[1:]) * np.maximum(0.0, ts[1:] - ts[:-1])))

    if start_i > 0:
        pre_v = v[:start_i]
        pos_amp = max(0.0, float(np.max(pre_v)))
        pos_dur = float(np.sum(pre_v > 0.0) * dt_ms)
        pos_area = trapz_area(np.clip(pre_v, 0.0, None), dt_ms)
    else:
        pos_amp = 0.0
        pos_dur = 0.0
        pos_area = 0.0

    biphasic = 1.0 if (pos_amp >= 10.0 and neg_amp_uv >= 10.0) else 0.0
    neg_onset_frac = float(start_f / max(n - 1, 1))

    return {
        "neg_dur_ms": neg_dur_ms,
        "neg_amp_uv": neg_amp_uv,
        "classic_uv_ms": classic_uv_ms,
        "area_uv_ms": area_uv_ms,
        "gt_4000": 1.0 if classic_uv_ms >= 4000.0 else 0.0,
        "gt_5000": 1.0 if classic_uv_ms >= 5000.0 else 0.0,
        "pos_amp_uv": pos_amp,
        "pos_dur_ms": pos_dur,
        "pos_area_uv_ms": pos_area,
        "neg_onset_frac": neg_onset_frac,
        "zc_slope_uv_ms": zc_slope,
        "biphasic": biphasic,
    }


def _find_single_lead_tend_tangent(
    lead_sig: np.ndarray,
    t_lo: int,
    t_hi: int,
    t_base: float,
    t_max_clamp: int,
    min_amp_uv: float,
) -> tuple[int, float, float]:
    """
    Tangent T_end estimator on a signed median beat lead.
    Supports both upright and inverted T waves via baseline-referenced rectification.
    Returns (t_peak_idx, t_end_float_idx, signed_t_amp_uv).
    """
    beat_len = int(lead_sig.shape[0])
    if t_hi <= t_lo + 10 or t_max_clamp <= t_lo + 12:
        return -1, float("nan"), float("nan")

    rel_seg = lead_sig[t_lo:t_hi] - t_base
    if not np.isfinite(rel_seg).all():
        return -1, float("nan"), float("nan")

    pk_rel = int(np.argmax(np.abs(rel_seg)))
    t_peak = t_lo + pk_rel
    signed_amp = float(rel_seg[pk_rel])
    if abs(signed_amp) < min_amp_uv:
        return t_peak, float("nan"), signed_amp

    sign = 1.0 if signed_amp >= 0.0 else -1.0
    w = sign * (lead_sig - t_base)
    w_s = smooth_boxcar(w, 5)

    slope_lo = min(beat_len - 4, t_peak + 3)
    slope_hi = min(beat_len - 3, t_peak + 110, t_max_clamp - 2)
    if slope_hi <= slope_lo + 6:
        return t_peak, float("nan"), signed_amp

    # Stop slope search at the first post-peak trough to avoid U / next P waves
    w_after = w_s[slope_lo:slope_hi]
    t_min_rel = int(np.argmin(w_after))
    if t_min_rel >= 6 and w_after[t_min_rel] < 0.25 * w_s[t_peak]:
        slope_hi = slope_lo + t_min_rel

    dw = np.gradient(w_s)
    i_steep = slope_lo + int(np.argmin(dw[slope_lo:slope_hi]))
    m_slope = float(dw[i_steep])
    if m_slope >= -0.05:
        return t_peak, float("nan"), signed_amp

    t_est = i_steep + (0.0 - float(w_s[i_steep])) / m_slope
    t_end_float = float(np.clip(t_est, float(t_peak + 6), float(t_max_clamp)))
    return t_peak, t_end_float, signed_amp


def _measure_inferior_lead_p(seg: np.ndarray, dt_ms: float) -> tuple[int, float, float]:
    """Return (is_biphasic_pos_neg, neg_amp_uv, neg_area_uv_ms) for an inferior lead P window."""
    pos_i = int(np.argmax(seg))
    is_bi = 0
    if seg[pos_i] >= 15.0 and pos_i < (seg.size - 2):
        if float(np.min(seg[pos_i + 1 :])) <= -15.0:
            is_bi = 1
    neg_vals = np.clip(-seg, 0.0, None)
    neg_amp = float(np.max(neg_vals))
    neg_area = trapz_area(neg_vals, dt_ms)
    return is_bi, neg_amp, neg_area


def _compute_p_dispersion(
    m_pbase: np.ndarray,
    p_on: int,
    p_off: int,
    qrs_on: int,
    dt_ms: float,
    min_amp_uv: float,
    min_snr: float,
    min_leads: int,
    min_dur_ms: float,
    max_dur_ms: float,
) -> dict[str, Any]:
    """Measure per-lead P durations across clean leads and compute P-wave dispersion with QC flag."""
    w_lo = max(0, p_on - 12)
    w_hi = min(qrs_on - 2, p_off + 12)
    if w_hi - w_lo < 18:
        return {
            "p_wave_dispersion_ms": float("nan"),
            "p_dur_lead_std_ms": float("nan"),
            "p_disp_n_leads": 0,
            "p_disp_valid": 0,
            "p_dur_II_env_ms": float("nan"),
        }

    durs: list[float] = []
    dur_ii = float("nan")
    n0 = max(0, p_on - 30)
    n1 = max(n0 + 4, p_on - 2)

    for li in range(m_pbase.shape[0]):
        seg = m_pbase[li, w_lo : w_hi + 1]
        abs_seg = np.abs(seg)
        pk_abs = float(np.max(abs_seg))
        noise_sd = float(np.std(m_pbase[li, n0:n1])) if (n1 - n0 >= 4) else 5.0
        if pk_abs < min_amp_uv or pk_abs < min_snr * max(noise_sd, 3.0):
            continue

        pk_i = int(np.argmax(abs_seg))
        thr = max(5.0, 0.15 * pk_abs)
        l_i = pk_i
        while l_i > 0 and abs_seg[l_i - 1] >= thr:
            l_i -= 1
        r_i = pk_i
        while r_i < (abs_seg.size - 1) and abs_seg[r_i + 1] >= thr:
            r_i += 1
        dur = float((r_i - l_i) * dt_ms)
        if min_dur_ms <= dur <= max_dur_ms:
            durs.append(dur)
            if li == 1:  # Lead II
                dur_ii = dur

    n_clean = len(durs)
    if n_clean >= min_leads:
        return {
            "p_wave_dispersion_ms": float(max(durs) - min(durs)),
            "p_dur_lead_std_ms": float(np.std(durs)),
            "p_disp_n_leads": n_clean,
            "p_disp_valid": 1,
            "p_dur_II_env_ms": dur_ii,
        }
    return {
        "p_wave_dispersion_ms": float("nan"),
        "p_dur_lead_std_ms": float("nan"),
        "p_disp_n_leads": n_clean,
        "p_disp_valid": 0,
        "p_dur_II_env_ms": dur_ii,
    }


def extract_features_from_beat(
    med_beat: np.ndarray,
    median_rr_ms: float,
    hr_bpm: float,
    st: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    fs = st["fs"]
    dt_ms = 1000.0 / fs
    pre_s = st["pre_s"]
    beat_len = int(med_beat.shape[1])
    lead_to_idx = st["lead_to_idx"]
    p_glob_idx = st["p_glob_idx"]
    qt_glob_idx = st["qt_glob_idx"]

    i_idx = lead_to_idx["I"]
    ii_idx = lead_to_idx["II"]
    iii_idx = lead_to_idx["III"]
    avl_idx = lead_to_idx["AVL"]
    avf_idx = lead_to_idx["AVF"]
    v1_idx = lead_to_idx["V1"]
    v2_idx = lead_to_idx["V2"]
    v3_idx = lead_to_idx["V3"]
    v4_idx = lead_to_idx["V4"]
    v5_idx = lead_to_idx["V5"]
    v6_idx = lead_to_idx["V6"]
    prec_idx = [v1_idx, v2_idx, v3_idx, v4_idx, v5_idx, v6_idx]

    rr_sec = median_rr_ms / 1000.0
    rr_samp = median_rr_ms * fs / 1000.0
    hr_use = (60.0 / rr_sec) if (math.isfinite(rr_sec) and rr_sec > 0.2) else hr_bpm
    t_max_clamp = min(
        beat_len - 1,
        pre_s + int(round(min(st["post_ms"], 0.78 * median_rr_ms) * fs / 1000.0)),
    )

    # 1. Initial quiet pre-P baseline zeroing
    init_hi = max(16, pre_s - int(round(0.150 * fs)))
    init_lo = max(0, pre_s - min(int(round(0.340 * fs)), int(round(0.45 * rr_samp))))
    if init_hi - init_lo < 12:
        init_lo = max(0, init_hi - 20)
    b0, b1 = find_quietest_window(med_beat[qt_glob_idx], init_lo, init_hi, win=10)
    m0 = med_beat - np.median(med_beat[:, b0:b1], axis=1, keepdims=True)

    # 2. Global QRS onset / offset via 8-independent-lead spatial velocity
    sv = smooth_boxcar(np.sqrt(np.mean(np.gradient(m0[qt_glob_idx], axis=1) ** 2, axis=0)), 3)
    core_lo = max(0, pre_s - 25)
    core_hi = min(beat_len, pre_s + 26)
    qrs_sv_peak = core_lo + int(np.argmax(sv[core_lo:core_hi]))
    sv_peak = float(sv[qrs_sv_peak])
    
    sv_noise = float(np.percentile(sv[max(0, pre_s - 130) : max(10, pre_s - 40)], 20))
    thr_qrs_on = max(0.035 * sv_peak, 2.0 * sv_noise)
    thr_qrs_off = max(0.05 * sv_peak, 2.2 * sv_noise)

    min_qon = max(0, pre_s - 65)
    qrs_on = min_qon
    low_run = 0
    for idx in range(qrs_sv_peak, min_qon - 1, -1):
        if sv[idx] < thr_qrs_on:
            low_run += 1
            if low_run >= 3:
                qrs_on = idx + 2
                break
        else:
            low_run = 0

    max_qoff = min(beat_len - 1, pre_s + 75)
    qrs_off = max_qoff
    low_run = 0
    for idx in range(qrs_sv_peak, max_qoff + 1):
        if sv[idx] < thr_qrs_off:
            low_run += 1
            if low_run >= 5:
                qrs_off = idx - 4
                break
        else:
            low_run = 0

    qrs_on = int(max(0, min(qrs_on, pre_s - 4)))
    qrs_off = int(max(pre_s + 5, min(qrs_off, beat_len - 10)))
    qrs_dur_ms = (qrs_off - qrs_on) * dt_ms
    qrs_valid = 40.0 <= qrs_dur_ms <= 240.0

    # 3. Global [P_on, P_off] golden window from RMS energy of I, II, V1, V2
    p_search_hi = max(8, qrs_on - 3)
    p_search_lo = max(4, qrs_on - min(155, int(round(0.32 * rr_samp))))
    p_wave_valid = False
    p_on = max(0, qrs_on - 90)
    p_off = max(p_on + 1, qrs_on - 25)
    p_peak = (p_on + p_off) // 2
    m_pbase = m0
    p_env_amp_uv = float("nan")

    if p_search_hi - p_search_lo >= 25:
        pb_hi = max(p_search_lo + 12, min(p_search_hi - 35, qrs_on - 80))
        pb_lo = max(0, p_search_lo - 15)
        if pb_hi - pb_lo >= 8:
            pb0, pb1 = find_quietest_window(m0[p_glob_idx], pb_lo, pb_hi, win=10)
            m_p0 = m0 - np.median(m0[:, pb0:pb1], axis=1, keepdims=True)
        else:
            m_p0 = m0

        p_env = smooth_boxcar(np.sqrt(np.mean(m_p0[p_glob_idx] ** 2, axis=0)), 5)
        cand_lo = max(p_search_lo + 3, qrs_on - 140)
        cand_hi = max(cand_lo + 6, p_search_hi - 3)
        sub_env = p_env[cand_lo:cand_hi]

        if sub_env.size >= 5:
            peaks, _ = find_peaks(sub_env, distance=15)
            best_rel = int(peaks[np.argmax(sub_env[peaks])]) if peaks.size > 0 else int(np.argmax(sub_env))
            p_peak = cand_lo + best_rel

            env_base = float(np.percentile(p_env[p_search_lo:p_search_hi], 15))
            p_env_amp_uv = float(p_env[p_peak] - env_base)
            thr_p_on = env_base + 0.12 * max(p_env_amp_uv, 0.0)

            p_on = max(p_search_lo, p_peak - 60)
            run_min = float(p_env[p_peak])
            for idx in range(p_peak, max(p_search_lo, p_peak - 60) - 1, -1):
                val = float(p_env[idx])
                if val < run_min:
                    run_min = val
                if val <= thr_p_on:
                    p_on = idx
                    break
                if (val - run_min) > 0.10 * max(p_env_amp_uv, 1.0) and run_min < (env_base + 0.40 * p_env_amp_uv):
                    p_on = idx + 1
                    break

            # Refine pre-P baseline right before p_on FIRST, then rebuild p_env
            # so residual T/U-tail offset in m_p0 cannot keep p_env elevated across PR.
            if p_on >= 10:
                r0 = max(0, p_on - 25)
                r1 = max(r0 + 4, p_on - 4)
                m_pbase = m0 - np.median(m0[:, r0:r1], axis=1, keepdims=True)
            else:
                m_pbase = m_p0

            p_env = smooth_boxcar(np.sqrt(np.mean(m_pbase[p_glob_idx] ** 2, axis=0)), 5)
            p_peak_sub = p_env[cand_lo:cand_hi]
            if p_peak_sub.size >= 5:
                pks2, _ = find_peaks(p_peak_sub, distance=15)
                br2 = int(pks2[np.argmax(p_peak_sub[pks2])]) if pks2.size > 0 else int(np.argmax(p_peak_sub))
                p_peak = cand_lo + br2

            env_base = float(np.percentile(p_env[p_search_lo:p_search_hi], 15))
            p_env_amp_uv = float(p_env[p_peak] - env_base)

            # Estimate quiet PR-segment floor (avoiding smeared QRS edge), capped at env_base + 0.25*amp
            # so genuinely wide P waves or short PR intervals do not push the threshold onto the P wave.
            pr_zone_hi = max(p_search_lo + 4, p_search_hi - 3)
            pr_zone_lo = min(pr_zone_hi - 2, max(p_peak + 15, qrs_on - 22))
            if pr_zone_hi - pr_zone_lo >= 5:
                pr_floor = float(np.percentile(p_env[pr_zone_lo:pr_zone_hi], 20))
                pr_floor_eff = min(pr_floor, env_base + 0.25 * max(p_env_amp_uv, 0.0))
            else:
                pr_floor_eff = env_base

            thr_p_off = max(
                env_base + 0.12 * max(p_env_amp_uv, 0.0),
                pr_floor_eff + 0.08 * max(p_env_amp_uv, 0.0),
            )

            p_off_lim = min(p_search_hi, p_peak + 55)
            p_off = p_off_lim
            crossed_off = False
            run_min = float(p_env[p_peak])
            for idx in range(p_peak, p_off_lim + 1):
                val = float(p_env[idx])
                if val < run_min:
                    run_min = val
                if val <= thr_p_off:
                    p_off = idx
                    crossed_off = True
                    break
                if (val - run_min) > 0.10 * max(p_env_amp_uv, 1.0) and run_min < (env_base + 0.40 * p_env_amp_uv):
                    p_off = idx - 1
                    crossed_off = True
                    break

            # Elbow fallback: if p_env hovered on an elevated Ta/PR plateau without hitting thr_p_off,
            # place p_off at the earliest point settling near the post-P trough rather than the QRS wall.
            if (not crossed_off) and (p_off_lim > p_peak + 8):
                fb_lo = p_peak + 8
                fb_seg = p_env[fb_lo : p_off_lim + 1]
                fb_min = float(np.min(fb_seg))
                fb_thr = fb_min + 0.08 * max(p_env_amp_uv, 0.0)
                settle_rel = np.where(fb_seg <= fb_thr)[0]
                p_off = (fb_lo + int(settle_rel[0])) if settle_rel.size > 0 else (fb_lo + int(np.argmin(fb_seg)))

            # Biphasic P-wave guard: extend at most 32 ms while staying >= 16 ms clear of QRS onset
            ext_hi = min(qrs_on - 8, p_off + 16)
            if ext_hi > p_off + 4 and p_env_amp_uv > 0:
                ext_seg = p_env[p_off : ext_hi + 1]
                ext_max_rel = int(np.argmax(ext_seg))
                if ext_seg[ext_max_rel] >= env_base + 0.25 * p_env_amp_uv and ext_max_rel < (ext_seg.size - 1):
                    post_rebound = ext_seg[ext_max_rel:]
                    end_min_rel = int(np.argmin(post_rebound))
                    if post_rebound[end_min_rel] <= max(thr_p_off * 1.25, env_base + 0.15 * p_env_amp_uv):
                        p_off = p_off + ext_max_rel + end_min_rel

            # Modest V1 tail recovery (max 16 ms, >= 10 ms before QRS_on): stops on flat/slow Ta drift
            v1_ext_hi = min(qrs_on - 5, p_off + 8)
            if v1_ext_hi > p_off and m_pbase[v1_idx, p_off] < -15.0:
                best_idx = p_off
                trough_val = float(m_pbase[v1_idx, p_off])
                flat_run = 0
                for idx in range(p_off + 1, v1_ext_hi + 1):
                    val = float(m_pbase[v1_idx, idx])
                    prev_val = float(m_pbase[v1_idx, idx - 1])
                    if val >= -4.0:
                        best_idx = idx
                        break
                    if val < trough_val:
                        trough_val = val
                        flat_run = 0
                        best_idx = idx
                    elif (val - prev_val) > 1.5:
                        flat_run = 0
                        best_idx = idx
                    else:
                        flat_run += 1
                        if flat_run >= 3:
                            break
                p_off = best_idx

            p_dur_cand = (p_off - p_on) * dt_ms
            if (
                p_env_amp_uv >= st["min_p_env_amp_uv"]
                and st["min_p_dur_ms"] <= p_dur_cand <= st["max_p_dur_ms"]
                and p_off < qrs_on
            ):
                p_wave_valid = True

    # 4. NeuroKit2 DWT delineation on tiled median beat (II, V1, V5)
    dwt_res: dict[str, dict[str, int]] = {}
    if st["run_dwt"]:
        for lname in st["dwt_leads"]:
            dwt_res[lname] = delineate_lead_dwt(
                m_pbase[lead_to_idx[lname]],
                fs=fs,
                pre_s=pre_s,
                rr_samp=rr_samp,
                gap_samples=st["dwt_gap_samples"],
                ramp_samples=st["dwt_ramp_samples"],
            )

    def _dwt_dur(lname: str, k_start: str, k_end: str, lo: float, hi: float) -> float:
        d = dwt_res.get(lname)
        if not d:
            return float("nan")
        s, e = d[k_start], d[k_end]
        if s < 0 or e <= s:
            return float("nan")
        val = (e - s) * dt_ms
        return val if (lo <= val <= hi) else float("nan")

    p_dur_II_dwt_ms = _dwt_dur("II", "p_on", "p_off", st["min_p_dur_ms"], st["max_p_dur_ms"])
    p_dur_V1_dwt_ms = _dwt_dur("V1", "p_on", "p_off", st["min_p_dur_ms"], st["max_p_dur_ms"])
    d_ii = dwt_res.get("II", {})
    d_v1 = dwt_res.get("V1", {})
    d_v5 = dwt_res.get("V5", {})

    def _dwt_qt_with_fallback_qon(d: dict[str, int]) -> float:
        if not d or d.get("t_off", -1) < 0 or not qrs_valid:
            return float("nan")
        # Anchor to global 8-lead QRS onset (single-lead DWT R_onset can jump into PR segment)
        if d["t_off"] <= qrs_on:
            return float("nan")
        val = (d["t_off"] - qrs_on) * dt_ms
        return val if (st["min_qt_ms"] <= val <= st["max_qt_ms"]) else float("nan")

    qt_II_dwt_ms = _dwt_qt_with_fallback_qon(d_ii)
    qt_V5_dwt_ms = _dwt_qt_with_fallback_qon(d_v5)
    qtc_II_dwt = compute_qtc_formulas(qt_II_dwt_ms, rr_sec, hr_use)
    qtc_V5_dwt = compute_qtc_formulas(qt_V5_dwt_ms, rr_sec, hr_use)

    dwt_ok_II = int(d_ii.get("p_on", -1) >= 0 and d_ii.get("p_off", -1) >= 0 and d_ii.get("t_off", -1) >= 0)
    dwt_ok_V1 = int(d_v1.get("p_on", -1) >= 0 and d_v1.get("p_off", -1) >= 0 and d_v1.get("s_peak", -1) >= 0)
    dwt_ok_V5 = int(d_v5.get("t_off", -1) >= 0)

    # 5. PR-segment baseline sensitivity variant ([QRS_on - 30 ms, QRS_on - 10 ms])
    pr_b0 = max(0, qrs_on - 15)
    pr_b1 = max(pr_b0 + 4, qrs_on - 5)
    pr_seg_base_V1_uv = float(np.median(m_pbase[v1_idx, pr_b0:pr_b1])) if (pr_b1 - pr_b0 >= 4) else float("nan")

    # 6. PTFV1 & complementary atrial / IAB feature pack
    p_dur_global_ms = (p_off - p_on) * dt_ms if p_wave_valid else float("nan")
    pr_interval_ms = (qrs_on - p_on) * dt_ms if (p_wave_valid and qrs_valid) else float("nan")
    pr_segment_ms = max(0.0, (qrs_on - p_off) * dt_ms) if (p_wave_valid and qrs_valid) else float("nan")
    p_macruz_index = (
        (p_dur_global_ms / pr_segment_ms)
        if (p_wave_valid and qrs_valid and pr_segment_ms >= 10.0)
        else float("nan")
    )

    if p_wave_valid:
        v1_p = m_pbase[v1_idx, p_on : p_off + 1]
        ptf = extract_v1_p_phase(v1_p, dt_ms)

        if math.isfinite(pr_seg_base_V1_uv):
            ptf_pr = extract_v1_p_phase(v1_p - pr_seg_base_V1_uv, dt_ms)
        else:
            ptf_pr = {"classic_uv_ms": float("nan"), "area_uv_ms": float("nan"), "gt_4000": float("nan"), "gt_5000": float("nan")}

        total_v1_area = ptf["pos_area_uv_ms"] + ptf["area_uv_ms"]
        p_v1_neg_area_ratio = ptf["area_uv_ms"] / total_v1_area if total_v1_area > 1e-6 else 0.0
        p_v1_p2p_uv = float(np.max(v1_p) - np.min(v1_p))
        p_v1_slope_min_uv_ms = float(np.min(np.gradient(v1_p)) / dt_ms)

        if v1_p.size >= 8 and float(np.std(v1_p)) > 1e-6:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_v1_skew = float(skew(v1_p, bias=False))
                p_v1_kurt = float(kurtosis(v1_p, fisher=True, bias=False))
        else:
            p_v1_skew = float("nan")
            p_v1_kurt = float("nan")

        # Inferior leads & IAB
        i_p = m_pbase[i_idx, p_on : p_off + 1]
        ii_p = m_pbase[ii_idx, p_on : p_off + 1]
        iii_p = m_pbase[iii_idx, p_on : p_off + 1]
        avl_p = m_pbase[avl_idx, p_on : p_off + 1]
        avf_p = m_pbase[avf_idx, p_on : p_off + 1]
        v2_p = m_pbase[v2_idx, p_on : p_off + 1]

        p_bi_ii, p_neg_II_uv, p_neg_area_II = _measure_inferior_lead_p(ii_p, dt_ms)
        p_bi_iii, p_neg_III_uv, p_neg_area_III = _measure_inferior_lead_p(iii_p, dt_ms)
        p_bi_avf, p_neg_aVF_uv, p_neg_area_aVF = _measure_inferior_lead_p(avf_p, dt_ms)
        biphasic_inf = p_bi_ii + p_bi_iii + p_bi_avf

        p_iab_partial = 1 if (p_dur_global_ms >= 120.0 and biphasic_inf == 0) else 0
        p_iab_advanced = 1 if (p_dur_global_ms >= 120.0 and biphasic_inf >= 2) else 0
        p_iab_any_inf_neg = 1 if (p_dur_global_ms >= 120.0 and biphasic_inf >= 1) else 0

        p_amp_II_uv = float(np.max(ii_p))
        p_area_II_uv_ms = trapz_area(ii_p, dt_ms)
        p_area_I_uv_ms = trapz_area(i_p, dt_ms)
        p_area_aVF_uv_ms = trapz_area(avf_p, dt_ms)
        p_axis_deg = compute_hexaxial_axis_deg(p_area_I_uv_ms, p_area_aVF_uv_ms)

        # Lead II peak count & P-mitrale notch (>= 2 peaks, >= 40 ms apart, >= 10 uV trough)
        ii_pks_cnt, _ = find_peaks(ii_p, distance=15, height=15.0)
        p_peak_count_II = int(ii_pks_cnt.size)
        p_notched_II = 0
        p_peak_sep_II_ms = 0.0
        ii_pks_notch, _ = find_peaks(ii_p, distance=20, height=15.0)
        if ii_pks_notch.size >= 2:
            top2 = sorted(ii_pks_notch[np.argsort(-ii_p[ii_pks_notch])[:2]])
            trough = float(np.min(ii_p[top2[0] : top2[1] + 1]))
            dip = min(float(ii_p[top2[0]]), float(ii_p[top2[1]])) - trough
            if dip >= 10.0:
                p_notched_II = 1
                p_peak_sep_II_ms = float((top2[1] - top2[0]) * dt_ms)

        p_rms_energy_uv = float(np.mean(np.sqrt(np.mean(m_pbase[p_glob_idx, p_on : p_off + 1] ** 2, axis=0))))
        p_amp_I_uv = float(np.max(i_p))
        p_amp_aVL_uv = float(np.max(avl_p))
        p_amp_V2_uv = float(np.max(v2_p))
        p_neg_V2_uv = max(0.0, -float(np.min(v2_p)))

        disp_info = _compute_p_dispersion(
            m_pbase=m_pbase,
            p_on=p_on,
            p_off=p_off,
            qrs_on=qrs_on,
            dt_ms=dt_ms,
            min_amp_uv=st["p_disp_min_amp_uv"],
            min_snr=st["p_disp_min_snr"],
            min_leads=st["p_disp_min_leads"],
            min_dur_ms=st["min_p_dur_ms"],
            max_dur_ms=st["max_p_dur_ms"],
        )
        p_dur_II_env_ms = disp_info["p_dur_II_env_ms"]
        if math.isfinite(p_dur_II_dwt_ms):
            p_dur_II_ms = p_dur_II_dwt_ms
            p_dur_II_source = "DWT"
        elif math.isfinite(p_dur_II_env_ms):
            p_dur_II_ms = p_dur_II_env_ms
            p_dur_II_source = "ENV"
        else:
            p_dur_II_ms = float("nan")
            p_dur_II_source = "NONE"
    else:
        ptf = {
            k: float("nan")
            for k in (
                "neg_dur_ms",
                "neg_amp_uv",
                "classic_uv_ms",
                "area_uv_ms",
                "gt_4000",
                "gt_5000",
                "pos_amp_uv",
                "pos_dur_ms",
                "pos_area_uv_ms",
                "neg_onset_frac",
                "zc_slope_uv_ms",
                "biphasic",
            )
        }
        ptf_pr = {"classic_uv_ms": float("nan"), "area_uv_ms": float("nan"), "gt_4000": float("nan"), "gt_5000": float("nan")}
        p_v1_neg_area_ratio = p_v1_p2p_uv = p_v1_slope_min_uv_ms = float("nan")
        p_v1_skew = p_v1_kurt = float("nan")
        p_bi_ii = p_bi_iii = p_bi_avf = biphasic_inf = 0
        p_neg_II_uv = p_neg_III_uv = p_neg_aVF_uv = float("nan")
        p_neg_area_II = p_neg_area_III = p_neg_area_aVF = float("nan")
        p_iab_partial = p_iab_advanced = p_iab_any_inf_neg = 0
        p_amp_II_uv = p_area_II_uv_ms = p_area_I_uv_ms = p_area_aVF_uv_ms = p_axis_deg = float("nan")
        p_peak_count_II = 0
        p_notched_II = 0
        p_peak_sep_II_ms = float("nan")
        p_rms_energy_uv = p_amp_I_uv = p_amp_aVL_uv = p_amp_V2_uv = p_neg_V2_uv = float("nan")
        disp_info = {
            "p_wave_dispersion_ms": float("nan"),
            "p_dur_lead_std_ms": float("nan"),
            "p_disp_n_leads": 0,
            "p_disp_valid": 0,
            "p_dur_II_env_ms": float("nan"),
        }
        p_dur_II_env_ms = float("nan")
        p_dur_II_ms = float("nan")
        p_dur_II_source = "NONE"

    # 7. Global T_peak / tangent T_end / QT / 4 QTc formulas (primary: Hodges)
    t_env = smooth_boxcar(np.sqrt(np.mean(m_pbase[qt_glob_idx] ** 2, axis=0)), 9)
    t_lo = min(beat_len - 20, qrs_off + 20)
    t_hi = min(beat_len - 5, pre_s + int(round(0.62 * rr_samp)))
    t_peak_g = -1
    t_end_g_idx = -1
    qt_valid = 0
    qt_global_ms = tpe_global_ms = jt_ms = jtc_hodges_ms = float("nan")
    qtc_g = {"hodges": float("nan"), "fridericia": float("nan"), "bazett": float("nan"), "framingham": float("nan")}

    if t_hi > t_lo + 10 and qrs_valid:
        t_peak_g = t_lo + int(np.argmax(t_env[t_lo:t_hi]))
        t_base_g = (
            float(np.median(t_env[max(0, p_on - 25) : p_on]))
            if (p_wave_valid and p_on >= 10)
            else float(np.median(t_env[b0:b1]))
        )
        if float(t_env[t_peak_g] - t_base_g) >= st["min_t_env_amp_uv"]:
            slope_lo = min(beat_len - 4, t_peak_g + 3)
            slope_hi = min(beat_len - 3, t_peak_g + 105, t_max_clamp - 4)
            if slope_hi > slope_lo + 6:
                t_after = t_env[slope_lo:slope_hi]
                t_min_rel = int(np.argmin(t_after))
                if t_min_rel >= 6:
                    slope_hi = slope_lo + t_min_rel
                dt_env = np.gradient(t_env)
                i_steep = slope_lo + int(np.argmin(dt_env[slope_lo:slope_hi]))
                m_slope = float(dt_env[i_steep])
                if m_slope < -0.1:
                    t_est = i_steep + (t_base_g - float(t_env[i_steep])) / m_slope
                    t_end_g_f = float(np.clip(t_est, float(t_peak_g + 6), float(t_max_clamp)))
                    t_end_g_idx = int(round(t_end_g_f))
                    qt_cand = (t_end_g_f - qrs_on) * dt_ms
                    if st["min_qt_ms"] <= qt_cand <= st["max_qt_ms"] and rr_sec > 0.2:
                        qt_valid = 1
                        qt_global_ms = qt_cand
                        qtc_g = compute_qtc_formulas(qt_global_ms, rr_sec, hr_use)
                        tpe_global_ms = max(0.0, (t_end_g_f - t_peak_g) * dt_ms)
                        jt_ms = max(0.0, qt_global_ms - qrs_dur_ms)
                        jtc_hodges_ms = qtc_g["hodges"] - qrs_dur_ms

    # 8. Lead-specific QT / QTc (II & V5) and Tp-e (V5 & V2) on signed median beat
    def _lead_base(li: int) -> float:
        if p_wave_valid and p_on >= 10:
            return float(np.median(m_pbase[li, max(0, p_on - 25) : p_on]))
        return float(np.median(m_pbase[li, b0:b1]))

    tp_ii, te_ii, t_amp_ii_uv = _find_single_lead_tend_tangent(
        m_pbase[ii_idx], t_lo, t_hi, _lead_base(ii_idx), t_max_clamp, st["min_t_lead_amp_uv"]
    )
    tp_v5, te_v5, t_amp_v5_uv = _find_single_lead_tend_tangent(
        m_pbase[v5_idx], t_lo, t_hi, _lead_base(v5_idx), t_max_clamp, st["min_t_lead_amp_uv"]
    )
    tp_v2, te_v2, t_amp_v2_uv = _find_single_lead_tend_tangent(
        m_pbase[v2_idx], t_lo, t_hi, _lead_base(v2_idx), t_max_clamp, st["min_t_lead_amp_uv"]
    )
    _, _, t_amp_v1_uv = _find_single_lead_tend_tangent(
        m_pbase[v1_idx], t_lo, t_hi, _lead_base(v1_idx), t_max_clamp, 5.0
    )

    qt_II_ms = float("nan")
    qt_II_valid = 0
    if qrs_valid and math.isfinite(te_ii):
        q_cand = (te_ii - qrs_on) * dt_ms
        if st["min_qt_ms"] <= q_cand <= st["max_qt_ms"]:
            qt_II_ms = q_cand
            qt_II_valid = 1
    qtc_ii = compute_qtc_formulas(qt_II_ms, rr_sec, hr_use)

    qt_V5_ms = float("nan")
    qt_V5_valid = 0
    if qrs_valid and math.isfinite(te_v5):
        q_cand = (te_v5 - qrs_on) * dt_ms
        if st["min_qt_ms"] <= q_cand <= st["max_qt_ms"]:
            qt_V5_ms = q_cand
            qt_V5_valid = 1
    qtc_v5 = compute_qtc_formulas(qt_V5_ms, rr_sec, hr_use)

    tpe_V5_ms = max(0.0, (te_v5 - tp_v5) * dt_ms) if (tp_v5 >= 0 and math.isfinite(te_v5)) else float("nan")
    tpe_V2_ms = max(0.0, (te_v2 - tp_v2) * dt_ms) if (tp_v2 >= 0 and math.isfinite(te_v2)) else float("nan")

    # 9. Ventricular hypertrophy (Sokolow-Lyon, Cornell, Peguero), axis & ST(J+60 ms)
    qrs_slice = m_pbase[:, qrs_on : qrs_off + 1]
    qrs_axis_deg = compute_hexaxial_axis_deg(
        trapz_area(qrs_slice[i_idx], dt_ms),
        trapz_area(qrs_slice[avf_idx], dt_ms),
    )

    s_v1_uv = abs(min(0.0, float(np.min(qrs_slice[v1_idx]))))
    r_v5_uv = max(0.0, float(np.max(qrs_slice[v5_idx])))
    r_v6_uv = max(0.0, float(np.max(qrs_slice[v6_idx])))
    sokolow_lyon_uv = s_v1_uv + max(r_v5_uv, r_v6_uv)

    r_avl_uv = max(0.0, float(np.max(qrs_slice[avl_idx])))
    s_v3_uv = abs(min(0.0, float(np.min(qrs_slice[v3_idx]))))
    cornell_uv = r_avl_uv + s_v3_uv

    s_max_prec = max(abs(min(0.0, float(np.min(qrs_slice[li])))) for li in prec_idx)
    s_v4_uv = abs(min(0.0, float(np.min(qrs_slice[v4_idx]))))
    peguero_uv = s_max_prec + s_v4_uv

    j60_idx = min(beat_len - 1, qrs_off + 30)
    st_j60_v1_uv = float(m_pbase[v1_idx, j60_idx])
    st_j60_ii_uv = float(m_pbase[ii_idx, j60_idx])
    st_j60_v5_uv = float(m_pbase[v5_idx, j60_idx])

    feats = {
        "p_wave_valid": int(p_wave_valid),
        "qrs_valid": int(qrs_valid),
        "qt_valid": int(qt_valid),
        "qt_II_valid": int(qt_II_valid),
        "qt_V5_valid": int(qt_V5_valid),
        "dwt_ok_II": int(dwt_ok_II),
        "dwt_ok_V1": int(dwt_ok_V1),
        "dwt_ok_V5": int(dwt_ok_V5),
        "p_env_amp_uv": p_env_amp_uv,
        # PTFV1 (nonnegative magnitude in uV*ms; 4000 / 5000 cutoffs; 0 for purely positive P)
        "ptfv1_classic_uv_ms": ptf["classic_uv_ms"],
        "ptfv1_area_uv_ms": ptf["area_uv_ms"],
        "ptfv1_gt_4000": ptf["gt_4000"],
        "ptfv1_gt_5000": ptf["gt_5000"],
        "ptfv1_classic_prbase_uv_ms": ptf_pr["classic_uv_ms"],
        "ptfv1_area_prbase_uv_ms": ptf_pr["area_uv_ms"],
        "ptfv1_gt_4000_prbase": ptf_pr["gt_4000"],
        "ptfv1_gt_5000_prbase": ptf_pr["gt_5000"],
        "ptfv1_neg_dur_ms": ptf["neg_dur_ms"],
        "ptfv1_neg_amp_uv": ptf["neg_amp_uv"],
        "pr_seg_base_V1_uv": pr_seg_base_V1_uv,
        # V1 P-wave morphology
        "p_pos_amp_V1_uv": ptf["pos_amp_uv"],
        "p_pos_dur_V1_ms": ptf["pos_dur_ms"],
        "p_pos_area_V1_uv_ms": ptf["pos_area_uv_ms"],
        "is_biphasic_V1": ptf["biphasic"],
        "p_v1_neg_onset_frac": ptf["neg_onset_frac"],
        "p_v1_neg_area_ratio": p_v1_neg_area_ratio,
        "p_v1_zc_slope_uv_ms": ptf["zc_slope_uv_ms"],
        "p_v1_slope_min_uv_ms": p_v1_slope_min_uv_ms,
        "p_v1_p2p_uv": p_v1_p2p_uv,
        "p_v1_skew": p_v1_skew,
        "p_v1_kurt": p_v1_kurt,
        # Global / Lead II P-wave, IAB, PR & dispersion
        "p_dur_global_ms": p_dur_global_ms,
        "p_dur_II_ms": p_dur_II_ms,
        "p_dur_II_dwt_ms": p_dur_II_dwt_ms,
        "p_dur_II_env_ms": p_dur_II_env_ms,
        "p_dur_II_source": p_dur_II_source,
        "p_dur_V1_dwt_ms": p_dur_V1_dwt_ms,
        "p_wave_dispersion_ms": disp_info["p_wave_dispersion_ms"],
        "p_dur_lead_std_ms": disp_info["p_dur_lead_std_ms"],
        "p_disp_n_leads": int(disp_info["p_disp_n_leads"]),
        "p_disp_valid": int(disp_info["p_disp_valid"]),
        "pr_interval_ms": pr_interval_ms,
        "pr_segment_ms": pr_segment_ms,
        "p_macruz_index": p_macruz_index,
        "p_amp_II_uv": p_amp_II_uv,
        "p_area_II_uv_ms": p_area_II_uv_ms,
        "p_area_I_uv_ms": p_area_I_uv_ms,
        "p_area_aVF_uv_ms": p_area_aVF_uv_ms,
        "p_axis_deg": p_axis_deg,
        "p_peak_count_II": int(p_peak_count_II),
        "p_notched_II": int(p_notched_II),
        "p_peak_sep_II_ms": p_peak_sep_II_ms,
        "p_biphasic_II": int(p_bi_ii),
        "p_biphasic_III": int(p_bi_iii),
        "p_biphasic_aVF": int(p_bi_avf),
        "p_biphasic_inf_count": int(biphasic_inf),
        "p_neg_II_uv": p_neg_II_uv,
        "p_neg_III_uv": p_neg_III_uv,
        "p_neg_aVF_uv": p_neg_aVF_uv,
        "p_neg_area_II_uv_ms": p_neg_area_II,
        "p_neg_area_III_uv_ms": p_neg_area_III,
        "p_neg_area_aVF_uv_ms": p_neg_area_aVF,
        "p_iab_partial": int(p_iab_partial),
        "p_iab_advanced": int(p_iab_advanced),
        "p_iab_any_inf_neg": int(p_iab_any_inf_neg),
        "p_rms_energy_uv": p_rms_energy_uv,
        "p_amp_I_uv": p_amp_I_uv,
        "p_amp_aVL_uv": p_amp_aVL_uv,
        "p_amp_V2_uv": p_amp_V2_uv,
        "p_neg_V2_uv": p_neg_V2_uv,
        # Global QT / QTc (primary: Hodges) & JTc
        "qrs_dur_ms": qrs_dur_ms,
        "qrs_axis_deg": qrs_axis_deg,
        "qt_global_ms": qt_global_ms,
        "qtc_hodges_ms": qtc_g["hodges"],
        "qtc_fridericia_ms": qtc_g["fridericia"],
        "qtc_bazett_ms": qtc_g["bazett"],
        "qtc_framingham_ms": qtc_g["framingham"],
        "tpe_global_ms": tpe_global_ms,
        "jt_ms": jt_ms,
        "jtc_hodges_ms": jtc_hodges_ms,
        # Lead-specific QT / QTc (II & V5 — tangent and DWT) + Tp-e (V5 & V2)
        "qt_II_ms": qt_II_ms,
        "qtc_hodges_II_ms": qtc_ii["hodges"],
        "qtc_fridericia_II_ms": qtc_ii["fridericia"],
        "qtc_bazett_II_ms": qtc_ii["bazett"],
        "qtc_framingham_II_ms": qtc_ii["framingham"],
        "qt_V5_ms": qt_V5_ms,
        "qtc_hodges_V5_ms": qtc_v5["hodges"],
        "qtc_fridericia_V5_ms": qtc_v5["fridericia"],
        "qtc_bazett_V5_ms": qtc_v5["bazett"],
        "qtc_framingham_V5_ms": qtc_v5["framingham"],
        "qt_II_dwt_ms": qt_II_dwt_ms,
        "qtc_hodges_II_dwt_ms": qtc_II_dwt["hodges"],
        "qt_V5_dwt_ms": qt_V5_dwt_ms,
        "qtc_hodges_V5_dwt_ms": qtc_V5_dwt["hodges"],
        "tpe_V5_ms": tpe_V5_ms,
        "tpe_V2_ms": tpe_V2_ms,
        # LVH / confounder & ST/T
        "s_v1_uv": s_v1_uv,
        "r_v5_uv": r_v5_uv,
        "r_v6_uv": r_v6_uv,
        "sokolow_lyon_uv": sokolow_lyon_uv,
        "cornell_uv": cornell_uv,
        "peguero_uv": peguero_uv,
        "st_j60_V1_uv": st_j60_v1_uv,
        "st_j60_II_uv": st_j60_ii_uv,
        "st_j60_V5_uv": st_j60_v5_uv,
        "t_amp_V1_uv": t_amp_v1_uv,
        "t_amp_II_uv": t_amp_ii_uv,
        "t_amp_V2_uv": t_amp_v2_uv,
        "t_amp_V5_uv": t_amp_v5_uv,
    }
    fiducials = {
        "p_on_idx": int(p_on),
        "p_peak_idx": int(p_peak),
        "p_off_idx": int(p_off),
        "qrs_on_idx": int(qrs_on),
        "r_peak_idx": int(pre_s),
        "qrs_off_idx": int(qrs_off),
        "t_peak_idx": int(t_peak_g),
        "t_end_idx": int(t_end_g_idx),
        "dwt_p_on_II_idx": int(d_ii.get("p_on", -1)),
        "dwt_p_off_II_idx": int(d_ii.get("p_off", -1)),
        "dwt_t_off_II_idx": int(d_ii.get("t_off", -1)),
        "dwt_p_on_V1_idx": int(d_v1.get("p_on", -1)),
        "dwt_p_off_V1_idx": int(d_v1.get("p_off", -1)),
        "dwt_s_peak_V1_idx": int(d_v1.get("s_peak", -1)),
        "dwt_t_off_V5_idx": int(d_v5.get("t_off", -1)),
    }
    return feats, fiducials


def _build_worker_state(cfg: dict[str, Any]) -> dict[str, Any]:
    pp = cfg["preprocess"]
    fc = cfg["features"]
    fs = int(pp["expected_fs"])
    target_leads = [str(l).strip().upper() for l in pp["target_leads"]]
    lead_to_idx = {l: i for i, l in enumerate(target_leads)}
    return {
        "fs": fs,
        "target_leads": target_leads,
        "lead_to_idx": lead_to_idx,
        "pre_s": int(round(float(fc["beat_pre_ms"]) * fs / 1000.0)),
        "post_s": int(round(float(fc["beat_post_ms"]) * fs / 1000.0)),
        "post_ms": float(fc["beat_post_ms"]),
        "min_left_s": int(round(float(fc["min_beat_left_ms"]) * fs / 1000.0)),
        "rr_tol": float(fc["rr_tolerance_frac"]),
        "corr_min": float(fc["min_beat_qrs_corr"]),
        "min_beats_after": int(fc["min_beats_after_corr"]),
        "p_glob_idx": [lead_to_idx[str(l).strip().upper()] for l in fc["global_p_leads"]],
        "qt_glob_idx": [lead_to_idx[str(l).strip().upper()] for l in fc["global_qt_leads"]],
        "v1_idx": lead_to_idx["V1"],
        "run_dwt": bool(fc.get("run_dwt", True)),
        "dwt_leads": [str(l).strip().upper() for l in fc.get("dwt_leads", ["II", "V1", "V5"])],
        "dwt_gap_samples": int(round(float(fc.get("dwt_gap_ms", 250.0)) * fs / 1000.0)),
        "dwt_ramp_samples": int(round(float(fc.get("dwt_ramp_ms", 30.0)) * fs / 1000.0)),
        "min_p_env_amp_uv": float(fc["min_p_env_amp_uv"]),
        "min_p_dur_ms": float(fc["min_p_dur_ms"]),
        "max_p_dur_ms": float(fc["max_p_dur_ms"]),
        "min_t_env_amp_uv": float(fc["min_t_env_amp_uv"]),
        "min_t_lead_amp_uv": float(fc["min_t_lead_amp_uv"]),
        "min_qt_ms": float(fc["min_qt_ms"]),
        "max_qt_ms": float(fc["max_qt_ms"]),
        "p_disp_min_amp_uv": float(fc["p_disp_min_amp_uv"]),
        "p_disp_min_snr": float(fc["p_disp_min_snr"]),
        "p_disp_min_leads": int(fc["p_disp_min_leads"]),
    }


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_STATE, _WORKER_MMAP_PATH, _WORKER_MMAP_ARR
    _WORKER_STATE = _build_worker_state(cfg)
    _WORKER_MMAP_PATH = None
    _WORKER_MMAP_ARR = None


def _process_one_task(task: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray | None, dict[str, int] | None]:
    global _WORKER_MMAP_PATH, _WORKER_MMAP_ARR
    st = _WORKER_STATE
    npy_path = task["npy_path"]
    if _WORKER_MMAP_PATH != npy_path:
        _WORKER_MMAP_ARR = np.load(npy_path, mmap_mode="r")
        _WORKER_MMAP_PATH = npy_path

    assert _WORKER_MMAP_ARR is not None
    sig_ct = np.asarray(_WORKER_MMAP_ARR[task["clean_row_idx"]], dtype=np.float64)
    r_peaks = task["r_peaks"]
    out_row = dict(task["meta"])
    med_rr_ms = float(out_row["median_rr_ms"])
    hr_bpm = float(out_row["hr_bpm"])

    med_beat, b_stats = extract_median_beat(
        sig_ct=sig_ct,
        r_peaks=r_peaks,
        median_rr_ms=med_rr_ms,
        fs=st["fs"],
        indep_idx=st["qt_glob_idx"],
        v1_idx=st["v1_idx"],
        pre_s=st["pre_s"],
        post_s=st["post_s"],
        rr_tol=st["rr_tol"],
        min_left_s=st["min_left_s"],
        corr_min=st["corr_min"],
        min_beats_after_corr=st["min_beats_after"],
    )
    out_row.update(b_stats)

    if med_beat is None:
        out_row["beat_ok"] = 0
        out_row["p_wave_valid"] = 0
        out_row["qrs_valid"] = 0
        out_row["qt_valid"] = 0
        out_row["qt_II_valid"] = 0
        out_row["qt_V5_valid"] = 0
        out_row["dwt_ok_II"] = 0
        out_row["dwt_ok_V1"] = 0
        out_row["dwt_ok_V5"] = 0
        return out_row, None, None

    feats, fids = extract_features_from_beat(
        med_beat=med_beat,
        median_rr_ms=med_rr_ms,
        hr_bpm=hr_bpm,
        st=st,
    )
    out_row["beat_ok"] = 1
    out_row.update(feats)
    out_row.update(fids)
    return out_row, med_beat.astype(np.float32), fids


def run_features(cfg: dict[str, Any], limit: int = 0, workers_override: int | None = None) -> None:
    paths_cfg = cfg["paths"]
    pp_cfg = cfg["preprocess"]
    feat_cfg = cfg["features"]

    fs = int(pp_cfg["expected_fs"])
    target_leads = [str(l).strip().upper() for l in pp_cfg["target_leads"]]
    pre_s = int(round(float(feat_cfg["beat_pre_ms"]) * fs / 1000.0))
    post_s = int(round(float(feat_cfg["beat_post_ms"]) * fs / 1000.0))
    beat_len = pre_s + post_s + 1

    qc_path = resolve_path(paths_cfg["preprocess_qc_out"])
    clean_dir = resolve_path(paths_cfg["clean_signals_dir"])
    rpeaks_path = resolve_path(paths_cfg["rpeaks_npz_out"])
    feats_out = resolve_path(paths_cfg["features_self_out"])
    beats_out = resolve_path(paths_cfg["beats_npz_out"])
    summary_out = resolve_path(paths_cfg["features_summary_out"])
    audit_out = resolve_path(paths_cfg["features_audit_out"])

    if not qc_path.exists():
        raise FileNotFoundError(f"Missing preprocess_qc.csv: {qc_path}")
    if not rpeaks_path.exists():
        raise FileNotFoundError(f"Missing rpeaks_500hz.npz: {rpeaks_path}")

    qc_df = pd.read_csv(qc_path)
    pass_df = qc_df.loc[qc_df["qc_pass"].astype(bool)].copy().reset_index(drop=True)
    is_smoke = limit > 0
    if is_smoke:
        pass_df = pass_df.head(limit).copy().reset_index(drop=True)

    n_workers = int(workers_override if workers_override is not None else feat_cfg.get("max_workers", 8))
    n_workers = max(1, min(n_workers, os.cpu_count() or 1))

    print("=" * 72)
    print("STEP 4: MEDIAN BEAT, DWT + GLOBAL DELINEATION, PTFV1, IAB & QTC")
    print("=" * 72)
    print(f"Input QC-pass : {len(pass_df):,} records (fs={fs} Hz, beat=[-{pre_s * 2}, +{post_s * 2}] ms, len={beat_len})")
    print(f"Global P RMS  : {feat_cfg['global_p_leads']} | DWT leads: {feat_cfg['dwt_leads']} (enabled={feat_cfg.get('run_dwt', True)})")
    print(f"Workers       : {n_workers} | Save outputs: {not is_smoke}")
    if is_smoke:
        print("[SMOKE TEST] Running subset only; production files will NOT be overwritten.")

    keep_meta_cols = [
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
            "median_rr_ms",
            "hr_bpm",
            "n_beats_rr_ok",
            "n_beats_window_ok",
            "rpeak_source",
        )
        if c in pass_df.columns
    ]

    t0 = time.perf_counter()
    rpeaks_npz = np.load(rpeaks_path)

    rows: list[dict[str, Any]] = []
    beats_list: list[np.ndarray] = []
    ecg_ids_list: list[int] = []
    folds_list: list[int] = []
    fid_keys = (
        "p_on_idx",
        "p_peak_idx",
        "p_off_idx",
        "qrs_on_idx",
        "r_peak_idx",
        "qrs_off_idx",
        "t_peak_idx",
        "t_end_idx",
        "dwt_p_on_II_idx",
        "dwt_p_off_II_idx",
        "dwt_t_off_II_idx",
        "dwt_p_on_V1_idx",
        "dwt_p_off_V1_idx",
        "dwt_s_peak_V1_idx",
        "dwt_t_off_V5_idx",
    )
    fid_lists: dict[str, list[int]] = {k: [] for k in fid_keys}

    if n_workers == 1:
        _init_worker(cfg)

    pbar = tqdm(total=len(pass_df), desc="Extract ECG feats", unit="ecg")
    executor = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(cfg,)) if n_workers > 1 else None
    n_beat_fail = 0
    try:
        for file_name, grp in pass_df.groupby("clean_array_file", sort=True):
            npy_path = str(clean_dir / str(file_name))
            tasks = [
                {
                    "npy_path": npy_path,
                    "clean_row_idx": int(rec["clean_row_idx"]),
                    "r_peaks": rpeaks_npz[str(int(rec["ecg_id"]))].astype(np.int32, copy=False),
                    "meta": {c: rec[c] for c in keep_meta_cols},
                }
                for rec in grp.to_dict(orient="records")
            ]
            pbar.set_postfix(file=str(file_name))
            iterator = executor.map(_process_one_task, tasks, chunksize=16) if executor is not None else (_process_one_task(t) for t in tasks)

            for out_row, beat_f32, fids in iterator:
                if out_row["beat_ok"] == 1 and beat_f32 is not None and fids is not None:
                    out_row["beat_row_idx"] = len(beats_list) if not is_smoke else -1
                    if not is_smoke:
                        beats_list.append(beat_f32)
                        ecg_ids_list.append(int(out_row["ecg_id"]))
                        folds_list.append(int(out_row["strat_fold"]))
                        for k in fid_keys:
                            fid_lists[k].append(int(fids[k]))
                else:
                    n_beat_fail += 1
                    out_row["beat_row_idx"] = -1
                rows.append(out_row)
                pbar.update(1)
    finally:
        pbar.close()
        rpeaks_npz.close()
        if executor is not None:
            executor.shutdown(wait=True)

    elapsed = time.perf_counter() - t0
    feat_df = pd.DataFrame(rows)
    n_tot = int(len(feat_df))

    def _cnt(col: str) -> int:
        return int(feat_df[col].sum()) if col in feat_df.columns else 0

    print("\n--- STEP 4 EXTRACTION SUMMARY ---")
    print(f"Processed        : {n_tot:,} in {elapsed:.1f}s ({n_tot / max(elapsed, 1e-6):.1f} ecg/s)")
    if is_smoke:
        est_min = (elapsed / max(n_tot, 1)) * 13377 / 60.0
        print(f"Projected 13,377 runtime (incl. spawn): ~{est_min:.1f} min")
    print(f"Median beat OK   : {_cnt('beat_ok'):,} ({100.0 * _cnt('beat_ok') / max(n_tot, 1):.2f}%) | failed: {n_beat_fail:,}")
    print(f"P-wave valid     : {_cnt('p_wave_valid'):,} ({100.0 * _cnt('p_wave_valid') / max(n_tot, 1):.2f}%) | p_disp_valid: {_cnt('p_disp_valid'):,}")
    print(f"QRS valid        : {_cnt('qrs_valid'):,} ({100.0 * _cnt('qrs_valid') / max(n_tot, 1):.2f}%)")
    print(f"QT valid (glob)  : {_cnt('qt_valid'):,} | Lead II: {_cnt('qt_II_valid'):,} | Lead V5: {_cnt('qt_V5_valid'):,}")
    print(f"DWT ok (II/V1/V5): {_cnt('dwt_ok_II'):,} / {_cnt('dwt_ok_V1'):,} / {_cnt('dwt_ok_V5'):,}")

    key_metrics = [
        "ptfv1_classic_uv_ms",
        "ptfv1_area_uv_ms",
        "ptfv1_classic_prbase_uv_ms",
        "ptfv1_neg_dur_ms",
        "ptfv1_neg_amp_uv",
        "p_dur_global_ms",
        "p_dur_II_ms",
        "p_dur_II_dwt_ms",
        "p_wave_dispersion_ms",
        "pr_interval_ms",
        "p_macruz_index",
        "qrs_dur_ms",
        "qt_global_ms",
        "qtc_hodges_ms",
        "qtc_hodges_II_ms",
        "qtc_hodges_V5_ms",
        "qtc_hodges_II_dwt_ms",
        "qtc_hodges_V5_dwt_ms",
        "qtc_fridericia_ms",
        "qtc_bazett_ms",
        "qtc_framingham_ms",
        "tpe_global_ms",
        "tpe_V5_ms",
        "tpe_V2_ms",
        "sokolow_lyon_uv",
        "cornell_uv",
        "peguero_uv",
        "beat_resid_uv_V1",
    ]
    summary_rows: list[dict[str, Any]] = []
    for col in key_metrics:
        if col not in feat_df.columns:
            continue
        s = pd.to_numeric(feat_df[col], errors="coerce").dropna()
        if s.empty:
            continue
        summary_rows.append(
            {
                "feature": col,
                "n_valid": int(s.size),
                "p05": round(float(s.quantile(0.05)), 2),
                "p25": round(float(s.quantile(0.25)), 2),
                "p50": round(float(s.quantile(0.50)), 2),
                "p75": round(float(s.quantile(0.75)), 2),
                "p95": round(float(s.quantile(0.95)), 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    print("\n--- PHYSIOLOGICAL DISTRIBUTION CHECK (PERCENTILES) ---")
    print(summary_df.to_string(index=False))

    pv = feat_df.loc[feat_df["p_wave_valid"] == 1].copy()
    if len(pv) > 0 and "y_primary" in pv.columns:
        c4000 = int((pv["ptfv1_gt_4000"] == 1.0).sum())
        c5000 = int((pv["ptfv1_gt_5000"] == 1.0).sum())
        c4000_pr = int((pv["ptfv1_gt_4000_prbase"] == 1.0).sum())
        c_zero = int((pv["ptfv1_classic_uv_ms"] == 0.0).sum())
        pos_ptf = pv.loc[pv["y_primary"] == 1, "ptfv1_classic_uv_ms"].dropna()
        neg_ptf = pv.loc[pv["y_primary"] == 0, "ptfv1_classic_uv_ms"].dropna()
        print("\n--- QUICK PTFV1 CLINICAL SIGNAL CHECK (VALID P-WAVES) ---")
        print(f"Purely positive (0 uV*ms): {c_zero:,} ({100.0 * c_zero / len(pv):.2f}%)")
        print(f"PTFV1 >= 4000 (pre-P)    : {c4000:,} ({100.0 * c4000 / len(pv):.2f}%) | PR-base: {c4000_pr:,}")
        print(f"PTFV1 >= 5000 (pre-P)    : {c5000:,} ({100.0 * c5000 / len(pv):.2f}%)")
        if len(pos_ptf) > 0 and len(neg_ptf) > 0:
            print(f"Median PTFV1 | LAO/LAE=0 : {neg_ptf.median():.1f} | LAO/LAE=1: {pos_ptf.median():.1f} uV*ms")

    if "strat_fold" in feat_df.columns:
        f_rows = []
        for f in sorted(feat_df["strat_fold"].dropna().astype(int).unique()):
            sf = feat_df.loc[feat_df["strat_fold"].astype(int) == f]
            f_rows.append(
                {
                    "strat_fold": f,
                    "n_in": int(len(sf)),
                    "p_valid": int(sf["p_wave_valid"].sum()),
                    "qt_valid": int(sf["qt_valid"].sum()),
                    "qt_II": int(sf["qt_II_valid"].sum()),
                    "qt_V5": int(sf["qt_V5_valid"].sum()),
                    "y_prim_in": int(sf["y_primary"].sum()) if "y_primary" in sf.columns else -1,
                    "y_prim_pv": int(sf.loc[sf["p_wave_valid"] == 1, "y_primary"].sum()) if "y_primary" in sf.columns else -1,
                }
            )
        print("\n--- VALIDITY BY STRAT_FOLD ---")
        print(pd.DataFrame(f_rows).to_string(index=False))

    if is_smoke:
        return

    feats_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    saved_feat_path = feats_out
    try:
        feat_df.to_parquet(feats_out, index=False)
    except ImportError:
        saved_feat_path = feats_out.with_suffix(".csv")
        feat_df.to_csv(saved_feat_path, index=False, encoding="utf-8")
        print(f"[INFO] pyarrow missing; saved CSV fallback: {saved_feat_path}")

    beats_arr = np.stack(beats_list, axis=0) if beats_list else np.empty((0, len(target_leads), beat_len), dtype=np.float32)
    np.savez(
        beats_out,
        beats=beats_arr,
        ecg_ids=np.asarray(ecg_ids_list, dtype=np.int64),
        strat_folds=np.asarray(folds_list, dtype=np.int8),
        lead_names=np.asarray(target_leads),
        fs=np.int32(fs),
        pre_samples=np.int32(pre_s),
        **{k: np.asarray(v, dtype=np.int16) for k, v in fid_lists.items()},
    )
    summary_df.to_csv(summary_out, index=False, encoding="utf-8")

    audit = {
        "config_snapshot": feat_cfg,
        "elapsed_sec": round(elapsed, 2),
        "workers": n_workers,
        "totals": {
            "n_in": n_tot,
            "n_beat_ok": _cnt("beat_ok"),
            "n_beat_fail": n_beat_fail,
            "n_p_wave_valid": _cnt("p_wave_valid"),
            "n_p_disp_valid": _cnt("p_disp_valid"),
            "n_qrs_valid": _cnt("qrs_valid"),
            "n_qt_valid": _cnt("qt_valid"),
            "n_qt_II_valid": _cnt("qt_II_valid"),
            "n_qt_V5_valid": _cnt("qt_V5_valid"),
            "n_dwt_ok_II": _cnt("dwt_ok_II"),
            "n_dwt_ok_V1": _cnt("dwt_ok_V1"),
            "n_dwt_ok_V5": _cnt("dwt_ok_V5"),
        },
        "beats_shape": list(beats_arr.shape),
        "ptfv1_rule_counts": {
            "purely_positive_zero": int((pv["ptfv1_classic_uv_ms"] == 0.0).sum()) if len(pv) else 0,
            "ge_4000_uv_ms": int((pv["ptfv1_gt_4000"] == 1.0).sum()) if len(pv) else 0,
            "ge_5000_uv_ms": int((pv["ptfv1_gt_5000"] == 1.0).sum()) if len(pv) else 0,
            "ge_4000_prbase_uv_ms": int((pv["ptfv1_gt_4000_prbase"] == 1.0).sum()) if len(pv) else 0,
            "median_lao_neg": round(float(pv.loc[pv["y_primary"] == 0, "ptfv1_classic_uv_ms"].median()), 2)
            if len(pv) and "y_primary" in pv.columns
            else None,
            "median_lao_pos": round(float(pv.loc[pv["y_primary"] == 1, "ptfv1_classic_uv_ms"].median()), 2)
            if len(pv) and "y_primary" in pv.columns
            else None,
        },
    }
    with audit_out.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  Features table           : {saved_feat_path}")
    print(f"  Median beats + fiducials : {beats_out} (shape={tuple(beats_arr.shape)}, float32 uV)")
    print(f"  Summary CSV              : {summary_out}")
    print(f"  Audit JSON               : {audit_out}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 12-lead median beats, DWT/global fiducials, PTFV1, IAB & QTc.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional subset size for smoke testing.")
    parser.add_argument("--workers", type=int, default=None, help="Override max_workers from config.yaml.")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    run_features(cfg, limit=args.limit, workers_override=args.workers)


if __name__ == "__main__":
    main()
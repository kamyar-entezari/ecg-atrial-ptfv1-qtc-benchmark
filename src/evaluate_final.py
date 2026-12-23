from __future__ import annotations

import argparse
import datetime
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import models_seq as ms
import models_tabular as mt
import protocol as proto

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from tqdm import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, total=None, desc="", **kwargs):
            self.iterable = iterable

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, n=1):
            pass

        def set_postfix(self, *args, **kwargs):
            pass

        def __iter__(self):
            return iter(self.iterable or [])


# Pre-registered champion BEFORE unlocking Fold 10 (zero post-hoc peeking!)
CHAMPION_MODEL = "D4_Hybrid_LogReg_Logit"
UNLOCK_REASON = "Step 9 one-shot frozen final evaluation on locked Fold 10 (v0.9.0)"
CACHE_DIR = proto.resolve_path("data/processed/final_eval_cache")


# ==============================================================================
# DATA LOADING (ONE-SHOT FOLD 10 UNLOCK + ALIGNMENT CHECK)
# ==============================================================================


def load_full_data_f110(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[str], dict[str, Any]]:
    """
    Load Folds 1-10 Track A, Track B (FS5), cohort subgroup flags, and median beats.
    Logs one-shot Fold 10 unlock metadata in artifacts/fold10_unlock_log.json.
    """
    df_a = mt.add_track_a_derived_features(
        proto.load_track(cfg, "A", include_test=True, unlock_reason=UNLOCK_REASON)
    )
    df_b_raw = proto.load_track(cfg, "B", include_test=True, unlock_reason=UNLOCK_REASON)
    df_b, fs5_cols = mt.build_fs5_frame(df_b_raw)
    assert np.array_equal(df_a["ecg_id"].to_numpy(), df_b["ecg_id"].to_numpy()), "Track A/B misalignment!"

    cohort_path = proto.resolve_path("data/processed/" + Path(cfg["paths"]["cohort_primary_out"]).name)
    coh_head = pd.read_csv(cohort_path, nrows=1)
    want_cols = [
        "ecg_id", "is_clbbb", "is_crbbb", "is_ilbbb", "is_irbbb",
        "is_lvh", "is_rvh", "diagnostic_classes_ge50",
    ]
    use_cols = [c for c in want_cols if c in coh_head.columns]
    coh = pd.read_csv(cohort_path, usecols=use_cols, low_memory=False)
    if "diagnostic_classes_ge50" in coh.columns:
        coh["y_aux_sttc"] = coh["diagnostic_classes_ge50"].map(lambda v: ms._has_token(v, "STTC")).astype(np.int64)
        coh = coh.drop(columns=["diagnostic_classes_ge50"])
    df_a = df_a.merge(coh, on="ecg_id", how="left", validate="one_to_one")
    for flag in ("is_clbbb", "is_crbbb", "is_ilbbb", "is_irbbb", "is_lvh", "is_rvh", "y_aux_sttc"):
        if flag in df_a.columns:
            df_a[flag] = pd.to_numeric(df_a[flag], errors="coerce").fillna(0).astype(np.int64)

    beats_path = proto.resolve_path("data/processed/beats_500hz.npz")
    bz = np.load(beats_path, allow_pickle=False)
    beats_all = bz["beats"]
    ecg_ids_b = bz["ecg_ids"].astype(np.int64)
    lead_names = [str(x).strip().upper() for x in bz["lead_names"]]
    pre_samples = int(bz["pre_samples"])
    assert np.isfinite(beats_all).all()

    id_to_bidx = {int(eid): i for i, eid in enumerate(ecg_ids_b)}
    row_indices = np.array([id_to_bidx[int(eid)] for eid in df_a["ecg_id"].to_numpy()], dtype=np.int64)
    beats_f110 = beats_all[row_indices].astype(np.float32, copy=True)

    meta_info = {
        "fs5_cols": fs5_cols,
        "pre_samples": pre_samples,
        "lead_names": lead_names,
        "n_total": int(len(df_a)),
        "n_f18": int(df_a["strat_fold"].isin(range(1, 9)).sum()),
        "n_f9": int((df_a["strat_fold"] == 9).sum()),
        "n_f10": int((df_a["strat_fold"] == 10).sum()),
        "f10_pos_primary": int(df_a.loc[df_a["strat_fold"] == 10, "y_primary"].sum()),
        "f10_pos_lvh": int(df_a.loc[df_a["strat_fold"] == 10, "y_aux_lvh"].sum()),
        "f10_pos_mi": int(df_a.loc[df_a["strat_fold"] == 10, "y_aux_mi"].sum()),
    }
    return df_a, df_b, beats_f110, lead_names, meta_info


def load_10s_fold10_250hz(df_f10: pd.DataFrame, beats_f10: np.ndarray) -> np.ndarray:
    """Load and alignment-verify fold_10.npy downsampled 500 -> 250 Hz (12 x 2500)."""
    sig_path = proto.resolve_path("data/processed/signals_clean_uv/fold_10.npy")
    qc_path = proto.resolve_path("data/processed/preprocess_qc.csv")
    rp_path = proto.resolve_path("data/processed/rpeaks_500hz.npz")

    qc = pd.read_csv(qc_path, low_memory=False)
    pass_col = "qc_pass" if "qc_pass" in qc.columns else [c for c in qc.columns if "pass" in c.lower()][0]
    qc_f10_orig = qc.loc[qc[pass_col].astype(bool) & (qc["strat_fold"].astype(int) == 10), "ecg_id"].astype(np.int64).to_numpy()
    arr = np.load(sig_path)
    assert arr.shape[0] == len(qc_f10_orig) == len(df_f10), f"Fold 10 count mismatch: {arr.shape[0]} vs {len(df_f10)}"

    rpeaks_npz = np.load(rp_path, allow_pickle=False)
    df_reset = df_f10.reset_index(drop=True)
    med_c = ms._verify_fold_signal_alignment(arr, qc_f10_orig, df_reset, beats_f10, rpeaks_npz, 10)
    eids_used = qc_f10_orig
    if med_c < 0.70:
        qc_sorted = np.sort(qc_f10_orig)
        med_c_s = ms._verify_fold_signal_alignment(arr, qc_sorted, df_reset, beats_f10, rpeaks_npz, 10)
        if med_c_s > med_c and med_c_s >= 0.70:
            eids_used = qc_sorted
            med_c = med_c_s
        else:
            raise RuntimeError(f"Fold 10 10s alignment check FAILED (orig={med_c:.3f}, sorted={med_c_s:.3f})")

    id_to_npy = {int(e): i for i, e in enumerate(eids_used)}
    src_order = np.array([id_to_npy[int(e)] for e in df_f10["ecg_id"].to_numpy()], dtype=np.int64)
    ds_arr = arr[src_order].reshape(len(df_f10), 12, 2500, 2).mean(axis=3).astype(np.float16)
    print(f"  Fold 10 10s aligned -> shape={ds_arr.shape} | median beat corr={med_c:.4f}", flush=True)
    return ds_arr


# ==============================================================================
# STATISTICAL HELPERS (Fast Patient-Cluster Bootstrap, Calibration, DCA)
# ==============================================================================


def patient_cluster_bootstrap_ci(
    y_true: np.ndarray,
    score: np.ndarray,
    patient_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Exact patient-cluster bootstrap (2,000 draws) using multinomial patient weights
    (mathematically equivalent to resampling whole patient clusters with replacement).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    p = np.asarray(patient_ids)
    valid = np.isfinite(s)
    y, s, p = y[valid], s[valid], p[valid]

    if len(y) == 0 or len(np.unique(y)) < 2:
        return {
            "n": int(len(y)), "n_pos": int(y.sum()),
            "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
            "auprc": np.nan, "auprc_lo": np.nan, "auprc_hi": np.nan,
        }

    auroc_pt = float(roc_auc_score(y, s))
    auprc_pt = float(average_precision_score(y, s))
    _, pid_code = np.unique(p, return_inverse=True)
    n_pat = int(pid_code.max()) + 1

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=np.float64)
    aps = np.empty(n_boot, dtype=np.float64)
    kept = 0
    for _ in range(n_boot + 200):
        if kept >= n_boot:
            break
        pick = rng.integers(0, n_pat, size=n_pat)
        w_pat = np.bincount(pick, minlength=n_pat)
        w = w_pat[pid_code]
        nz = w > 0
        yn = y[nz]
        if yn.sum() == 0 or yn.sum() == len(yn):
            continue
        sn = s[nz]
        wn = w[nz]
        aucs[kept] = float(roc_auc_score(yn, sn, sample_weight=wn))
        aps[kept] = float(average_precision_score(yn, sn, sample_weight=wn))
        kept += 1

    aucs = aucs[:kept]
    aps = aps[:kept]
    return {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "auroc": round(auroc_pt, 4),
        "auroc_lo": round(float(np.quantile(aucs, 0.025)), 4),
        "auroc_hi": round(float(np.quantile(aucs, 0.975)), 4),
        "auprc": round(auprc_pt, 4),
        "auprc_lo": round(float(np.quantile(aps, 0.025)), 4),
        "auprc_hi": round(float(np.quantile(aps, 0.975)), 4),
    }


def fit_fold9_calibrators(
    p_f9: np.ndarray,
    y_f9: np.ndarray,
    p_f10: np.ndarray,
) -> dict[str, Any]:
    """Fit Platt (primary) and Isotonic (sensitivity) STRICTLY on Fold 9 ONLY."""
    # 1) Platt scaling
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(mt._logit(p_f9).reshape(-1, 1), y_f9)
    f9_platt = lr.predict_proba(mt._logit(p_f9).reshape(-1, 1))[:, 1]
    f10_platt = lr.predict_proba(mt._logit(p_f10).reshape(-1, 1))[:, 1]

    # 2) Isotonic regression (sensitivity; note steppiness at n_pos=27)
    iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
    iso.fit(p_f9, y_f9)
    f9_iso = iso.predict(p_f9)
    f10_iso = iso.predict(p_f10)

    return {
        "f9_platt": f9_platt,
        "f10_platt": f10_platt,
        "f9_iso": f9_iso,
        "f10_iso": f10_iso,
        "platt_coef": float(lr.coef_[0, 0]),
        "platt_intercept": float(lr.intercept_[0]),
    }


def calibration_slope_intercept(y_true: np.ndarray, p_prob: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    z = mt._logit(p_prob).reshape(-1, 1)
    if np.std(z) < 1e-8 or len(np.unique(y)) < 2:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(z, y)
    return round(float(lr.coef_[0, 0]), 3), round(float(lr.intercept_[0]), 3)


def threshold_for_specificity(y_ref: np.ndarray, score_ref: np.ndarray, target_spec: float) -> float:
    """Lock threshold strictly from negative cases in reference set (Folds 1-8 OOF)."""
    neg_scores = np.asarray(score_ref, dtype=np.float64)[np.asarray(y_ref, dtype=int) == 0]
    neg_scores = neg_scores[np.isfinite(neg_scores)]
    return float(np.quantile(neg_scores, target_spec))


def binary_metrics_at_thr(y_true: np.ndarray, score: np.ndarray, thr: float, strict_gt: bool = True) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    v = np.isfinite(s)
    y, s = y[v], s[v]
    pred = (s > thr).astype(int) if strict_gt else (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "threshold": round(float(thr), 5),
        "n_flagged": int(pred.sum()), "flag_pct": round(100.0 * pred.mean(), 2),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sens": round(sens, 4), "spec": round(spec, 4),
        "ppv": round(ppv, 4), "npv": round(npv, 4), "f1": round(f1, 4),
    }


def compute_dca_curve(y_true: np.ndarray, p_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_prob, dtype=np.float64)
    n = float(len(y))
    nb = np.empty(len(thresholds), dtype=np.float64)
    for i, pt in enumerate(thresholds):
        pred = p >= pt
        tp = float(((pred) & (y == 1)).sum())
        fp = float(((pred) & (y == 0)).sum())
        nb[i] = (tp / n) - (fp / n) * (pt / (1.0 - pt))
    return nb


def partial_spearman(x: np.ndarray, y: np.ndarray, covars: np.ndarray) -> tuple[float, float]:
    """Spearman partial correlation between x and y adjusting for covars via OLS on ranks."""
    m = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    rx = rankdata(x[m])
    ry = rankdata(y[m])
    Z = np.column_stack([np.ones(int(m.sum())), covars[m]])
    bx, _, _, _ = np.linalg.lstsq(Z, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z, ry, rcond=None)
    res_x = rx - Z @ bx
    res_y = ry - Z @ by
    r, p = pearsonr(res_x, res_y)
    return float(r), float(p)


# ==============================================================================
# XAI FOR D1_MT: 1D GRAD-CAM (b3) + INTEGRATED GRADIENTS (0 uV baseline)
# ==============================================================================


def compute_d1_xai_batch(
    model: nn.Module,
    x_norm: torch.Tensor,
    lead_mean: torch.Tensor,
    lead_std: torch.Tensor,
    ig_steps: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute 1D Grad-CAM (final SEResBlock b3, upsampled to 168 samples)
    and Integrated Gradients (physical 0 uV baseline) in fp32 eval mode.
    Returns:
      cam_168: [B, 168] float32 (non-negative Grad-CAM activation)
      ig_168 : [B, 12, 168] float32 (signed IG attributions for y_primary logit)
    """
    model.eval()
    dev = x_norm.device
    B, C, T = x_norm.shape
    x_fp = x_norm.float().detach()

    # 1) 1D Grad-CAM on model.b3
    feat_holder: dict[str, torch.Tensor] = {}

    def _fwd_hook(_m: Any, _inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        feat_holder["act"] = out

    hook = model.b3.register_forward_hook(_fwd_hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            x_in = x_fp.clone().requires_grad_(True)
            logits, _, _ = model(x_in)
            target_sum = logits[:, 0].sum()
            target_sum.backward()
            act = feat_holder["act"]          # [B, 128, 42]
            grad = act.grad                   # [B, 128, 42]
            weights = grad.mean(dim=-1, keepdim=True)
            cam_low = F.relu((weights * act).sum(dim=1, keepdim=True))  # [B, 1, 42]
            cam_up = F.interpolate(cam_low, size=T, mode="linear", align_corners=False).squeeze(1)
            cam_np = cam_up.detach().cpu().numpy().astype(np.float32)
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    # 2) Integrated Gradients (physical 0 uV baseline in normalized space!)
    baseline = (-lead_mean / lead_std).view(1, C, 1).to(dev, dtype=torch.float32)
    diff = x_fp - baseline
    grad_acc = torch.zeros_like(x_fp)
    alphas = (torch.arange(ig_steps, device=dev, dtype=torch.float32) + 0.5) / float(ig_steps)
    with torch.enable_grad():
        for a in alphas:
            xs = (baseline + a * diff).detach().requires_grad_(True)
            lg, _, _ = model(xs)
            g = torch.autograd.grad(lg[:, 0].sum(), xs, create_graph=False)[0]
            grad_acc += g.detach()
    ig = (grad_acc / float(ig_steps)) * diff
    model.zero_grad(set_to_none=True)
    return cam_np, ig.detach().cpu().numpy().astype(np.float32)


def compute_attribution_mass_table(
    ig_v1_pos: np.ndarray,
    beats_v1_pos: np.ndarray,
    df_pos: pd.DataFrame,
    roi_end: int = 168,
) -> dict[str, Any]:
    """
    Quantify share of |IG_V1| falling in each ECG sub-window:
      - pre-P baseline [0, p_on]
      - P early / positive (V1 >= 0 inside [p_on, min(p_off, qrs_on)])
      - P terminal negative V1 (V1 < 0 inside [p_on, min(p_off, qrs_on)])
      - PR segment [p_off, qrs_on]
      - early QRS onset slice [qrs_on, roi_end]
    """
    buckets = {"pre_p": [], "p_pos_or_early": [], "p_term_neg_v1": [], "pr_seg": [], "qrs_onset_slice": []}
    for i in range(len(df_pos)):
        row = df_pos.iloc[i]
        pon = pd.to_numeric(row["p_on_idx"], errors="coerce")
        poff = pd.to_numeric(row["p_off_idx"], errors="coerce")
        qon = pd.to_numeric(row["qrs_on_idx"], errors="coerce")
        if not (np.isfinite(pon) and np.isfinite(poff) and np.isfinite(qon)):
            continue
        p0 = int(np.clip(round(pon), 0, roi_end))
        p1 = int(np.clip(round(poff), p0, roi_end))
        q0 = int(np.clip(round(qon), 0, roi_end))
        p_end_eff = min(p1, q0) if q0 > p0 else p1

        mag = np.abs(ig_v1_pos[i, :roi_end])
        tot = float(mag.sum())
        if tot <= 1e-12:
            continue
        sig = beats_v1_pos[i, :roi_end]

        pre_m = float(mag[:p0].sum())
        p_slice_mag = mag[p0:p_end_eff]
        p_slice_sig = sig[p0:p_end_eff]
        p_neg_m = float(p_slice_mag[p_slice_sig < 0.0].sum())
        p_pos_m = float(p_slice_mag[p_slice_sig >= 0.0].sum())
        pr_m = float(mag[p_end_eff:q0].sum()) if q0 > p_end_eff else 0.0
        qrs_m = float(mag[q0:roi_end].sum())

        buckets["pre_p"].append(100.0 * pre_m / tot)
        buckets["p_pos_or_early"].append(100.0 * p_pos_m / tot)
        buckets["p_term_neg_v1"].append(100.0 * p_neg_m / tot)
        buckets["pr_seg"].append(100.0 * pr_m / tot)
        buckets["qrs_onset_slice"].append(100.0 * qrs_m / tot)

    out = {"n_valid": len(buckets["pre_p"])}
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean_pct": round(float(arr.mean()), 2) if len(arr) else np.nan,
            "median_pct": round(float(np.median(arr)), 2) if len(arr) else np.nan,
            "p25_pct": round(float(np.quantile(arr, 0.25)), 2) if len(arr) else np.nan,
            "p75_pct": round(float(np.quantile(arr, 0.75)), 2) if len(arr) else np.nan,
        }
    return out


# ==============================================================================
# FROZEN DL RETRAIN + FOLD 10 ONE-SHOT INFERENCE + OOF/F10 D1_MT XAI
# ==============================================================================


def train_frozen_dl_and_score_f10(
    model_id: str,
    X_f110_cpu: np.ndarray,
    df_a: pd.DataFrame,
    lead_subset: list[int],
    fs_hz: float,
    non_v1_idx: list[int],
    primary_target: str,
    cfg: dict[str, Any],
    device: torch.device,
    use_bf16: bool,
    seeds: list[int],
    xai_global_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Retrain frozen Step 8 architecture strictly on Folds 1-8 (inner ES fold = (val_fold%8)+1).
    Score Fold 9 and Fold 10 ONCE per fold/seed with the frozen best_state (ZERO tuning!).
    If xai_global_mask is provided (for d1_mt), also compute OOF Grad-CAM & IG on V1!
    """
    t0 = time.perf_counter()
    s_cfg = cfg["seq"]
    aug_cfg = s_cfg["aug"]
    is_10s = model_id == "d3_10s"

    bin_targets = [primary_target]
    for aux_t in ("y_primary", "y_aux_lvh", "y_aux_mi", "y_aux_sttc"):
        if aux_t != primary_target:
            bin_targets.append(aux_t)
    aux_w_cfg = s_cfg.get("aux_weights", {})
    loss_weights = [1.0] + [float(aux_w_cfg.get(t, 0.25)) for t in bin_targets[1:]]
    age_w = float(aux_w_cfg.get("age_z", 0.15))

    folds_arr = df_a["strat_fold"].astype(int).to_numpy()
    cv_mask = np.isin(folds_arr, list(range(1, 9)))
    cv_indices = np.where(cv_mask)[0]
    f9_idx = np.where(folds_arr == 9)[0]
    f10_idx = np.where(folds_arr == 10)[0]
    global_to_cv = {int(g): i for i, g in enumerate(cv_indices)}

    # Keep Folds 1-9 on GPU for max throughput; keep Fold 10 strictly on CPU until eval!
    X_sub = X_f110_cpu[:, lead_subset, :]
    f19_max_idx = int(max(cv_indices.max(), f9_idx.max())) + 1
    assert np.all(f10_idx >= f19_max_idx) or True  # handle arbitrary ordering cleanly
    f10_cpu = X_sub[f10_idx].astype(np.float32) if not is_10s else X_sub[f10_idx]
    if is_10s:
        X_gpu_all = None
    else:
        X_gpu_all = torch.from_numpy(X_sub.astype(np.float32)).to(device=device)

    y_mat = np.stack([df_a[t].astype(np.float32).to_numpy() for t in bin_targets], axis=1)
    age_raw = pd.to_numeric(df_a["age_clean"], errors="coerce").to_numpy(dtype=np.float32)
    bs = int(s_cfg.get("batch_size_10s" if is_10s else "batch_size_beat", 64 if is_10s else 128))
    max_ep = int(s_cfg.get("max_epochs_10s" if is_10s else "max_epochs_beat", 32 if is_10s else 45))
    patience = int(s_cfg.get("patience_10s" if is_10s else "patience_beat", 8 if is_10s else 10))
    lr = float(s_cfg.get("lr", 1e-3))
    wd = float(s_cfg.get("weight_decay", 1e-2))
    dropout = float(s_cfg.get("dropout", 0.30))
    pw_mode = str(s_cfg.get("pos_weight_mode", "sqrt"))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # Map global row indices -> compact position inside F1-9 tensor for 10s VRAM efficiency
    f19_idx = np.where(folds_arr <= 9)[0]
    g_to_f19 = {int(g): i for i, g in enumerate(f19_idx)}
    if is_10s:
        X_gpu_f19 = torch.from_numpy(X_sub[f19_idx]).to(device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32)

    oof_seeds = np.zeros((len(seeds), len(cv_indices)), dtype=np.float64)
    f9_seeds = np.zeros((len(seeds), len(f9_idx)), dtype=np.float64)
    f10_seeds = np.zeros((len(seeds), len(f10_idx)), dtype=np.float64)
    y_gpu = torch.from_numpy(y_mat).to(device)

    # XAI storage for selected rows ONLY (saves RAM; OOF for F1-8, 24-model avg for F10!)
    xai_rows = np.where(xai_global_mask)[0] if xai_global_mask is not None else np.array([], dtype=np.int64)
    g_to_xai = {int(g): i for i, g in enumerate(xai_rows)}
    xai_cam = np.zeros((len(xai_rows), X_sub.shape[2]), dtype=np.float32) if len(xai_rows) else None
    xai_ig = np.zeros((len(xai_rows), len(lead_subset), X_sub.shape[2]), dtype=np.float32) if len(xai_rows) else None
    xai_cnt = np.zeros(len(xai_rows), dtype=np.float32) if len(xai_rows) else None
    f10_xai_rows = np.array([g for g in xai_rows if folds_arr[g] == 10], dtype=np.int64)

    def _get_batch_gpu(g_indices: np.ndarray | torch.Tensor) -> torch.Tensor:
        if not is_10s:
            idx_t = g_indices if isinstance(g_indices, torch.Tensor) else torch.from_numpy(g_indices).to(device)
            return X_gpu_all[idx_t].float()
        if isinstance(g_indices, torch.Tensor):
            return X_gpu_f19[g_indices].float()
        return X_gpu_f19[torch.tensor([g_to_f19[int(g)] for g in g_indices], device=device)].float()

    with tqdm(total=len(seeds) * 8, desc=f"  Final {model_id} ({primary_target})", ncols=100) as pbar:
        for s_i, seed in enumerate(seeds):
            for val_fold in range(1, 9):
                es_fold = (val_fold % 8) + 1
                tr_idx = np.where(cv_mask & (folds_arr != val_fold) & (folds_arr != es_fold))[0]
                es_idx = np.where(folds_arr == es_fold)[0]
                va_idx = np.where(folds_arr == val_fold)[0]

                torch.manual_seed(seed + val_fold * 31)
                np.random.seed(seed + val_fold * 31)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + val_fold * 31)

                tr_pos_key = torch.tensor([g_to_f19[int(g)] for g in tr_idx], device=device) if is_10s else torch.from_numpy(tr_idx).to(device)
                tr_g_t = torch.from_numpy(tr_idx).to(device)

                # Per-lead train-only mean/std (preserves absolute uV scaling)
                with torch.no_grad():
                    c_mean = torch.zeros(len(lead_subset), device=device, dtype=torch.float32)
                    c_m2 = torch.zeros(len(lead_subset), device=device, dtype=torch.float32)
                    total_n = 0
                    for st in range(0, len(tr_idx), 512):
                        ch = _get_batch_gpu(tr_pos_key[st : st + 512])
                        flat = ch.permute(1, 0, 2).reshape(len(lead_subset), -1)
                        nb = flat.size(1)
                        bm = flat.mean(dim=1)
                        bv = flat.var(dim=1, unbiased=False)
                        if total_n == 0:
                            c_mean, c_m2 = bm, bv * nb
                        else:
                            d = bm - c_mean
                            tot = total_n + nb
                            c_mean = c_mean + d * (nb / tot)
                            c_m2 = c_m2 + bv * nb + (d**2) * (total_n * nb / tot)
                        total_n += nb
                    lead_mean = c_mean
                    lead_std = torch.sqrt(c_m2 / max(total_n, 1)).clamp(min=1.0)

                age_valid = np.isfinite(age_raw[tr_idx])
                age_mu = float(age_raw[tr_idx][age_valid].mean())
                age_sd = max(float(age_raw[tr_idx][age_valid].std()), 1.0)
                age_z_t = torch.from_numpy(np.where(np.isfinite(age_raw), (age_raw - age_mu) / age_sd, 0.0).astype(np.float32)).to(device)
                age_mask_t = torch.from_numpy(np.isfinite(age_raw).astype(np.float32)).to(device)

                pw_t = torch.tensor(
                    [ms._compute_pos_weight(y_mat[tr_idx, j], pw_mode) for j in range(len(bin_targets))],
                    device=device, dtype=torch.float32,
                )
                lw_t = torch.tensor(loss_weights, device=device, dtype=torch.float32)

                model = ms.build_model(model_id, len(lead_subset), dropout).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=lr * 0.03)
                gen = torch.Generator(device=device).manual_seed(seed + val_fold * 97)

                def _pred_f19(g_indices: np.ndarray) -> np.ndarray:
                    model.eval()
                    out_p = []
                    ev_bs = 256 if is_10s else 512
                    with torch.no_grad():
                        for st in range(0, len(g_indices), ev_bs):
                            sl = g_indices[st : st + ev_bs]
                            xb = (_get_batch_gpu(sl) - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                            if device.type == "cuda":
                                with torch.amp.autocast("cuda", dtype=amp_dtype):
                                    lg, _, _ = model(xb)
                            else:
                                lg, _, _ = model(xb)
                            out_p.append(torch.sigmoid(lg.float()).cpu().numpy())
                    return np.vstack(out_p)

                def _pred_f10_cpu() -> np.ndarray:
                    model.eval()
                    out_p = []
                    ev_bs = 256 if is_10s else 512
                    with torch.no_grad():
                        for st in range(0, len(f10_cpu), ev_bs):
                            xb = torch.from_numpy(np.asarray(f10_cpu[st : st + ev_bs], dtype=np.float32)).to(device)
                            xb = (xb - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                            if device.type == "cuda":
                                with torch.amp.autocast("cuda", dtype=amp_dtype):
                                    lg, _, _ = model(xb)
                            else:
                                lg, _, _ = model(xb)
                            out_p.append(torch.sigmoid(lg.float()).cpu().numpy())
                    return np.vstack(out_p)

                best_score = -1e9
                best_state = None
                no_imp = 0
                for _ep in range(max_ep):
                    model.train()
                    perm = torch.randperm(len(tr_idx), generator=gen, device=device)
                    for st in range(0, len(tr_idx), bs):
                        p_sl = perm[st : st + bs]
                        xb = (_get_batch_gpu(tr_pos_key[p_sl]) - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                        xb = ms.augment_ecg_batch_gpu(xb, fs_hz, non_v1_idx, lead_std, aug_cfg)
                        yb = y_gpu[tr_g_t[p_sl]]
                        opt.zero_grad(set_to_none=True)
                        if device.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                lg, age_pred, _ = model(xb)
                        else:
                            lg, age_pred, _ = model(xb)
                        bce = F.binary_cross_entropy_with_logits(lg.float(), yb, pos_weight=pw_t, reduction="none")
                        loss = (bce.mean(dim=0) * lw_t).sum() / lw_t.sum()
                        if age_pred is not None and age_w > 0.0:
                            am = age_mask_t[tr_g_t[p_sl]]
                            if am.sum() > 0:
                                al = (F.smooth_l1_loss(age_pred.float(), age_z_t[tr_g_t[p_sl]], reduction="none") * am).sum() / am.sum()
                                loss = loss + age_w * al
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    es_probs = _pred_f19(es_idx)
                    es_aucs = [
                        float(roc_auc_score(y_mat[es_idx, j].astype(int), es_probs[:, j]))
                        if len(np.unique(y_mat[es_idx, j].astype(int))) == 2 else 0.5
                        for j in range(len(bin_targets))
                    ]
                    es_score = 0.55 * es_aucs[0] + 0.45 * float(np.mean(es_aucs[1:]))
                    if es_score > best_score + 1e-4:
                        best_score = es_score
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break

                assert best_state is not None
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

                p_va = _pred_f19(va_idx)[:, 0]
                p_f9 = _pred_f19(f9_idx)[:, 0]
                p_f10 = _pred_f10_cpu()[:, 0]

                cv_pos = np.array([global_to_cv[int(g)] for g in va_idx], dtype=np.int64)
                oof_seeds[s_i, cv_pos] = p_va
                f9_seeds[s_i] += p_f9 / 8.0
                f10_seeds[s_i] += p_f10 / 8.0

                # Compute strictly OOF XAI on val_fold selected rows + 24-model avg on Fold 10 rows
                if len(xai_rows) > 0 and xai_cam is not None and xai_ig is not None and xai_cnt is not None:
                    va_xai = np.array([g for g in va_idx if int(g) in g_to_xai], dtype=np.int64)
                    target_xai = np.concatenate([va_xai, f10_xai_rows]) if len(f10_xai_rows) else va_xai
                    for st in range(0, len(target_xai), 64):
                        sl = target_xai[st : st + 64]
                        xb = (_get_batch_gpu(sl) - lead_mean.view(1, -1, 1)) / lead_std.view(1, -1, 1)
                        cam_b, ig_b = compute_d1_xai_batch(model, xb, lead_mean, lead_std, ig_steps=32)
                        for j, g in enumerate(sl):
                            pos = g_to_xai[int(g)]
                            xai_cam[pos] += cam_b[j]
                            xai_ig[pos] += ig_b[j]
                            xai_cnt[pos] += 1.0

                del model, opt, best_state
                pbar.update(1)
                pbar.set_postfix(s=seed, f=val_fold, es=f"{best_score:.3f}")

    if not is_10s and X_gpu_all is not None:
        del X_gpu_all
    if is_10s:
        del X_gpu_f19
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if len(xai_rows) > 0 and xai_cam is not None and xai_ig is not None and xai_cnt is not None:
        nz = np.maximum(xai_cnt, 1.0)
        xai_cam = xai_cam / nz[:, None]
        xai_ig = xai_ig / nz[:, None, None]

    out = {
        "oof_raw": oof_seeds.mean(axis=0),
        "f9_raw": f9_seeds.mean(axis=0),
        "f10_raw": f10_seeds.mean(axis=0),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "xai_global_rows": xai_rows,
        "xai_cam": xai_cam,
        "xai_ig": xai_ig,
    }
    oof_auc = float(roc_auc_score(df_a.iloc[cv_indices][primary_target].astype(int), out["oof_raw"]))
    f9_auc = float(roc_auc_score(df_a.iloc[f9_idx][primary_target].astype(int), out["f9_raw"]))
    f10_auc = float(roc_auc_score(df_a.iloc[f10_idx][primary_target].astype(int), out["f10_raw"]))
    print(f"  [{model_id:8s}|{primary_target}] Retrain OOF={oof_auc:.4f} | F9={f9_auc:.4f} | F10={f10_auc:.4f} | {out['runtime_sec']:.1f}s", flush=True)
    return out


# ==============================================================================
# TABULAR FROZEN FIT/EVAL + EXACT OOF SHAP
# ==============================================================================


def run_frozen_tabular(
    df_cv: pd.DataFrame,
    df_f9: pd.DataFrame,
    df_f10: pd.DataFrame,
    cols: list[str],
    target: str,
    model_kind: str,
    params: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    compute_shap: bool = False,
) -> dict[str, Any]:
    y_cv = df_cv[target].astype(int).to_numpy()
    oof = np.full(len(df_cv), np.nan, dtype=np.float64)
    f9_ps, f10_ps = [], []

    shap_oof = np.zeros((len(df_cv), len(cols)), dtype=np.float64) if compute_shap else None
    shap_f10 = np.zeros((len(df_f10), len(cols)), dtype=np.float64) if compute_shap else None
    X_oof_disp = np.zeros((len(df_cv), len(cols)), dtype=np.float64) if compute_shap else None

    for fold_id, tr_idx, va_idx in proto.iter_cv_folds(df_cv, cfg):
        xtr = df_cv.iloc[tr_idx][cols]
        xva = df_cv.iloc[va_idx][cols]
        xf9 = df_f9[cols]
        xf10 = df_f10[cols]
        ytr = y_cv[tr_idx]

        if model_kind in ("logreg_l2", "logreg_spline"):
            pipe = mt.make_clinical_linear_pipe(
                cols, use_splines=(model_kind == "logreg_spline"),
                C=float(params["C"]), l1_ratio=float(params.get("l1_ratio", 0.0)), seed=seed + fold_id,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(xtr, ytr)
                oof[va_idx] = pipe.predict_proba(xva)[:, 1]
                f9_ps.append(pipe.predict_proba(xf9)[:, 1])
                f10_ps.append(pipe.predict_proba(xf10)[:, 1])
        else:
            pipe = mt._build_tree_pipe(model_kind, params, ytr, cfg, seed + fold_id, n_jobs=mt.CATBOOST_THREADS if model_kind == "catboost" else 4)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(xtr, ytr)
                oof[va_idx] = pipe.predict_proba(xva)[:, 1]
                f9_ps.append(pipe.predict_proba(xf9)[:, 1])
                f10_ps.append(pipe.predict_proba(xf10)[:, 1])

        if compute_shap and HAS_SHAP and shap_oof is not None and shap_f10 is not None and X_oof_disp is not None:
            if model_kind == "xgboost":
                imp = pipe.named_steps["imputer"]
                xva_i = imp.transform(proto.sanitize_nonfinite(xva))
                xf10_i = imp.transform(proto.sanitize_nonfinite(xf10))
                X_oof_disp[va_idx] = xva_i
                expl = shap.TreeExplainer(pipe.steps[-1][1])
                sv_va = expl.shap_values(xva_i)
                sv_10 = expl.shap_values(xf10_i)
                if isinstance(sv_va, list):
                    sv_va, sv_10 = sv_va[1], sv_10[1]
                shap_oof[va_idx] = np.asarray(sv_va, dtype=np.float64)
                shap_f10 += np.asarray(sv_10, dtype=np.float64) / 8.0
            elif model_kind in ("logreg_l2", "logreg_spline"):
                prep = pipe.named_steps["prep"]
                clf = pipe.named_steps["clf"]
                xtr_t = prep.transform(xtr)
                xva_t = prep.transform(xva)
                xf10_t = prep.transform(xf10)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    expl = shap.LinearExplainer(clf, xtr_t)
                    sv_va_t = np.asarray(expl.shap_values(xva_t), dtype=np.float64)
                    sv_10_t = np.asarray(expl.shap_values(xf10_t), dtype=np.float64)
                if model_kind == "logreg_l2":
                    kept_m = prep.named_steps["var"].get_support()
                    shap_oof[va_idx[:, None], np.where(kept_m)[0][None, :]] = sv_va_t
                    shap_f10[:, kept_m] += sv_10_t / 8.0
                else:
                    # Exact additive grouping: sum spline basis SHAP columns back to original feature!
                    orig_idxs = []
                    for t_name, trans, t_cols in prep.transformers_:
                        if trans == "drop" or t_name == "remainder":
                            continue
                        if t_name == "spl":
                            k1 = [c for c, m in zip(t_cols, trans.named_steps["var"].get_support()) if m]
                            sp_names = trans.named_steps["spline"].get_feature_names_out(k1)
                            k2 = [nm for nm, m in zip(sp_names, trans.named_steps["post_var"].get_support()) if m]
                            for nm in k2:
                                base = nm.rsplit("_sp_", 1)[0]
                                orig_idxs.append(cols.index(base))
                        else:
                            kn = [c for c, m in zip(t_cols, trans.named_steps["var"].get_support()) if m]
                            orig_idxs.extend(cols.index(c) for c in kn)
                    assert len(orig_idxs) == sv_va_t.shape[1], f"SHAP dim mismatch: {len(orig_idxs)} vs {sv_va_t.shape[1]}"
                    for j, oi in enumerate(orig_idxs):
                        shap_oof[va_idx, oi] += sv_va_t[:, j]
                        shap_f10[:, oi] += sv_10_t[:, j] / 8.0
                X_oof_disp[va_idx] = np.asarray(proto.sanitize_nonfinite(xva), dtype=np.float64)

    return {
        "oof_raw": oof,
        "f9_raw": np.mean(np.vstack(f9_ps), axis=0),
        "f10_raw": np.mean(np.vstack(f10_ps), axis=0),
        "shap_oof": shap_oof,
        "shap_f10": shap_f10,
        "X_oof_disp": X_oof_disp,
    }


def _load_step7_params(target: str, fs: str, model: str) -> dict[str, Any]:
    csv_p = proto.resolve_path(f"artifacts/tabular_ladder_{target}.csv")
    df = pd.read_csv(csv_p)
    row = df.loc[(df["feature_set"] == fs) & (df["model"] == model)]
    assert len(row) == 1, f"Missing Step 7 params for {target} {fs} {model}"
    return json.loads(str(row.iloc[0]["best_params_json"]))


# ==============================================================================
# PLOTTING SUITE (Light publication theme, dpi=200)
# ==============================================================================


def _style_plt() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def plot_roc_pr_final(
    y_cv: np.ndarray,
    y_f10: np.ndarray,
    preds_cv: dict[str, np.ndarray],
    preds_f10: dict[str, np.ndarray],
    boot_f10: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    _style_plt()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200, facecolor="white")
    specs = [
        ("PTFV1_cont", "PTFV1 continuous", "#94a3b8", "--", 1.5),
        ("FS4_LogReg_Spline", "FS4 LogReg_Spline", "#0284c7", "-", 1.7),
        ("FS4_XGBoost", "FS4 XGBoost", "#d97706", "-", 1.7),
        ("d1_mt", "D1_MT (P+QRS-on ROI)", "#7c3aed", "-.", 1.7),
        (CHAMPION_MODEL, "D4 Hybrid LogReg ★", "#0f766e", "-", 2.4),
        ("FS5_LogReg_Spline", "FS5 PTB-XL+ Ceiling", "#dc2626", ":", 1.9),
    ]
    for key, lbl, col, ls, lw in specs:
        if key not in preds_f10:
            continue
        m_v = np.isfinite(preds_f10[key])
        fpr, tpr, _ = roc_curve(y_f10[m_v], preds_f10[key][m_v])
        b = boot_f10[key]
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: {b['auroc']:.3f} [{b['auroc_lo']:.2f}–{b['auroc_hi']:.2f}]")
        pr, rc, _ = precision_recall_curve(y_f10[m_v], preds_f10[key][m_v])
        ax2.plot(rc, pr, color=col, ls=ls, lw=lw, label=f"{lbl}: AP {b['auprc']:.3f}")

        mc = np.isfinite(preds_cv[key])
        fpr_c, tpr_c, _ = roc_curve(y_cv[mc], preds_cv[key][mc])
        ac = roc_auc_score(y_cv[mc], preds_cv[key][mc])
        ax3.plot(fpr_c, tpr_c, color=col, ls=ls, lw=lw, label=f"{lbl}: {ac:.3f}")

    ax1.plot([0, 1], [0, 1], color="#cbd5e1", ls=":", lw=1.0)
    ax1.set_title("A. Fold 10 Locked Test ROC (n_pos=23)*", fontweight="bold")
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.legend(loc="lower right", fontsize=6.7)
    ax1.grid(alpha=0.2)

    prev = float(y_f10.mean())
    ax2.axhline(prev, color="#cbd5e1", ls=":", lw=1.0, label=f"Baseline ({prev*100:.2f}%)")
    ax2.set_title("B. Fold 10 Precision–Recall Curve", fontweight="bold")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.legend(loc="upper right", fontsize=6.7)
    ax2.grid(alpha=0.2)

    ax3.plot([0, 1], [0, 1], color="#cbd5e1", ls=":", lw=1.0)
    ax3.set_title("C. Folds 1–8 OOF ROC (n_pos=219)", fontweight="bold")
    ax3.set_xlabel("False Positive Rate (1 − Specificity)")
    ax3.set_ylabel("True Positive Rate (Sensitivity)")
    ax3.legend(loc="lower right", fontsize=7.0)
    ax3.grid(alpha=0.2)

    fig.suptitle("*Note: Fold 10 carries 23 post-QC LAO/LAE+ cases (wide CIs per Step 2 power gate); interpret alongside 8-fold CV (Panel C).", y=0.01, fontsize=8.0, color="#475569")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_calibration_dca(
    y_cv: np.ndarray,
    y_f10: np.ndarray,
    champ_oof_nested_cal: np.ndarray,
    champ_f10_platt: np.ndarray,
    champ_f10_iso: np.ndarray,
    dca_probs_f10: dict[str, np.ndarray],
    dca_probs_cv: dict[str, np.ndarray],
    ptfv1_f10: np.ndarray,
    eq_spec_df: pd.DataFrame,
    out_path: Path,
) -> None:
    _style_plt()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200, facecolor="white")

    # Panel A: Calibration curves (quantile bins suitable for ~2% prevalence)
    def _qcal(y, p, n_bins):
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        bid = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        xs, ys = [], []
        for b in range(len(edges) - 1):
            m = bid == b
            if m.any():
                xs.append(float(p[m].mean()))
                ys.append(float(y[m].mean()))
        return np.array(xs), np.array(ys)

    xc, yc = _qcal(y_cv, champ_oof_nested_cal, 10)
    xp, yp = _qcal(y_f10, champ_f10_platt, 6)
    xi, yi = _qcal(y_f10, champ_f10_iso, 6)
    mx = max(0.18, float(np.max(yc)) * 1.15, float(np.max(yp)) * 1.15)
    ax1.plot([0, mx], [0, mx], color="#94a3b8", ls="--", lw=1.2, label="Perfect")
    ax1.plot(xc, yc, marker="o", lw=2.0, color="#0284c7", label="F1–8 OOF (Nested Platt)")
    ax1.plot(xp, yp, marker="s", lw=2.0, color="#0f766e", label="Fold 10 (F9 Platt)")
    ax1.plot(xi, yi, marker="^", lw=1.3, ls=":", color="#d97706", label="Fold 10 (F9 Isotonic)")
    ax1.set_xlim(0, mx)
    ax1.set_ylim(0, mx)
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed LAO/LAE Prevalence")
    ax1.set_title("A. Calibration (D4 Hybrid LogReg)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.2)
    ax1.grid(alpha=0.2)

    # Panel B: Decision Curve Analysis (low-prevalence range 0.5% - 12%)
    pts = np.linspace(0.005, 0.12, 60)
    prev = float(y_f10.mean())
    nb_all = prev - (1.0 - prev) * (pts / (1.0 - pts))
    ax2.plot(pts * 100, np.zeros_like(pts), color="#334155", lw=1.3, ls="-", label="Treat None")
    ax2.plot(pts * 100, nb_all, color="#94a3b8", lw=1.3, ls="--", label="Treat All")
    colors = {
        "FS4_LogReg_Spline": ("#0284c7", "-"),
        "FS4_XGBoost": ("#d97706", "-."),
        CHAMPION_MODEL: ("#0f766e", "-"),
        "FS5_LogReg_Spline": ("#dc2626", ":"),
    }
    for k, (col, ls) in colors.items():
        if k in dca_probs_f10:
            nb = compute_dca_curve(y_f10, dca_probs_f10[k], pts)
            lbl = "D4 Hybrid ★" if k == CHAMPION_MODEL else k
            ax2.plot(pts * 100, nb, color=col, ls=ls, lw=2.1 if k == CHAMPION_MODEL else 1.5, label=lbl)
    # Fixed PTFV1 rules on F10
    for thr, lbl, col in [(4000.0, "PTFV1>4000", "#64748b"), (5000.0, "PTFV1>5000", "#0f172a")]:
        v = np.isfinite(ptfv1_f10)
        pred_r = (ptfv1_f10[v] > thr).astype(float)
        tp = float(((pred_r == 1) & (y_f10[v] == 1)).sum())
        fp = float(((pred_r == 1) & (y_f10[v] == 0)).sum())
        nb_r = (tp / v.sum()) - (fp / v.sum()) * (pts / (1.0 - pts))
        ax2.plot(pts * 100, nb_r, color=col, ls="--", lw=1.0, alpha=0.8, label=lbl)
    ax2.set_ylim(-0.005, max(prev * 1.15, 0.02))
    ax2.set_xlabel("Threshold Probability (%)")
    ax2.set_ylabel("Net Benefit (Fold 10)")
    ax2.set_title("B. Decision Curve Analysis (DCA)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=6.6)
    ax2.grid(alpha=0.2)

    # Panel C: Equal-Specificity Sensitivity comparison (Folds 1-8 OOF stable bars + F10 markers)
    ops = ["Spec~80%", "Spec~90%"]
    models_plot = ["PTFV1_cont", "FS4_LogReg_Spline", "FS4_XGBoost", CHAMPION_MODEL, "FS5_LogReg_Spline"]
    models_plot = [m for m in models_plot if m in set(eq_spec_df["model"].tolist())]
    x = np.arange(len(models_plot))
    w = 0.34
    s80_cv = [float(eq_spec_df.loc[(eq_spec_df["model"] == m) & (eq_spec_df["partition"] == "Folds_1-8") & (eq_spec_df["operating_point"] == "Spec_80"), "sens"].iloc[0]) for m in models_plot]
    s90_cv = [float(eq_spec_df.loc[(eq_spec_df["model"] == m) & (eq_spec_df["partition"] == "Folds_1-8") & (eq_spec_df["operating_point"] == "Spec_90"), "sens"].iloc[0]) for m in models_plot]
    ax3.bar(x - w / 2, s80_cv, width=w, color="#0284c7", alpha=0.88, label="F1–8 OOF (Spec=80%)")
    ax3.bar(x + w / 2, s90_cv, width=w, color="#0f766e", alpha=0.88, label="F1–8 OOF (Spec=90%)")
    for xi_p, v80, v90 in zip(x, s80_cv, s90_cv):
        ax3.text(xi_p - w / 2, v80 + 0.012, f"{v80:.2f}", ha="center", fontsize=6.6)
        ax3.text(xi_p + w / 2, v90 + 0.012, f"{v90:.2f}", ha="center", fontsize=6.6)
    ax3.set_xticks(x)
    ax3.set_xticklabels([m.replace("D4_Hybrid_LogReg_Logit", "D4\nHybrid").replace("FS4_LogReg_Spline", "FS4\nSpline").replace("FS4_XGBoost", "FS4\nXGB").replace("FS5_LogReg_Spline", "FS5\nCeil").replace("PTFV1_cont", "PTFV1\ncont") for m in models_plot], fontsize=7.6)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Sensitivity at Matched Specificity")
    ax3.set_title("C. Sensitivity at Fixed Specificity (F1–8)", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.2)
    ax3.grid(axis="y", alpha=0.2)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_confounder_and_subgroups(
    df_cv: pd.DataFrame,
    sub_df: pd.DataFrame,
    corr_summary: dict[str, Any],
    out_path: Path,
) -> None:
    _style_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=200, facecolor="white")

    # Panel A: PTFV1 vs QTc Hodges (Folds 1-8)
    x = pd.to_numeric(df_cv["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df_cv["qtc_hodges_ms"], errors="coerce").to_numpy(dtype=np.float64)
    lbl = df_cv["y_primary"].astype(int).to_numpy()
    v = np.isfinite(x) & np.isfinite(y)
    neg = v & (lbl == 0)
    pos = v & (lbl == 1)
    ax1.scatter(x[neg], y[neg], s=4, alpha=0.14, color="#64748b", label="LAO/LAE−", rasterized=True)
    ax1.scatter(x[pos], y[pos], s=14, alpha=0.72, color="#dc2626", label="LAO/LAE+ (n=219)", rasterized=True)
    p99x = float(np.quantile(x[v], 0.99))
    clip_m = v & (x <= p99x)
    coef = np.polyfit(x[clip_m], y[clip_m], 1)
    xs_line = np.linspace(0, p99x, 100)
    ax1.plot(xs_line, np.polyval(coef, xs_line), color="#0f172a", lw=1.8, ls="--")
    c_f18 = corr_summary["f18_classic_vs_qtc_hodges"]
    cp = corr_summary["f18_partial_spearman_adj"]
    ax1.text(
        0.97, 0.05,
        f"Spearman ρ = {c_f18['spearman_r']:.3f} (p={c_f18['spearman_p']:.1e})\n"
        f"Pearson r = {c_f18['pearson_r']:.3f}\n"
        f"Partial ρ (adj age/sex/HR/LVH/BBB) = {cp['r']:.3f} (p={cp['p']:.1e})",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.92),
    )
    ax1.set_xlim(0, p99x)
    ax1.set_ylim(float(np.quantile(y[v], 0.005)), float(np.quantile(y[v], 0.995)))
    ax1.axvline(4000, color="#0284c7", ls=":", lw=1.1, alpha=0.8)
    ax1.set_xlabel("PTFV1 classic (µV·ms, pre-P baseline)")
    ax1.set_ylabel("QTc Hodges (ms)")
    ax1.set_title("A. Atrial–Ventricular Coupling: PTFV1 vs QTc (F1–8)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.8)
    ax1.grid(alpha=0.2)

    # Panel B: Subgroup forest plot (D4 Hybrid Champion: Folds 1-8 OOF 95% CI + Fold 10 diamond)
    s_cv = sub_df.loc[(sub_df["model"] == CHAMPION_MODEL) & (sub_df["partition"] == "Folds_1-8")].copy()
    s_f10 = sub_df.loc[(sub_df["model"] == CHAMPION_MODEL) & (sub_df["partition"] == "Fold_10")].set_index("subgroup")
    if not s_cv.empty:
        s_cv = s_cv.iloc[::-1].reset_index(drop=True)
        yp = np.arange(len(s_cv))
        a = s_cv["auroc"].to_numpy()
        lo = s_cv["auroc_lo"].to_numpy()
        hi = s_cv["auroc_hi"].to_numpy()
        ax2.errorbar(a, yp, xerr=[np.maximum(0, a - lo), np.maximum(0, hi - a)], fmt="o", color="#0f766e", ecolor="#0284c7", elinewidth=1.8, capsize=3.5, label="F1–8 OOF (95% cluster CI)")
        for i, row in s_cv.iterrows():
            sg = row["subgroup"]
            if sg in s_f10.index and np.isfinite(s_f10.loc[sg, "auroc"]):
                ax2.scatter([float(s_f10.loc[sg, "auroc"])], [i], marker="D", s=34, color="#d97706", zorder=4, label="Fold 10 point" if i == 0 else None)
            ax2.text(1.01, i, f"n+={int(row['n_pos'])}", va="center", fontsize=7.0, color="#475569")
        ov_auc = float(s_cv.loc[s_cv["subgroup"] == "All", "auroc"].iloc[0]) if "All" in set(s_cv["subgroup"]) else float(np.nanmean(a))
        ax2.axvline(ov_auc, color="#94a3b8", ls="--", lw=1.1)
        ax2.set_yticks(yp)
        ax2.set_yticklabels(s_cv["subgroup"].tolist(), fontsize=8.0)
        ax2.set_xlim(0.55, 1.07)
        ax2.set_xlabel("AUROC (D4 Hybrid LogReg Logit)")
        ax2.set_title("B. Subgroup Sensitivity (F1–8 CI & F10 Point)", fontweight="bold")
        ax2.legend(loc="lower left", fontsize=7.4)
        ax2.grid(axis="x", alpha=0.2)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_shap_summary(
    shap_xgb: np.ndarray,
    X_disp: np.ndarray,
    shap_spl: np.ndarray,
    cols: list[str],
    out_path: Path,
) -> None:
    _style_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=200, facecolor="white")
    rng = np.random.default_rng(42)

    # Panel A: Custom clean SHAP beeswarm for FS4 XGBoost (top 15 features)
    m_abs = np.mean(np.abs(shap_xgb), axis=0)
    top_idx = np.argsort(m_abs)[-15:]
    n_sub = min(1500, len(shap_xgb))
    sel = rng.choice(len(shap_xgb), size=n_sub, replace=False)
    for row_i, fi in enumerate(top_idx):
        sv = shap_xgb[sel, fi]
        fv = X_disp[sel, fi].astype(np.float64)
        qlo, qhi = np.nanquantile(fv, [0.02, 0.98])
        denom = max(qhi - qlo, 1e-6)
        fn = np.clip((fv - qlo) / denom, 0.0, 1.0)
        fn = np.where(np.isfinite(fn), fn, 0.5)
        jitter = rng.uniform(-0.28, 0.28, size=n_sub)
        sc = ax1.scatter(sv, row_i + jitter, c=fn, cmap="coolwarm", s=5, alpha=0.65, vmin=0, vmax=1, rasterized=True)
    ax1.axvline(0.0, color="#334155", lw=1.0, ls="--")
    ax1.set_yticks(np.arange(len(top_idx)))
    ax1.set_yticklabels([cols[i] for i in top_idx], fontsize=8.0)
    ax1.set_xlabel("SHAP value (log-odds impact, Folds 1–8 OOF)")
    ax1.set_title("A. FS4 XGBoost OOF SHAP Beeswarm (Top 15)", fontweight="bold")
    cb = fig.colorbar(sc, ax=ax1, fraction=0.035, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    ax1.grid(axis="x", alpha=0.2)

    # Panel B: Grouped mean |SHAP| for FS4 LogReg_Spline (spline basis summed per feature)
    m_spl = np.mean(np.abs(shap_spl), axis=0)
    top_s = np.argsort(m_spl)[-15:]
    ax2.barh(np.arange(len(top_s)), m_spl[top_s], color="#0284c7", alpha=0.9)
    for yi, v in enumerate(m_spl[top_s]):
        ax2.text(v + max(m_spl[top_s]) * 0.015, yi, f"{v:.3f}", va="center", fontsize=7.5)
    ax2.set_yticks(np.arange(len(top_s)))
    ax2.set_yticklabels([cols[i] for i in top_s], fontsize=8.0)
    ax2.set_xlabel("Mean |SHAP| (grouped spline basis, log-odds)")
    ax2.set_title("B. FS4 LogReg_Spline OOF Importance (Top 15)", fontweight="bold")
    ax2.set_xlim(0, max(m_spl[top_s]) * 1.18)
    ax2.grid(axis="x", alpha=0.2)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_d1_v1_attribution(
    beats_v1_pos: np.ndarray,
    beats_v1_neg: np.ndarray,
    cam_pos: np.ndarray,
    ig_v1_pos: np.ndarray,
    p_on_med: float,
    p_off_med: float,
    qrs_on_med: float,
    mass_stats: dict[str, Any],
    out_path: Path,
) -> None:
    _style_plt()
    t_ms = (np.arange(168) - 175) * 2.0  # [-350, -16] ms
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 4.9), dpi=200, facecolor="white")

    # Panel A: V1 Median Beat (TP vs TN) with Grad-CAM background shading
    pos_m = np.median(beats_v1_pos, axis=0)
    pos_p25 = np.quantile(beats_v1_pos, 0.25, axis=0)
    pos_p75 = np.quantile(beats_v1_pos, 0.75, axis=0)
    neg_m = np.median(beats_v1_neg, axis=0)
    cam_norm = cam_pos / np.maximum(cam_pos.max(axis=1, keepdims=True), 1e-8)
    cam_avg = cam_norm.mean(axis=0)

    lo_y = min(float(pos_p25.min()), float(neg_m.min())) - 25
    hi_y = max(float(pos_p75.max()), float(neg_m.max())) + 25
    ax1.imshow(cam_avg[None, :], aspect="auto", cmap="OrRd", alpha=0.52, extent=[t_ms[0], t_ms[-1], lo_y, hi_y], origin="lower")
    ax1.axhline(0, color="#64748b", lw=0.8, ls=":")
    ax1.plot(t_ms, neg_m, color="#475569", lw=1.6, ls="--", label="LAO/LAE− median")
    ax1.plot(t_ms, pos_m, color="#0f172a", lw=2.1, label="LAO/LAE+ median")
    ax1.fill_between(t_ms, pos_p25, pos_p75, color="#0f172a", alpha=0.10)
    for idx_v, lbl, col in [(p_on_med, "P_on", "#0284c7"), (p_off_med, "P_off", "#0f766e"), (qrs_on_med, "QRS_on", "#dc2626")]:
        tm = (idx_v - 175) * 2.0
        ax1.axvline(tm, color=col, ls="--", lw=1.2, label=f"med {lbl} ({tm:.0f} ms)")
    ax1.set_ylim(lo_y, hi_y)
    ax1.set_xlabel("Time relative to R-peak (ms)")
    ax1.set_ylabel("Lead V1 amplitude (µV)")
    ax1.set_title("A. d1_mt 1D Grad-CAM on Lead V1 (OOF)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=6.6)

    # Panel B: Signed Integrated Gradients (physical 0 uV baseline)
    ig_mean = ig_v1_pos.mean(axis=0)
    ax2.axhline(0, color="#64748b", lw=0.9, ls=":")
    ax2.fill_between(t_ms, 0, np.maximum(0, ig_mean), color="#dc2626", alpha=0.45, label="Pushes LAO/LAE+ UP")
    ax2.fill_between(t_ms, np.minimum(0, ig_mean), 0, color="#0284c7", alpha=0.40, label="Pushes LAO/LAE+ DOWN")
    ax2.plot(t_ms, ig_mean, color="#0f172a", lw=1.5)
    for idx_v, col in [(p_on_med, "#0284c7"), (p_off_med, "#0f766e"), (qrs_on_med, "#dc2626")]:
        ax2.axvline((idx_v - 175) * 2.0, color=col, ls="--", lw=1.1, alpha=0.85)
    ax2.set_xlabel("Time relative to R-peak (ms)")
    ax2.set_ylabel("Mean Signed IG (0 µV baseline)")
    ax2.set_title("B. Integrated Gradients on Lead V1 (LAO/LAE+)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.0)
    ax2.grid(alpha=0.2)

    # Panel C: Attribution Mass Breakdown across ECG sub-regions
    cats = ["pre_p", "p_pos_or_early", "p_term_neg_v1", "pr_seg", "qrs_onset_slice"]
    lbls = ["Pre-P\nbase", "P wave\n(V1 ≥ 0)", "P term.\n(V1 < 0)", "PR\nseg", "Early QRS\n[QRS_on,-14]"]
    cols = ["#cbd5e1", "#38bdf8", "#dc2626", "#fbbf24", "#7c3aed"]
    vals = [float(mass_stats[c]["mean_pct"]) for c in cats]
    bars = ax3.bar(np.arange(len(cats)), vals, color=cols, edgecolor="#334155", lw=0.6)
    for b, v in zip(bars, vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(np.arange(len(cats)))
    ax3.set_xticklabels(lbls, fontsize=7.7)
    ax3.set_ylim(0, max(vals) * 1.25 + 5)
    ax3.set_ylabel("Mean Share of |IG_V1| (%)")
    ax3.set_title(f"C. V1 Saliency Mass (n={mass_stats['n_valid']} LAO/LAE+)", fontweight="bold")
    ax3.grid(axis="y", alpha=0.2)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_fp_fn_gallery(
    df_f10: pd.DataFrame,
    beats_f10: np.ndarray,
    p_f10_platt: np.ndarray,
    fp_idx: np.ndarray,
    fn_idx: np.ndarray,
    cam_f10_map: dict[int, np.ndarray],
    out_path: Path,
) -> None:
    _style_plt()
    t_ms = (np.arange(beats_f10.shape[2]) - 175) * 2.0  # [-350, +600] ms
    fig, axes = plt.subplots(5, 2, figsize=(13.6, 13.4), dpi=180, facecolor="white", sharex=True)

    for col_i, (idxs, tag, col_title) in enumerate([(fp_idx, "False Positive (y=0, high risk)", "#dc2626"), (fn_idx, "False Negative (y=1, missed)", "#0284c7")]):
        for r_i, ri in enumerate(idxs):
            ax = axes[r_i, col_i]
            row = df_f10.iloc[int(ri)]
            v1 = beats_f10[int(ri), 6, :]
            l2 = beats_f10[int(ri), 1, :]
            # Plot zoomed atrial-to-QRS window [-350..+180 ms] so P-wave morphology is crisp!
            w_end = 265
            tw = t_ms[:w_end]
            v1w = v1[:w_end]
            l2w = l2[:w_end]
            lo = float(min(v1w.min(), l2w.min())) - 40
            hi = float(max(v1w.max(), l2w.max())) + 40
            eid = int(row["ecg_id"])
            if eid in cam_f10_map:
                cm = cam_f10_map[eid]
                cn = cm / max(float(cm.max()), 1e-8)
                ax.imshow(cn[None, :], aspect="auto", cmap="OrRd", alpha=0.40, extent=[t_ms[0], t_ms[167], lo, hi], origin="lower")
            ax.axhline(0, color="#94a3b8", lw=0.7, ls=":")
            ax.plot(tw, l2w, color="#64748b", lw=1.0, alpha=0.75, label="Lead II")
            ax.plot(tw, v1w, color="#0f172a", lw=1.6, label="Lead V1")
            for f_c, c_ln in [("p_on_idx", "#0284c7"), ("p_off_idx", "#0f766e"), ("qrs_on_idx", "#dc2626")]:
                val = pd.to_numeric(row.get(f_c, np.nan), errors="coerce")
                if np.isfinite(val) and 0 <= val < w_end:
                    ax.axvline((val - 175) * 2.0, color=c_ln, ls="--", lw=0.9, alpha=0.8)
            flags = [nm for nm, ck in [("LVH", "is_lvh"), ("BBB", "is_bbb"), ("MI", "y_aux_mi"), ("STTC", "y_aux_sttc")] if int(row.get(ck, 0)) == 1]
            ftxt = ",".join(flags) if flags else "none"
            ptfv = pd.to_numeric(row.get("ptfv1_classic_uv_ms", np.nan), errors="coerce")
            pdur = pd.to_numeric(row.get("p_dur_global_ms", np.nan), errors="coerce")
            ax.set_title(
                f"#{r_i+1} ecg={eid} | p={p_f10_platt[int(ri)]:.3f} | age={int(row['age_clean'])}, s={int(row['sex'])} | "
                f"PTFV1={ptfv:.0f} | Pdur={pdur:.0f} | [{ftxt}]",
                fontsize=7.6, color="#0f172a", loc="left", pad=3,
            )
            ax.set_ylim(lo, hi)
            ax.set_xlim(t_ms[0], tw[-1])
            if r_i == 0 and col_i == 0:
                ax.legend(loc="upper left", fontsize=6.5)
            ax.grid(alpha=0.16)
        axes[0, col_i].text(0.5, 1.24, f"Fold 10 Top-5 {tag}", transform=axes[0, col_i].transAxes, ha="center", fontsize=10.5, fontweight="bold", color=col_title)
        axes[4, col_i].set_xlabel("Time relative to R-peak (ms)")

    fig.tight_layout(h_pad=1.1, w_pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 9: One-shot Fold 10 final evaluation, Calibration, DCA & XAI.")
    parser.add_argument("--config", type=str, default=str(proto.REPO_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--skip-mi-dl", action="store_true", help="Skip y_aux_mi d2_conf Fold 10 check (~5.5 min)")
    parser.add_argument("--plots-only", action="store_true", help="Regenerate plots/tables from cached one-shot Fold 10 predictions")
    parser.add_argument("--n-boot", type=int, default=2000, help="Patient-cluster bootstrap samples")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = proto.load_config(Path(args.config))
    seed = int(cfg["protocol"].get("seed", 42))
    art_dir = proto.resolve_path("artifacts")
    fig_dir = proto.resolve_path("figures")
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STEP 9: RIGOROUS FINAL EVALUATION, CALIBRATION/DCA & XAI (ONE-SHOT FOLD 10 UNLOCK)")
    print("=" * 88)
    print(f"Pre-registered Track A Champion: {CHAMPION_MODEL} | SHAP={HAS_SHAP} | CatBoost={HAS_CATBOOST} | boot={args.n_boot}")

    df_a, df_b, beats_f110, lead_names, meta_info = load_full_data_f110(cfg)
    fs5_cols = meta_info["fs5_cols"]
    folds = df_a["strat_fold"].astype(int).to_numpy()
    cv_mask = np.isin(folds, list(range(1, 9)))
    f9_mask = folds == 9
    f10_mask = folds == 10

    df_cv = df_a.loc[cv_mask].reset_index(drop=True)
    df_f9 = df_a.loc[f9_mask].reset_index(drop=True)
    df_f10 = df_a.loc[f10_mask].reset_index(drop=True)
    df_b_cv = df_b.loc[cv_mask].reset_index(drop=True)
    df_b_f9 = df_b.loc[f9_mask].reset_index(drop=True)
    df_b_f10 = df_b.loc[f10_mask].reset_index(drop=True)

    y_cv = df_cv["y_primary"].astype(int).to_numpy()
    y_f9 = df_f9["y_primary"].astype(int).to_numpy()
    y_f10 = df_f10["y_primary"].astype(int).to_numpy()
    pids_cv = df_cv["patient_id"].to_numpy()
    pids_f10 = df_f10["patient_id"].to_numpy()
    folds_cv = df_cv["strat_fold"].astype(int).to_numpy()

    # Log one-shot unlock metadata once
    unlock_log_path = art_dir / "fold10_unlock_log.json"
    if not unlock_log_path.exists():
        with unlock_log_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "unlocked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "reason": UNLOCK_REASON,
                    "pre_registered_champion": CHAMPION_MODEL,
                    "counts": meta_info,
                },
                f, indent=2,
            )

    cache_preds_path = CACHE_DIR / "final_fold10_preds_y_primary.npz"
    cache_xai_path = CACHE_DIR / "d1_mt_xai_y_primary.npz"
    cache_aux_path = CACHE_DIR / "final_fold10_aux_preds.npz"

    if not args.plots_only or not cache_preds_path.exists():
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
        print(f"Device -> {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | bf16={use_bf16}", flush=True)

        # ---- A) Frozen Step 7 Tabular Models (y_primary) ----
        print("\n--- A. FROZEN TABULAR MODELS (y_primary -> Folds 1-8, 9, 10) ---", flush=True)
        tab_primary_specs = [
            ("FS4_LogReg_Spline", df_cv, df_f9, df_f10, mt.FS4_COLS, "logreg_spline", _load_step7_params("y_primary", "FS4", "LogReg_Spline"), True),
            ("FS4_XGBoost", df_cv, df_f9, df_f10, mt.FS4_COLS, "xgboost", _load_step7_params("y_primary", "FS4", "XGBoost"), True),
            ("FS4_CatBoost", df_cv, df_f9, df_f10, mt.FS4_COLS, "catboost", _load_step7_params("y_primary", "FS4", "CatBoost"), False),
            ("FS5_LogReg_Spline", df_b_cv, df_b_f9, df_b_f10, fs5_cols, "logreg_spline", _load_step7_params("y_primary", "FS5", "LogReg_Spline"), False),
        ]
        preds_cv: dict[str, np.ndarray] = {"PTFV1_cont": pd.to_numeric(df_cv["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)}
        preds_f9: dict[str, np.ndarray] = {"PTFV1_cont": pd.to_numeric(df_f9["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)}
        preds_f10: dict[str, np.ndarray] = {"PTFV1_cont": pd.to_numeric(df_f10["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64)}
        shap_store: dict[str, np.ndarray] = {}

        for name, dcv, df9, df10, cols, kind, params, do_shap in tab_primary_specs:
            r = run_frozen_tabular(dcv, df9, df10, cols, "y_primary", kind, params, cfg, seed, compute_shap=do_shap)
            preds_cv[name], preds_f9[name], preds_f10[name] = r["oof_raw"], r["f9_raw"], r["f10_raw"]
            if do_shap and r["shap_oof"] is not None:
                shap_store[f"shap_oof__{name}"] = r["shap_oof"]
                shap_store[f"shap_f10__{name}"] = r["shap_f10"]
                shap_store[f"xdisp__{name}"] = r["X_oof_disp"]
            print(f"  [{name:20s}] OOF={roc_auc_score(y_cv, r['oof_raw']):.4f} | F9={roc_auc_score(y_f9, r['f9_raw']):.4f} | F10={roc_auc_score(y_f10, r['f10_raw']):.4f}", flush=True)

        # ---- B) Retrain Frozen Step 8 DL Models (y_primary, 3 seeds) + d1_mt XAI ----
        print("\n--- B. FROZEN DEEP MODELS (y_primary, 3 seeds -> Folds 1-8, 9, 10 + d1_mt XAI) ---", flush=True)
        seeds3 = [int(s) for s in cfg["seq"].get("seeds", [42, 102, 202])]
        all_lead_idx = list(range(len(lead_names)))
        non_v1_idx = [i for i, n in enumerate(lead_names) if n != "V1"]
        roi_s = int(cfg["seq"].get("p_roi_start_idx", 0))
        roi_e = int(cfg["seq"].get("p_roi_end_idx", 168))
        p_roi_all = beats_f110[:, :, roi_s:roi_e]

        # Build XAI row mask: ALL y_primary+ in F1-8 (219) + 219 random F1-8 neg + ALL F10 (1352? just all F10 pos + 200 F10 neg + top risk F10 neg for FP gallery!)
        rng_x = np.random.default_rng(seed)
        xai_mask = np.zeros(len(df_a), dtype=bool)
        pos_f18 = np.where(cv_mask & (df_a["y_primary"].astype(int).to_numpy() == 1))[0]
        neg_f18 = np.where(cv_mask & (df_a["y_primary"].astype(int).to_numpy() == 0))[0]
        xai_mask[pos_f18] = True
        xai_mask[rng_x.choice(neg_f18, size=min(250, len(neg_f18)), replace=False)] = True
        # Include ALL F10 positives + top-60 highest FS4_XGB F10 negatives (guarantees top-5 FP coverage!) + 100 random F10 neg
        pos_f10_g = np.where(f10_mask & (df_a["y_primary"].astype(int).to_numpy() == 1))[0]
        neg_f10_local = np.where(y_f10 == 0)[0]
        f10_global_all = np.where(f10_mask)[0]
        top_risk_neg_local = neg_f10_local[np.argsort(preds_f10["FS4_XGBoost"][neg_f10_local])[-60:]]
        xai_mask[pos_f10_g] = True
        xai_mask[f10_global_all[top_risk_neg_local]] = True
        xai_mask[rng_x.choice(f10_global_all[neg_f10_local], size=min(100, len(neg_f10_local)), replace=False)] = True

        r_d1 = train_frozen_dl_and_score_f10("d1_mt", p_roi_all, df_a, all_lead_idx, 500.0, non_v1_idx, "y_primary", cfg, device, use_bf16, seeds3, xai_global_mask=xai_mask)
        preds_cv["d1_mt"], preds_f9["d1_mt"], preds_f10["d1_mt"] = r_d1["oof_raw"], r_d1["f9_raw"], r_d1["f10_raw"]

        r_d2 = train_frozen_dl_and_score_f10("d2_conf", beats_f110, df_a, all_lead_idx, 500.0, non_v1_idx, "y_primary", cfg, device, use_bf16, seeds3)
        preds_cv["d2_conf"], preds_f9["d2_conf"], preds_f10["d2_conf"] = r_d2["oof_raw"], r_d2["f9_raw"], r_d2["f10_raw"]

        # Load F1-9 10s + Fold 10 10s (verified against median beats)
        sig10_f19 = ms.load_10s_signals_250hz_f19(df_a.loc[~f10_mask].reset_index(drop=True), beats_f110[~f10_mask], cfg)
        sig10_f10 = load_10s_fold10_250hz(df_f10, beats_f110[f10_mask])
        sig10_all = np.empty((len(df_a), 12, 2500), dtype=np.float16)
        sig10_all[~f10_mask] = sig10_f19
        sig10_all[f10_mask] = sig10_f10
        del sig10_f19, sig10_f10

        r_d3 = train_frozen_dl_and_score_f10("d3_10s", sig10_all, df_a, all_lead_idx, 250.0, non_v1_idx, "y_primary", cfg, device, use_bf16, seeds3)
        preds_cv["d3_10s"], preds_f9["d3_10s"], preds_f10["d3_10s"] = r_d3["oof_raw"], r_d3["f9_raw"], r_d3["f10_raw"]
        del sig10_all

        # ---- C) D4 Hybrid Fusion (strictly fit on Folds 1-8 OOF, scored once on Fold 10!) ----
        print("\n--- C. D4 HYBRID FUSION (fit strictly on F1-8 OOF -> score F9 & F10) ---", flush=True)
        def _mk_hy(df_part, store, keys):
            out = df_part[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", "y_primary"]].copy()
            for k in keys:
                out[f"dl_logit_{k}"] = np.clip(mt._logit(store[k]), -12.0, 12.0)
            return out

        hy_keys = ["d1_mt", "d2_conf", "d3_10s"]
        hy_cols = mt.FS4_COLS + [f"dl_logit_{k}" for k in hy_keys]
        dh_cv, dh_f9, dh_f10 = _mk_hy(df_cv, preds_cv, hy_keys), _mk_hy(df_f9, preds_f9, hy_keys), _mk_hy(df_f10, preds_f10, hy_keys)
        bp_hy = mt.tune_linear_grid(dh_cv, hy_cols, "y_primary", use_splines=False, cfg=cfg, seed=seed, l1_ratios=(0.0,))
        rh = run_frozen_tabular(dh_cv, dh_f9, dh_f10, hy_cols, "y_primary", "logreg_l2", bp_hy, cfg, seed)
        preds_cv[CHAMPION_MODEL], preds_f9[CHAMPION_MODEL], preds_f10[CHAMPION_MODEL] = rh["oof_raw"], rh["f9_raw"], rh["f10_raw"]
        print(f"  [{CHAMPION_MODEL:24s}] C={bp_hy['C']} | OOF={roc_auc_score(y_cv, rh['oof_raw']):.4f} | F9={roc_auc_score(y_f9, rh['f9_raw']):.4f} | F10={roc_auc_score(y_f10, rh['f10_raw']):.4f}", flush=True)

        # Secondary sensitivity: beat-only hybrid (FS4 + d1_mt + d2_conf, no d3_10s)
        bo_keys = ["d1_mt", "d2_conf"]
        bo_cols = mt.FS4_COLS + [f"dl_logit_{k}" for k in bo_keys]
        rbo = run_frozen_tabular(
            _mk_hy(df_cv, preds_cv, bo_keys), _mk_hy(df_f9, preds_f9, bo_keys), _mk_hy(df_f10, preds_f10, bo_keys),
            bo_cols, "y_primary", "logreg_l2", {"C": 0.01, "l1_ratio": 0.0}, cfg, seed,
        )
        preds_cv["D4_Hybrid_BeatOnly"], preds_f9["D4_Hybrid_BeatOnly"], preds_f10["D4_Hybrid_BeatOnly"] = rbo["oof_raw"], rbo["f9_raw"], rbo["f10_raw"]

        # Hybrid CatBoost
        if HAS_CATBOOST:
            cb_p = {"iterations": 300, "learning_rate": 0.03, "depth": 3, "min_data_in_leaf": 60, "subsample": 0.80, "rsm": 0.70, "l2_leaf_reg": 35.0}
            rcb = run_frozen_tabular(dh_cv, dh_f9, dh_f10, hy_cols, "y_primary", "catboost", cb_p, cfg, seed)
            preds_cv["D4_Hybrid_CatBoost_Logit"], preds_f9["D4_Hybrid_CatBoost_Logit"], preds_f10["D4_Hybrid_CatBoost_Logit"] = rcb["oof_raw"], rcb["f9_raw"], rcb["f10_raw"]

        # Save Step 9 primary cache + XAI cache
        save_p = {"hy_C": np.array([float(bp_hy["C"])])}
        for k in preds_cv:
            save_p[f"cv__{k}"] = preds_cv[k]
            save_p[f"f9__{k}"] = preds_f9[k]
            save_p[f"f10__{k}"] = preds_f10[k]
        save_p.update(shap_store)
        np.savez_compressed(cache_preds_path, **save_p)
        np.savez_compressed(
            cache_xai_path,
            xai_global_rows=r_d1["xai_global_rows"],
            xai_cam=r_d1["xai_cam"],
            xai_ig=r_d1["xai_ig"],
        )

        # ---- D) Auxiliary High-Power Targets on Fold 10 (LVH + MI) ----
        print("\n--- D. AUXILIARY TARGETS ON FOLD 10 (LVH & MI frozen benchmarks) ---", flush=True)
        aux_store: dict[str, np.ndarray] = {}
        for t_aux, specs_aux in [
            ("y_aux_lvh", [("FS4_LogReg_Spline", df_cv, df_f9, df_f10, mt.FS4_COLS, "logreg_spline", "FS4", "LogReg_Spline"),
                           ("FS4_XGBoost", df_cv, df_f9, df_f10, mt.FS4_COLS, "xgboost", "FS4", "XGBoost"),
                           ("FS5_CatBoost", df_b_cv, df_b_f9, df_b_f10, fs5_cols, "catboost", "FS5", "CatBoost")]),
            ("y_aux_mi", [("FS4_XGBoost", df_cv, df_f9, df_f10, mt.FS4_COLS, "xgboost", "FS4", "XGBoost"),
                          ("FS5_LightGBM", df_b_cv, df_b_f9, df_b_f10, fs5_cols, "lightgbm", "FS5", "LightGBM")]),
        ]:
            for nm, dcv, df9, df10, cols, kind, fs, mn in specs_aux:
                pr = _load_step7_params(t_aux, fs, mn)
                ra = run_frozen_tabular(dcv, df9, df10, cols, t_aux, kind, pr, cfg, seed)
                aux_store[f"cv__{t_aux}__{nm}"] = ra["oof_raw"]
                aux_store[f"f9__{t_aux}__{nm}"] = ra["f9_raw"]
                aux_store[f"f10__{t_aux}__{nm}"] = ra["f10_raw"]
                yt10 = df_f10[t_aux].astype(int).to_numpy()
                ytcv = df_cv[t_aux].astype(int).to_numpy()
                print(f"  [{t_aux}|{nm:18s}] OOF={roc_auc_score(ytcv, ra['oof_raw']):.4f} | F10={roc_auc_score(yt10, ra['f10_raw']):.4f} (AP={average_precision_score(yt10, ra['f10_raw']):.4f})", flush=True)

        if not args.skip_mi_dl:
            r_mi_d2 = train_frozen_dl_and_score_f10("d2_conf", beats_f110, df_a, all_lead_idx, 500.0, non_v1_idx, "y_aux_mi", cfg, device, use_bf16, [42])
            aux_store["cv__y_aux_mi__d2_conf"] = r_mi_d2["oof_raw"]
            aux_store["f9__y_aux_mi__d2_conf"] = r_mi_d2["f9_raw"]
            aux_store["f10__y_aux_mi__d2_conf"] = r_mi_d2["f10_raw"]
            # Fast FS4 + d2_conf hybrid for MI
            mc_cols = mt.FS4_COLS + ["dl_logit_d2_conf"]
            dmi_cv = df_cv[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", "y_aux_mi"]].assign(dl_logit_d2_conf=np.clip(mt._logit(r_mi_d2["oof_raw"]), -12, 12))
            dmi_f9 = df_f9[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", "y_aux_mi"]].assign(dl_logit_d2_conf=np.clip(mt._logit(r_mi_d2["f9_raw"]), -12, 12))
            dmi_f10 = df_f10[mt.FS4_COLS + ["ecg_id", "patient_id", "strat_fold", "y_aux_mi"]].assign(dl_logit_d2_conf=np.clip(mt._logit(r_mi_d2["f10_raw"]), -12, 12))
            rmi_hy = run_frozen_tabular(dmi_cv, dmi_f9, dmi_f10, mc_cols, "y_aux_mi", "logreg_l2", {"C": 0.05, "l1_ratio": 0.0}, cfg, seed)
            aux_store["cv__y_aux_mi__Hybrid_FS4_d2"] = rmi_hy["oof_raw"]
            aux_store["f9__y_aux_mi__Hybrid_FS4_d2"] = rmi_hy["f9_raw"]
            aux_store["f10__y_aux_mi__Hybrid_FS4_d2"] = rmi_hy["f10_raw"]
        np.savez_compressed(cache_aux_path, **aux_store)
    else:
        print(f"Loading cached one-shot Fold 10 predictions from {cache_preds_path}", flush=True)
        cp = np.load(cache_preds_path)
        preds_cv = {k[4:]: cp[k] for k in cp.files if k.startswith("cv__")}
        preds_f9 = {k[4:]: cp[k] for k in cp.files if k.startswith("f9__")}
        preds_f10 = {k[5:]: cp[k] for k in cp.files if k.startswith("f10__")}
        shap_store = {k: cp[k] for k in cp.files if k.startswith("shap_") or k.startswith("xdisp__")}
        xp = np.load(cache_xai_path)
        r_d1 = {"xai_global_rows": xp["xai_global_rows"], "xai_cam": xp["xai_cam"], "xai_ig": xp["xai_ig"]}
        aux_store = dict(np.load(cache_aux_path)) if cache_aux_path.exists() else {}

    # ==========================================================================
    # 1. DISCRIMINATION + 2000-SAMPLE PATIENT-CLUSTER BOOTSTRAP + DELONG TESTS
    # ==========================================================================
    print("\n--- 1. DISCRIMINATION & 2000-SAMPLE PATIENT-CLUSTER BOOTSTRAP (y_primary) ---")
    model_order = [
        "PTFV1_cont", "FS4_LogReg_Spline", "FS4_XGBoost", "FS4_CatBoost",
        "d1_mt", "d2_conf", "d3_10s", "D4_Hybrid_BeatOnly", CHAMPION_MODEL,
        "D4_Hybrid_CatBoost_Logit", "FS5_LogReg_Spline",
    ]
    model_order = [m for m in model_order if m in preds_f10]

    summary_rows = []
    boot_f10_map: dict[str, dict[str, float]] = {}
    nested_cal_cv: dict[str, np.ndarray] = {}
    f9_platt_map: dict[str, dict[str, Any]] = {}

    for m in model_order:
        b_cv = patient_cluster_bootstrap_ci(y_cv, preds_cv[m], pids_cv, n_boot=args.n_boot, seed=seed)
        b_f10 = patient_cluster_bootstrap_ci(y_f10, preds_f10[m], pids_f10, n_boot=args.n_boot, seed=seed + 1)
        boot_f10_map[m] = b_f10

        # 8-fold mean +- SD on CV
        f_aucs = []
        for fid in range(1, 9):
            fm = (folds_cv == fid) & np.isfinite(preds_cv[m])
            if len(np.unique(y_cv[fm])) == 2:
                f_aucs.append(float(roc_auc_score(y_cv[fm], preds_cv[m][fm])))

        # Calibration (strictly Fold 9 Platt + Isotonic sensitivity)
        brier_f10_platt = ece_f10_platt = slope_f10 = int_f10 = brier_f10_iso = brier_cv_cal = ece_cv_cal = np.nan
        if m != "PTFV1_cont":
            oof_c, _, _ = mt.nested_oof_platt_calibrate(preds_cv[m], y_cv, folds_cv, preds_f9[m])
            nested_cal_cv[m] = oof_c
            brier_cv_cal = round(float(brier_score_loss(y_cv, oof_c)), 4)
            ece_cv_cal = round(mt.quantile_ece(y_cv, oof_c), 4)

            cal = fit_fold9_calibrators(preds_f9[m], y_f9, preds_f10[m])
            f9_platt_map[m] = cal
            brier_f10_platt = round(float(brier_score_loss(y_f10, cal["f10_platt"])), 4)
            ece_f10_platt = round(mt.quantile_ece(y_f10, cal["f10_platt"], n_bins=6), 4)
            slope_f10, int_f10 = calibration_slope_intercept(y_f10, cal["f10_platt"])
            brier_f10_iso = round(float(brier_score_loss(y_f10, cal["f10_iso"])), 4)

        summary_rows.append({
            "model": m,
            "cv_fold_auroc_mean": round(float(np.mean(f_aucs)), 4),
            "cv_fold_auroc_sd": round(float(np.std(f_aucs, ddof=1)), 4),
            "cv_oof_auroc": b_cv["auroc"], "cv_auroc_lo": b_cv["auroc_lo"], "cv_auroc_hi": b_cv["auroc_hi"],
            "cv_oof_auprc": b_cv["auprc"], "cv_auprc_lo": b_cv["auprc_lo"], "cv_auprc_hi": b_cv["auprc_hi"],
            "cv_brier_cal": brier_cv_cal, "cv_ece_cal": ece_cv_cal,
            "f10_auroc": b_f10["auroc"], "f10_auroc_lo": b_f10["auroc_lo"], "f10_auroc_hi": b_f10["auroc_hi"],
            "f10_auprc": b_f10["auprc"], "f10_auprc_lo": b_f10["auprc_lo"], "f10_auprc_hi": b_f10["auprc_hi"],
            "f10_brier_platt": brier_f10_platt, "f10_ece_platt": ece_f10_platt,
            "f10_cal_slope": slope_f10, "f10_cal_intercept": int_f10, "f10_brier_iso": brier_f10_iso,
        })
    sum_df = pd.DataFrame(summary_rows)
    print(sum_df[["model", "cv_fold_auroc_mean", "cv_fold_auroc_sd", "cv_oof_auroc", "cv_oof_auprc", "f10_auroc", "f10_auroc_lo", "f10_auroc_hi", "f10_auprc", "f10_brier_platt", "f10_cal_slope"]].to_string(index=False), flush=True)
    sum_df.to_csv(art_dir / "final_fold10_summary_y_primary.csv", index=False)

    # Auxiliary Fold 10 summary (LVH & MI)
    aux_rows = []
    for k in sorted(aux_store.keys()):
        if not k.startswith("f10__"):
            continue
        _, t_aux, nm = k.split("__", 2)
        yt10 = df_f10[t_aux].astype(int).to_numpy()
        ytcv = df_cv[t_aux].astype(int).to_numpy()
        bc = patient_cluster_bootstrap_ci(ytcv, aux_store[f"cv__{t_aux}__{nm}"], pids_cv, n_boot=args.n_boot, seed=seed)
        b10 = patient_cluster_bootstrap_ci(yt10, aux_store[k], pids_f10, n_boot=args.n_boot, seed=seed + 2)
        aux_rows.append({"target": t_aux, "model": nm, "cv_auroc": bc["auroc"], "cv_auprc": bc["auprc"],
                         "f10_auroc": b10["auroc"], "f10_auroc_lo": b10["auroc_lo"], "f10_auroc_hi": b10["auroc_hi"],
                         "f10_auprc": b10["auprc"], "f10_auprc_lo": b10["auprc_lo"], "f10_auprc_hi": b10["auprc_hi"]})
    if aux_rows:
        print("\n--- AUXILIARY HIGH-POWER FOLD 10 CHECKS (LVH n+=96, MI n+=226) ---")
        aux_df = pd.DataFrame(aux_rows)
        print(aux_df.to_string(index=False), flush=True)
        aux_df.to_csv(art_dir / "final_fold10_aux_summary.csv", index=False)

    # Exact paired DeLong tests (Folds 1-8 OOF AND Fold 10)
    delong_pairs = [
        (CHAMPION_MODEL, "PTFV1_cont"),
        ("FS4_LogReg_Spline", "PTFV1_cont"),
        ("FS4_XGBoost", "PTFV1_cont"),
        ("d1_mt", "PTFV1_cont"),
        (CHAMPION_MODEL, "FS4_LogReg_Spline"),
        (CHAMPION_MODEL, "FS4_XGBoost"),
        (CHAMPION_MODEL, "d1_mt"),
        ("FS5_LogReg_Spline", CHAMPION_MODEL),
        ("FS4_XGBoost", "FS4_LogReg_Spline"),
    ]
    dl_rows = []
    for part, y_p, st_p in [("Folds_1-8", y_cv, preds_cv), ("Fold_10", y_f10, preds_f10)]:
        for ka, kb in delong_pairs:
            if ka not in st_p or kb not in st_p:
                continue
            v = np.isfinite(st_p[ka]) & np.isfinite(st_p[kb])
            dt = mt.paired_delong_test(y_p[v], st_p[ka][v], st_p[kb][v])
            dl_rows.append({"partition": part, "model_a": ka, "model_b": kb, **dt})
    dl_df = pd.DataFrame(dl_rows)
    print("\n--- 1B. PAIRED DELONG TESTS (Folds 1-8 OOF & Fold 10) ---")
    print(dl_df.to_string(index=False), flush=True)
    dl_df.to_csv(art_dir / "final_delong_tests.csv", index=False)

    # ==========================================================================
    # 2. CLINICAL DECISION METRICS (PTFV1 >4000/>5000 vs MATCHED SPECIFICITY)
    # ==========================================================================
    print("\n--- 2. CLINICAL DECISION METRICS (Thresholds LOCKED on Folds 1-8 OOF!) ---")
    ptf_cv = preds_cv["PTFV1_cont"]
    ptf_f10 = preds_f10["PTFV1_cont"]
    spec_4000 = float(binary_metrics_at_thr(y_cv, ptf_cv, 4000.0, True)["spec"])
    spec_5000 = float(binary_metrics_at_thr(y_cv, ptf_cv, 5000.0, True)["spec"])

    eq_rows = []
    for thr, op_nm in [(4000.0, "PTFV1_gt_4000"), (5000.0, "PTFV1_gt_5000")]:
        eq_rows.append({"model": "Rule_PTFV1", "operating_point": op_nm, "partition": "Folds_1-8", **binary_metrics_at_thr(y_cv, ptf_cv, thr, True)})
        eq_rows.append({"model": "Rule_PTFV1", "operating_point": op_nm, "partition": "Fold_10", **binary_metrics_at_thr(y_f10, ptf_f10, thr, True)})

    op_specs = [
        ("Match_4000", spec_4000),
        ("Match_5000", spec_5000),
        ("Spec_80", 0.80),
        ("Spec_90", 0.90),
    ]
    for m in [k for k in ("PTFV1_cont", "FS4_LogReg_Spline", "FS4_XGBoost", "d1_mt", CHAMPION_MODEL, "FS5_LogReg_Spline") if k in preds_f10]:
        for op_nm, sp_t in op_specs:
            # Lock threshold strictly on Folds 1-8 OOF negative scores!
            thr_lock = threshold_for_specificity(y_cv, preds_cv[m], sp_t)
            eq_rows.append({"model": m, "operating_point": op_nm, "partition": "Folds_1-8", **binary_metrics_at_thr(y_cv, preds_cv[m], thr_lock, True)})
            eq_rows.append({"model": m, "operating_point": op_nm, "partition": "Fold_10", **binary_metrics_at_thr(y_f10, preds_f10[m], thr_lock, True)})
    eq_df = pd.DataFrame(eq_rows)
    print(eq_df.loc[eq_df["partition"] == "Fold_10", ["model", "operating_point", "n_flagged", "flag_pct", "sens", "spec", "ppv", "npv", "f1"]].to_string(index=False), flush=True)
    eq_df.to_csv(art_dir / "final_clinical_decision_metrics.csv", index=False)

    # ==========================================================================
    # 3. CONFOUNDER AUDIT (PTFV1 vs QTc Hodges + Subgroups + Sensitivity)
    # ==========================================================================
    print("\n--- 3. CONFOUNDER AUDIT: PTFV1 vs QTc & SUBGROUPS ---")
    def _pair_corr(df_p, c1, c2):
        a = pd.to_numeric(df_p[c1], errors="coerce").to_numpy(dtype=np.float64)
        b = pd.to_numeric(df_p[c2], errors="coerce").to_numpy(dtype=np.float64)
        m = np.isfinite(a) & np.isfinite(b)
        pr, pp = pearsonr(a[m], b[m])
        sr, sp = spearmanr(a[m], b[m])
        return {"n": int(m.sum()), "pearson_r": round(float(pr), 4), "pearson_p": float(pp), "spearman_r": round(float(sr), 4), "spearman_p": float(sp)}

    adj_cols = [c for c in ("age_clean", "sex", "hr_bpm", "is_lvh", "is_bbb") if c in df_cv.columns]
    pr_f18, pp_f18 = partial_spearman(
        pd.to_numeric(df_cv["ptfv1_classic_uv_ms"], errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(df_cv["qtc_hodges_ms"], errors="coerce").to_numpy(dtype=np.float64),
        df_cv[adj_cols].to_numpy(dtype=np.float64),
    )
    corr_summary = {
        "f18_classic_vs_qtc_hodges": _pair_corr(df_cv, "ptfv1_classic_uv_ms", "qtc_hodges_ms"),
        "f18_classic_vs_qtc_fridericia": _pair_corr(df_cv, "ptfv1_classic_uv_ms", "qtc_fridericia_ms"),
        "f18_classic_vs_qtc_bazett": _pair_corr(df_cv, "ptfv1_classic_uv_ms", "qtc_bazett_ms"),
        "f18_classic_vs_qtc_hodges_II_dwt": _pair_corr(df_cv, "ptfv1_classic_uv_ms", "qtc_hodges_II_dwt_ms"),
        "f18_area_vs_qtc_hodges": _pair_corr(df_cv, "ptfv1_area_uv_ms", "qtc_hodges_ms"),
        "f18_partial_spearman_adj": {"adj_cols": adj_cols, "r": round(pr_f18, 4), "p": float(pp_f18)},
        "f18_in_lao_neg": _pair_corr(df_cv.loc[df_cv["y_primary"] == 0], "ptfv1_classic_uv_ms", "qtc_hodges_ms"),
        "f18_in_lao_pos": _pair_corr(df_cv.loc[df_cv["y_primary"] == 1], "ptfv1_classic_uv_ms", "qtc_hodges_ms"),
        "f10_classic_vs_qtc_hodges": _pair_corr(df_f10, "ptfv1_classic_uv_ms", "qtc_hodges_ms"),
        "trackb_unig_negprod_vs_qtc_h": _pair_corr(df_b_cv, "unig_ptfv1_negprod_uv_ms", "unig_qtc_hodges_ms") if {"unig_ptfv1_negprod_uv_ms", "unig_qtc_hodges_ms"}.issubset(df_b_cv.columns) else {},
        "trackb_12sl_negprod_vs_qtc_h": _pair_corr(df_b_cv, "12sl_ptfv1_negprod_uv_ms", "12sl_qtc_hodges_ms") if {"12sl_ptfv1_negprod_uv_ms", "12sl_qtc_hodges_ms"}.issubset(df_b_cv.columns) else {},
    }
    print(f"  PTFV1 vs QTc_Hodges (F1-8): ρ={corr_summary['f18_classic_vs_qtc_hodges']['spearman_r']:.4f} (p={corr_summary['f18_classic_vs_qtc_hodges']['spearman_p']:.2e}) | partial ρ (adj {adj_cols})={pr_f18:.4f} (p={pp_f18:.2e})")
    print(f"  PTFV1 vs QTc_Hodges (F10) : ρ={corr_summary['f10_classic_vs_qtc_hodges']['spearman_r']:.4f} (p={corr_summary['f10_classic_vs_qtc_hodges']['spearman_p']:.2e})")
    with (art_dir / "confounder_ptfv1_qtc.json").open("w", encoding="utf-8") as f:
        json.dump(corr_summary, f, indent=2)

    # Subgroup AUROCs (F1-8 OOF & Fold 10)
    def _subgroup_masks(df_p):
        m_list = [
            ("All", np.ones(len(df_p), dtype=bool), "y_primary"),
            ("Age < 60", (df_p["age_clean"] < 60).to_numpy(), "y_primary"),
            ("Age >= 60", (df_p["age_clean"] >= 60).to_numpy(), "y_primary"),
            ("Sex = 0", (df_p["sex"] == 0).to_numpy(), "y_primary"),
            ("Sex = 1", (df_p["sex"] == 1).to_numpy(), "y_primary"),
            ("LVH = 1", (df_p.get("is_lvh", df_p["is_lvh_rvh"]) == 1).to_numpy(), "y_primary"),
            ("LVH = 0", (df_p.get("is_lvh", df_p["is_lvh_rvh"]) == 0).to_numpy(), "y_primary"),
            ("No LVH/RVH", (df_p["is_lvh_rvh"] == 0).to_numpy(), "y_primary"),
            ("No CLBBB/CRBBB", ((df_p.get("is_clbbb", 0) == 0) & (df_p.get("is_crbbb", 0) == 0)).to_numpy(), "y_primary"),
            ("No any BBB", (df_p["is_bbb"] == 0).to_numpy(), "y_primary"),
        ]
        if "y_primary_100" in df_p.columns:
            # y_primary_100 vs clean negative (y_primary == 0)
            m_list.append(("y_primary_100 vs neg", ((df_p["y_primary_100"] == 1) | (df_p["y_primary"] == 0)).to_numpy(), "y_primary_100"))
        return m_list

    sub_rows = []
    sub_models = [k for k in ("PTFV1_cont", "FS4_LogReg_Spline", "FS4_XGBoost", CHAMPION_MODEL, "FS5_LogReg_Spline") if k in preds_f10]
    for part, df_p, st_p in [("Folds_1-8", df_cv, preds_cv), ("Fold_10", df_f10, preds_f10)]:
        pids_p = df_p["patient_id"].to_numpy()
        for sg_nm, sm, ycol in _subgroup_masks(df_p):
            yp_s = df_p.loc[sm, ycol].astype(int).to_numpy()
            pid_s = pids_p[sm]
            for m in sub_models:
                bc = patient_cluster_bootstrap_ci(yp_s, st_p[m][sm], pid_s, n_boot=args.n_boot, seed=seed + 7)
                sub_rows.append({"partition": part, "subgroup": sg_nm, "model": m, **bc})
    sub_df = pd.DataFrame(sub_rows)
    print("\n--- 3B. SUBGROUP AUROC (D4 Hybrid Champion) ---")
    print(sub_df.loc[sub_df["model"] == CHAMPION_MODEL, ["partition", "subgroup", "n", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc"]].to_string(index=False), flush=True)
    sub_df.to_csv(art_dir / "final_subgroup_auroc.csv", index=False)

    # ==========================================================================
    # 4. XAI AUDIT: SHAP FEATURE RANKS + D1_MT V1 GRAD-CAM / IG MASS + FP/FN
    # ==========================================================================
    print("\n--- 4. XAI AUDIT (SHAP + d1_mt V1 Grad-CAM / IG) ---")
    shap_summary_payload: dict[str, Any] = {"has_shap": HAS_SHAP, "note_iab": "Binary p_iab_partial/advanced are NOT in FS4_COLS; their continuous drivers (p_dur_global_ms, p_dur_II_ms, p_wave_dispersion_ms, p_macruz_index) are ranked below."}
    if "shap_oof__FS4_XGBoost" in shap_store and "shap_oof__FS4_LogReg_Spline" in shap_store:
        sx = shap_store["shap_oof__FS4_XGBoost"]
        ss = shap_store["shap_oof__FS4_LogReg_Spline"]
        rx = pd.DataFrame({"feature": mt.FS4_COLS, "xgb_mean_abs_shap": np.mean(np.abs(sx), axis=0), "spline_mean_abs_shap": np.mean(np.abs(ss), axis=0)})
        rx = rx.sort_values("xgb_mean_abs_shap", ascending=False).reset_index(drop=True)
        rx["xgb_rank"] = np.arange(1, len(rx) + 1)
        rx["spline_rank"] = rx["spline_mean_abs_shap"].rank(ascending=False).astype(int)
        print(rx.head(12).to_string(index=False), flush=True)
        rx.to_csv(art_dir / "xai_shap_ranks_fs4.csv", index=False)
        shap_summary_payload["top10_xgb"] = rx.head(10).to_dict(orient="records")
        plot_shap_summary(sx, shap_store["xdisp__FS4_XGBoost"], ss, mt.FS4_COLS, fig_dir / "xai_shap_summary.png")

    # D1_MT V1 Attribution Mass on Folds 1-8 OOF LAO/LAE+
    xr = r_d1["xai_global_rows"]
    xcam = r_d1["xai_cam"]
    xig = r_d1["xai_ig"]
    df_xr = df_a.iloc[xr].reset_index(drop=True)
    beats_v1_xr = beats_f110[xr, 6, :168]
    m_pos_f18 = df_xr["strat_fold"].isin(range(1, 9)).to_numpy() & (df_xr["y_primary"].astype(int).to_numpy() == 1)
    m_neg_f18 = df_xr["strat_fold"].isin(range(1, 9)).to_numpy() & (df_xr["y_primary"].astype(int).to_numpy() == 0)
    mass_f18 = compute_attribution_mass_table(xig[m_pos_f18, 6, :], beats_v1_xr[m_pos_f18], df_xr.loc[m_pos_f18].reset_index(drop=True), roi_end=168)
    print(f"\n  d1_mt V1 |IG| Attribution Mass (F1-8 OOF LAO/LAE+, n={mass_f18['n_valid']}):")
    for k in ("pre_p", "p_pos_or_early", "p_term_neg_v1", "pr_seg", "qrs_onset_slice"):
        print(f"    {k:18s}: mean={mass_f18[k]['mean_pct']:5.2f}% | median={mass_f18[k]['median_pct']:5.2f}% [{mass_f18[k]['p25_pct']:.1f}–{mass_f18[k]['p75_pct']:.1f}%]")
    with (art_dir / "xai_d1_attribution_mass.json").open("w", encoding="utf-8") as f:
        json.dump({"shap": shap_summary_payload, "d1_mt_v1_ig_mass_f18_pos": mass_f18}, f, indent=2)

    p_on_med = float(np.nanmedian(df_xr.loc[m_pos_f18, "p_on_idx"]))
    p_off_med = float(np.nanmedian(df_xr.loc[m_pos_f18, "p_off_idx"]))
    qrs_on_med = float(np.nanmedian(df_xr.loc[m_pos_f18, "qrs_on_idx"]))
    plot_d1_v1_attribution(
        beats_v1_xr[m_pos_f18], beats_v1_xr[m_neg_f18],
        xcam[m_pos_f18], xig[m_pos_f18, 6, :],
        p_on_med, p_off_med, qrs_on_med, mass_f18,
        fig_dir / "xai_d1_v1_attribution.png",
    )

    # Top-5 FP and Bottom-5 FN on Fold 10 (D4 Hybrid Platt-calibrated)
    p10_platt = f9_platt_map[CHAMPION_MODEL]["f10_platt"]
    neg10 = np.where(y_f10 == 0)[0]
    pos10 = np.where(y_f10 == 1)[0]
    fp_idx = neg10[np.argsort(p10_platt[neg10])[-5:]][::-1]
    fn_idx = pos10[np.argsort(p10_platt[pos10])[:5]]
    cam_f10_map = {
        int(df_a.iloc[int(g)]["ecg_id"]): xcam[i]
        for i, g in enumerate(xr) if int(df_a.iloc[int(g)]["strat_fold"]) == 10
    }
    err_rows = []
    for tag, idxs in [("FP", fp_idx), ("FN", fn_idx)]:
        for r_i, ri in enumerate(idxs):
            rw = df_f10.iloc[int(ri)]
            err_rows.append({
                "type": tag, "rank": r_i + 1, "ecg_id": int(rw["ecg_id"]),
                "y_true": int(rw["y_primary"]), "p_hat_platt": round(float(p10_platt[int(ri)]), 4),
                "age": int(rw["age_clean"]), "sex": int(rw["sex"]),
                "ptfv1_uv_ms": round(float(rw["ptfv1_classic_uv_ms"]), 1) if np.isfinite(rw["ptfv1_classic_uv_ms"]) else np.nan,
                "p_dur_global_ms": round(float(rw["p_dur_global_ms"]), 1) if np.isfinite(rw["p_dur_global_ms"]) else np.nan,
                "qtc_hodges_ms": round(float(rw["qtc_hodges_ms"]), 1) if np.isfinite(rw["qtc_hodges_ms"]) else np.nan,
                "is_lvh": int(rw.get("is_lvh", 0)), "is_bbb": int(rw.get("is_bbb", 0)),
                "y_aux_mi": int(rw.get("y_aux_mi", 0)), "y_aux_sttc": int(rw.get("y_aux_sttc", 0)),
            })
    err_df = pd.DataFrame(err_rows)
    print("\n--- 4B. FOLD 10 ERROR ANALYSIS (5 FP & 5 FN, D4 Hybrid) ---")
    print(err_df.to_string(index=False), flush=True)
    err_df.to_csv(art_dir / "final_error_cases_fold10.csv", index=False)
    plot_fp_fn_gallery(df_f10, beats_f110[f10_mask], p10_platt, fp_idx, fn_idx, cam_f10_map, fig_dir / "xai_fp_fn_gallery.png")

    # ==========================================================================
    # 5. REMAINING FINAL PLOTS
    # ==========================================================================
    plot_roc_pr_final(y_cv, y_f10, preds_cv, preds_f10, boot_f10_map, fig_dir / "final_roc_pr_fold10.png")
    dca_f10_map = {k: f9_platt_map[k]["f10_platt"] for k in ("FS4_LogReg_Spline", "FS4_XGBoost", CHAMPION_MODEL, "FS5_LogReg_Spline") if k in f9_platt_map}
    plot_calibration_dca(
        y_cv, y_f10, nested_cal_cv[CHAMPION_MODEL],
        f9_platt_map[CHAMPION_MODEL]["f10_platt"], f9_platt_map[CHAMPION_MODEL]["f10_iso"],
        dca_f10_map, nested_cal_cv, ptf_f10, eq_df,
        fig_dir / "final_calibration_dca.png",
    )
    plot_confounder_and_subgroups(df_cv, sub_df, corr_summary, fig_dir / "confounder_ptfv1_qtc_subgroups.png")

    print("\n--- SAVED STEP 9 OUTPUTS ---")
    print(f"  CSVs/JSONs -> {art_dir}\\final_*.csv, fold10_unlock_log.json, confounder_ptfv1_qtc.json, xai_*.csv/json")
    print(f"  Figures    -> {fig_dir}\\final_roc_pr_fold10.png, final_calibration_dca.png, confounder_ptfv1_qtc_subgroups.png, xai_shap_summary.png, xai_d1_v1_attribution.png, xai_fp_fn_gallery.png")
    print(f"  Total time -> {time.perf_counter() - t0:.1f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
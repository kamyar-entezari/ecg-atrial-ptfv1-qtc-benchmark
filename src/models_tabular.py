from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
)

import protocol as proto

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


# Optional model libraries (detected cleanly at runtime)
try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import lightgbm as lgb

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Threading tuned for hybrid multi-core CPUs (avoids OpenMP oversubscription on 10k rows)
N_CPU = os.cpu_count() or 4
FOLD_WORKERS = min(8, N_CPU)
CATBOOST_THREADS = min(6, N_CPU)

# ==============================================================================
# FEATURE SETS (FS1 -> FS4 on Track A; FS5 = matched FS4 equivalent on PTB-XL+)
# ==============================================================================

FS1_COLS = ["ptfv1_classic_uv_ms", "ptfv1_gt_4000", "ptfv1_gt_5000"]
FS2_COLS = ["ptfv1_classic_uv_ms", "age_clean", "sex"]
FS3_COLS = [
    "age_clean",
    "sex",
    "ptfv1_classic_uv_ms",
    "ptfv1_area_uv_ms",
    "ptfv1_neg_dur_ms",
    "ptfv1_neg_amp_uv",
    "p_dur_global_ms",
    "p_dur_II_ms",
    "p_dur_II_dwt_ms",
    "p_wave_dispersion_ms",
    "p_amp_II_uv",
    "pr_interval_ms",
    "pr_segment_ms",
    "p_macruz_index",
]
FS4_VENT_COLS = [
    "qt_global_ms",
    "qtc_hodges_ms",
    "qrs_dur_ms",
    "tpe_global_ms",
    "tpe_V5_ms",
    "tpe_V2_ms",
    "sokolow_lyon_uv",
    "cornell_uv",
    "peguero_uv",
    "hr_bpm",
    "median_rr_ms",
]
FS4_COLS = FS3_COLS + FS4_VENT_COLS

SPLINE_CANDIDATES = {
    "ptfv1_classic_uv_ms",
    "age_clean",
    "p_dur_global_ms",
    "qtc_hodges_ms",
    "unig_ptfv1_negprod_uv_ms",
    "12sl_ptfv1_negprod_uv_ms",
    "unig_qtc_hodges_ms",
    "12sl_qtc_hodges_ms",
}


def add_track_a_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row-wise clinical threshold flags (NaN preserved for in-fold imputation)."""
    out = df.copy()
    p = pd.to_numeric(out["ptfv1_classic_uv_ms"], errors="coerce")
    out["ptfv1_gt_4000"] = np.where(p.notna(), (p > 4000.0).astype(np.float64), np.nan)
    out["ptfv1_gt_5000"] = np.where(p.notna(), (p > 5000.0).astype(np.float64), np.nan)
    return out


def build_fs5_frame(df_b: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Build FS5: compact FS4-equivalent reference panel from UNIG + 12SL ONLY.
    Avoids the 1,532-column p >> n_pos overfitting trap flagged in Step 6.
    Note: Tp-e is not directly exported in PTB-XL+ tables.
    """
    out = df_b.copy()
    cols: list[str] = []

    def _add(name: str, series: pd.Series) -> None:
        out[name] = pd.to_numeric(series, errors="coerce")
        cols.append(name)

    def _copy_if_exists(src: str, dst: str, scale: float = 1.0, abs_val: bool = False) -> None:
        if src in out.columns:
            s = pd.to_numeric(out[src], errors="coerce") * scale
            if abs_val:
                s = s.abs()
            _add(dst, s)

    for c in ("age_clean", "sex"):
        if c in out.columns:
            cols.append(c)

    for alg in ("unig", "12sl"):
        p_term = f"ref_{alg}_P_Term_V1"
        p_neg_amp = f"ref_{alg}_P-_Amp_V1"
        p_neg_dur = f"ref_{alg}_P-_Dur_V1"
        _copy_if_exists(p_term, f"{alg}_p_term_v1_uv_ms", scale=1000.0, abs_val=True)
        if p_neg_amp in out.columns and p_neg_dur in out.columns:
            amp = pd.to_numeric(out[p_neg_amp], errors="coerce").abs() * 1000.0
            dur = pd.to_numeric(out[p_neg_dur], errors="coerce").abs()
            _add(f"{alg}_ptfv1_negprod_uv_ms", amp * dur)
        _copy_if_exists(p_neg_dur, f"{alg}_pneg_dur_v1_ms", scale=1.0, abs_val=True)
        _copy_if_exists(p_neg_amp, f"{alg}_pneg_amp_v1_uv", scale=1000.0, abs_val=True)
        _copy_if_exists(f"ref_{alg}_P_Area_V1", f"{alg}_p_area_v1", scale=1.0)
        _copy_if_exists(f"ref_{alg}_P_Morph_V1", f"{alg}_p_morph_v1", scale=1.0)
        _copy_if_exists(f"ref_{alg}_P_Dur_Global", f"{alg}_p_dur_global_ms", scale=1.0)
        _copy_if_exists(f"ref_{alg}_P_DurFull_II", f"{alg}_p_dur_II_ms", scale=1.0)
        _copy_if_exists(f"ref_{alg}_P_Amp_II", f"{alg}_p_amp_II_uv", scale=1000.0)
        _copy_if_exists(f"ref_{alg}_PR_Int_Global", f"{alg}_pr_int_ms", scale=1.0)
        _copy_if_exists(f"ref_{alg}_QRS_Dur_Global", f"{alg}_qrs_dur_ms", scale=1.0)
        _copy_if_exists(f"ref_{alg}_QT_Int_Global", f"{alg}_qt_global_ms", scale=1.0)

        hr_col = f"ref_{alg}_HR__Global" if f"ref_{alg}_HR__Global" in out.columns else f"ref_{alg}_HR_Ventr_Global"
        if f"ref_{alg}_QT_IntHodge_Global" in out.columns:
            _copy_if_exists(f"ref_{alg}_QT_IntHodge_Global", f"{alg}_qtc_hodges_ms", scale=1.0)
        elif f"ref_{alg}_QT_Int_Global" in out.columns and hr_col in out.columns:
            qt = pd.to_numeric(out[f"ref_{alg}_QT_Int_Global"], errors="coerce")
            hr = pd.to_numeric(out[hr_col], errors="coerce")
            _add(f"{alg}_qtc_hodges_ms", qt + 1.75 * (hr - 60.0))

        _copy_if_exists(hr_col, f"{alg}_hr_bpm", scale=1.0)
        _copy_if_exists(f"ref_{alg}_RR_Mean_Global", f"{alg}_rr_mean_ms", scale=1.0)

        sv1_c, rv5_c, rv6_c = f"ref_{alg}_S_Amp_V1", f"ref_{alg}_R_Amp_V5", f"ref_{alg}_R_Amp_V6"
        if all(c in out.columns for c in (sv1_c, rv5_c, rv6_c)):
            sv1 = pd.to_numeric(out[sv1_c], errors="coerce").abs() * 1000.0
            rv5 = pd.to_numeric(out[rv5_c], errors="coerce").clip(lower=0.0) * 1000.0
            rv6 = pd.to_numeric(out[rv6_c], errors="coerce").clip(lower=0.0) * 1000.0
            _add(f"{alg}_sokolow_lyon_uv", sv1 + np.maximum(rv5, rv6))

        sv3_c, ravl_c = f"ref_{alg}_S_Amp_V3", f"ref_{alg}_R_Amp_aVL"
        if sv3_c in out.columns and ravl_c in out.columns:
            sv3 = pd.to_numeric(out[sv3_c], errors="coerce").abs() * 1000.0
            ravl = pd.to_numeric(out[ravl_c], errors="coerce").clip(lower=0.0) * 1000.0
            _add(f"{alg}_cornell_uv", sv3 + ravl)

    clean = [
        c
        for c in cols
        if c not in proto.LEAKAGE_BLACKLIST
        and not c.lower().startswith("y_")
        and pd.api.types.is_numeric_dtype(out[c])
    ]
    assert len(clean) >= 20, f"FS5 built too few columns: {len(clean)}"
    return out, clean


# ==============================================================================
# STATISTICAL UTILITIES (Fast DeLong, Nested Platt, Quantile ECE, Rule Stats)
# ==============================================================================


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def paired_delong_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Exact paired DeLong test (Sun & Xu 2014): H0 is AUROC(a) == AUROC(b)."""
    y = np.asarray(y_true, dtype=int)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        return {"auc_a": np.nan, "auc_b": np.nan, "diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "z": np.nan, "p_value": np.nan}

    preds = np.vstack([np.asarray(p_a, dtype=np.float64), np.asarray(p_b, dtype=np.float64)])
    order = np.concatenate([np.where(pos_mask)[0], np.where(neg_mask)[0]])
    preds = preds[:, order]
    k = 2
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(preds[r, :m])
        ty[r] = _compute_midrank(preds[r, m:])
        tz[r] = _compute_midrank(preds[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = float(aucs[0] - aucs[1])
    var = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 0.0)
    if var <= 1e-18:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "ci_lo": diff, "ci_hi": diff, "z": 0.0, "p_value": 1.0}
    se = math.sqrt(var)
    z = diff / se
    pval = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "diff": round(diff, 4),
        "ci_lo": round(diff - 1.96 * se, 4),
        "ci_hi": round(diff + 1.96 * se, 4),
        "z": round(z, 3),
        "p_value": float(pval),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def quantile_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Quantile-binned Expected Calibration Error (appropriate for ~2% prevalence)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    ece = 0.0
    n = len(y)
    for b in range(len(edges) - 1):
        m = bin_ids == b
        if m.any():
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def nested_oof_platt_calibrate(
    oof_raw: np.ndarray,
    y_cv: np.ndarray,
    folds_cv: np.ndarray,
    f9_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Leak-free nested Platt scaling on Folds 1-8 OOF, then fit on F1-8 -> transform F9."""
    oof_cal = np.full_like(oof_raw, np.nan, dtype=np.float64)
    l_oof = _logit(oof_raw).reshape(-1, 1)
    y = np.asarray(y_cv, dtype=int)
    for fid in sorted(np.unique(folds_cv).astype(int).tolist()):
        va = folds_cv == fid
        tr = ~va
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(l_oof[tr], y[tr])
        oof_cal[va] = lr.predict_proba(l_oof[va])[:, 1]
    assert np.isfinite(oof_cal).all()

    lr_full = LogisticRegression(C=1.0, solver="lbfgs")
    lr_full.fit(l_oof, y)
    f9_cal = lr_full.predict_proba(_logit(f9_raw).reshape(-1, 1))[:, 1]
    return oof_cal, f9_cal, {"coef": float(lr_full.coef_[0, 0]), "intercept": float(lr_full.intercept_[0])}


def rule_metrics_row(name: str, partition: str, y_true: np.ndarray, score: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    valid = np.isfinite(s)
    yv, sv = y[valid], s[valid]
    if threshold is None:
        return {
            "rule": name,
            "partition": partition,
            "n": int(len(yv)),
            "n_pos": int(yv.sum()),
            "pos_rate_pred": np.nan,
            "auroc": round(float(roc_auc_score(yv, sv)), 4),
            "auprc": round(float(average_precision_score(yv, sv)), 4),
            "sens": np.nan,
            "spec": np.nan,
            "ppv": np.nan,
            "npv": np.nan,
            "f1": np.nan,
            "bal_acc": np.nan,
            "youden_j": np.nan,
        }
    pred = (sv > threshold).astype(int)
    tp = int(((pred == 1) & (yv == 1)).sum())
    tn = int(((pred == 0) & (yv == 0)).sum())
    fp = int(((pred == 1) & (yv == 0)).sum())
    fn = int(((pred == 0) & (yv == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "rule": name,
        "partition": partition,
        "n": int(len(yv)),
        "n_pos": int(yv.sum()),
        "pos_rate_pred": round(float(pred.mean()), 4),
        "auroc": round(float(0.5 * (sens + spec)), 4),
        "auprc": np.nan,
        "sens": round(sens, 4),
        "spec": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1": round(f1, 4),
        "bal_acc": round(0.5 * (sens + spec), 4),
        "youden_j": round(sens + spec - 1.0, 4),
    }


# ==============================================================================
# PIPELINE & MODEL BUILDERS (Leak-free + post-spline StandardScaler for SAGA)
# ==============================================================================


def _build_linear_prep(feature_cols: list[str], use_splines: bool) -> Any:
    spl_cols = [c for c in feature_cols if use_splines and c in SPLINE_CANDIDATES]
    num_cols = [c for c in feature_cols if c not in spl_cols]

    if spl_cols:
        transformers: list[tuple[str, Any, list[str]]] = [
            (
                "spl",
                Pipeline(
                    [
                        ("sanitize", FunctionTransformer(proto.sanitize_nonfinite)),
                        ("imputer", SimpleImputer(strategy="median")),
                        ("var", VarianceThreshold(0.0)),
                        ("scaler", RobustScaler()),
                        ("clip", FunctionTransformer(proto.clip_z10)),
                        (
                            "spline",
                            SplineTransformer(
                                n_knots=4,
                                degree=3,
                                knots="quantile",
                                extrapolation="linear",
                                include_bias=False,
                            ),
                        ),
                        # Post-spline standardization fixes SAGA conditioning under class_weight="balanced"
                        ("post_var", VarianceThreshold(0.0)),
                        ("post_scaler", StandardScaler()),
                        ("post_clip", FunctionTransformer(proto.clip_z10)),
                    ]
                ),
                spl_cols,
            )
        ]
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("sanitize", FunctionTransformer(proto.sanitize_nonfinite)),
                            ("imputer", SimpleImputer(strategy="median")),
                            ("var", VarianceThreshold(0.0)),
                            ("scaler", RobustScaler()),
                            ("clip", FunctionTransformer(proto.clip_z10)),
                        ]
                    ),
                    num_cols,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop")

    return Pipeline(
        [
            ("sanitize", FunctionTransformer(proto.sanitize_nonfinite)),
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(0.0)),
            ("scaler", RobustScaler()),
            ("clip", FunctionTransformer(proto.clip_z10)),
        ]
    )


def _make_logreg_clf(C: float, l1_ratio: float, seed: int, tol: float | None = None, max_iter: int | None = None) -> LogisticRegression:
    if l1_ratio > 0.0:
        return LogisticRegression(
            solver="saga",
            l1_ratio=float(l1_ratio),
            C=float(C),
            class_weight="balanced",
            tol=2e-3 if tol is None else float(tol),
            max_iter=1500 if max_iter is None else int(max_iter),
            random_state=seed,
        )
    return LogisticRegression(
        solver="lbfgs",
        l1_ratio=0.0,
        C=float(C),
        class_weight="balanced",
        tol=1e-4 if tol is None else float(tol),
        max_iter=1000 if max_iter is None else int(max_iter),
        random_state=seed,
    )


def make_clinical_linear_pipe(
    feature_cols: list[str],
    use_splines: bool = True,
    C: float = 0.05,
    l1_ratio: float = 0.0,
    seed: int = 42,
    tol: float | None = None,
    max_iter: int | None = None,
) -> Pipeline:
    """Leak-free regularized LogisticRegression (sklearn 1.8 l1_ratio API)."""
    prep = _build_linear_prep(feature_cols, use_splines=use_splines)
    clf = _make_logreg_clf(C=C, l1_ratio=l1_ratio, seed=seed, tol=tol, max_iter=max_iter)
    return Pipeline([("prep", prep), ("clf", clf)])


def _build_tree_estimator(
    family: str,
    params: dict[str, Any],
    spw: float,
    cfg: dict[str, Any],
    seed: int,
    n_jobs: int = 1,
) -> Any:
    proto.validate_tree_params(family, params, cfg)
    fam = family.lower()

    if fam == "catboost":
        return CatBoostClassifier(
            iterations=int(params["iterations"]),
            learning_rate=float(params["learning_rate"]),
            depth=int(params["depth"]),
            min_data_in_leaf=int(params["min_data_in_leaf"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            bootstrap_type="Bernoulli",
            subsample=float(params["subsample"]),
            rsm=float(params["rsm"]),
            scale_pos_weight=spw,
            random_seed=seed,
            thread_count=int(n_jobs),
            verbose=0,
            allow_writing_files=False,
        )
    if fam == "lightgbm":
        max_d = int(params["max_depth"])
        n_leaves = min(int(params["num_leaves"]), max(4, (2**max_d) - 1))
        return lgb.LGBMClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=max_d,
            num_leaves=n_leaves,
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=float(params["reg_lambda"]),
            reg_alpha=float(params["reg_alpha"]),
            scale_pos_weight=spw,
            force_col_wise=True,
            random_state=seed,
            n_jobs=int(n_jobs),
            verbose=-1,
        )
    if fam == "xgboost":
        return xgb.XGBClassifier(
            tree_method="hist",
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_child_weight=float(params["min_child_weight"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=float(params["reg_lambda"]),
            reg_alpha=float(params["reg_alpha"]),
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=int(n_jobs),
            verbosity=0,
        )
    raise ValueError(f"Unsupported tree family: {family}")


def _build_tree_pipe(
    family: str,
    params: dict[str, Any],
    y_tr: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    n_jobs: int = 1,
) -> Pipeline:
    spw = proto.compute_scale_pos_weight(y_tr)
    model = _build_tree_estimator(family, params, spw, cfg, seed, n_jobs=n_jobs)
    return proto.make_tree_imputer_pipeline(model)


# ==============================================================================
# LEAK-FREE PER-FOLD PREPROCESSING CACHE (fit strictly on each Train fold once!)
# ==============================================================================


def _prepare_linear_fold_cache(
    df_cv: pd.DataFrame,
    cols: list[str],
    y_cv: np.ndarray,
    use_splines: bool,
    cfg: dict[str, Any],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    cache = []
    for fid, tr_idx, va_idx in proto.iter_cv_folds(df_cv, cfg):
        X_tr_raw = df_cv.iloc[tr_idx][cols]
        fit_cols = [c for c in cols if np.isfinite(pd.to_numeric(X_tr_raw[c], errors="coerce").to_numpy(dtype=np.float64)).any()]
        prep = _build_linear_prep(fit_cols, use_splines=use_splines)
        X_tr_arr = prep.fit_transform(X_tr_raw[fit_cols])
        X_va_arr = prep.transform(df_cv.iloc[va_idx][fit_cols])
        cache.append((fid, va_idx, X_tr_arr, y_cv[tr_idx], X_va_arr, y_cv[va_idx]))
    return cache


def _prepare_tree_fold_cache(
    df_cv: pd.DataFrame,
    cols: list[str],
    y_cv: np.ndarray,
    cfg: dict[str, Any],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    cache = []
    for fid, tr_idx, va_idx in proto.iter_cv_folds(df_cv, cfg):
        X_tr_raw = df_cv.iloc[tr_idx][cols]
        fit_cols = [c for c in cols if np.isfinite(pd.to_numeric(X_tr_raw[c], errors="coerce").to_numpy(dtype=np.float64)).any()]
        imp = SimpleImputer(strategy="median")
        vt = VarianceThreshold(0.0)
        X_tr_arr = vt.fit_transform(imp.fit_transform(proto.sanitize_nonfinite(X_tr_raw[fit_cols]))).astype(np.float32)
        X_va_arr = vt.transform(imp.transform(proto.sanitize_nonfinite(df_cv.iloc[va_idx][fit_cols]))).astype(np.float32)
        y_tr = y_cv[tr_idx]
        spw = proto.compute_scale_pos_weight(y_tr)
        cache.append((fid, va_idx, X_tr_arr, y_tr, X_va_arr, spw))
    return cache


# ==============================================================================
# OPTIONAL LIGHTWEIGHT RESIDUAL TABULAR MLP (GPU direct tensor slicing)
# ==============================================================================

if HAS_TORCH:

    class _LightResTabularMLP(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.35) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, hidden_dim)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.lin1 = nn.Linear(hidden_dim, hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.lin2 = nn.Linear(hidden_dim, hidden_dim)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = h + self.drop(self.act(self.lin1(self.norm1(h))))
            h = h + self.drop(self.act(self.lin2(self.norm2(h))))
            return self.head(h).squeeze(-1)


def _fit_predict_mlp_fold(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    X_eval_dfs: list[pd.DataFrame],
    tab_cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    imp = SimpleImputer(strategy="median")
    vt = VarianceThreshold(0.0)
    scl = RobustScaler()
    X_tr = np.clip(scl.fit_transform(vt.fit_transform(imp.fit_transform(proto.sanitize_nonfinite(X_tr_df)))), -10.0, 10.0).astype(np.float32)
    X_evs = [
        np.clip(scl.transform(vt.transform(imp.transform(proto.sanitize_nonfinite(xe)))), -10.0, 10.0).astype(np.float32)
        for xe in X_eval_dfs
    ]

    model = _LightResTabularMLP(
        in_dim=X_tr.shape[1],
        hidden_dim=int(tab_cfg.get("mlp_hidden_dim", 64)),
        dropout=float(tab_cfg.get("mlp_dropout", 0.35)),
    ).to(device)
    spw = torch.tensor([proto.compute_scale_pos_weight(y_tr)], dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=spw)
    epochs = int(tab_cfg.get("mlp_epochs", 35))
    bs = int(tab_cfg.get("mlp_batch_size", 256))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tab_cfg.get("mlp_lr", 1e-3)),
        weight_decay=float(tab_cfg.get("mlp_weight_decay", 0.03)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Full fold fits easily in VRAM (~1 MB); avoids slow Python DataLoader overhead
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    n_tr = X_tr_t.shape[0]
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        p_tr = torch.sigmoid(model(X_tr_t)).cpu().numpy().astype(np.float64)
        p_evs = [
            torch.sigmoid(model(torch.from_numpy(xe).to(device))).cpu().numpy().astype(np.float64)
            for xe in X_evs
        ]
    return p_tr, p_evs


# ==============================================================================
# CORE CV + FOLD 9 EVALUATION + FAST TUNING (Fold 10 NEVER touched)
# ==============================================================================


def run_cv_and_f9(
    df_cv: pd.DataFrame,
    df_f9: pd.DataFrame,
    cols: list[str],
    target: str,
    fit_predict_fold_fn: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
    desc: str | None = None,
) -> dict[str, Any]:
    y_cv = df_cv[target].astype(int).to_numpy()
    y_f9 = df_f9[target].astype(int).to_numpy()
    folds_cv = df_cv["strat_fold"].astype(int).to_numpy()
    oof = np.full(len(df_cv), np.nan, dtype=np.float64)
    f9_preds = []
    tr_aucs = []
    va_aucs = []

    fold_iter = list(proto.iter_cv_folds(df_cv, cfg))
    if desc:
        bar = tqdm(fold_iter, total=len(fold_iter), desc=desc, leave=False, ncols=96)
    else:
        bar = fold_iter

    for fold_id, tr_idx, va_idx in bar:
        X_tr_raw = df_cv.iloc[tr_idx][cols]
        fit_cols = [c for c in cols if np.isfinite(pd.to_numeric(X_tr_raw[c], errors="coerce").to_numpy(dtype=np.float64)).any()]
        p_tr, p_va, p_f9 = fit_predict_fold_fn(
            X_tr_raw[fit_cols], y_cv[tr_idx], df_cv.iloc[va_idx][fit_cols], df_f9[fit_cols], fold_id
        )
        oof[va_idx] = p_va
        f9_preds.append(p_f9)
        if len(np.unique(y_cv[tr_idx])) == 2:
            tr_aucs.append(float(roc_auc_score(y_cv[tr_idx], p_tr)))
        if len(np.unique(y_cv[va_idx])) == 2:
            va_aucs.append(float(roc_auc_score(y_cv[va_idx], p_va)))

    assert np.isfinite(oof).all()
    f9_raw = np.mean(np.vstack(f9_preds), axis=0)
    oof_cal, f9_cal, platt_full_params = nested_oof_platt_calibrate(oof, y_cv, folds_cv, f9_raw)

    n_rep = int(cfg["protocol"].get("patient_eval_n_repeats", 100))
    seed = int(cfg["protocol"].get("seed", 42))
    m_oof_raw = proto.evaluate_predictions(y_cv, oof, df_cv["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
    m_oof_cal = proto.evaluate_predictions(y_cv, oof_cal, df_cv["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
    m_f9_cal = proto.evaluate_predictions(y_f9, f9_cal, df_f9["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)

    tr_auc = float(np.mean(tr_aucs))
    gap = tr_auc - m_oof_raw["ecg_auroc"]
    max_gap = float(cfg["protocol"].get("max_train_cv_gap_warn", 0.08))

    return {
        "oof_raw": oof,
        "oof_cal": oof_cal,
        "f9_raw": f9_raw,
        "f9_cal": f9_cal,
        "train_auroc_mean": round(tr_auc, 4),
        "oof_auroc": round(m_oof_raw["ecg_auroc"], 4),
        "fold_auroc_mean": round(float(np.mean(va_aucs)), 4),
        "fold_auroc_sd": round(float(np.std(va_aucs, ddof=1)), 4),
        "train_minus_cv_gap": round(gap, 4),
        "overfit_flag": bool(gap > max_gap),
        "oof_auprc": round(m_oof_raw["ecg_auprc"], 4),
        "oof_brier_raw": round(m_oof_raw["ecg_brier"], 4),
        "oof_brier_cal": round(m_oof_cal["ecg_brier"], 4),
        "oof_logloss_cal": round(float(log_loss(y_cv, np.clip(oof_cal, 1e-6, 1 - 1e-6))), 4),
        "oof_ece_cal": round(quantile_ece(y_cv, oof_cal), 4),
        "patient_auroc_mean": round(m_oof_raw["patient_auroc_mean"], 4),
        "patient_auroc_p025": round(m_oof_raw["patient_auroc_p025"], 4),
        "patient_auroc_p975": round(m_oof_raw["patient_auroc_p975"], 4),
        "patient_auprc_mean": round(m_oof_raw["patient_auprc_mean"], 4),
        "f9_auroc": round(m_f9_cal["ecg_auroc"], 4),
        "f9_auprc": round(m_f9_cal["ecg_auprc"], 4),
        "f9_brier_cal": round(m_f9_cal["ecg_brier"], 4),
        "platt_oof_to_f9_params": platt_full_params,
    }


def tune_tree_optuna(
    family: str,
    df_cv: pd.DataFrame,
    cols: list[str],
    target: str,
    cfg: dict[str, Any],
    n_trials: int,
    seed: int,
    fold_cache: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
    label: str = "",
) -> dict[str, Any]:
    proto.assert_optuna_budget(n_trials, df_cv, cfg)
    y_cv = df_cv[target].astype(int).to_numpy()
    penalty_w = float(cfg["tabular"].get("overfit_penalty_weight", 0.5))
    max_gap = float(cfg["protocol"].get("max_train_cv_gap_warn", 0.08))
    tc = cfg["protocol"]["tree_constraints"]
    d_lo, d_hi = int(tc["max_depth"][0]), int(tc["max_depth"][1])
    mc_lo, mc_hi = int(tc["min_child_samples"][0]), int(tc["min_child_samples"][1])
    ss_lo, ss_hi = float(tc["subsample"][0]), float(tc["subsample"][1])
    cs_lo, cs_hi = float(tc["colsample_bytree"][0]), float(tc["colsample_bytree"][1])
    rl_lo = float(tc["reg_lambda"][0])

    if fold_cache is None:
        fold_cache = _prepare_tree_fold_cache(df_cv, cols, y_cv, cfg)

    def _suggest(trial: Any) -> dict[str, Any]:
        fam = family.lower()
        if fam == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 100, 420, step=40),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "depth": trial.suggest_int("depth", d_lo, d_hi),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", mc_lo, mc_hi),
                "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                "rsm": trial.suggest_float("rsm", cs_lo, cs_hi),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", rl_lo, 80.0, log=True),
            }
        if fam == "lightgbm":
            md = trial.suggest_int("max_depth", d_lo, d_hi)
            nl_hi = min(15, max(7, (2**md) - 1))
            nl_lo = min(7, nl_hi) if md >= 3 else 4
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 360, step=40),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.055, log=True),
                "max_depth": md,
                "num_leaves": trial.suggest_int("num_leaves", nl_lo, nl_hi),
                "min_child_samples": trial.suggest_int("min_child_samples", max(mc_lo, 40), mc_hi),
                "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                "colsample_bytree": trial.suggest_float("colsample_bytree", cs_lo, cs_hi),
                "reg_lambda": trial.suggest_float("reg_lambda", max(rl_lo, 8.0), 100.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            }
        if fam == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 360, step=40),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.055, log=True),
                "max_depth": trial.suggest_int("max_depth", d_lo, d_hi),
                "min_child_weight": trial.suggest_float("min_child_weight", 8.0, 45.0, log=True),
                "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                "colsample_bytree": trial.suggest_float("colsample_bytree", cs_lo, cs_hi),
                "reg_lambda": trial.suggest_float("reg_lambda", max(rl_lo, 8.0), 100.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            }
        raise ValueError(family)

    def _default_params() -> dict[str, Any]:
        fam = family.lower()
        if fam == "catboost":
            return {"iterations": 220, "learning_rate": 0.03, "depth": 3, "min_data_in_leaf": 60, "subsample": 0.80, "rsm": 0.70, "l2_leaf_reg": 20.0}
        if fam == "lightgbm":
            return {"n_estimators": 160, "learning_rate": 0.03, "max_depth": 3, "num_leaves": 7, "min_child_samples": 60, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 25.0, "reg_alpha": 1.0}
        return {"n_estimators": 160, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 15.0, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 25.0, "reg_alpha": 1.0}

    if not HAS_OPTUNA or n_trials <= 0:
        return _default_params()

    fam_l = family.lower()
    use_fold_threads = fam_l in ("lightgbm", "xgboost")

    def _fit_one_fold(item: tuple[Any, dict[str, Any]]) -> tuple[np.ndarray, float, np.ndarray]:
        (fid, va_idx, X_tr_arr, y_tr, X_va_arr, spw), params = item
        nj = 1 if use_fold_threads else CATBOOST_THREADS
        model = _build_tree_estimator(family, params, spw, cfg, seed + fid, n_jobs=nj)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_tr_arr, y_tr)
            p_tr = model.predict_proba(X_tr_arr)[:, 1]
            p_va = model.predict_proba(X_va_arr)[:, 1]
        return va_idx, float(roc_auc_score(y_tr, p_tr)), p_va

    best_seen = {"obj": -1e9, "auc": 0.0, "gap": 0.0}
    with tqdm(total=n_trials, desc=label or f"  Optuna {family}", leave=False, ncols=96) as pbar:
        def _objective(trial: Any) -> float:
            params = _suggest(trial)
            oof = np.full(len(y_cv), np.nan, dtype=np.float64)
            tr_aucs: list[float] = []
            items = [(fc, params) for fc in fold_cache]
            if use_fold_threads:
                with ThreadPoolExecutor(max_workers=FOLD_WORKERS) as ex:
                    for va_idx, tr_auc, p_va in ex.map(_fit_one_fold, items):
                        oof[va_idx] = p_va
                        tr_aucs.append(tr_auc)
            else:
                for it in items:
                    va_idx, tr_auc, p_va = _fit_one_fold(it)
                    oof[va_idx] = p_va
                    tr_aucs.append(tr_auc)
            oof_auc = float(roc_auc_score(y_cv, oof))
            gap = float(np.mean(tr_aucs)) - oof_auc
            obj = oof_auc - penalty_w * max(0.0, gap - max_gap)
            trial.set_user_attr("oof_auc", round(oof_auc, 4))
            trial.set_user_attr("gap", round(gap, 4))
            if obj > best_seen["obj"]:
                best_seen["obj"] = obj
                best_seen["auc"] = oof_auc
                best_seen["gap"] = gap
            pbar.update(1)
            pbar.set_postfix(best=f"{best_seen['auc']:.4f}", gap=f"{best_seen['gap']:+.3f}")
            return obj

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.enqueue_trial(_default_params())
        study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def tune_linear_grid(
    df_cv: pd.DataFrame,
    cols: list[str],
    target: str,
    use_splines: bool,
    cfg: dict[str, Any],
    seed: int,
    l1_ratios: tuple[float, ...] = (0.0, 0.25, 0.6),
    label: str = "",
) -> dict[str, Any]:
    """
    Fast leak-free grid search:
      - Fits preprocessing strictly on Train ONCE per fold (reused across grid configs).
      - Runs the 8 folds in parallel across threads.
      - Pure L2 skips slow SAGA fits when l1_ratios=(0.0,).
    """
    y_cv = df_cv[target].astype(int).to_numpy()
    penalty_w = float(cfg["tabular"].get("overfit_penalty_weight", 0.5))
    max_gap = float(cfg["protocol"].get("max_train_cv_gap_warn", 0.08))
    fold_cache = _prepare_linear_fold_cache(df_cv, cols, y_cv, use_splines=use_splines, cfg=cfg)

    candidates = [
        {"C": c, "l1_ratio": lr}
        for c in (0.005, 0.01, 0.03, 0.05, 0.1, 0.3)
        for lr in l1_ratios
    ]

    def _fit_one_fold(item: tuple[Any, dict[str, Any]]) -> tuple[np.ndarray, float, np.ndarray]:
        (fid, va_idx, X_tr_arr, y_tr, X_va_arr, _), cand = item
        # Fast tolerance during grid search; stricter refit afterwards
        clf = _make_logreg_clf(
            C=cand["C"],
            l1_ratio=cand["l1_ratio"],
            seed=seed + fid,
            tol=3e-3 if cand["l1_ratio"] > 0.0 else 1e-4,
            max_iter=800 if cand["l1_ratio"] > 0.0 else 600,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_tr_arr, y_tr)
            p_tr = clf.predict_proba(X_tr_arr)[:, 1]
            p_va = clf.predict_proba(X_va_arr)[:, 1]
        return va_idx, float(roc_auc_score(y_tr, p_tr)), p_va

    best_obj = -1e9
    best_auc = 0.0
    best_params = {"C": 0.05, "l1_ratio": float(l1_ratios[0])}

    with tqdm(total=len(candidates), desc=label or "  Grid LogReg", leave=False, ncols=96) as pbar:
        with ThreadPoolExecutor(max_workers=FOLD_WORKERS) as ex:
            for cand in candidates:
                oof = np.full(len(y_cv), np.nan, dtype=np.float64)
                tr_aucs: list[float] = []
                for va_idx, tr_auc, p_va in ex.map(_fit_one_fold, [(fc, cand) for fc in fold_cache]):
                    oof[va_idx] = p_va
                    tr_aucs.append(tr_auc)
                oof_auc = float(roc_auc_score(y_cv, oof))
                gap = float(np.mean(tr_aucs)) - oof_auc
                obj = oof_auc - penalty_w * max(0.0, gap - max_gap)
                if obj > best_obj:
                    best_obj = obj
                    best_auc = oof_auc
                    best_params = dict(cand)
                pbar.update(1)
                pbar.set_postfix(best=f"{best_auc:.4f}", C=best_params["C"], l1=best_params["l1_ratio"])
    return best_params


def extract_odds_ratios(
    df_cv: pd.DataFrame,
    cols: list[str],
    target: str,
    C: float,
    cfg: dict[str, Any],
    fs_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Extract interpretable L2 Odds Ratios per 1-IQR (RobustScaler unit) across the 8 folds."""
    y_cv = df_cv[target].astype(int).to_numpy()
    coefs_by_col: dict[str, list[float]] = {c: [] for c in cols}
    iqrs: dict[str, list[float]] = {c: [] for c in cols}

    for fold_id, tr_idx, _ in proto.iter_cv_folds(df_cv, cfg):
        X_tr = df_cv.iloc[tr_idx][cols]
        pipe = make_clinical_linear_pipe(cols, use_splines=False, C=C, l1_ratio=0.0, seed=seed + fold_id)
        pipe.fit(X_tr, y_cv[tr_idx])
        kept_mask = pipe.named_steps["prep"].named_steps["var"].get_support()
        kept_cols = [c for c, k in zip(cols, kept_mask) if k]
        w = pipe.named_steps["clf"].coef_.ravel()
        scales = pipe.named_steps["prep"].named_steps["scaler"].scale_
        for c, wi, si in zip(kept_cols, w, scales):
            coefs_by_col[c].append(float(wi))
            iqrs[c].append(float(si))

    rows = []
    for c in cols:
        ws = np.asarray(coefs_by_col[c], dtype=np.float64)
        if ws.size == 0:
            continue
        m_w = float(ws.mean())
        sd_w = float(ws.std(ddof=1)) if ws.size > 1 else 0.0
        rows.append(
            {
                "feature_set": fs_name,
                "feature": c,
                "iqr_median_across_folds": round(float(np.median(iqrs[c])), 4),
                "coef_mean": round(m_w, 4),
                "coef_fold_sd": round(sd_w, 4),
                "OR_per_IQR": round(math.exp(m_w), 3),
                "OR_fold_lo_2sd": round(math.exp(m_w - 2.0 * sd_w), 3),
                "OR_fold_hi_2sd": round(math.exp(m_w + 2.0 * sd_w), 3),
                "OR_per_1_unit": round(math.exp(m_w / max(float(np.median(iqrs[c])), 1e-6)), 5),
            }
        )
    rows.sort(key=lambda r: abs(r["coef_mean"]), reverse=True)
    return rows


# ==============================================================================
# PLOTS (Light background, clean publication layout)
# ==============================================================================


def plot_ladder_ablation(ladder_df: pd.DataFrame, target: str, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200, facecolor="white")

    fs_order = ["FS1", "FS2", "FS3", "FS4", "FS5"]
    x_pos = np.arange(len(fs_order))
    lin_aucs, best_aucs = [], []
    for fs in fs_order:
        sub = ladder_df.loc[ladder_df["feature_set"] == fs]
        if sub.empty:
            lin_aucs.append(np.nan)
            best_aucs.append(np.nan)
            continue
        best_aucs.append(float(sub["oof_auroc"].max()))
        lsub = sub.loc[sub["model"].str.contains("LogReg")]
        lin_aucs.append(float(lsub["oof_auroc"].max()) if not lsub.empty else np.nan)

    ax1.plot(x_pos, lin_aucs, marker="o", lw=2.0, color="#0284c7", label="Best LogReg / Spline")
    ax1.plot(x_pos, best_aucs, marker="s", lw=2.0, ls="--", color="#0f172a", label="Best model in FS")
    for xi, lv, bv in zip(x_pos, lin_aucs, best_aucs):
        if math.isfinite(bv):
            ax1.text(xi, bv + 0.004, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
        if math.isfinite(lv) and abs(bv - lv) > 0.006:
            ax1.text(xi, lv - 0.006, f"{lv:.3f}", ha="center", va="top", fontsize=7.4, color="#0284c7")

    vals_all = [v for v in lin_aucs + best_aucs if math.isfinite(v)]
    if vals_all:
        y_lo = max(0.45, min(vals_all) - 0.04)
        y_hi = min(1.0, max(vals_all) + 0.03)
        ax1.set_ylim(y_lo, y_hi)
    ax1.axvline(3.5, color="#94a3b8", ls=":", lw=1.1)
    ax1.text(3.55, ax1.get_ylim()[0] + 0.005, "Track B\nceiling →", fontsize=7.2, color="#64748b", va="bottom")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["FS1\n(PTFV1)", "FS2\n(+age/sex)", "FS3\n(Atrial)", "FS4\n(+Vent/QTc)", "FS5\n(PTB-XL+)"])
    ax1.set_ylabel("8-fold OOF AUROC (Folds 1–8)")
    ax1.set_title(f"A. Feature-Set Ablation ({target})", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.22)

    fs4 = ladder_df.loc[ladder_df["feature_set"].isin(["FS4", "FS4_BLEND"])].copy().sort_values("oof_auroc")
    if not fs4.empty:
        y_pos = np.arange(len(fs4))
        ax2.barh(y_pos - 0.16, fs4["oof_auroc"], height=0.32, color="#0284c7", label="OOF AUROC (F1–8)")
        ax2.barh(y_pos + 0.16, fs4["train_auroc_mean"], height=0.32, color="#cbd5e1", label="Train AUROC (mean)")
        for yi, o, t, g in zip(y_pos, fs4["oof_auroc"], fs4["train_auroc_mean"], fs4["train_minus_cv_gap"]):
            t_disp = t if math.isfinite(t) else o
            g_str = f" (Δ{g:+.3f})" if math.isfinite(g) else ""
            ax2.text(max(o, t_disp) + 0.004, yi, f"OOF {o:.3f}{g_str}", va="center", fontsize=7.5, color="#0f172a")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(fs4["model"].tolist(), fontsize=8.2)
        ax2.set_xlabel("AUROC")
        ax2.set_title(f"B. Model Families & Train–CV Gap (FS4, {target})", fontweight="bold", pad=10)
        lo_x = max(0.5, float(fs4["oof_auroc"].min()) - 0.06)
        hi_x = min(1.04, float(max(fs4["train_auroc_mean"].dropna().max() if fs4["train_auroc_mean"].notna().any() else 0.0, fs4["oof_auroc"].max())) + 0.09)
        ax2.set_xlim(lo_x, hi_x)
        ax2.legend(loc="lower right", fontsize=7.8)
        ax2.grid(axis="x", alpha=0.22)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_odds_ratios(or_rows: list[dict[str, Any]], target: str, out_path: Path) -> None:
    df = pd.DataFrame(or_rows)
    df = df.loc[df["feature_set"] == "FS4"].head(16).copy()
    if df.empty:
        return
    df = df.iloc[::-1].reset_index(drop=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=200, facecolor="white")
    y_pos = np.arange(len(df))
    ors = df["OR_per_IQR"].to_numpy()
    lo = df["OR_fold_lo_2sd"].to_numpy()
    hi = df["OR_fold_hi_2sd"].to_numpy()
    ax.axvline(1.0, color="#dc2626", ls="--", lw=1.1, alpha=0.8)
    ax.errorbar(ors, y_pos, xerr=[np.maximum(0, ors - lo), np.maximum(0, hi - ors)], fmt="o", color="#0f172a", ecolor="#0284c7", elinewidth=1.6, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["feature"].tolist(), fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Odds Ratio per 1-IQR (8-fold L2 mean ± 2 fold-SD, log scale)")
    ax.set_title(f"Interpretable L2 Odds Ratios on FS4 ({target}, Folds 1–8)", fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7: Tabular model ladder (FS1-FS5, Fold 10 strictly locked).")
    parser.add_argument("--config", type=str, default=str(proto.REPO_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--target", type=str, default="y_primary", help="y_primary | y_aux_lvh | y_aux_mi")
    parser.add_argument("--trials", type=int, default=None, help="Override Optuna trial count (<=35)")
    parser.add_argument("--no-mlp", action="store_true", help="Skip optional PyTorch Residual Tabular MLP")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = proto.load_config(Path(args.config))
    tab_cfg = cfg["tabular"]
    p_cfg = cfg["protocol"]
    target = str(args.target)
    seed = int(p_cfg.get("seed", 42))
    n_trials = int(args.trials) if args.trials is not None else int(tab_cfg.get("optuna_trials", 30))
    run_mlp = bool(tab_cfg.get("run_optional_mlp", True)) and not args.no_mlp and HAS_TORCH
    gpu_name = torch.cuda.get_device_name(0) if (HAS_TORCH and torch.cuda.is_available()) else "CPU"

    print("=" * 84)
    print(f"STEP 7: TABULAR LADDER (target={target} | Fold 10 STRICTLY LOCKED)")
    print("=" * 84)
    print(
        f"Libraries -> optuna={HAS_OPTUNA} (trials={n_trials}) | catboost={HAS_CATBOOST} "
        f"| lightgbm={HAS_LGBM} | xgboost={HAS_XGB} | torch={HAS_TORCH} (mlp_dev={gpu_name}, run={run_mlp}) | tqdm={HAS_TQDM}"
    )
    print(f"Parallel  -> fold_workers={FOLD_WORKERS} (LogReg/LGBM/XGB n_jobs=1 per fold) | catboost_threads={CATBOOST_THREADS}")

    # Strictly drop Fold 10 at load time
    df_a_all = add_track_a_derived_features(proto.load_track(cfg, "A", include_test=False))
    df_b_raw = proto.load_track(cfg, "B", include_test=False)
    df_b_all, fs5_cols = build_fs5_frame(df_b_raw)

    cv_folds = [int(f) for f in p_cfg["train_cv_folds"]]
    val_fold = int(p_cfg["val_fold"])

    df_a_cv = df_a_all.loc[df_a_all["strat_fold"].isin(cv_folds)].reset_index(drop=True)
    df_a_f9 = df_a_all.loc[df_a_all["strat_fold"] == val_fold].reset_index(drop=True)
    df_b_cv = df_b_all.loc[df_b_all["strat_fold"].isin(cv_folds)].reset_index(drop=True)
    df_b_f9 = df_b_all.loc[df_b_all["strat_fold"] == val_fold].reset_index(drop=True)

    assert np.array_equal(df_a_cv["ecg_id"].to_numpy(), df_b_cv["ecg_id"].to_numpy()), "Track A/B F1-8 misalignment!"
    assert np.array_equal(df_a_f9["ecg_id"].to_numpy(), df_b_f9["ecg_id"].to_numpy()), "Track A/B F9 misalignment!"
    assert 10 not in set(df_a_cv["strat_fold"].unique()) and 10 not in set(df_a_f9["strat_fold"].unique())

    y_cv = df_a_cv[target].astype(int).to_numpy()
    y_f9 = df_a_f9[target].astype(int).to_numpy()
    folds_cv = df_a_cv["strat_fold"].astype(int).to_numpy()
    print(
        f"Data ready -> F1-8: {len(df_a_cv):,} rows ({int(y_cv.sum())} pos, prev={y_cv.mean()*100:.2f}%) "
        f"| F9: {len(df_a_f9):,} rows ({int(y_f9.sum())} pos) | FS5 cols={len(fs5_cols)}",
        flush=True,
    )

    # 1) Clinical Rule Baselines (no learned parameters)
    rule_rows = [
        rule_metrics_row("TrackA_PTFV1_gt_4000", "Folds_1-8", y_cv, df_a_cv["ptfv1_classic_uv_ms"].to_numpy(), 4000.0),
        rule_metrics_row("TrackA_PTFV1_gt_5000", "Folds_1-8", y_cv, df_a_cv["ptfv1_classic_uv_ms"].to_numpy(), 5000.0),
        rule_metrics_row("TrackA_PTFV1_continuous", "Folds_1-8", y_cv, df_a_cv["ptfv1_classic_uv_ms"].to_numpy(), None),
        rule_metrics_row("TrackA_PTFV1_gt_4000", "Fold_9_Val", y_f9, df_a_f9["ptfv1_classic_uv_ms"].to_numpy(), 4000.0),
        rule_metrics_row("TrackA_PTFV1_gt_5000", "Fold_9_Val", y_f9, df_a_f9["ptfv1_classic_uv_ms"].to_numpy(), 5000.0),
        rule_metrics_row("TrackA_PTFV1_continuous", "Fold_9_Val", y_f9, df_a_f9["ptfv1_classic_uv_ms"].to_numpy(), None),
    ]
    if "unig_ptfv1_negprod_uv_ms" in df_b_cv.columns:
        rule_rows.append(rule_metrics_row("UNIG_negprod_gt_4000", "Folds_1-8", y_cv, df_b_cv["unig_ptfv1_negprod_uv_ms"].to_numpy(), 4000.0))
        rule_rows.append(rule_metrics_row("UNIG_negprod_continuous", "Folds_1-8", y_cv, df_b_cv["unig_ptfv1_negprod_uv_ms"].to_numpy(), None))
    if "12sl_ptfv1_negprod_uv_ms" in df_b_cv.columns:
        rule_rows.append(rule_metrics_row("12SL_negprod_gt_4000", "Folds_1-8", y_cv, df_b_cv["12sl_ptfv1_negprod_uv_ms"].to_numpy(), 4000.0))
        rule_rows.append(rule_metrics_row("12SL_negprod_continuous", "Folds_1-8", y_cv, df_b_cv["12sl_ptfv1_negprod_uv_ms"].to_numpy(), None))
    print("\n--- 1. CLINICAL RULE BASELINES (Folds 1-8) ---")
    print(pd.DataFrame(rule_rows).loc[lambda d: d["partition"] == "Folds_1-8"].to_string(index=False), flush=True)

    # 2) Run Tabular Model Ladder across FS1 -> FS5
    feature_sets: list[tuple[str, str, pd.DataFrame, pd.DataFrame, list[str]]] = [
        ("FS1", "Track_A", df_a_cv, df_a_f9, FS1_COLS),
        ("FS2", "Track_A", df_a_cv, df_a_f9, FS2_COLS),
        ("FS3", "Track_A", df_a_cv, df_a_f9, FS3_COLS),
        ("FS4", "Track_A", df_a_cv, df_a_f9, FS4_COLS),
        ("FS5", "Track_B", df_b_cv, df_b_f9, fs5_cols),
    ]

    ladder_rows: list[dict[str, Any]] = []
    or_rows: list[dict[str, Any]] = []
    preds_store: dict[str, np.ndarray] = {
        "cv_ecg_id": df_a_cv["ecg_id"].to_numpy(),
        "cv_patient_id": df_a_cv["patient_id"].to_numpy(),
        "cv_fold": folds_cv,
        "cv_y": y_cv,
        "f9_ecg_id": df_a_f9["ecg_id"].to_numpy(),
        "f9_patient_id": df_a_f9["patient_id"].to_numpy(),
        "f9_y": y_f9,
    }
    platt_params_map: dict[str, dict[str, float]] = {}

    def _record(fs: str, track: str, mname: str, n_feat: int, res: dict[str, Any], params: dict[str, Any], elapsed_s: float) -> None:
        key = f"{fs}__{mname}"
        preds_store[f"oof_raw__{key}"] = res["oof_raw"]
        preds_store[f"oof_cal__{key}"] = res["oof_cal"]
        preds_store[f"f9_raw__{key}"] = res["f9_raw"]
        preds_store[f"f9_cal__{key}"] = res["f9_cal"]
        platt_params_map[key] = res["platt_oof_to_f9_params"]
        row = {
            "feature_set": fs,
            "track": track,
            "model": mname,
            "n_features": n_feat,
            **{k: v for k, v in res.items() if k not in ("oof_raw", "oof_cal", "f9_raw", "f9_cal", "platt_oof_to_f9_params")},
            "best_params_json": json.dumps(params, default=proto.json_default),
        }
        ladder_rows.append(row)
        print(
            f"  [{fs}|{mname:20s}] OOF={res['oof_auroc']:.4f} (pt={res['patient_auroc_mean']:.4f}) "
            f"| AP={res['oof_auprc']:.4f} | Brier_c={res['oof_brier_cal']:.4f} | Gap={res['train_minus_cv_gap']:+.4f} "
            f"| F9={res['f9_auroc']:.4f} | {elapsed_s:5.1f}s{' [OVERFIT]' if res['overfit_flag'] else ''}",
            flush=True,
        )

    def _fit_lin_fold(
        xtr: pd.DataFrame,
        ytr: np.ndarray,
        xva: pd.DataFrame,
        xf9: pd.DataFrame,
        fid: int,
        use_splines: bool,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pipe = make_clinical_linear_pipe(
            list(xtr.columns),
            use_splines=use_splines,
            C=float(params["C"]),
            l1_ratio=float(params["l1_ratio"]),
            seed=seed + fid,
            tol=1e-3 if float(params["l1_ratio"]) > 0.0 else 1e-4,
            max_iter=2000 if float(params["l1_ratio"]) > 0.0 else 1500,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(xtr, ytr)
            return pipe.predict_proba(xtr)[:, 1], pipe.predict_proba(xva)[:, 1], pipe.predict_proba(xf9)[:, 1]

    print("\n--- 2. MODEL LADDER (Folds 1-8 CV; Fold 9 strictly held out from tuning) ---")
    for fs_name, trk_name, d_cv, d_f9, cols in feature_sets:
        print(f"\n>>> {fs_name} ({trk_name}, {len(cols)} features)", flush=True)

        # (a) Interpretable Pure L2 Linear (ONLY searches l1_ratio=0.0 -> 3x faster!)
        t_m = time.perf_counter()
        bp_l2 = tune_linear_grid(
            d_cv, cols, target, use_splines=False, cfg=cfg, seed=seed,
            l1_ratios=(0.0,), label=f"  {fs_name} Grid L2",
        )
        res_l2 = run_cv_and_f9(
            d_cv, d_f9, cols, target,
            lambda xtr, ytr, xva, xf9, fid, p=bp_l2: _fit_lin_fold(xtr, ytr, xva, xf9, fid, False, p),
            cfg,
        )
        _record(fs_name, trk_name, "LogReg_L2", len(cols), res_l2, bp_l2, time.perf_counter() - t_m)
        if fs_name in ("FS2", "FS4"):
            or_rows.extend(extract_odds_ratios(d_cv, cols, target, bp_l2["C"], cfg, fs_name, seed))

        # (b) Regularized ElasticNet / L2 + SplineTransformer (with post-spline StandardScaler)
        t_m = time.perf_counter()
        bp_spl = tune_linear_grid(
            d_cv, cols, target, use_splines=True, cfg=cfg, seed=seed + 100,
            l1_ratios=(0.0, 0.25, 0.6), label=f"  {fs_name} Grid Spline",
        )
        res_spl = run_cv_and_f9(
            d_cv, d_f9, cols, target,
            lambda xtr, ytr, xva, xf9, fid, p=bp_spl: _fit_lin_fold(xtr, ytr, xva, xf9, fid, True, p),
            cfg,
        )
        _record(fs_name, trk_name, "LogReg_Spline", len(cols), res_spl, bp_spl, time.perf_counter() - t_m)

        # (c) Tree families + optional GPU MLP on FS3, FS4, and FS5
        if fs_name in ("FS3", "FS4", "FS5"):
            tree_cache = _prepare_tree_fold_cache(d_cv, cols, y_cv, cfg)

            for fam, avail, label in (
                ("catboost", HAS_CATBOOST, "CatBoost"),
                ("lightgbm", HAS_LGBM, "LightGBM"),
                ("xgboost", HAS_XGB, "XGBoost"),
            ):
                if not avail:
                    print(f"  [{fs_name}|{label:20s}] SKIPPED (package not installed)", flush=True)
                    continue
                t_m = time.perf_counter()
                bp_t = tune_tree_optuna(
                    fam, d_cv, cols, target, cfg, n_trials=n_trials, seed=seed + 200,
                    fold_cache=tree_cache, label=f"  {fs_name} {label}",
                )
                refit_nj = CATBOOST_THREADS if fam == "catboost" else min(4, N_CPU)
                def _fit_t(xtr, ytr, xva, xf9, fid, f=fam, p=bp_t, nj=refit_nj):
                    pipe = _build_tree_pipe(f, p, ytr, cfg, seed + fid, n_jobs=nj)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pipe.fit(xtr, ytr)
                        return pipe.predict_proba(xtr)[:, 1], pipe.predict_proba(xva)[:, 1], pipe.predict_proba(xf9)[:, 1]
                res_t = run_cv_and_f9(d_cv, d_f9, cols, target, _fit_t, cfg, desc=f"  {fs_name} {label} refit")
                _record(fs_name, trk_name, label, len(cols), res_t, bp_t, time.perf_counter() - t_m)

            if run_mlp:
                t_m = time.perf_counter()
                res_mlp = run_cv_and_f9(
                    d_cv, d_f9, cols, target,
                    lambda xtr, ytr, xva, xf9, fid: (
                        lambda out: (out[0], out[1][0], out[1][1])
                    )(_fit_predict_mlp_fold(xtr, ytr, [xva, xf9], tab_cfg, seed + 500 + fid)),
                    cfg,
                    desc=f"  {fs_name} ResMLP CV",
                )
                _record(
                    fs_name, trk_name, "ResTabularMLP", len(cols), res_mlp,
                    {"hidden_dim": tab_cfg.get("mlp_hidden_dim", 64), "dropout": tab_cfg.get("mlp_dropout", 0.35), "epochs": tab_cfg.get("mlp_epochs", 35), "device": gpu_name},
                    time.perf_counter() - t_m,
                )

    ladder_df = pd.DataFrame(ladder_rows)

    # 3) Simple Blend (Track A FS3/FS4 ONLY: weighted calibrated logit of Best Linear + Best Tree)
    print("\n--- 3. SIMPLE BLEND (Track A FS3/FS4 only; weights fit strictly on nested-cal F1-8 OOF) ---")
    ta_sub = ladder_df.loc[ladder_df["feature_set"].isin(["FS3", "FS4"])].copy()
    lin_sub = ta_sub.loc[ta_sub["model"].str.contains("LogReg")].sort_values(["overfit_flag", "oof_auroc"], ascending=[True, False])
    tree_sub = ta_sub.loc[ta_sub["model"].isin(["CatBoost", "LightGBM", "XGBoost"])].sort_values(["overfit_flag", "oof_auroc"], ascending=[True, False])

    blend_info: dict[str, Any] = {"accepted": False}
    if not lin_sub.empty and not tree_sub.empty:
        best_lin_row = lin_sub.iloc[0]
        best_tree_row = tree_sub.iloc[0]
        k_lin = f"{best_lin_row['feature_set']}__{best_lin_row['model']}"
        k_tree = f"{best_tree_row['feature_set']}__{best_tree_row['model']}"
        zl_oof = _logit(preds_store[f"oof_cal__{k_lin}"])
        zt_oof = _logit(preds_store[f"oof_cal__{k_tree}"])
        zl_f9 = _logit(preds_store[f"f9_cal__{k_lin}"])
        zt_f9 = _logit(preds_store[f"f9_cal__{k_tree}"])

        ws = np.linspace(0.0, 1.0, 51)
        best_ll = 1e9
        best_w = 0.5
        for w in ws:
            pb = _sigmoid(w * zl_oof + (1.0 - w) * zt_oof)
            ll = float(log_loss(y_cv, np.clip(pb, 1e-6, 1 - 1e-6)))
            if ll < best_ll:
                best_ll = ll
                best_w = float(w)

        oof_blend = _sigmoid(best_w * zl_oof + (1.0 - best_w) * zt_oof)
        f9_blend = _sigmoid(best_w * zl_f9 + (1.0 - best_w) * zt_f9)
        n_rep = int(p_cfg.get("patient_eval_n_repeats", 100))
        mb_oof = proto.evaluate_predictions(y_cv, oof_blend, df_a_cv["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
        mb_f9 = proto.evaluate_predictions(y_f9, f9_blend, df_a_f9["patient_id"].to_numpy(), n_patient_repeats=n_rep, seed=seed)
        single_best_auc = max(float(best_lin_row["oof_auroc"]), float(best_tree_row["oof_auroc"]))
        single_best_ll = min(float(best_lin_row["oof_logloss_cal"]), float(best_tree_row["oof_logloss_cal"]))
        beats_auc = mb_oof["ecg_auroc"] > single_best_auc + 1e-4
        beats_ll = best_ll < single_best_ll - 1e-4
        accepted = bool(beats_auc or (not bool(tab_cfg.get("blend_require_strict_gain", True)) and beats_ll))

        dl_vs_lin = paired_delong_test(y_cv, oof_blend, preds_store[f"oof_raw__{k_lin}"])
        dl_vs_tree = paired_delong_test(y_cv, oof_blend, preds_store[f"oof_raw__{k_tree}"])
        blend_info = {
            "linear_model": k_lin,
            "tree_model": k_tree,
            "w_linear": round(best_w, 2),
            "w_tree": round(1.0 - best_w, 2),
            "oof_auroc": round(mb_oof["ecg_auroc"], 4),
            "oof_auprc": round(mb_oof["ecg_auprc"], 4),
            "oof_brier_cal": round(mb_oof["ecg_brier"], 4),
            "oof_logloss_cal": round(best_ll, 4),
            "oof_ece_cal": round(quantile_ece(y_cv, oof_blend), 4),
            "patient_auroc_mean": round(mb_oof["patient_auroc_mean"], 4),
            "f9_auroc": round(mb_f9["ecg_auroc"], 4),
            "f9_auprc": round(mb_f9["ecg_auprc"], 4),
            "f9_brier_cal": round(mb_f9["ecg_brier"], 4),
            "beats_best_single_auc": bool(beats_auc),
            "beats_best_single_logloss": bool(beats_ll),
            "accepted": accepted,
            "delong_vs_linear": dl_vs_lin,
            "delong_vs_tree": dl_vs_tree,
        }
        preds_store["oof_cal__BLEND_TrackA"] = oof_blend
        preds_store["f9_cal__BLEND_TrackA"] = f9_blend
        print(
            f"  {best_w:.2f}*{k_lin} + {1-best_w:.2f}*{k_tree} -> "
            f"OOF AUROC={mb_oof['ecg_auroc']:.4f} (best single {single_best_auc:.4f}, p_lin={dl_vs_lin['p_value']:.4f}, p_tree={dl_vs_tree['p_value']:.4f}) | "
            f"LogLoss={best_ll:.4f} (best single {single_best_ll:.4f}) | F9={mb_f9['ecg_auroc']:.4f} | ACCEPTED={accepted}",
            flush=True,
        )
        if accepted:
            ladder_rows.append(
                {
                    "feature_set": "FS4_BLEND",
                    "track": "Track_A",
                    "model": f"Blend({best_w:.2f}L+{1-best_w:.2f}T)",
                    "n_features": int(max(best_lin_row["n_features"], best_tree_row["n_features"])),
                    "train_auroc_mean": np.nan,
                    "oof_auroc": round(mb_oof["ecg_auroc"], 4),
                    "fold_auroc_mean": np.nan,
                    "fold_auroc_sd": np.nan,
                    "train_minus_cv_gap": np.nan,
                    "overfit_flag": False,
                    "oof_auprc": round(mb_oof["ecg_auprc"], 4),
                    "oof_brier_raw": np.nan,
                    "oof_brier_cal": round(mb_oof["ecg_brier"], 4),
                    "oof_logloss_cal": round(best_ll, 4),
                    "oof_ece_cal": round(quantile_ece(y_cv, oof_blend), 4),
                    "patient_auroc_mean": round(mb_oof["patient_auroc_mean"], 4),
                    "patient_auroc_p025": round(mb_oof["patient_auroc_p025"], 4),
                    "patient_auroc_p975": round(mb_oof["patient_auroc_p975"], 4),
                    "patient_auprc_mean": round(mb_oof["patient_auprc_mean"], 4),
                    "f9_auroc": round(mb_f9["ecg_auroc"], 4),
                    "f9_auprc": round(mb_f9["ecg_auprc"], 4),
                    "f9_brier_cal": round(mb_f9["ecg_brier"], 4),
                    "best_params_json": json.dumps({"linear": k_lin, "tree": k_tree, "w_linear": round(best_w, 2)}),
                }
            )
            ladder_df = pd.DataFrame(ladder_rows)

    # 4) Paired DeLong Ablation Tests (Folds 1-8 OOF)
    def _best_key_for(fs: str) -> str | None:
        s = ladder_df.loc[ladder_df["feature_set"] == fs].sort_values("oof_auroc", ascending=False)
        return f"{fs}__{s.iloc[0]['model']}" if not s.empty else None

    delong_rows = []
    pairs = [
        ("FS2 vs FS1 (LogReg_Spline)", "FS2__LogReg_Spline", "FS1__LogReg_Spline"),
        ("FS3 vs FS2 (LogReg_Spline)", "FS3__LogReg_Spline", "FS2__LogReg_Spline"),
        ("FS4 vs FS3 (LogReg_Spline)", "FS4__LogReg_Spline", "FS3__LogReg_Spline"),
        ("FS5 vs FS4 (LogReg_Spline)", "FS5__LogReg_Spline", "FS4__LogReg_Spline"),
        ("FS4 best vs FS1 best", _best_key_for("FS4"), _best_key_for("FS1")),
        ("FS4 best vs FS2 best", _best_key_for("FS4"), _best_key_for("FS2")),
        ("FS4 best vs FS3 best", _best_key_for("FS4"), _best_key_for("FS3")),
        ("FS5 best vs FS4 best (Ceiling vs Track A)", _best_key_for("FS5"), _best_key_for("FS4")),
    ]
    if "FS4__LogReg_Spline" in [f"{r['feature_set']}__{r['model']}" for r in ladder_rows]:
        for m in ("CatBoost", "LightGBM", "XGBoost", "ResTabularMLP"):
            if f"oof_raw__FS4__{m}" in preds_store:
                pairs.append((f"FS4 {m} vs LogReg_Spline", f"FS4__{m}", "FS4__LogReg_Spline"))

    for label, ka, kb in pairs:
        if ka and kb and f"oof_raw__{ka}" in preds_store and f"oof_raw__{kb}" in preds_store:
            dt = paired_delong_test(y_cv, preds_store[f"oof_raw__{ka}"], preds_store[f"oof_raw__{kb}"])
            delong_rows.append({"comparison": label, "model_a": ka, "model_b": kb, **dt})

    print("\n--- 4. PAIRED DELONG ABLATION TESTS (Folds 1-8 OOF) ---")
    if delong_rows:
        print(pd.DataFrame(delong_rows).to_string(index=False), flush=True)

    # 5) Save artifacts & figures (Fold 10 untouched)
    art_dir = proto.resolve_path(cfg["paths"].get("tabular_artifacts_dir", "artifacts"))
    fig_dir = proto.resolve_path(cfg["paths"].get("tabular_figures_dir", "figures"))
    pred_prefix = proto.resolve_path(cfg["paths"].get("tabular_preds_prefix", "data/processed/tabular_preds"))
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred_prefix.parent.mkdir(parents=True, exist_ok=True)

    ladder_csv = art_dir / f"tabular_ladder_{target}.csv"
    rules_csv = art_dir / f"tabular_rules_{target}.csv"
    or_csv = art_dir / f"tabular_odds_ratios_{target}.csv"
    delong_csv = art_dir / f"tabular_paired_delong_{target}.csv"
    audit_json = art_dir / f"tabular_audit_{target}.json"
    preds_npz = Path(f"{pred_prefix}_{target}.npz")

    ladder_df.to_csv(ladder_csv, index=False, encoding="utf-8")
    pd.DataFrame(rule_rows).to_csv(rules_csv, index=False, encoding="utf-8")
    pd.DataFrame(or_rows).to_csv(or_csv, index=False, encoding="utf-8")
    pd.DataFrame(delong_rows).to_csv(delong_csv, index=False, encoding="utf-8")
    np.savez_compressed(preds_npz, **preds_store)

    f9_deploy_platt: dict[str, Any] = {}
    if blend_info.get("accepted"):
        c_f9 = proto.fit_probability_calibrator(preds_store["f9_cal__BLEND_TrackA"], y_f9, np.full_like(y_f9, val_fold), cfg, method="platt")
        f9_deploy_platt["target_model"] = "BLEND_TrackA"
        f9_deploy_platt["calibration_source"] = "Fold_9_only"
        del c_f9

    audit_payload = {
        "target": target,
        "fold10_touched": False,
        "optuna_trials_per_tree": n_trials,
        "feature_sets": {"FS1": FS1_COLS, "FS2": FS2_COLS, "FS3": FS3_COLS, "FS4": FS4_COLS, "FS5": fs5_cols},
        "fs5_note": "Matched FS4 equivalent using UNIG + 12SL ref_* only (Tp-e not exported in PTB-XL+).",
        "blend": blend_info,
        "platt_oof_to_f9_params": platt_params_map,
        "f9_deploy_platt": f9_deploy_platt,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False, default=proto.json_default)

    fig_ablation = fig_dir / ("tabular_ladder_ablation.png" if target == "y_primary" else f"tabular_ladder_ablation_{target}.png")
    fig_or = fig_dir / ("tabular_odds_ratios_fs4.png" if target == "y_primary" else f"tabular_odds_ratios_fs4_{target}.png")
    plot_ladder_ablation(ladder_df, target, fig_ablation)
    if or_rows:
        plot_odds_ratios(or_rows, target, fig_or)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  Ladder CSV   : {ladder_csv}")
    print(f"  Rules CSV    : {rules_csv}")
    print(f"  OddsRatios   : {or_csv}")
    print(f"  DeLong CSV   : {delong_csv}")
    print(f"  Audit JSON   : {audit_json}")
    print(f"  Preds NPZ    : {preds_npz} (gitignored)")
    print(f"  Figures      : {fig_ablation}, {fig_or}")
    print(f"  Total time   : {time.perf_counter() - t0:.1f}s | Fold 10 touched: False")
    print("=" * 84)


if __name__ == "__main__":
    main()
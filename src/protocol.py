from __future__ import annotations

import argparse
import inspect
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Columns strictly forbidden inside feature matrix X (IDs, splits, labels, label-derived flags)
LEAKAGE_BLACKLIST = {
    "ecg_id",
    "patient_id",
    "strat_fold",
    "filename_hr",
    "filename_lr",
    "scp_codes",
    "static_noise",
    "baseline_drift",
    "burst_noise",
    "electrodes_problems",
    "extra_beats",
    "pacemaker",
    "heart_axis",
    "is_bbb",
    "is_incomplete_bbb",
    "is_lvh_rvh",
    "is_stark_or_noisy",
    "quality_ok_strict",
    "quality_ok_severe",
    "qc_pass",
    "qc_reason",
    "rpeak_source",
    "beat_ok",
    "p_wave_valid",
    "p_disp_valid",
    "qrs_valid",
    "qt_valid",
    "qt_II_valid",
    "qt_V5_valid",
}

# Raw-waveform Track A features transferable to external hospital ECGs (pre-P primary locked in Step 5)
TRACK_A_CORE_FEATURES = [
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
    "qrs_dur_ms",
    "qt_global_ms",
    "qtc_hodges_ms",
    "qtc_hodges_II_ms",
    "qtc_hodges_V5_ms",
    "qtc_fridericia_ms",
    "qtc_bazett_ms",
    "qtc_framingham_ms",
    "tpe_global_ms",
    "tpe_V5_ms",
    "tpe_V2_ms",
    "sokolow_lyon_uv",
    "cornell_uv",
    "peguero_uv",
    "hr_bpm",
    "median_rr_ms",
    "beat_resid_uv_V1",
]

# Compact clinical feature subset for low-df baseline / spline models
TRACK_A_SPLINE_COLS = [
    "ptfv1_classic_uv_ms",
    "age_clean",
    "p_dur_global_ms",
    "qtc_hodges_ms",
]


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


def sanitize_nonfinite(X: Any) -> np.ndarray:
    """Stateless transformer: convert +-inf to NaN before median imputation."""
    arr = np.asarray(X, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        arr = np.where(np.isinf(arr), np.nan, arr)
    return arr


def clip_z10(X: Any) -> np.ndarray:
    """Stateless transformer: cap extreme z-scores at +-10 for solver stability."""
    return np.clip(np.asarray(X, dtype=np.float64), -10.0, 10.0)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_table(path: Path) -> pd.DataFrame:
    if path.exists() and path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    csv_fb = path.with_suffix(".csv")
    if csv_fb.exists():
        return pd.read_csv(csv_fb, low_memory=False)
    raise FileNotFoundError(f"Missing table: {path} (and CSV fallback {csv_fb})")


def _norm_int_set(series: pd.Series) -> set[int]:
    vals = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(vals)) and np.all(vals == np.floor(vals)), "Non-integer IDs detected!"
    return set(vals.astype(np.int64).tolist())


def verify_split_integrity(df: pd.DataFrame, cfg: dict[str, Any], name: str = "dataset") -> dict[str, Any]:
    """
    Non-negotiable programmatic assertions for PTB-XL patient-grouped splits.
    Fold 10 is inspected strictly for ID disjointness and row/patient count only.
    """
    p_cfg = cfg["protocol"]
    assert not bool(p_cfg.get("allow_smote_before_split", False)), "SMOTE before split is prohibited!"

    cv_folds = [int(f) for f in p_cfg["train_cv_folds"]]
    val_fold = int(p_cfg["val_fold"])
    test_fold = int(p_cfg["test_fold"])
    expected_all = set(cv_folds) | {val_fold, test_fold}

    required = {"ecg_id", "patient_id", "strat_fold"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"[{name}] missing required columns: {sorted(missing)}")

    assert not df["ecg_id"].duplicated().any(), f"[{name}] duplicate ecg_id detected!"
    assert df["patient_id"].notna().all(), f"[{name}] missing patient_id detected!"
    assert df["strat_fold"].notna().all(), f"[{name}] missing strat_fold detected!"

    folds = pd.to_numeric(df["strat_fold"], errors="raise").astype(int)
    found_folds = set(folds.unique().tolist())
    assert found_folds.issubset(expected_all), f"[{name}] unexpected folds: {sorted(found_folds - expected_all)}"

    pids_cv = _norm_int_set(df.loc[folds.isin(cv_folds), "patient_id"])
    pids_val = _norm_int_set(df.loc[folds == val_fold, "patient_id"])
    pids_test = _norm_int_set(df.loc[folds == test_fold, "patient_id"])

    ov_cv_val = len(pids_cv & pids_val)
    ov_cv_test = len(pids_cv & pids_test)
    ov_val_test = len(pids_val & pids_test)

    assert ov_cv_val == 0, f"[{name}] LEAKAGE! patient_id overlap F1-8 vs F9 = {ov_cv_val}"
    assert ov_cv_test == 0, f"[{name}] LEAKAGE! patient_id overlap F1-8 vs F10 = {ov_cv_test}"
    assert ov_val_test == 0, f"[{name}] LEAKAGE! patient_id overlap F9 vs F10 = {ov_val_test}"

    # Pairwise zero overlap inside Folds 1-8
    per_fold_pids = {f: _norm_int_set(df.loc[folds == f, "patient_id"]) for f in cv_folds}
    max_inner_ov = 0
    for i, f1 in enumerate(cv_folds):
        for f2 in cv_folds[i + 1 :]:
            ov = len(per_fold_pids[f1] & per_fold_pids[f2])
            max_inner_ov = max(max_inner_ov, ov)
            assert ov == 0, f"[{name}] LEAKAGE! patient_id overlap F{f1} vs F{f2} = {ov}"

    target = str(p_cfg["primary_target"])
    aux_targets = [str(t) for t in p_cfg.get("aux_targets", [])]
    pos_counts_cv = {
        t: int(df.loc[folds.isin(cv_folds), t].sum()) for t in [target] + aux_targets if t in df.columns
    }
    pos_counts_val = {
        t: int(df.loc[folds == val_fold, t].sum()) for t in [target] + aux_targets if t in df.columns
    }

    return {
        "name": name,
        "n_total": int(len(df)),
        "n_unique_patients": len(pids_cv) + len(pids_val) + len(pids_test),
        "overlap_cv_val": ov_cv_val,
        "overlap_cv_test": ov_cv_test,
        "overlap_val_test": ov_val_test,
        "max_inner_cv_overlap": max_inner_ov,
        "cv_rows": int(folds.isin(cv_folds).sum()),
        "cv_patients": len(pids_cv),
        "cv_pos": pos_counts_cv,
        "val_rows": int((folds == val_fold).sum()),
        "val_patients": len(pids_val),
        "val_pos": pos_counts_val,
        # Locked Fold 10: row & patient count ONLY (no feature/label inspection here)
        "test_rows_locked": int((folds == test_fold).sum()),
        "test_patients_locked": len(pids_test),
        "multi_ecg_patients_cv": int((df.loc[folds.isin(cv_folds)].groupby("patient_id").size() > 1).sum()),
        "multi_ecg_patients_val": int((df.loc[folds == val_fold].groupby("patient_id").size() > 1).sum()),
    }


def load_track(
    cfg: dict[str, Any],
    track: str,
    include_test: bool = False,
    unlock_reason: str = "",
) -> pd.DataFrame:
    """
    Load Track A (self-extracted) or Track B (PTB-XL+ UNIG+12SL).
    Verifies split integrity on the full table, then DROPS Fold 10 by default.
    Accessing Fold 10 requires BOTH include_test=True and a non-empty unlock_reason.
    """
    if include_test and not unlock_reason.strip():
        raise PermissionError("Fold 10 is locked! Pass a non-empty unlock_reason only for final frozen evaluation.")

    track = track.upper()
    if track == "A":
        df = _read_table(resolve_path(cfg["paths"]["features_self_out"]))
    elif track == "B":
        df = _read_table(resolve_path(cfg["paths"]["track_b_out"]))
    else:
        raise ValueError(f"Unknown track '{track}'. Use 'A' or 'B'.")

    verify_split_integrity(df, cfg, name=f"Track_{track}")
    if not include_test:
        test_fold = int(cfg["protocol"]["test_fold"])
        df = df.loc[df["strat_fold"].astype(int) != test_fold].copy().reset_index(drop=True)
    return df


def select_feature_columns(df: pd.DataFrame, track: str) -> tuple[list[str], list[str]]:
    """
    Return (clean_numeric_features, missing_expected_features) for Track A or Track B.
    Strictly enforces LEAKAGE_BLACKLIST and blocks target/ID columns.
    """
    track = track.upper()
    missing_expected: list[str] = []
    if track == "A":
        missing_expected = [c for c in TRACK_A_CORE_FEATURES if c not in df.columns]
        candidates = [c for c in TRACK_A_CORE_FEATURES if c in df.columns]
    elif track == "B":
        candidates = [c for c in df.columns if c in ("age_clean", "sex") or c.startswith("ref_")]
    else:
        raise ValueError(f"Unknown track '{track}'.")

    clean_cols: list[str] = []
    for c in candidates:
        cl = c.lower()
        if c in LEAKAGE_BLACKLIST or cl.startswith("y_"):
            continue
        if cl.endswith("_ecg_id") or cl.endswith("_patient_id") or cl.endswith("_strat_fold"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            clean_cols.append(c)

    assert len(clean_cols) > 0, f"No valid numeric feature columns selected for Track {track}!"
    assert not any(c.lower().startswith("y_") for c in clean_cols), "Target column leaked into X!"
    assert not any(c in LEAKAGE_BLACKLIST for c in clean_cols), "Blacklisted column leaked into X!"
    return clean_cols, missing_expected


def iter_cv_folds(df_cv: pd.DataFrame, cfg: dict[str, Any]) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_id, train_idx, val_idx) using official PTB-XL strat_fold 1..8 only."""
    cv_folds = [int(f) for f in cfg["protocol"]["train_cv_folds"]]
    val_fold = int(cfg["protocol"]["val_fold"])
    test_fold = int(cfg["protocol"]["test_fold"])
    folds_arr = df_cv["strat_fold"].astype(int).to_numpy()
    assert not np.isin(folds_arr, [test_fold]).any(), "Fold 10 leaked into CV iterator!"
    assert not np.isin(folds_arr, [val_fold]).any(), "Fold 9 leaked into CV iterator!"
    for fold_id in cv_folds:
        val_mask = folds_arr == fold_id
        tr_mask = ~val_mask
        assert val_mask.sum() > 0 and tr_mask.sum() > 0, f"Empty split on fold {fold_id}!"
        yield fold_id, np.where(tr_mask)[0], np.where(val_mask)[0]


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """Compute negative/positive ratio strictly from the training fold."""
    y_bin = np.asarray(y_train, dtype=int)
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(np.sum(y_bin == 0))
    return float(n_neg / max(n_pos, 1))


def validate_tree_params(model_family: str, params: dict[str, Any], cfg: dict[str, Any]) -> None:
    """
    Enforce anti-overfit degree-of-freedom limits for low-positive-count LAO/LAE training.
    Raises ValueError if any constraint in cfg['protocol']['tree_constraints'] is violated.
    """
    tc = cfg["protocol"]["tree_constraints"]
    d_lo, d_hi = int(tc["max_depth"][0]), int(tc["max_depth"][1])
    mc_lo, mc_hi = int(tc["min_child_samples"][0]), int(tc["min_child_samples"][1])
    ss_lo, ss_hi = float(tc["subsample"][0]), float(tc["subsample"][1])
    cs_lo, cs_hi = float(tc["colsample_bytree"][0]), float(tc["colsample_bytree"][1])
    rl_lo = float(tc["reg_lambda"][0])

    fam = model_family.strip().lower()
    errors: list[str] = []

    depth_key = "depth" if fam == "catboost" else "max_depth"
    if depth_key in params:
        d = params[depth_key]
        if d is None or not (d_lo <= int(d) <= d_hi):
            errors.append(f"{depth_key}={d} outside [{d_lo}, {d_hi}]")
    else:
        errors.append(f"Missing required '{depth_key}'")

    min_key = {
        "lightgbm": "min_child_samples",
        "hgb": "min_samples_leaf",
        "catboost": "min_data_in_leaf",
        "xgboost": "min_child_weight",
    }.get(fam, "min_child_samples")
    if min_key in params:
        mv = float(params[min_key])
        if fam == "xgboost":
            # min_child_weight is sum of Hessians; enforce >= 5 for rare positives unless explicitly capped higher
            if mv < 5.0:
                errors.append(f"min_child_weight={mv} too small (<5.0)")
        elif not (mc_lo <= mv <= mc_hi):
            errors.append(f"{min_key}={mv} outside [{mc_lo}, {mc_hi}]")

    if "subsample" in params:
        sv = float(params["subsample"])
        if not (ss_lo <= sv <= ss_hi):
            errors.append(f"subsample={sv} outside [{ss_lo}, {ss_hi}]")

    col_key = {
        "lightgbm": "colsample_bytree",
        "xgboost": "colsample_bytree",
        "hgb": "max_features",
        "catboost": "rsm",
    }.get(fam, "colsample_bytree")
    if col_key in params and params[col_key] is not None:
        cv = float(params[col_key])
        if not (cs_lo <= cv <= cs_hi):
            errors.append(f"{col_key}={cv} outside [{cs_lo}, {cs_hi}]")

    reg_key = {
        "hgb": "l2_regularization",
        "catboost": "l2_leaf_reg",
    }.get(fam, "reg_lambda")
    if reg_key in params:
        rv = float(params[reg_key])
        if rv < rl_lo:
            errors.append(f"{reg_key}={rv} below minimum {rl_lo}")
    else:
        errors.append(f"Missing required '{reg_key}'")

    if errors:
        raise ValueError(f"[{fam}] Tree regularization violation: " + "; ".join(errors))


def assert_optuna_budget(n_trials: int, df_cv: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Enforce Optuna trial cap (<=40) and block Fold 9 / Fold 10 inside tuning."""
    p_cfg = cfg["protocol"]
    hard_cap = int(p_cfg.get("optuna_hard_cap", 40))
    cfg_cap = int(p_cfg.get("optuna_max_trials", 35))
    if not (1 <= int(n_trials) <= min(cfg_cap, hard_cap)):
        raise ValueError(f"Optuna n_trials={n_trials} exceeds allowed cap {min(cfg_cap, hard_cap)}.")
    folds = set(df_cv["strat_fold"].astype(int).unique().tolist())
    assert int(p_cfg["val_fold"]) not in folds, "Fold 9 must NOT be used inside Optuna!"
    assert int(p_cfg["test_fold"]) not in folds, "Fold 10 is LOCKED and must NOT be used inside Optuna!"


def make_linear_pipeline(
    feature_cols: list[str],
    spline_cols: list[str] | None = None,
    scaler: str = "robust",
    C: float = 0.05,
    l1_ratio: float | None = None,
    random_state: int = 42,
    clip_outliers: bool = False,
    tol: float = 1e-4,
    max_iter: int = 1500,
) -> Pipeline:
    """
    Leak-free preprocessing + regularized LogisticRegression pipeline.
    Sanitization, imputation, variance filtering, scaling, and splines fit ONLY on Train.
    """
    scl_cls = RobustScaler if scaler == "robust" else StandardScaler
    spl_cols = [c for c in (spline_cols or []) if c in feature_cols]
    other_cols = [c for c in feature_cols if c not in spl_cols]

    if spl_cols:
        transformers: list[tuple[str, Any, list[str]]] = [
            (
                "spl",
                Pipeline(
                    [
                        ("sanitize", FunctionTransformer(sanitize_nonfinite)),
                        ("imputer", SimpleImputer(strategy="median")),
                        ("var", VarianceThreshold(0.0)),
                        ("scaler", scl_cls()),
                        ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
                    ]
                ),
                spl_cols,
            )
        ]
        if other_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("sanitize", FunctionTransformer(sanitize_nonfinite)),
                            ("imputer", SimpleImputer(strategy="median")),
                            ("var", VarianceThreshold(0.0)),
                            ("scaler", scl_cls()),
                        ]
                    ),
                    other_cols,
                )
            )
        pre: Any = ColumnTransformer(transformers=transformers, remainder="drop")
    else:
        pre_steps: list[tuple[str, Any]] = [
            ("sanitize", FunctionTransformer(sanitize_nonfinite)),
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(0.0)),
            ("scaler", scl_cls()),
        ]
        if clip_outliers:
            pre_steps.append(("clip", FunctionTransformer(clip_z10)))
        pre = Pipeline(pre_steps)

    if l1_ratio is not None:
        clf = LogisticRegression(
            solver="saga",
            l1_ratio=float(l1_ratio),
            C=float(C),
            class_weight="balanced",
            tol=max(float(tol), 1e-3),
            max_iter=max(int(max_iter), 2500),
            random_state=random_state,
        )
    else:
        clf = LogisticRegression(
            solver="lbfgs",
            l1_ratio=0.0,
            C=float(C),
            class_weight="balanced",
            tol=float(tol),
            max_iter=int(max_iter),
            random_state=random_state,
        )

    return Pipeline([("prep", pre), ("clf", clf)])


def make_constrained_hgb_pipeline(
    cfg: dict[str, Any],
    select_k: int | None = None,
    random_state: int = 42,
) -> Pipeline:
    """
    Anti-overfit HistGradientBoostingClassifier inside a leak-free Pipeline.
    early_stopping=False prevents hidden random inner splits that would break patient grouping.
    """
    params: dict[str, Any] = {
        "max_depth": 3,
        "min_samples_leaf": 50,
        "l2_regularization": 20.0,
        "learning_rate": 0.05,
        "max_iter": 120,
        "class_weight": "balanced",
        "early_stopping": False,
        "random_state": random_state,
    }
    if "max_features" in inspect.signature(HistGradientBoostingClassifier.__init__).parameters:
        params["max_features"] = 0.70

    validate_tree_params("hgb", params, cfg)

    steps: list[tuple[str, Any]] = [
        ("sanitize", FunctionTransformer(sanitize_nonfinite)),
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(0.0)),
    ]
    if select_k is not None:
        steps.append(("kbest", SelectKBest(score_func=f_classif, k=int(select_k))))
    steps.append(("clf", HistGradientBoostingClassifier(**params)))
    return Pipeline(steps)


def make_tree_imputer_pipeline(model: Any) -> Pipeline:
    """Wrap any tree estimator with non-finite cleanup, median imputation & zero-var filter fit ONLY on Train."""
    return Pipeline(
        [
            ("sanitize", FunctionTransformer(sanitize_nonfinite)),
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(0.0)),
            ("clf", model),
        ]
    )


def fit_probability_calibrator(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    val_folds: np.ndarray,
    cfg: dict[str, Any],
    method: str = "platt",
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Fit probability calibration strictly on Fold 9 (never Train or Fold 10).
    Use 'platt' for low-positive-count y_primary (~27 pos in Fold 9); 'isotonic' only for larger aux targets.
    """
    expected_val_fold = int(cfg["protocol"]["val_fold"])
    uniq = set(np.asarray(val_folds, dtype=int).tolist())
    assert uniq == {expected_val_fold}, f"Calibration must run strictly on Fold {expected_val_fold}, got {sorted(uniq)}!"

    p = np.clip(np.asarray(val_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(val_y, dtype=int)
    m = method.strip().lower()

    if m == "platt":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(logits, y)

        def _apply(raw_p: np.ndarray) -> np.ndarray:
            rc = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
            lg = np.log(rc / (1.0 - rc)).reshape(-1, 1)
            return lr.predict_proba(lg)[:, 1]

        return _apply

    if m == "isotonic":
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(p, y)
        return lambda raw_p: iso.predict(np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6))

    raise ValueError(f"Unsupported calibration method '{method}'. Use 'platt' or 'isotonic'.")


def null_auroc_se(n_pos: int, n_neg: int) -> float:
    """Exact Wilcoxon-Mann-Whitney standard error of AUROC under H0 (AUROC = 0.50)."""
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    return math.sqrt((n_pos + n_neg + 1.0) / (12.0 * n_pos * n_neg))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    n_patient_repeats: int = 100,
    seed: int = 42,
) -> dict[str, float]:
    """
    Compute BOTH ECG-level and one-ECG-per-patient metrics (AUROC, AUPRC, Brier).
    Uses uniform random permutation + np.unique(return_index=True) for exact unbiased sampling.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pids = np.asarray(patient_ids)
    n_rows = int(len(y))

    ecg_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    ecg_ap = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    ecg_brier = float(brier_score_loss(y, p))

    uniq_pids, counts = np.unique(pids, return_counts=True)
    n_multi = int(np.sum(counts > 1))

    if n_multi > 0:
        rng = np.random.default_rng(seed)
        pt_aucs: list[float] = []
        pt_aps: list[float] = []
        pt_briers: list[float] = []
        for _ in range(int(n_patient_repeats)):
            order = rng.permutation(n_rows)
            _, first_pos = np.unique(pids[order], return_index=True)
            idx = order[first_pos]
            ys = y[idx]
            ps = p[idx]
            if len(np.unique(ys)) == 2:
                pt_aucs.append(float(roc_auc_score(ys, ps)))
                pt_aps.append(float(average_precision_score(ys, ps)))
                pt_briers.append(float(brier_score_loss(ys, ps)))
        pt_auc = float(np.mean(pt_aucs)) if pt_aucs else float("nan")
        pt_lo = float(np.percentile(pt_aucs, 2.5)) if pt_aucs else float("nan")
        pt_hi = float(np.percentile(pt_aucs, 97.5)) if pt_aucs else float("nan")
        pt_ap = float(np.mean(pt_aps)) if pt_aps else float("nan")
        pt_brier = float(np.mean(pt_briers)) if pt_briers else float("nan")
    else:
        pt_auc = pt_lo = pt_hi = ecg_auc
        pt_ap = ecg_ap
        pt_brier = ecg_brier

    return {
        "n_ecg": n_rows,
        "n_pos": int(np.sum(y == 1)),
        "n_patients": int(len(uniq_pids)),
        "n_multi_ecg_patients": n_multi,
        "ecg_auroc": ecg_auc,
        "ecg_auprc": ecg_ap,
        "ecg_brier": ecg_brier,
        "patient_auroc_mean": pt_auc,
        "patient_auroc_p025": pt_lo,
        "patient_auroc_p975": pt_hi,
        "patient_auprc_mean": pt_ap,
        "patient_brier_mean": pt_brier,
    }


def cross_validate_pipeline(
    df_cv: pd.DataFrame,
    feature_cols: list[str],
    y_override: np.ndarray | None,
    target_col: str,
    build_pipe_fn: Callable[[list[str]], Pipeline],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Run strict 8-fold CV on strat_fold 1..8, dropping all-NaN columns per Train fold ONLY.
    Returns OOF predictions, Train-CV AUROC gap, overfit flag, and ECG/patient-level metrics.
    """
    p_cfg = cfg["protocol"]
    y_all = np.asarray(y_override, dtype=int) if y_override is not None else df_cv[target_col].astype(int).to_numpy()
    pids = df_cv["patient_id"].to_numpy()
    oof = np.full(len(df_cv), np.nan, dtype=np.float64)

    tr_aucs: list[float] = []
    va_aucs: list[float] = []
    fold1_meds: np.ndarray | None = None
    fold2_meds: np.ndarray | None = None

    for fold_id, tr_idx, va_idx in iter_cv_folds(df_cv, cfg):
        X_tr_raw = df_cv.iloc[tr_idx][feature_cols]
        fit_cols = [c for c in feature_cols if np.isfinite(pd.to_numeric(X_tr_raw[c], errors="coerce").to_numpy(dtype=np.float64)).any()]
        X_tr = X_tr_raw[fit_cols]
        X_va = df_cv.iloc[va_idx][fit_cols]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]

        pipe = build_pipe_fn(fit_cols)
        pipe.fit(X_tr, y_tr)
        p_tr = pipe.predict_proba(X_tr)[:, 1]
        p_va = pipe.predict_proba(X_va)[:, 1]
        oof[va_idx] = p_va

        if len(np.unique(y_tr)) == 2:
            tr_aucs.append(float(roc_auc_score(y_tr, p_tr)))
        if len(np.unique(y_va)) == 2:
            va_aucs.append(float(roc_auc_score(y_va, p_va)))

        # Capture imputer statistics across folds 1 & 2 strictly to confirm per-fold refitting
        if fold_id in (1, 2):
            prep = pipe.named_steps.get("prep")
            imp_stats = None
            if isinstance(prep, Pipeline) and "imputer" in prep.named_steps:
                imp_stats = prep.named_steps["imputer"].statistics_.copy()
            elif "imputer" in pipe.named_steps:
                imp_stats = pipe.named_steps["imputer"].statistics_.copy()
            elif isinstance(prep, ColumnTransformer):
                parts = []
                for _, trans, _ in prep.transformers_:
                    if isinstance(trans, Pipeline) and "imputer" in trans.named_steps:
                        parts.append(trans.named_steps["imputer"].statistics_)
                if parts:
                    imp_stats = np.concatenate(parts)
            if fold_id == 1:
                fold1_meds = imp_stats
            else:
                fold2_meds = imp_stats

    assert np.isfinite(oof).all(), "OOF predictions contain NaN!"
    metrics = evaluate_predictions(
        y_true=y_all,
        y_prob=oof,
        patient_ids=pids,
        n_patient_repeats=int(p_cfg.get("patient_eval_n_repeats", 100)),
        seed=int(p_cfg.get("seed", 42)),
    )
    train_auc = float(np.mean(tr_aucs)) if tr_aucs else float("nan")
    fold_auc_mean = float(np.mean(va_aucs)) if va_aucs else float("nan")
    fold_auc_sd = float(np.std(va_aucs, ddof=1)) if len(va_aucs) > 1 else float("nan")
    gap = float(train_auc - metrics["ecg_auroc"])
    max_gap = float(p_cfg.get("max_train_cv_gap_warn", 0.08))

    per_fold_refit_verified = None
    if fold1_meds is not None and fold2_meds is not None and fold1_meds.shape == fold2_meds.shape:
        per_fold_refit_verified = bool(float(np.max(np.abs(fold1_meds - fold2_meds))) > 0.0)

    return {
        "oof_prob": oof,
        "train_auroc_mean": round(train_auc, 4),
        "cv_oof_auroc": round(metrics["ecg_auroc"], 4),
        "cv_fold_auroc_mean": round(fold_auc_mean, 4),
        "cv_fold_auroc_sd": round(fold_auc_sd, 4),
        "train_minus_cv_gap": round(gap, 4),
        "overfit_flag": bool(math.isfinite(gap) and gap > max_gap),
        "per_fold_refit_verified": per_fold_refit_verified,
        "metrics": metrics,
    }


def single_feature_leakage_scan(
    df_cv: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    auc_warn: float = 0.95,
) -> list[dict[str, Any]]:
    """Catch target-proxy columns that might slip past the blacklist (Folds 1-8 only)."""
    y = df_cv[target_col].astype(int).to_numpy()
    flagged: list[dict[str, Any]] = []
    for c in feature_cols:
        x = pd.to_numeric(df_cv[c], errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(x)
        if mask.sum() < 50:
            continue
        xm, ym = x[mask], y[mask]
        n_pos_m = int(np.sum(ym == 1))
        n_neg_m = int(np.sum(ym == 0))
        if n_pos_m < 10 or n_neg_m < 10 or len(np.unique(xm)) < 2:
            continue
        auc = float(roc_auc_score(ym, xm))
        eff_auc = max(auc, 1.0 - auc)
        if eff_auc >= auc_warn:
            flagged.append({
                "feature": c,
                "target": target_col,
                "n_valid": int(mask.sum()),
                "n_pos": n_pos_m,
                "abs_auroc": round(eff_auc, 4),
                "raw_auroc": round(auc, 4),
            })
    return flagged


def run_shuffled_label_tests(cfg: dict[str, Any], track: str) -> list[dict[str, Any]]:
    """
    Two complementary sanity checks (Fold 10 completely untouched):
      - Test 7A (CV_global_shuffle): permute y across F1-8 before 8-fold CV -> detects split/SMOTE/overlap leaks.
      - Test 7B (Train_to_Fold9):    permute y on F1-8, evaluate on TRUE unshuffled Fold 9 -> detects class/scoring bugs.
    Runs both Linear(+Spline for Track A) and anti-overfit HistGradientBoosting.
    """
    p_cfg = cfg["protocol"]
    cv_folds = [int(f) for f in p_cfg["train_cv_folds"]]
    val_fold = int(p_cfg["val_fold"])
    targets = [str(t) for t in p_cfg.get("shuffled_targets", [p_cfg["primary_target"]])]
    lo_b, hi_b = [float(x) for x in p_cfg["shuffled_auc_bounds"]]
    n_rep = int(p_cfg.get("shuffled_n_repeats", 3))
    base_seed = int(p_cfg.get("seed", 42))

    df = load_track(cfg, track, include_test=False)
    feat_cols, _ = select_feature_columns(df, track)
    df_cv = df.loc[df["strat_fold"].isin(cv_folds)].reset_index(drop=True)
    df_val = df.loc[df["strat_fold"] == val_fold].reset_index(drop=True)
    feat_cols = [c for c in feat_cols if np.isfinite(pd.to_numeric(df_cv[c], errors="coerce").to_numpy(dtype=np.float64)).any()]

    spline_cols = TRACK_A_SPLINE_COLS if track.upper() == "A" else []
    kbest_track_b = 40 if track.upper() == "B" else None

    rows: list[dict[str, Any]] = []
    for target in targets:
        if target not in df_cv.columns:
            continue
        y_cv_true = df_cv[target].astype(int).to_numpy()
        y_val_true = df_val[target].astype(int).to_numpy()
        se_cv = null_auroc_se(int(y_cv_true.sum()), int((1 - y_cv_true).sum()))
        se_f9 = null_auroc_se(int(y_val_true.sum()), int((1 - y_val_true).sum()))

        for model_name in ("LinearSpline" if track.upper() == "A" else "Linear", "ConstrainedHGB"):
            def _make(cols: list[str], rep_seed: int, mname: str = model_name) -> Pipeline:
                if mname == "ConstrainedHGB":
                    return make_constrained_hgb_pipeline(cfg, select_k=kbest_track_b, random_state=rep_seed)
                if track.upper() == "B":
                    return make_linear_pipeline(
                        cols, spline_cols=[], scaler="standard", C=0.01,
                        random_state=rep_seed, clip_outliers=True, tol=1e-3, max_iter=300,
                    )
                return make_linear_pipeline(
                    cols, spline_cols=spline_cols, C=0.05,
                    random_state=rep_seed, tol=1e-3, max_iter=600,
                )

            t_blk = time.perf_counter()
            print(f"  [RUN] Track_{track.upper()} | {target} | {model_name} ({n_rep} repeats)...", flush=True)
            for rep in range(n_rep):
                rep_seed = base_seed + 1000 + rep * 17
                rng = np.random.default_rng(rep_seed)
                y_shuf = rng.permutation(y_cv_true)

                # Test 7A: global shuffle on F1-8 -> 8-fold CV (only run repeat 1 for HGB to stay fast)
                if model_name != "ConstrainedHGB" or rep == 0:
                    cv_res = cross_validate_pipeline(
                        df_cv=df_cv,
                        feature_cols=feat_cols,
                        y_override=y_shuf,
                        target_col=target,
                        build_pipe_fn=lambda cols, s=rep_seed: _make(cols, s),
                        cfg=cfg,
                    )
                    auc_oof = cv_res["cv_oof_auroc"]
                    rows.append(
                        {
                            "track": f"Track_{track.upper()}",
                            "target": target,
                            "test": "7A_CV_F1-8_global_shuf",
                            "model": model_name,
                            "repeat": rep + 1,
                            "n_features": len(feat_cols),
                            "train_shuf_auroc": cv_res["train_auroc_mean"],
                            "eval_auroc": auc_oof,
                            "null_95_lo": round(0.5 - 1.96 * se_cv, 4),
                            "null_95_hi": round(0.5 + 1.96 * se_cv, 4),
                            "in_048_052": bool(lo_b <= auc_oof <= hi_b),
                            "in_null_95ci": bool((0.5 - 1.96 * se_cv) <= auc_oof <= (0.5 + 1.96 * se_cv)),
                        }
                    )

                # Test 7B: fit on shuffled F1-8 -> evaluate on TRUE unshuffled Fold 9
                pipe = _make(feat_cols, rep_seed)
                pipe.fit(df_cv[feat_cols], y_shuf)
                p_tr = pipe.predict_proba(df_cv[feat_cols])[:, 1]
                p_f9 = pipe.predict_proba(df_val[feat_cols])[:, 1]
                auc_tr = float(roc_auc_score(y_shuf, p_tr))
                auc_f9 = float(roc_auc_score(y_val_true, p_f9))
                rows.append(
                    {
                        "track": f"Track_{track.upper()}",
                        "target": target,
                        "test": "7B_TrainShuf_to_TrueF9",
                        "model": model_name,
                        "repeat": rep + 1,
                        "n_features": len(feat_cols),
                        "train_shuf_auroc": round(auc_tr, 4),
                        "eval_auroc": round(auc_f9, 4),
                        "null_95_lo": round(0.5 - 1.96 * se_f9, 4),
                        "null_95_hi": round(0.5 + 1.96 * se_f9, 4),
                        "in_048_052": bool(lo_b <= auc_f9 <= hi_b),
                        "in_null_95ci": bool((0.5 - 1.96 * se_f9) <= auc_f9 <= (0.5 + 1.96 * se_f9)),
                    }
                )
            print(f"        -> done in {time.perf_counter() - t_blk:.1f}s", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 6: Verify anti-leakage splits, Pipeline refitting, tree guards, and shuffled-label sanity checks."
    )
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    p_cfg = cfg["protocol"]
    print("=" * 82)
    print("STEP 6: ANTI-LEAKAGE & ANTI-OVERFIT PROTOCOL VERIFICATION")
    print("=" * 82)

    # 1) Programmatic split & alignment assertions (Fold 10 count checked only)
    full_a = _read_table(resolve_path(cfg["paths"]["features_self_out"]))
    full_b = _read_table(resolve_path(cfg["paths"]["track_b_out"]))
    sum_a = verify_split_integrity(full_a, cfg, name="Track_A")
    sum_b = verify_split_integrity(full_b, cfg, name="Track_B")
    assert set(full_a["ecg_id"].tolist()) == set(full_b["ecg_id"].tolist()), "Track A and B ecg_id sets differ!"

    feat_a, miss_a = select_feature_columns(full_a, "A")
    feat_b, _ = select_feature_columns(full_b, "B")
    print("[PASS] Zero patient_id overlap verified across {1..8}, {9}, {10} and pairwise inside {1..8}.")
    print(f"[PASS] Track A features: {len(feat_a)} cols (missing expected: {miss_a})")
    print(f"[PASS] Track B features: {len(feat_b)} cols (isolated UNIG/12SL ref_* + age/sex only).")
    print(
        f"       F1-8: {sum_a['cv_rows']:,} ECGs ({sum_a['cv_patients']:,} pts, "
        f"{sum_a['multi_ecg_patients_cv']} multi-ECG) | pos={sum_a['cv_pos']}"
    )
    print(
        f"       F9  : {sum_a['val_rows']:,} ECGs ({sum_a['val_patients']:,} pts, "
        f"{sum_a['multi_ecg_patients_val']} multi-ECG) | pos={sum_a['val_pos']}"
    )
    print(f"       F10 : {sum_a['test_rows_locked']:,} ECGs ({sum_a['test_patients_locked']:,} pts) [LOCKED]")

    # 2) Unit-check guardrails (tree depth cap + Optuna cap + Fold 10 access lock)
    try:
        validate_tree_params("lightgbm", {"max_depth": 6, "min_child_samples": 10, "reg_lambda": 0.1}, cfg)
        raise AssertionError("Tree guard failed to reject invalid max_depth=6!")
    except ValueError:
        print("[PASS] Tree regularization guard rejected max_depth=6 / low reg_lambda.")

    df_cv_a = load_track(cfg, "A", include_test=False)
    df_cv_a = df_cv_a.loc[df_cv_a["strat_fold"].isin(p_cfg["train_cv_folds"])].reset_index(drop=True)
    df_cv_b = load_track(cfg, "B", include_test=False)
    df_cv_b = df_cv_b.loc[df_cv_b["strat_fold"].isin(p_cfg["train_cv_folds"])].reset_index(drop=True)
    assert_optuna_budget(int(p_cfg["optuna_max_trials"]), df_cv_a, cfg)
    try:
        assert_optuna_budget(60, df_cv_a, cfg)
        raise AssertionError("Optuna guard failed to reject n_trials=60!")
    except ValueError:
        print(f"[PASS] Optuna budget guard enforced (<= {min(int(p_cfg['optuna_max_trials']), int(p_cfg['optuna_hard_cap']))} trials, F1-8 only).")

    try:
        load_track(cfg, "A", include_test=True, unlock_reason="")
        raise AssertionError("Fold 10 lock failed!")
    except PermissionError:
        print("[PASS] Fold 10 lock enforced (requires explicit unlock_reason).")

    # 3) Single-feature proxy leakage scan (Folds 1-8 only)
    auc_warn = float(p_cfg.get("single_feature_leak_auc_warn", 0.95))
    leak_flags = single_feature_leakage_scan(df_cv_a, feat_a, str(p_cfg["primary_target"]), auc_warn=auc_warn)
    leak_flags += single_feature_leakage_scan(df_cv_b, feat_b, str(p_cfg["primary_target"]), auc_warn=auc_warn)
    if leak_flags:
        print(f"[WARN] Single-feature proxy scan flagged {len(leak_flags)} col(s) >= {auc_warn}: {leak_flags}")
    else:
        print(f"[PASS] Single-feature proxy leakage scan: 0 cols >= {auc_warn} on {p_cfg['primary_target']} (F1-8).")

    # 4) Protocol smoke CV on Track A (verifies per-fold Pipeline refit, gap & ECG vs patient-level eval)
    print("\n--- PROTOCOL SMOKE CV (TRACK A, y_primary, fixed L2 C=0.05 — NOT model selection) ---")
    smoke = cross_validate_pipeline(
        df_cv=df_cv_a,
        feature_cols=feat_a,
        y_override=None,
        target_col=str(p_cfg["primary_target"]),
        build_pipe_fn=lambda cols: make_linear_pipeline(cols, spline_cols=TRACK_A_SPLINE_COLS, C=0.05),
        cfg=cfg,
    )
    sm = smoke["metrics"]
    print(
        f"  Per-fold imputer refit changed across F1 vs F2: {smoke['per_fold_refit_verified']}\n"
        f"  Train AUROC (mean): {smoke['train_auroc_mean']:.4f} | CV OOF AUROC: {smoke['cv_oof_auroc']:.4f} "
        f"(fold mean {smoke['cv_fold_auroc_mean']:.4f} ± {smoke['cv_fold_auroc_sd']:.4f}) | "
        f"Gap: {smoke['train_minus_cv_gap']:+.4f} | overfit_flag: {smoke['overfit_flag']}\n"
        f"  ECG-level     (n={sm['n_ecg']:,}, pos={sm['n_pos']}): AUROC={sm['ecg_auroc']:.4f} | "
        f"AUPRC={sm['ecg_auprc']:.4f} | Brier(raw balanced)={sm['ecg_brier']:.4f}\n"
        f"  Patient-level (n={sm['n_patients']:,}, multi={sm['n_multi_ecg_patients']}): "
        f"AUROC={sm['patient_auroc_mean']:.4f} [{sm['patient_auroc_p025']:.4f}, {sm['patient_auroc_p975']:.4f}] | "
        f"AUPRC={sm['patient_auprc_mean']:.4f} | Brier(raw balanced)={sm['patient_brier_mean']:.4f}"
    )

    # 5) Shuffled-label sanity tests (7A + 7B on Track A & Track B, y_primary & y_aux_mi)
    print("\n--- SHUFFLED-LABEL SANITY TESTS (7A: global CV F1-8 | 7B: train-shuf -> true Fold 9) ---")
    shuf_rows = run_shuffled_label_tests(cfg, "A") + run_shuffled_label_tests(cfg, "B")
    shuf_df = pd.DataFrame(shuf_rows)
    disp_cols = [
        "track",
        "target",
        "test",
        "model",
        "repeat",
        "train_shuf_auroc",
        "eval_auroc",
        "null_95_lo",
        "null_95_hi",
        "in_null_95ci",
    ]
    print(shuf_df[disp_cols].to_string(index=False))

    grp = shuf_df.groupby(["track", "target", "test", "model"])["eval_auroc"].mean().round(4)
    print("\nMean eval AUROC by group (expected ~0.50):")
    print(grp.to_string())
    n_out_ci = int((~shuf_df["in_null_95ci"]).sum())
    print(f"\nRuns outside exact 95% null CI: {n_out_ci} / {len(shuf_df)}")

    # 6) Save audit artifacts
    split_audit_out = resolve_path(cfg["paths"]["split_audit_out"])
    shuf_out = resolve_path(cfg["paths"]["shuffled_test_out"])
    split_audit_out.parent.mkdir(parents=True, exist_ok=True)
    shuf_df.to_csv(shuf_out, index=False, encoding="utf-8")

    audit_payload = {
        "track_a": sum_a,
        "track_b": sum_b,
        "n_features_track_a": len(feat_a),
        "n_features_track_b": len(feat_b),
        "missing_expected_track_a": miss_a,
        "track_a_features": feat_a,
        "track_a_spline_cols": TRACK_A_SPLINE_COLS,
        "single_feature_leak_flags": leak_flags,
        "protocol_smoke_cv_track_a_primary": {k: v for k, v in smoke.items() if k != "oof_prob"},
        "shuffled_summary_mean_auroc": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": float(v) for k, v in grp.items()},
        "shuffled_runs_outside_95ci": n_out_ci,
        "shuffled_total_runs": int(len(shuf_df)),
        "protocol": p_cfg,
    }
    with split_audit_out.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  Split audit JSON   : {split_audit_out}")
    print(f"  Shuffled test CSV  : {shuf_out}")
    print("=" * 82)


if __name__ == "__main__":
    main()
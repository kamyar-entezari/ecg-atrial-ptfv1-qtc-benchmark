from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_INDEX = {lead: i for i, lead in enumerate(LEAD_ORDER)}
ALL_KEYWORDS = {"ALL", "ALLES", "ALLE", "GLOBAL"}
EMPTY_TOKENS = {"", "NONE", "NAN", "NULL", "NA"}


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


def parse_scp_codes(raw: Any) -> dict[str, float]:
    if pd.isna(raw):
        return {}
    if isinstance(raw, dict):
        return {str(k).strip().upper(): float(v) for k, v in raw.items()}
    s = str(raw).strip()
    if not s:
        return {}
    parsed = ast.literal_eval(s)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected dict in scp_codes, got {type(parsed)}: {s[:120]}")
    return {str(k).strip().upper(): float(v) for k, v in parsed.items()}


def parse_noise_entry(raw: Any) -> dict[str, Any]:
    if pd.isna(raw):
        return {"has_noise": False, "is_all": False, "leads": set(), "unparsed": []}
    s = str(raw).strip().strip(",").strip()
    if s.upper() in EMPTY_TOKENS:
        return {"has_noise": False, "is_all": False, "leads": set(), "unparsed": []}

    tokens = [t.strip().upper() for t in re.split(r"[,;/]+", s) if t.strip()]
    if not tokens:
        return {"has_noise": False, "is_all": False, "leads": set(), "unparsed": []}

    is_all = False
    leads: set[str] = set()
    unparsed: list[str] = []

    for tok in tokens:
        tok_clean = tok.strip()
        if tok_clean.upper() in EMPTY_TOKENS:
            continue
        if tok_clean in ALL_KEYWORDS or re.search(r"\b(ALLES|ALLE|ALL)\b", tok_clean):
            is_all = True
            leads.update(LEAD_ORDER)
            continue

        if tok_clean in LEAD_INDEX:
            leads.add(tok_clean)
            continue

        # Expand lead ranges such as I-V1, II-AVR, or V1-V6
        if "-" in tok_clean:
            parts = [p.strip() for p in tok_clean.split("-")]
            if len(parts) == 2 and parts[0] in LEAD_INDEX and parts[1] in LEAD_INDEX:
                i1, i2 = LEAD_INDEX[parts[0]], LEAD_INDEX[parts[1]]
                lo, hi = min(i1, i2), max(i1, i2)
                leads.update(LEAD_ORDER[lo : hi + 1])
                continue

        # Extract lead names embedded in composite tokens (e.g., "I V1")
        sub_matches = [m for m in re.findall(r"\b(?:AVR|AVL|AVF|III|II|I|V[1-6])\b", tok_clean)]
        if sub_matches:
            leads.update(sub_matches)
            continue

        unparsed.append(tok_clean)

    return {"has_noise": True, "is_all": is_all, "leads": leads, "unparsed": unparsed}


def is_noise_severe(
    parsed: dict[str, Any],
    col_name: str,
    quality_cfg: dict[str, Any],
) -> bool:
    if not parsed["has_noise"]:
        return False
    if col_name == "electrodes_problems" and quality_cfg.get("electrodes_any_is_severe", True):
        return True
    if parsed["is_all"]:
        return True
    min_leads = int(quality_cfg.get("min_affected_leads_for_severe", 3))
    if len(parsed["leads"]) >= min_leads:
        return True
    critical_leads = {str(x).strip().upper() for x in quality_cfg.get("critical_leads", [])}
    if critical_leads and (parsed["leads"] & critical_leads):
        return True
    if quality_cfg.get("treat_unparsed_tokens_as_severe", False) and parsed["unparsed"]:
        return True
    return False


def hanley_mcneil_se_and_width(
    n_pos: int,
    n_neg: int,
    auroc: float = 0.75,
) -> tuple[float, float]:
    if n_pos <= 0 or n_neg <= 0:
        return float("nan"), float("nan")
    q1 = auroc / (2.0 - auroc)
    q2 = (2.0 * auroc * auroc) / (1.0 + auroc)
    var = (
        auroc * (1.0 - auroc)
        + (n_pos - 1) * (q1 - auroc * auroc)
        + (n_neg - 1) * (q2 - auroc * auroc)
    ) / (n_pos * n_neg)
    se = math.sqrt(max(var, 0.0))
    return se, 2.0 * 1.96 * se


def code_score(codes: dict[str, float], target_code: str) -> float:
    return codes.get(target_code, float("nan"))


def has_code_ge(codes: dict[str, float], target_code: str, min_likelihood: float) -> bool:
    return target_code in codes and codes[target_code] >= min_likelihood


def build_cohort(cfg: dict[str, Any]) -> None:
    paths_cfg = cfg["paths"]
    cohort_cfg = cfg["cohort"]
    inc_cfg = cohort_cfg["inclusion"]
    exc_cfg = cohort_cfg["exclusion"]
    qual_cfg = cohort_cfg["quality"]
    sens_cfg = cohort_cfg["sensitivity_flags"]
    meta_cfg = cfg["metadata"]
    tgt_cfg = cfg["targets"]
    aux_cfg = tgt_cfg["auxiliary"]
    gate_cfg = tgt_cfg["gate"]

    ptbxl_dir = resolve_path(paths_cfg["ptbxl_dir"])
    processed_dir = resolve_path(paths_cfg["processed_dir"])
    artifacts_dir = resolve_path(paths_cfg["artifacts_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    db_path = ptbxl_dir / paths_cfg["ptbxl_database_csv"]
    scp_path = ptbxl_dir / paths_cfg["scp_statements_csv"]

    if not db_path.exists():
        raise FileNotFoundError(f"Missing database file: {db_path}")
    if not scp_path.exists():
        raise FileNotFoundError(f"Missing scp_statements file: {scp_path}")

    print("=" * 72)
    print("STEP 2: COHORT DEFINITION, TARGETS & POSITIVE-COUNT SAFETY GATE")
    print("=" * 72)
    print(f"Database      : {db_path}")
    print(f"SCP statements: {scp_path}")

    df = pd.read_csv(db_path)
    scp_df = pd.read_csv(scp_path, index_col=0)
    scp_df.index = scp_df.index.astype(str).str.strip().str.upper()

    for col in ("diagnostic", "form", "rhythm"):
        if col in scp_df.columns:
            scp_df[col] = pd.to_numeric(scp_df[col], errors="coerce").fillna(0).eq(1)
        else:
            scp_df[col] = False

    # Build fast lookup structures from scp_statements.csv
    diag_codes_set = set(scp_df.index[scp_df["diagnostic"]])
    form_codes_set = set(scp_df.index[scp_df["form"]])
    rhythm_codes_set = set(scp_df.index[scp_df["rhythm"]])
    valid_scp_set = set(scp_df.index)
    diag_class_map = (
        scp_df.loc[scp_df["diagnostic"], "diagnostic_class"].dropna().astype(str).str.strip().to_dict()
        if "diagnostic_class" in scp_df.columns
        else {}
    )
    diag_subclass_map = (
        scp_df.loc[scp_df["diagnostic"], "diagnostic_subclass"].dropna().astype(str).str.strip().to_dict()
        if "diagnostic_subclass" in scp_df.columns
        else {}
    )
    mi_class_name = str(aux_cfg["mi_diagnostic_class"]).strip().upper()
    mi_codes_set = {k for k, v in diag_class_map.items() if v.upper() == mi_class_name}

    # 1. Parse scp_codes and verify key codes exist in scp_statements.csv
    sr_code = str(inc_cfg["sr_code"]).strip().upper()
    sr_min = float(inc_cfg["sr_min_likelihood"])
    mandatory_codes = [str(c).strip().upper() for c in exc_cfg["mandatory_codes"]]
    mandatory_min = float(exc_cfg["mandatory_min_likelihood"])
    complete_bbb_codes = [str(c).strip().upper() for c in sens_cfg["complete_bbb_codes"]]
    incomplete_bbb_codes = [str(c).strip().upper() for c in sens_cfg["incomplete_bbb_codes"]]
    lvh_code = str(sens_cfg["hypertrophy_lvh_code"]).strip().upper()
    rvh_code = str(sens_cfg["hypertrophy_rvh_code"]).strip().upper()
    primary_code = str(tgt_cfg["primary_code"]).strip().upper()
    primary_min = float(tgt_cfg["primary_min_likelihood"])
    primary_sens_min = float(tgt_cfg["primary_sensitivity_likelihood"])
    aux_lvh_code = str(aux_cfg["lvh_code"]).strip().upper()
    aux_lvh_min = float(aux_cfg["lvh_min_likelihood"])
    aux_mi_min = float(aux_cfg["mi_min_likelihood"])
    aux_afib_code = str(aux_cfg["patient_afib_code"]).strip().upper()
    aux_afib_min = float(aux_cfg["patient_afib_min_likelihood"])

    key_codes_to_check = sorted(
        set(
            [sr_code, lvh_code, rvh_code, primary_code, aux_lvh_code, aux_afib_code]
            + mandatory_codes
            + complete_bbb_codes
            + incomplete_bbb_codes
        )
    )
    missing_from_statements = [c for c in key_codes_to_check if c not in valid_scp_set]
    print(f"\nLoaded {len(df):,} records | {len(scp_df):,} SCP statements.")
    print(f"MI codes mapped from diagnostic_class=='{mi_class_name}': {sorted(mi_codes_set)}")
    if missing_from_statements:
        print(f"[WARNING] Key codes missing in scp_statements.csv: {missing_from_statements}")
    else:
        print("All configured key SCP codes found in scp_statements.csv.")

    parsed_list = [parse_scp_codes(raw) for raw in df["scp_codes"].tolist()]

    unknown_code_counts: dict[str, int] = {}
    mapped_diag_codes: list[str] = []
    mapped_form_codes: list[str] = []
    mapped_rhythm_codes: list[str] = []
    mapped_diag_classes: list[str] = []
    mapped_diag_classes_ge50: list[str] = []
    mapped_diag_subclasses: list[str] = []

    for codes in parsed_list:
        d_c, f_c, r_c = [], [], []
        d_cls, d_cls50, d_sub = set(), set(), set()
        for k, v in codes.items():
            if k not in valid_scp_set:
                unknown_code_counts[k] = unknown_code_counts.get(k, 0) + 1
            if k in diag_codes_set:
                d_c.append(k)
                if k in diag_class_map:
                    d_cls.add(diag_class_map[k])
                    if v >= 50.0:
                        d_cls50.add(diag_class_map[k])
                if k in diag_subclass_map:
                    d_sub.add(diag_subclass_map[k])
            if k in form_codes_set:
                f_c.append(k)
            if k in rhythm_codes_set:
                r_c.append(k)
        mapped_diag_codes.append("|".join(sorted(d_c)))
        mapped_form_codes.append("|".join(sorted(f_c)))
        mapped_rhythm_codes.append("|".join(sorted(r_c)))
        mapped_diag_classes.append("|".join(sorted(d_cls)))
        mapped_diag_classes_ge50.append("|".join(sorted(d_cls50)))
        mapped_diag_subclasses.append("|".join(sorted(d_sub)))

    out = df.copy()
    out["scp_diagnostic_codes"] = mapped_diag_codes
    out["scp_form_codes"] = mapped_form_codes
    out["scp_rhythm_codes"] = mapped_rhythm_codes
    out["diagnostic_classes_any"] = mapped_diag_classes
    out["diagnostic_classes_ge50"] = mapped_diag_classes_ge50
    out["diagnostic_subclasses_any"] = mapped_diag_subclasses

    if unknown_code_counts:
        print(f"[WARNING] Unknown codes in scp_codes (not in scp_statements): {unknown_code_counts}")

    # Print empirical likelihood distributions (exposes the 0.0 rhythm-code convention)
    print("\n--- SCP LIKELIHOOD DISTRIBUTIONS (ALL RECORDS) ---")
    sr_scores = pd.Series([code_score(c, sr_code) for c in parsed_list], index=out.index)
    lao_scores = pd.Series([code_score(c, primary_code) for c in parsed_list], index=out.index)
    out["sr_score"] = sr_scores
    out["lao_lae_score"] = lao_scores

    print(f"{sr_code} score value_counts (NaN = absent):")
    print(sr_scores.value_counts(dropna=False).sort_index().to_dict())

    print(f"\n{primary_code} score value_counts (NaN = absent):")
    print(lao_scores.value_counts(dropna=False).sort_index().to_dict())

    mandatory_dist: dict[str, dict[str, int]] = {}
    print("\nMandatory exclusion code presence (key present >=0 vs >=50):")
    for c in mandatory_codes:
        n_any = sum(has_code_ge(d, c, 0.0) for d in parsed_list)
        n_ge50 = sum(has_code_ge(d, c, 50.0) for d in parsed_list)
        mandatory_dist[c] = {"present_ge0": n_any, "present_ge50": n_ge50}
        print(f"  {c:6s}: present (>=0) = {n_any:5d} | >=50 = {n_ge50:5d}")

    # 2. Inclusion and mandatory exclusion flags
    out["is_sr_any"] = sr_scores.notna()
    out["is_sr_ge50"] = sr_scores >= 50.0
    out["is_sr_cfg"] = [has_code_ge(d, sr_code, sr_min) for d in parsed_list]

    for c in mandatory_codes:
        out[f"excl_{c.lower()}"] = [has_code_ge(d, c, mandatory_min) for d in parsed_list]
    excl_cols = [f"excl_{c.lower()}" for c in mandatory_codes]
    out["has_mandatory_exclusion"] = out[excl_cols].any(axis=1)

    # Signal quality (noise metadata columns)
    noise_cols = qual_cfg["columns"]
    unparsed_noise_tokens: dict[str, dict[str, int]] = {}
    severe_cols: list[str] = []
    any_noise_cols: list[str] = []

    print("\n--- NOISE COLUMNS AUDIT (TOP NON-EMPTY VALUES) ---")
    for ncol in noise_cols:
        if ncol not in out.columns:
            print(f"[WARNING] Noise column missing from database CSV: {ncol}")
            out[f"has_{ncol}"] = False
            out[f"severe_{ncol}"] = False
            any_noise_cols.append(f"has_{ncol}")
            severe_cols.append(f"severe_{ncol}")
            continue

        top_vals = out[ncol].dropna().astype(str).value_counts().head(8).to_dict()
        print(f"  {ncol}: non-null={out[ncol].notna().sum():,}, top={top_vals}")

        parsed_noise = [parse_noise_entry(v) for v in out[ncol].tolist()]
        has_n = [p["has_noise"] for p in parsed_noise]
        sev_n = [is_noise_severe(p, ncol, qual_cfg) for p in parsed_noise]

        unp_counter: dict[str, int] = {}
        for p in parsed_noise:
            for tok in p["unparsed"]:
                unp_counter[tok] = unp_counter.get(tok, 0) + 1
        if unp_counter:
            unparsed_noise_tokens[ncol] = unp_counter
            print(f"    [INFO] Unparsed tokens in {ncol}: {unp_counter}")

        out[f"has_{ncol}"] = has_n
        out[f"severe_{ncol}"] = sev_n
        any_noise_cols.append(f"has_{ncol}")
        severe_cols.append(f"severe_{ncol}")

    out["has_any_noise"] = out[any_noise_cols].any(axis=1)
    out["has_severe_noise"] = out[severe_cols].any(axis=1)
    out["quality_ok_strict"] = ~out["has_any_noise"]
    out["quality_ok_no_severe"] = ~out["has_severe_noise"]

    qual_mode = str(qual_cfg["mode"]).strip().lower()
    if qual_mode == "strict_no_noise":
        out["quality_ok"] = out["quality_ok_strict"]
    elif qual_mode == "severe_only":
        out["quality_ok"] = out["quality_ok_no_severe"]
    else:
        raise ValueError(f"Unsupported quality.mode: {qual_mode}")

    # Sensitivity flags for BBB and LVH/RVH (both >=0 presence and >=50 likelihood)
    for c in complete_bbb_codes + incomplete_bbb_codes + [lvh_code, rvh_code]:
        out[f"has_{c.lower()}_any"] = [has_code_ge(d, c, 0.0) for d in parsed_list]
        out[f"has_{c.lower()}_ge50"] = [has_code_ge(d, c, 50.0) for d in parsed_list]

    out["is_clbbb"] = out["has_clbbb_any"]
    out["is_crbbb"] = out["has_crbbb_any"]
    out["is_ilbbb"] = out["has_ilbbb_any"]
    out["is_irbbb"] = out["has_irbbb_any"]
    out["is_bbb"] = out[[f"has_{c.lower()}_any" for c in complete_bbb_codes]].any(axis=1)
    out["is_incomplete_bbb"] = out[[f"has_{c.lower()}_any" for c in incomplete_bbb_codes]].any(axis=1)
    out["is_lvh"] = out[f"has_{lvh_code.lower()}_any"]
    out["is_rvh"] = out[f"has_{rvh_code.lower()}_any"]
    out["is_lvh_rvh"] = out["is_lvh"] | out["is_rvh"]

    # 3. Metadata cleaning (age and key integrity checks)
    print("\n--- METADATA CLEANING (AGE & KEYS) ---")
    age_raw = pd.to_numeric(out["age"], errors="coerce")
    topcode_thresh = float(meta_cfg["age_topcode_threshold"])
    clip_upper = float(meta_cfg["age_clip_upper"])

    print("Raw age describe():")
    print(age_raw.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict())

    n_age_missing = int(age_raw.isna().sum())
    n_age_eq_300 = int((age_raw == 300).sum())
    n_age_gt_thresh = int((age_raw > topcode_thresh).sum())
    n_age_neg = int((age_raw < 0).sum())
    n_age_gt120_not300 = int(((age_raw > 120) & (age_raw != 300)).sum())

    out["age_raw"] = age_raw
    out["age_missing"] = age_raw.isna()
    out["age_censored_90plus"] = (age_raw > topcode_thresh).fillna(False)
    age_clean = age_raw.copy()
    age_clean = age_clean.mask(age_clean < 0, np.nan)
    age_clean = age_clean.clip(upper=clip_upper)
    out["age_clean"] = age_clean

    print(
        f"Age flags -> missing={n_age_missing:,}, eq_300={n_age_eq_300:,}, "
        f"gt_{int(topcode_thresh)}={n_age_gt_thresh:,}, negative={n_age_neg:,}, "
        f"gt120_not300={n_age_gt120_not300:,}"
    )
    print("Cleaned age describe():")
    print(age_clean.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict())

    if "sex" in out.columns:
        print(f"Sex value_counts (raw, dropna=False): {out['sex'].value_counts(dropna=False).to_dict()}")
    for col in ("height", "weight", "filename_lr", "filename_hr"):
        if col in out.columns:
            print(f"Missing in {col}: {int(out[col].isna().sum()):,}")

    # Check patient_id leakage across strat_fold partitions
    out["strat_fold"] = pd.to_numeric(out["strat_fold"], errors="coerce")
    bad_folds = int(out["strat_fold"].isna().sum() + (~out["strat_fold"].isin(range(1, 11))).sum())
    patient_missing = int(out["patient_id"].isna().sum())
    multi_fold_patients = 0
    if "patient_id" in out.columns:
        valid_p = out.dropna(subset=["patient_id", "strat_fold"])
        folds_per_patient = valid_p.groupby("patient_id")["strat_fold"].nunique()
        multi_fold_patients = int((folds_per_patient > 1).sum())
    print(
        f"\nIntegrity -> bad_strat_fold={bad_folds}, missing_patient_id={patient_missing}, "
        f"patients_in_multiple_folds={multi_fold_patients}"
    )
    if multi_fold_patients > 0:
        print("[WARNING] Some patient_id values span multiple strat_fold values (check leakage!).")

    # 4. Primary, sensitivity, and auxiliary target definitions
    out["y_primary_any"] = [int(has_code_ge(d, primary_code, 0.0)) for d in parsed_list]
    out["y_primary"] = [int(has_code_ge(d, primary_code, primary_min)) for d in parsed_list]
    out["y_primary_100"] = [int(has_code_ge(d, primary_code, primary_sens_min)) for d in parsed_list]

    out["y_aux_lvh"] = [int(has_code_ge(d, aux_lvh_code, aux_lvh_min)) for d in parsed_list]
    out["y_aux_mi"] = [
        int(any(has_code_ge(d, code, aux_mi_min) for code in mi_codes_set))
        for d in parsed_list
    ]
    # Explicit composite label (never silently replaces y_primary)
    out["y_structural_remodeling"] = ((out["y_primary"] == 1) | (out["y_aux_lvh"] == 1)).astype(int)

    # AFIB in other ECGs from the same patient (computed across full dataset, excluding self)
    self_afib = pd.Series(
        [int(has_code_ge(d, aux_afib_code, aux_afib_min)) for d in parsed_list],
        index=out.index,
    )
    out["self_afib_for_aux"] = self_afib
    if "patient_id" in out.columns:
        valid_mask = out["patient_id"].notna()
        other_afib = pd.Series(0, index=out.index, dtype=int)
        afib_sum_per_pat = out.loc[valid_mask].groupby("patient_id")["self_afib_for_aux"].transform("sum")
        other_afib.loc[valid_mask] = (
            (afib_sum_per_pat - out.loc[valid_mask, "self_afib_for_aux"]) > 0
        ).astype(int)
        out["y_aux_patient_afib"] = other_afib
    else:
        out["y_aux_patient_afib"] = 0

    # Cohort filtering funnel
    require_sr = bool(inc_cfg["require_sr"])
    mask_sr = out["is_sr_cfg"] if require_sr else pd.Series(True, index=out.index)
    mask_no_excl = ~out["has_mandatory_exclusion"]
    out["in_base_cohort"] = mask_sr & mask_no_excl
    out["in_base_cohort_if_sr_any"] = (out["is_sr_any"] if require_sr else True) & mask_no_excl

    active_mask = out["in_base_cohort"].copy()
    if sens_cfg.get("require_quality_ok", True):
        active_mask &= out["quality_ok"]
    if sens_cfg.get("exclude_complete_bbb", False):
        active_mask &= ~out["is_bbb"]
    if sens_cfg.get("exclude_incomplete_bbb", False):
        active_mask &= ~out["is_incomplete_bbb"]
    if sens_cfg.get("exclude_lvh_rvh", False):
        active_mask &= ~out["is_lvh_rvh"]
    out["in_active_cohort"] = active_mask

    base_df = out.loc[out["in_base_cohort"]].copy()
    base_sr_any_df = out.loc[out["in_base_cohort_if_sr_any"]].copy()
    primary_df = out.loc[out["in_active_cohort"]].copy()

    funnel = {
        "total_records": int(len(out)),
        "after_sr_cfg": int(mask_sr.sum()),
        "after_sr_any_reference": int(out["is_sr_any"].sum()),
        "after_sr_cfg_and_no_mandatory_excl": int(len(base_df)),
        "after_sr_any_and_no_mandatory_excl_reference": int(len(base_sr_any_df)),
        "base_with_quality_ok_no_severe": int((out["in_base_cohort"] & out["quality_ok_no_severe"]).sum()),
        "base_with_quality_ok_strict": int((out["in_base_cohort"] & out["quality_ok_strict"]).sum()),
        "base_no_complete_bbb": int((out["in_base_cohort"] & ~out["is_bbb"]).sum()),
        "base_no_incomplete_bbb": int((out["in_base_cohort"] & ~out["is_incomplete_bbb"]).sum()),
        "base_no_lvh_rvh": int((out["in_base_cohort"] & ~out["is_lvh_rvh"]).sum()),
        "base_no_bbb_no_lvh_rvh": int((out["in_base_cohort"] & ~out["is_bbb"] & ~out["is_lvh_rvh"]).sum()),
        "active_cohort_final": int(len(primary_df)),
        "active_cohort_y_primary_pos": int(primary_df["y_primary"].sum()),
        "active_cohort_y_primary_100_pos": int(primary_df["y_primary_100"].sum()),
        "base_sr_any_y_primary_pos_reference": int(base_sr_any_df["y_primary"].sum()),
    }

    print("\n--- COHORT FUNNEL ---")
    for k, v in funnel.items():
        print(f"  {k:46s}: {v:,}")

    # Positive-count safety gate across strat_fold 1..10 on active_cohort
    gate_rows: list[dict[str, Any]] = []
    for f in range(1, 11):
        sub = primary_df.loc[primary_df["strat_fold"] == f]
        n_tot = int(len(sub))
        n_pos = int(sub["y_primary"].sum())
        n_neg = n_tot - n_pos
        prev = (100.0 * n_pos / n_tot) if n_tot > 0 else 0.0
        gate_rows.append(
            {
                "strat_fold": f,
                "n_total": n_tot,
                "y_primary_pos": n_pos,
                "y_primary_neg": n_neg,
                "prev_pct": round(prev, 2),
                "y_primary_100_pos": int(sub["y_primary_100"].sum()),
                "pos_no_bbb": int(sub.loc[~sub["is_bbb"], "y_primary"].sum()),
                "pos_no_lvh_rvh": int(sub.loc[~sub["is_lvh_rvh"], "y_primary"].sum()),
                "pos_no_bbb_no_lvh_rvh": int(
                    sub.loc[(~sub["is_bbb"]) & (~sub["is_lvh_rvh"]), "y_primary"].sum()
                ),
                "pos_strict_quality": int(sub.loc[sub["quality_ok_strict"], "y_primary"].sum()),
                "y_aux_lvh_pos": int(sub["y_aux_lvh"].sum()),
                "y_aux_mi_pos": int(sub["y_aux_mi"].sum()),
                "y_aux_pat_afib_pos": int(sub["y_aux_patient_afib"].sum()),
                "y_struct_remod_pos": int(sub["y_structural_remodeling"].sum()),
            }
        )

    gate_df = pd.DataFrame(gate_rows)
    total_row = {
        "strat_fold": "TOTAL",
        "n_total": int(gate_df["n_total"].sum()),
        "y_primary_pos": int(gate_df["y_primary_pos"].sum()),
        "y_primary_neg": int(gate_df["y_primary_neg"].sum()),
        "prev_pct": round(
            (100.0 * gate_df["y_primary_pos"].sum() / gate_df["n_total"].sum())
            if gate_df["n_total"].sum() > 0
            else 0.0,
            2,
        ),
        "y_primary_100_pos": int(gate_df["y_primary_100_pos"].sum()),
        "pos_no_bbb": int(gate_df["pos_no_bbb"].sum()),
        "pos_no_lvh_rvh": int(gate_df["pos_no_lvh_rvh"].sum()),
        "pos_no_bbb_no_lvh_rvh": int(gate_df["pos_no_bbb_no_lvh_rvh"].sum()),
        "pos_strict_quality": int(gate_df["pos_strict_quality"].sum()),
        "y_aux_lvh_pos": int(gate_df["y_aux_lvh_pos"].sum()),
        "y_aux_mi_pos": int(gate_df["y_aux_mi_pos"].sum()),
        "y_aux_pat_afib_pos": int(gate_df["y_aux_pat_afib_pos"].sum()),
        "y_struct_remod_pos": int(gate_df["y_struct_remod_pos"].sum()),
    }
    gate_df_print = pd.concat([gate_df, pd.DataFrame([total_row])], ignore_index=True)

    print(f"\n--- POSITIVE-COUNT SAFETY GATE BY STRAT_FOLD (ACTIVE COHORT, quality.mode={qual_mode}) ---")
    print(gate_df_print.to_string(index=False))

    # Automated Fold 10 safety gate evaluation
    test_fold = int(gate_cfg["test_fold"])
    f10 = gate_df.loc[gate_df["strat_fold"] == test_fold].iloc[0]
    f10_pos = int(f10["y_primary_pos"])
    f10_neg = int(f10["y_primary_neg"])
    ref_auc = float(gate_cfg["reference_auroc_for_ci"])
    se_auc, ci_width = hanley_mcneil_se_and_width(f10_pos, f10_neg, ref_auc)

    pass_th = int(gate_cfg["min_positives_pass"])
    bord_th = int(gate_cfg["min_positives_borderline"])
    if f10_pos >= pass_th:
        verdict = "PASS"
    elif f10_pos >= bord_th:
        verdict = "BORDERLINE"
    else:
        verdict = "FAIL_LOW_POWER"

    print(f"\n--- FOLD {test_fold} GATE VERDICT ---")
    print(
        f"Fold {test_fold}: n_total={int(f10['n_total'])}, y_primary_pos={f10_pos}, "
        f"y_primary_neg={f10_neg} -> VERDICT: {verdict}"
    )
    print(
        f"Approx. Hanley-McNeil SE(AUROC={ref_auc:.2f}) = {se_auc:.4f} | "
        f"95% CI width ~= {ci_width:.4f}"
    )
    if verdict != "PASS":
        print(
            "[ACTION] Fold 10 positive count is low for narrow AUROC CIs. "
            "Keep y_primary (LAO/LAE) as primary analysis, AND report a higher-power "
            "auxiliary target alongside it (e.g., y_aux_lvh, y_aux_mi, or y_aux_patient_afib). "
            "Do NOT silently merge LAO/LAE + LVH (if used, name it explicitly 'structural_remodeling')."
        )
        print(
            f"         Aux counts in fold {test_fold}: "
            f"y_aux_lvh={int(f10['y_aux_lvh_pos'])}, "
            f"y_aux_mi={int(f10['y_aux_mi_pos'])}, "
            f"y_aux_patient_afib={int(f10['y_aux_pat_afib_pos'])}, "
            f"y_structural_remodeling={int(f10['y_struct_remod_pos'])}"
        )

    # Save outputs
    all_out_path = processed_dir / paths_cfg["cohort_all_out"]
    primary_out_path = processed_dir / paths_cfg["cohort_primary_out"]
    gate_out_path = artifacts_dir / paths_cfg["gate_table_out"]
    audit_out_path = artifacts_dir / paths_cfg["audit_json_out"]

    out.to_csv(all_out_path, index=False, encoding="utf-8")
    primary_df.to_csv(primary_out_path, index=False, encoding="utf-8")
    gate_df_print.to_csv(gate_out_path, index=False, encoding="utf-8")

    audit = {
        "config_snapshot": cfg,
        "dataset_summary": {
            "total_records": int(len(out)),
            "total_scp_statements": int(len(scp_df)),
            "missing_key_codes_in_statements": missing_from_statements,
            "unknown_scp_codes_found": unknown_code_counts,
            "mi_codes_mapped": sorted(mi_codes_set),
        },
        "sr_score_distribution": {
            ("NaN" if pd.isna(k) else str(k)): int(v)
            for k, v in sr_scores.value_counts(dropna=False).sort_index().items()
        },
        "lao_lae_score_distribution": {
            ("NaN" if pd.isna(k) else str(k)): int(v)
            for k, v in lao_scores.value_counts(dropna=False).sort_index().items()
        },
        "mandatory_exclusion_counts": mandatory_dist,
        "unparsed_noise_tokens": unparsed_noise_tokens,
        "age_audit": {
            "missing": n_age_missing,
            "eq_300": n_age_eq_300,
            "gt_topcode_threshold": n_age_gt_thresh,
            "negative": n_age_neg,
            "gt120_not300": n_age_gt120_not300,
            "raw_describe": age_raw.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
            "clean_describe": age_clean.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
        },
        "integrity": {
            "bad_strat_fold": bad_folds,
            "missing_patient_id": patient_missing,
            "patients_in_multiple_folds": multi_fold_patients,
        },
        "funnel": funnel,
        "gate_test_fold": {
            "fold": test_fold,
            "n_total": int(f10["n_total"]),
            "y_primary_pos": f10_pos,
            "y_primary_neg": f10_neg,
            "verdict": verdict,
            "reference_auroc": ref_auc,
            "approx_hanley_mcneil_se": se_auc,
            "approx_95ci_width": ci_width,
        },
    }
    with audit_out_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False, default=json_default)

    print("\n--- SAVED OUTPUTS ---")
    print(f"  All annotated : {all_out_path}")
    print(f"  Active cohort : {primary_out_path}")
    print(f"  Gate table    : {gate_out_path}")
    print(f"  Audit JSON    : {audit_out_path}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PTB-XL cohort and run positive-count gate.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "config.yaml"),
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    build_cohort(cfg)


if __name__ == "__main__":
    main()
# ECG Atrial PTFV1 & QTc Benchmark (`v0.1.0`)

Benchmarking 500 Hz 12-lead ECG extraction of P-wave terminal force in V1 (PTFV1), atrial conduction features, and Hodges QTc against fixed clinical cutoffs (`4000` and `5000 µV·ms`), PTB-XL+ reference algorithms, and leakage-controlled tabular and sequence models.

**Status (`v0.1.0`):** Steps 1–2 complete (config, SCP-ECG parsing, cohort definition, metadata cleaning, noise audit, and Fold 10 power gate). Signal processing, feature extraction, and modeling (Steps 3–10) are queued.

## Data Sources

- **PTB-XL (PhysioNet):** `21,799` 10-second 12-lead ECGs with `71` SCP-ECG statements (`records500/` at `500 Hz`, i.e., `2 ms/sample`). `100 Hz` (`10 ms/sample`) is avoided because terminal negative P-wave durations in V1 can be `20–60 ms`.
- **PTB-XL+ (`v1.0.1`, PhysioNet):** Reference feature tables (`12SL`, `UNIG`, `ECGDeli`) reserved for agreement validation (Bland-Altman, ICC) and tabular ceiling comparison.

## Cohort Funnel & Partition Summary

| Stage / Partition | `N` | `y_primary` (`LAO/LAE ≥50`) | `y_primary_100` | `pos_no_bbb` | `pos_no_lvh_rvh` | `y_aux_lvh` | `y_aux_mi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full PTB-XL database | 21,799 | 415 | — | — | — | — | — |
| Base sinus (`SR` present; no `AFIB/AFLT/SVARR/PACE/BIGU/TRIGU`) | 16,692 | 331 | — | — | — | — | — |
| *Strict no-noise reference* | *12,911* | *269 (2.08%)* | — | — | — | — | — |
| **Active cohort (`severe_only`)** | **13,603** | **281 (2.07%)** | **197** | **223** | **209** | **998** | **2,272** |
| ├─ Folds 1–8 (Train / 8-fold CV) | 10,890 | 229 | 162 | 182 | 171 | 801 | 1,838 |
| ├─ Fold 9 (Validation / Calibration) | 1,339 | 27 | 19 | 17 | 23 | 96 | 206 |
| └─ Fold 10 (Locked Test) | 1,374 | 25 (1.82%) | 16 | 24 | 15 | 101 | 228 |

*`y_aux_mi` maps 14 diagnostic codes under `diagnostic_class == "MI"` (`≥50`). Full per-fold counts and raw token logs live in `artifacts/cohort_gate_by_fold.csv` and `artifacts/cohort_audit.json`.*

## Empirical Audit & Locked Decisions

- **Rhythm-code `0.0` encoding:** All `16,748` `SR` records carry likelihood `0.0` (`SR ≥ 50` returns `0` records), and gating exclusions at `≥50` misses `1,466` `AFIB` (`1,514` vs. `48`), all `157` `SVARR`, and all `20` `TRIGU` records. Rhythm inclusion/exclusion is therefore gated on key presence (`≥0.0`).
- **Fold 10 power gate (`FAIL_LOW_POWER`):** `n_pos = 25`, `n_neg = 1,349` in Fold 10 (Hanley-McNeil `SE = 0.0570` at `AUROC = 0.75`; 95% CI width `~0.2233`). Pairwise DeLong tests on Fold 10 alone are likely underpowered for modest gains. Modeling reports both **8-fold patient-grouped OOF CV (Folds 1–8, `229` positives)** and a **single locked Fold 10 evaluation (`25` positives)**.
- **Auxiliary endpoints:** `y_aux_lvh` (`998`; `101` in Fold 10) and `y_aux_mi` (`2,272`; `228` in Fold 10) provide higher-power ventricular/QTc benchmarks. `y_aux_patient_afib` (`138`; `8` in Fold 9, `23` in Fold 10) is excluded from modeling due to low counts and missing temporal directionality. `y_structural_remodeling` (`LAO/LAE` or `LVH`; `1,212` total, `116` in Fold 10) is stored separately and not substituted for `LAO/LAE`.
- **Confounders & metadata:** `exclude_complete_bbb`, `exclude_incomplete_bbb`, and `exclude_lvh_rvh` stay `false`; `25.6%` (`72/281`) of `LAO/LAE+` records co-occur with `LVH`/`RVH`, so BBB and hypertrophy are evaluated in Step 9 subgroup/sensitivity checks. `age` has `0` missing and `293` records top-coded at `300`, clipped to `90` (`age_censored_90plus` flag; mean `62.77 → 59.95`, SD `32.31 → 17.01`, median `62.0`). `sex` (`0`: `11,354`; `1`: `10,445`) and `filename_hr` are complete; `height` (`14,825` missing) and `weight` (`12,378` missing) are excluded. Cross-fold leakage check passed (`bad_strat_fold = 0`, `missing_patient_id = 0`, `patients_in_multiple_folds = 0`).
- **Noise filtering:** `quality.mode = severe_only` preserves `12` `LAO/LAE+` cases over `strict`. Residual unparsed severity strings (e.g., `STARK`: `31` in `static_noise`, `3` in `baseline_drift`; `NOISY RECORDING`: `56`) are deferred to objective 500 Hz waveform QC in Step 3 (`std < 5 µV`, `max |V| > 5000 µV`, or `< 6` valid beats).

## Reproducibility (`v0.1.0`)

```bash
# Place extracted PTB-XL in data/raw/ptbxl/ and PTB-XL+ in data/raw/ptbxl_plus/
python src/cohort.py --config configs/config.yaml
```

Generated outputs:
- `data/processed/cohort_all_annotated.csv` (`21,799` records with parsed SCP mappings and flags)
- `data/processed/cohort_primary.csv` (`13,603` active cohort records)
- `artifacts/cohort_gate_by_fold.csv` (per-fold counts, `strat_fold` 1–10)
- `artifacts/cohort_audit.json` (config snapshot, score distributions, noise/age audits)

## Roadmap

| Step | Scope | Status |
|---|---|---|
| 1–2 | Data setup, cohort funnel, metadata audit & Fold 10 gate (`src/cohort.py`) | Complete (`v0.1.0`) |
| 3–4 | 500 Hz QC, filtering, 12-lead median beat, PTFV1 & Hodges QTc | Planned |
| 5 | Feature agreement vs. PTB-XL+ (Bland-Altman, ICC, outlier audit) | Planned |
| 6–7 | Anti-leakage splits & tabular ladder (`Rule`, `ElasticNet`, `CatBoost`, `LGBM`, `XGB`) | Planned |
| 8–10 | `1D-SE-ResNet`, `CNN-Conformer`, `Hybrid`, locked Fold 10 eval, figures & one-pager | Planned |

## Limitations & Scope

- `LAO/LAE` represents ECG-statement labels in PTB-XL rather than echocardiographic LAVI.
- Fold 10 `LAO/LAE` estimates carry wide CIs (`n_pos = 25`) and require reading alongside Fold 1–8 OOF CV and auxiliary endpoints.
- Research benchmark only; not intended for clinical diagnosis or patient management.

## License & Contact

Released under the **MIT License**.  
Built by **Kamyar Entezari** — open to Bio-AI collaborations and select ML projects.  
[GitHub](https://github.com/kamyar-entezari) · [ORCID](https://orcid.org/0009-0008-0516-0376) · [LinkedIn](https://www.linkedin.com/in/kamyar-entezari) · [X](https://x.com/Kamyar_Entezari) · [Email](mailto:k.entezari22@gmail.com)
# ECG Atrial PTFV1 & QTc Benchmark (`v0.3.0`)

500 Hz 12-lead ECG pipeline for extracting P-wave terminal force in V1 (PTFV1), atrial conduction metrics, and Hodges QTc, benchmarked against clinical cutoffs (`4000`/`5000 µV·ms`), PTB-XL+ reference algorithms, and leakage-controlled tabular and sequence models.

**Status (`v0.3.0`):** Steps 1–4 complete (cohort audit, two-branch 500 Hz preprocessing/QC, lag-aligned median beats, DWT + global delineation, and feature tables). Next: Step 5 agreement validation against PTB-XL+ (Bland-Altman, ICC, outlier audit).

## Data Sources

- **PTB-XL (PhysioNet):** `21,799` 10 s 12-lead ECGs, `71` SCP-ECG statements, `records500/` (`500 Hz`, `2 ms/sample`). `100 Hz` (`10 ms/sample`) is avoided because V1 terminal negative P-waves can last `20–60 ms`.
- **PTB-XL+ (`v1.0.1`, PhysioNet):** Reference feature tables (`12SL`, `UNIG`, `ECGDeli`), reserved for Step 5 agreement validation and tabular baseline comparison.

## Cohort & Retention Funnel

| Stage / Partition | `N` | `y_primary` (`LAO/LAE ≥50`) | `y_primary_100` | `pos_no_bbb` | `pos_no_lvh_rvh` | `y_aux_lvh` | `y_aux_mi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full PTB-XL | 21,799 | 415 | — | — | — | — | — |
| Base sinus (`SR` present; no `AFIB/AFLT/SVARR/PACE/BIGU/TRIGU`) | 16,692 | 331 | — | — | — | — | — |
| *Strict no-noise reference* | *12,911* | *269 (2.08%)* | — | — | — | — | — |
| Active cohort (`severe_only`, Step 2) | 13,603 | 281 (2.07%) | 197 | 223 | 209 | 998 | 2,272 |
| **Post-QC & valid P-wave (Steps 3–4)** | **13,377** *(P: 13,340)* | **269 (2.01%)** | — | — | — | **958** | **2,218** |
| ├─ Folds 1–8 (Train / 8-fold CV) | 10,705 *(10,890 raw)* | 219 *(229 raw)* | 162* | 182* | 171* | 769 *(801)* | 1,789 *(1,838)* |
| ├─ Fold 9 (Validation / Calibration) | 1,320 *(1,339 raw)* | 27 *(27 raw)* | 19* | 17* | 23* | 93 *(96)* | 203 *(206)* |
| └─ Fold 10 (Locked Test) | 1,352 *(1,374 raw)* | 23 *(25 raw)* | 16* | 24* | 15* | 96 *(101)* | 226 *(228)* |

*`*` = Step 2 active-cohort counts before Step 3 QC. `y_aux_mi` maps 14 diagnostic codes under `diagnostic_class == "MI"` (`≥50`). Per-fold counts and configs live in `artifacts/*.csv` and `artifacts/*_audit.json`.*

## Steps 1–2: Cohort & Metadata Audit

- **Rhythm `0.0` encoding:** All `16,748` `SR` records carry likelihood `0.0` (`≥50` returns `0` rows). Gating exclusions at `≥50` misses `1,466` `AFIB` (`1,514` vs. `48`), all `157` `SVARR`, and all `20` `TRIGU` records, so rhythm gates use key presence (`≥0.0`).
- **Fold 10 power gate (`FAIL_LOW_POWER`):** `25` positives pre-QC (`23` post-QC; Hanley-McNeil `SE = 0.0570` at `AUROC = 0.75`, 95% CI width `~0.2233` pre-QC). Reporting pairs **8-fold patient-grouped OOF CV (Folds 1–8, `219` post-QC positives)** with a **locked Fold 10 evaluation (`23`)** and auxiliary targets `y_aux_lvh` (`958`) and `y_aux_mi` (`2,218`).
- **Auxiliary & excluded labels:** `y_aux_patient_afib` (`138`; `8` Fold 9, `23` Fold 10) is excluded (low counts, no temporal direction). `y_structural_remodeling` (`LAO/LAE | LVH`, `1,212` pre-QC, `116` Fold 10) is stored separately.
- **Metadata & leakage:** `bad_strat_fold = 0`, `missing_patient_id = 0`, `patients_in_multiple_folds = 0`. `age` has `0` missing; `293` top-coded `300` values are clipped to `90` (`age_censored_90plus`, mean `62.77 → 59.95`, SD `32.31 → 17.01`, median `62.0`). `sex` (`0`: `11,354`; `1`: `10,445`) is complete; `height` (`14,825` missing) and `weight` (`12,378` missing) are dropped. `BBB` and `LVH/RVH` remain flagged (`25.6%`, `72/281` `LAO/LAE+` overlap `LVH/RVH`) for Step 9 subgroup checks. `severe_only` preserves `12` `LAO/LAE+` cases over `strict`.

## Step 3: 500 Hz Preprocessing & QC (`src/preprocess.py`)

- **Two-branch zero-phase filtering:** Baseline wander removed via edge-padded two-stage median filter (`200 ms` / `101` samples, then `600 ms` / `301` samples). Branch A (measurement, `float32`, physical `µV`, no z-score/min-max) applies 4th-order Butterworth LP `40 Hz` + `50 Hz` notch (`Q=30`, `sosfiltfilt`). Branch B (temporary `0.5–100 Hz` BP + `50 Hz` notch) runs `neurokit2.ecg_peaks()` on Lead II (`13,360` records) with 8-lead RMS fallback (`243`). Enabling the `50 Hz` notch shifted Lead II clean peak-to-peak median by `~0.5 µV` (`961.61 → 961.09 µV`; `p05/p95`: `493.34 / 1763.35 µV`).
- **QC result (`41.8s`, `328.3 ecg/s`, 8 workers):** `13,377 / 13,603` passed (`98.34%`); `226` failed (`1.66%`), one reason each: `TOO_FEW_VALID_BEATS` (`206`), `EXTREME_AMP_V5` (`16`), `EXTREME_AMP_V1` (`4`). Zero I/O, flatline, unit, or sampling-rate failures.
- **Locked decisions:** `88` records with `n_beats_window_ok < 6` (`85` at 5 beats, `3` at 4, `0` `<4`) stay in to keep sinus bradycardia. The `5000 µV` cap stays locked (`20` fails: `12` `LVH+`, `2` `LAO/LAE+`, including Fold 10 `ecg_id 17638` at `8675 µV`) to avoid tuning on test labels. `42` surviving `STARK`/`NOISY` records (`0.31%`, `0` Fold 10) defer to Step 5 outlier audit.

## Step 4: Median Beats & Feature Extraction (`src/features_ecg.py`)

- **Pipeline (`187.3s`, `71.4 ecg/s`, 8 workers):** RR filter (`±20%`), `±20 ms` QRS cross-correlation alignment on 8 independent leads (`I, II, V1–V6`), `r ≥ 0.70` beat rejection → `12 × 476` median beat (`[-350, +600 ms]`, R-peak at index `175`, `float32 µV`). Pre-P baseline is primary; PR-segment baseline (`[QRS_on−30, QRS_on−10 ms]`) is stored alongside for sensitivity. Global QRS uses 8-lead spatial velocity; global `[P_on, P_off]` uses 4-lead RMS (`I, II, V1, V2`), rebuilt after pre-P baseline refinement with elbow fallback, biphasic guard, and capped V1 tail recovery. `neurokit2.ecg_delineate(..., method='dwt')` runs on 5× smoothly tiled beats in `II, V1, V5`, with QT anchored to global `QRS_on` (single-lead DWT `R_onset` drifted into PR on some records).
- **Coverage:** `beat_ok = 13,377` (`100%`), `p_wave_valid = 13,340` (`99.72%`, `269/269` `LAO/LAE+` kept; `p_disp_valid = 13,285`), `qrs_valid = 13,371` (`99.96%`), `qt_valid = 13,354` global (`13,167` II, `13,191` V5). Single-lead DWT succeeded on `12,676` II (`94.76%`), `13,026` V5 (`97.38%`), and `8,972` V1 (`67.07%`), confirming why V1 needs the global P-window.
- **200-record calibration fixes:** Rebuilding `p_env` post-baseline removed PR-wall sticking (`p_macruz_index` valid `125 → 196/199`, `p_dur_global_ms` median `134 → 106 ms`); relaxing terminal V1 tail matching cleared false zeros (`p25` PTFV1 `0 → 822 µV·ms`); anchoring DWT QT to global `QRS_on` cut `qtc_hodges_II_dwt_ms` `p95` from `503.9 → 450.8 ms`.

| Feature | `n_valid` | `p50 [p25–p75]` | `p95` | Notes |
|---|---:|---:|---:|---|
| `beat_resid_uv_V1` (µV) | 13,377 | `7.96 [6.71–9.73]` | `14.45` | Atrial-zone residual noise |
| `ptfv1_classic_uv_ms` (pre-P) | 13,340 | `3347.4 [1714.3–5354.7]` | `9825.4` | `≥4000`: `5,343` (`40.05%`); `≥5000`: `3,825` (`28.67%`); `0`: `444` |
| `ptfv1_classic_prbase_uv_ms` | 13,340 | `2800.8 [1145.9–5143.8]` | `10068.5` | `≥4000`: `4,695` (`35.19%`) |
| `ptfv1_area_uv_ms` (µV·ms) | 13,340 | `2089.2 [1145.1–3148.9]` | `5345.7` | Trapezoidal negative integral |
| `p_dur_global_ms` / `p_dur_II_dwt_ms` | 13,340 / 12,990 | `108 [94–124]` / `114 [102–124]` | `154` / `143` | `p_macruz`: `2.04`; `p_disp`: `54.0 ms` |
| `pr_interval_ms` / `qrs_dur_ms` | 13,335 / 13,377 | `162 [146–180]` / `92 [86–102]` | `210` / `138` | QRS `p95` includes BBB |
| `qtc_hodges_ms` (`II` / `V5` / `II_dwt`) | 13,354 | `388.7 [375.0–404.2]` | `435.8` | `II`: `389.2`; `V5`: `387.8`; `II_dwt`: `400.2`; `Bazett`: `400.1` |
| `sokolow_lyon_uv` (`cornell` / `peguero`) | 13,377 | `2123.5 [1666.7–2656.1]` | `3697.6` | `cornell`: `1400.5`; `peguero`: `1790.3` |

Unadjusted median `ptfv1_classic_uv_ms` is `3301.6` (`LAO/LAE=0`) vs. `7446.8 µV·ms` (`LAO/LAE=1`, `~2.26×`); not yet adjusted for age, sex, or LVH.

## Reproduce (`v0.3.0`)

```bash
# Place PTB-XL in data/raw/ptbxl/ and PTB-XL+ in data/raw/ptbxl_plus/
pip install -r requirements.txt
python src/cohort.py --config configs/config.yaml
python src/preprocess.py --config configs/config.yaml
python src/features_ecg.py --config configs/config.yaml
```

Local outputs (gitignored): `data/processed/cohort_primary.csv`, `signals_clean_uv/fold_01..10.npy`, `rpeaks_500hz.npz`, `beats_500hz.npz` (`(13377, 12, 476)`), `features_self.parquet`. Tracked summaries/audits live in `artifacts/`.

## Roadmap

| Step | Scope | Status |
|---|---|---|
| 1–4 | Cohort audit, 500 Hz QC/filtering, median beats, PTFV1/IAB/QTc/LVH | Complete (`v0.3.0`) |
| 5 | Agreement vs. PTB-XL+ (Bland-Altman, ICC, top-10 outlier audit, hero figure) | Next |
| 6–7 | Anti-leakage splits & tabular ladder (`Rule`, `ElasticNet`, `CatBoost`, `LGBM`, `XGB`) | Planned |
| 8–10 | `1D-SE-ResNet`, `CNN-Conformer`, `Hybrid`, locked Fold 10 eval & one-pager | Planned |

## Open Checks & Limitations

- `LAO/LAE` labels are PTB-XL ECG statements, not echo LAVI; Fold 10 (`23` post-QC positives) carries wide CIs.
- Deferred to Step 5: `~547 µV·ms` median gap between `pre-P` and `PR-base` PTFV1 (`40.05%` vs. `35.19%` `≥4000`), `~11 ms` gap between global tangent `qtc_hodges_ms` (`388.7`) and DWT Lead II (`400.2`), elevated `p_macruz_index` (`2.04`) and `p_wave_dispersion_ms` (`54.0`), and `40 Hz` LP softening of sharp QRS peaks (`Sokolow-Lyon`).
- Research benchmark only; not intended for clinical diagnosis or patient management.

## License & Contact

MIT License · **Kamyar Entezari** — Bio-AI & ML collaborations  
[GitHub](https://github.com/kamyar-entezari) · [ORCID](https://orcid.org/0009-0008-0516-0376) · [LinkedIn](https://www.linkedin.com/in/kamyar-entezari) · [X](https://x.com/Kamyar_Entezari) · [Email](mailto:k.entezari22@gmail.com)
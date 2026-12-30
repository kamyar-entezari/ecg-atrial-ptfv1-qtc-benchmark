# ECG Atrial PTFV1 & QTc Benchmark (`v1.0.0`)

![Release](https://img.shields.io/badge/release-v1.0.0-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Fold 10](https://img.shields.io/badge/Fold%2010-locked-orange)

Commercial ECG algorithms (UNIG, 12SL) silently drop purely negative V1 P-waves across **3,725 records in UNIG (27.91%)** and **2,132 records in 12SL (15.97%)** (of 13,348 valid-P records). This leakage-controlled 500 Hz PTB-XL benchmark audits that failure mode and raises locked Fold 10 LAO/LAE AUROC from **0.6228** (classical PTFV1) to **0.9123** (`d1_mt`), with **56.08% mean / 65.87% median** of Lead V1 Integrated Gradients mass landing directly on the terminal negative P-wave (`p_term_neg_v1`).

[One-Page PDF](reports/one_pager.pdf) · [Model Table](#complete-model-comparison-y_primary-laolae) · [Step 5 Validation](#step-5-ptb-xl-agreement-outlier-audit--track-b-srcagreementpy) · [Step 9 Fold 10](#step-9-one-shot-locked-fold-10-evaluation-calibrationdca--xai-srcevaluate_finalpy)

| Model | Folds 1–8 OOF | Locked Fold 10 AUROC |
| :--- | :---: | :---: |
| Classical PTFV1 (>4000 / >5000 µV·ms) | 0.7240 / 0.7448 | 0.6228 (continuous) |
| Best Track A Tabular (FS4 XGBoost) | 0.9028 | 0.8105 |
| Hybrid (D4 LogReg Logit) | 0.9066 | 0.8555 |
| Raw-Waveform DL (`d1_mt`, 3 seeds) | 0.8945 | **0.9123** [0.8694–0.9500] |

*Cohort: N = 1,352 ECGs (n_pos = 23) on locked Fold 10; UNIG/12SL mask `P_Term_V1 = 0` unless `P_Morph_V1 == 2` (3,725 UNIG, 2,132 12SL records). Research benchmark only, not for clinical diagnosis; PTB-XL LAO/LAE labels are ECG statements, not echocardiographic LAVI.*

![500 Hz V1 PTFV1 Anatomy & Integrated Gradients](figures/fig1_v1_ptfv1_anatomy.png)
*v1.0.0 — complete & frozen on locked Fold 10. Full step-by-step audit and figures below.*

## Complete Model Comparison (`y_primary: LAO/LAE`)

All models are trained strictly on **Folds 1–8** (`N = 10,705`, `n+ = 219`); deep sequence models use an inner rotating early-stopping fold (`es_fold = (val_fold % 8) + 1`) so **Fold 9** (`n+ = 27`, calibration only) and **Fold 10** (`n+ = 23`, locked test) never affect training or stopping. *Cells marked `—` were not scored on locked Fold 10 (only frozen representative models were unlocked once).*

| Stage / Track | Model (Feature Set / Input) | `F1–8 OOF AUROC` (`Patient`) | `F1–8 AUPRC` | `Brier_cal` | `Train−CV Gap` | `F9 AUROC` | `Fold 10 AUROC [95% CI]` | `F10 AP` |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Rule | `PTFV1 > 4000` (binary cutoff) | `0.7240` | — | — | — | — | *(Se 0.696 / Sp 0.592)* | — |
| Rule | `PTFV1 > 5000` (binary cutoff) | `0.7448` | — | — | — | — | *(Se 0.565 / Sp 0.736)* | — |
| Rule | `PTFV1_cont` (pre-P continuous) | `0.8023` | `0.1155` | — | — | `0.6703` | `0.6228 [0.4613–0.7799]` | `0.0663` |
| Tab `FS1` (`3`) | `LogReg_L2` | `0.7999` | `0.1147` | `0.0192` | `+0.0012` | `0.6705` | — | — |
| Tab `FS1` (`3`) | `LogReg_Spline` | `0.8130` (`0.8156`) | `0.1032` | `0.0191` | `+0.0042` | `0.7644` | — | — |
| Tab `FS2` (`3`) | `LogReg_L2` | `0.8265` | `0.1139` | `0.0193` | `+0.0025` | `0.7341` | — | — |
| Tab `FS2` (`3`) | `LogReg_Spline` | `0.8385` (`0.8408`) | `0.1077` | `0.0191` | `+0.0046` | `0.7923` | — | — |
| Tab `FS3` (`14`) | `LogReg_Spline` | `0.8758` | `0.1830` | `0.0183` | `+0.0189` | `0.8288` | — | — |
| Tab `FS3` (`14`) | `XGBoost` | `0.8876` (`0.8883`) | `0.1681` | `0.0183` | `+0.0639` | `0.8492` | — | — |
| Tab `FS4` (`25`, A) | `LogReg_L2` | `0.8902` (`0.8954`) | `0.1991` | `0.0183` | `+0.0142` | `0.8743` | — | — |
| Tab `FS4` (`25`, A) | `LogReg_Spline` | `0.8928` (`0.8976`) | `0.2019` | `0.0181` | `+0.0180` | `0.8828` | `0.8105 [0.7329–0.8797]` | `0.0942` |
| Tab `FS4` (`25`, A) | `CatBoost` | `0.8970` (`0.8996`) | `0.1904` | `0.0180` | `+0.0552` | `0.8680` | `0.8113 [0.7327–0.8903]` | `0.0959` |
| Tab `FS4` (`25`, A) | `LightGBM` | `0.9019` (`0.9052`) | `0.1938` | `0.0180` | `+0.0646` | `0.8714` | — | — |
| Tab `FS4` (`25`, A) | `XGBoost` | `0.9028` (`0.9053`) | `0.2023` | `0.0178` | `+0.0738` | `0.8666` | `0.8105 [0.7277–0.8921]` | `0.1191` |
| Tab `FS4` (`25`, A) | `ResTabularMLP` (GPU) | `0.8881` (`0.8901`) | `0.1834` | `0.0180` | `+0.0701` | `0.8606` | — | — |
| Tab `FS4` (`25`, A) | `Simple Blend` *(rejected: 0.30 Spline + 0.70 XGB)* | `0.9029` | — | — | — | — | — | — |
| Seq `D1` (`172K`) | `d1_st` (12L ROI, single-task) | `0.8773` (`0.8809`) | `0.1916` | `0.0181` | `+0.0482` | `0.8573` | — | — |
| Seq `D1` (`172K`) | `d1_a7` (7L atrial ROI, multi-task) | `0.8825` (`0.8816`) | `0.2065` | `0.0179` | `+0.0627` | `0.8672` | — | — |
| Seq `D1` (`173K`) | **`d1_mt`** (12L ROI, multi-task, 3 seeds)* | `0.8945` (`0.8960`) / `0.8875`* | `0.2067` / `0.1917`* | `0.0179` | `+0.0561` | `0.8558` / `0.8594`* | **`0.9123 [0.8694–0.9500]`** | **`0.1322`** |
| Seq `D2` (`32K`) | `d2_cnn` (beat DW-Sep CNN) | `0.8008` (`0.8042`) | `0.1051` | `0.0192` | `+0.0749` | `0.8438` | — | — |
| Seq `D2` (`82K`) | `d2_xlead` (Cross-Lead Attention) | `0.8483` (`0.8528`) | `0.1252` | `0.0188` | `+0.0567` | `0.8629` | — | — |
| Seq `D2` (`226K`) | `d2_conf` (beat CNN-Conformer, 3 seeds)* | `0.8768` (`0.8796`) / `0.8789`* | `0.1752` / `0.1775`* | `0.0183` | `+0.0761` | `0.8771` / `0.8802`* | `0.8800 [0.8114–0.9377]` | `0.1298` |
| Seq `D3` (`321K`) | `d3_10s` (10 s raw 250 Hz, 3 seeds)* | `0.8591` (`0.8621`) / `0.8587`* | `0.1629` / `0.1568`* | `0.0185` | **`+0.1022`** `[OVERFIT]` | `0.8951` / `0.8979`* | `0.8518 [0.7625–0.9262]` | `0.1306` |
| Hybrid `D4` (`27`) | `D4_Hybrid_BeatOnly` (`FS4+d1+d2`) | `0.9042`* | `0.2177`* | — | — | — | `0.8590 [0.8018–0.9100]` | `0.1003` |
| Hybrid `D4` (`28`) | **`D4_Hybrid_LogReg_Logit` ★** *(pre-reg)* | **`0.9066`** (`0.9106`) / `0.9045`* | **`0.2232`** / `0.2220`* | `0.0178` | **`+0.0118`** | `0.8893` / `0.8919`* | `0.8555 [0.7953–0.9089]` | `0.0999` |
| Hybrid `D4` (`28`) | `D4_Hybrid_CatBoost_Logit` | **`0.9067`** (`0.9092`) / `0.9015`* | `0.2201` / `0.2160`* | `0.0177` | `+0.0418` | `0.8798` | `0.8830 [0.8329–0.9280]` | `0.1190` |
| Hybrid `D4` (`33`) | `D4_Hybrid_LogReg_PCA8_d1_mt`† | `0.8791` (`0.8837`) | `0.1876` | `0.0184` | `+0.0334` | `0.8847` | — *(excluded†)* | — |
| Ceil `FS5` (`36`, B) | `LogReg_L2` | `0.9189` | **`0.2625`** | `0.0175‡` | `+0.0117` | `0.8904` | — | — |
| Ceil `FS5` (`36`, B) | **`LogReg_Spline`** *(Track B ceiling)* | **`0.9191`** (`0.9208`) | `0.2460` | `0.0175‡` | `+0.0136` | `0.8883` | `0.9216 [0.8796–0.9551]` | `0.1419` |
| Ceil `FS5` (`36`, B) | `CatBoost` / `LightGBM` / `XGB` / `MLP` | `0.9138` / `0.9110` / `0.9157` / `0.9046` | `0.237` / `0.232` / `0.221` / `0.208` | `0.0174–0.0177` | `+0.050–0.070` | `0.8736–0.8858` | — | — |

*`*` = Step 9 frozen retrain values (`±0.002–0.007` cuDNN drift vs. Step 8). `†` Excluded cross-fold `PCA8` rotation artifact (unaligned fold embeddings; supervised OOF logit fusion is rotation-invariant). `‡` Shared linear `FS5` `Brier_cal` reported in Step 7 summary (`0.0175`).*

## Data Sources

- **PTB-XL (PhysioNet):** `21,799` 10 s 12-lead ECGs, `71` SCP-ECG statements, `records500/` (`500 Hz`, `2 ms/sample`). `100 Hz` (`10 ms/sample`) is avoided because terminal negative P-waves in V1 can last `20–60 ms`.
- **PTB-XL+ (`v1.0.1`, PhysioNet):** Reference feature tables under `features/`: `unig_features.csv` (`21,795` rows), `12sl_features.csv` (`21,799` rows), and `ecgdeli_features.csv` (`21,799` rows), all with zero duplicate `ecg_id`s and covering `100%` of post-QC Track A (`13,377` total: `F1–8 = 10,705`, `F9 = 1,320`, `F10 = 1,352`). `features/old/` is ignored.

## Cohort & Retention Funnel

| Stage / Partition | `N` | `y_primary` (`LAO/LAE ≥50`) | `y_primary_100` | `pos_no_bbb` | `pos_no_lvh_rvh` | `y_aux_lvh` | `y_aux_mi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full PTB-XL | 21,799 | 415 | — | — | — | — | — |
| Base sinus (`SR` present; no `AFIB/AFLT/SVARR/PACE/BIGU/TRIGU`) | 16,692 | 331 | — | — | — | — | — |
| *Strict no-noise reference* | *12,911* | *269 (2.08%)* | — | — | — | — | — |
| Active cohort (`severe_only`, Step 2) | 13,603 | 281 (2.07%) | 197 | 223 | 209 | 998 | 2,272 |
| **Post-QC & valid P-wave (Steps 3–4)** | **13,377** *(P: 13,340; post-patch P: 13,348)* | **269 (2.01%)** | — | — | — | **958** | **2,218** |
| ├─ Folds 1–8 (Train / 8-fold CV) | 10,705 *(10,890 raw)* | 219 *(229 raw)* | 162* | 182* | 171* | 769 *(801)* | 1,789 *(1,838)* |
| ├─ Fold 9 (Validation / Calibration) | 1,320 *(1,339 raw)* | 27 *(27 raw)* | 19* | 17* | 23* | 93 *(96)* | 203 *(206)* |
| └─ Fold 10 (Locked Test) | 1,352 *(1,374 raw)* | 23 *(25 raw)* | 16* | 24* | 15* | 96 *(101)* | 226 *(228)* |

*`*` = Step 2 active-cohort counts before Step 3 QC. `y_aux_mi` maps 14 diagnostic codes under `diagnostic_class == "MI"` (`≥50`). After the Step 5 Pass 0 + `thr_p_on=0.12` rerun, `p_wave_valid` increased `13,340 → 13,348` and `qt_valid` increased `13,354 → 13,356` (Step 3 QC cohort unchanged at `13,377`). Per-fold counts and configs live in `artifacts/*.csv` and `artifacts/*_audit.json`.*

## Steps 1–2: Cohort & Metadata Audit

- **Rhythm `0.0` encoding:** All `16,748` `SR` records carry likelihood `0.0` (`≥50` returns `0` rows). Gating exclusions at `≥50` misses `1,466` `AFIB` (`1,514` vs. `48`), all `157` `SVARR`, and all `20` `TRIGU` records, so rhythm gates use key presence (`≥0.0`).
- **Fold 10 power gate (`FAIL_LOW_POWER`):** `25` positives pre-QC (`23` post-QC; Hanley-McNeil `SE = 0.0570` at `AUROC = 0.75`, 95% CI width `~0.2233` pre-QC). Reporting pairs **8-fold patient-grouped OOF CV (Folds 1–8, `219` post-QC positives)** with a **locked Fold 10 evaluation (`23`)** and auxiliary targets `y_aux_lvh` (`958`) and `y_aux_mi` (`2,218`).
- **Auxiliary & excluded labels:** `y_aux_patient_afib` (`138`; `8` Fold 9, `23` Fold 10) is excluded (low counts, no temporal direction). `y_structural_remodeling` (`LAO/LAE | LVH`, `1,212` pre-QC, `116` Fold 10) is stored separately.
- **Metadata & leakage:** `bad_strat_fold = 0`, `missing_patient_id = 0`, `patients_in_multiple_folds = 0`. `age` has `0` missing; `293` top-coded `300` values are clipped to `90` (`age_censored_90plus`, mean `62.77 → 59.95`, SD `32.31 → 17.01`, median `62.0`). `sex` (`0` = Male: `11,354`; `1` = Female: `10,445`, verified via median QTc `384.6 vs 392.8 ms` and Sokolow-Lyon `2244.9 vs 2024.1 µV`) is complete; `height` (`14,825` missing) and `weight` (`12,378` missing) are dropped. `BBB` and `LVH/RVH` remain flagged (`25.6%`, `72/281` `LAO/LAE+` overlap `LVH/RVH`) for Step 9 subgroup checks. `severe_only` preserves `12` `LAO/LAE+` cases over `strict`.

## Step 3: 500 Hz Preprocessing & QC (`src/preprocess.py`)

- **Two-branch zero-phase filtering:** Baseline wander removed via edge-padded two-stage median filter (`200 ms` / `101` samples, then `600 ms` / `301` samples). Branch A (measurement, `float32`, physical `µV`, no z-score/min-max) applies 4th-order Butterworth LP `40 Hz` + `50 Hz` notch (`Q=30`, `sosfiltfilt`). Branch B (temporary `0.5–100 Hz` BP + `50 Hz` notch) runs `neurokit2.ecg_peaks()` on Lead II (`13,360` records) with 8-lead RMS fallback (`243`). Enabling the `50 Hz` notch shifted Lead II clean peak-to-peak median by `~0.5 µV` (`961.61 → 961.09 µV`; `p05/p95`: `493.34 / 1763.35 µV`).
- **QC result (`41.8s`, `328.3 ecg/s`, 8 workers):** `13,377 / 13,603` passed (`98.34%`); `226` failed (`1.66%`), one reason each: `TOO_FEW_VALID_BEATS` (`206`), `EXTREME_AMP_V5` (`16`), `EXTREME_AMP_V1` (`4`). Zero I/O, flatline, unit, or sampling-rate failures.
- **Locked decisions:** `88` records with `n_beats_window_ok < 6` (`85` at 5 beats, `3` at 4, `0` `<4`) stay in to keep sinus bradycardia. The `5000 µV` cap stays locked (`20` fails: `12` `LVH+`, `2` `LAO/LAE+`, including Fold 10 `ecg_id 17638` at `8675 µV`) to avoid tuning on test labels. `42` surviving `STARK`/`NOISY` records (`0.31%`, `0` Fold 10) defer to Step 5 outlier audit.

## Step 4: Median Beats & Feature Extraction (`src/features_ecg.py`)

- **Pipeline (`202.9s`, `~65.9 ecg/s`, 8 workers):** RR filter (`±20%`), `±20 ms` QRS cross-correlation alignment on 8 independent leads (`I, II, V1–V6`), `r ≥ 0.70` beat rejection → `12 × 476` median beat (`[-350, +600 ms]`, R-peak at index `175`, `float32 µV`). Pre-P baseline is primary; PR-segment baseline (`[QRS_on−30, QRS_on−10 ms]`) is stored alongside for sensitivity. Global QRS uses 8-lead spatial velocity; global `[P_on, P_off]` uses 4-lead RMS (`I, II, V1, V2`), rebuilt after pre-P baseline refinement with elbow fallback, biphasic guard, and capped V1 tail recovery. `neurokit2.ecg_delineate(..., method='dwt')` runs on 5× smoothly tiled beats in `II, V1, V5`, with QT anchored to global `QRS_on` (single-lead DWT `R_onset` drifted into PR on some records).
- **Coverage (post-patch `p_wave_valid`, `qt_valid`, and DWT synced to `artifacts/features_audit.json`; `*` = initial `v0.3.0` run):** `beat_ok = 13,377` (`100%`), `p_wave_valid = 13,348` (`99.78%`; `13,340*`, `269/269` `LAO/LAE+` kept; `p_disp_valid = 13,285*`), `qrs_valid = 13,371*` (`99.96%`), `qt_valid = 13,356` global (`13,354*`; `13,167*` II, `13,191*` V5). Single-lead DWT succeeded on `12,685` II (`94.83%`), `13,027` V5 (`97.38%`), and `8,965` V1 (`67.02%`), confirming why V1 needs the global P-window.
- **200-record calibration fixes:** Rebuilding `p_env` post-baseline removed PR-wall sticking (`p_macruz_index` valid `125 → 196/199`, `p_dur_global_ms` median `134 → 106 ms`); relaxing terminal V1 tail matching cleared false zeros (`p25` PTFV1 `0 → 822 µV·ms`); anchoring DWT QT to global `QRS_on` cut `qtc_hodges_II_dwt_ms` `p95` from `503.9 → 450.8 ms`.

| Feature | `n_valid` | `p50 [p25–p75]` | `p95` | Notes |
|---|---:|---:|---:|---|
| `beat_resid_uv_V1` (µV) | 13,377 | `7.96 [6.71–9.73]` | `14.45` | Atrial-zone residual noise |
| `ptfv1_classic_uv_ms` (pre-P) | 13,348 | `3357.2 [1722.8–5342.2]` | `9607.8` | `≥4000`: `5,379` (`40.30%`); `≥5000`: `3,793` (`28.42%`); `0`: `445` |
| `ptfv1_classic_prbase_uv_ms` | 13,348 | `2797.0 [1140.2–5091.0]` | `9784.3` | `≥4000`: `4,689` (`35.13%`) |
| `ptfv1_area_uv_ms` (µV·ms) | 13,340* | `2089.2 [1145.1–3148.9]*` | `5345.7*` | Trapezoidal negative integral |
| `p_dur_global_ms` / `p_dur_II_dwt_ms` | 13,348 / 12,990* | `102.0 [90.0–118.0]` / `114 [102–124]*` | `146.0` / `143*` | `p_macruz`: `1.96`; `p_disp`: `52.0 ms` |
| `pr_interval_ms` / `qrs_dur_ms` | 13,343 / 13,377 | `156.0 [140.0–174.0]` / `92 [86–102]*` | `206.0` / `138*` | QRS `p95` includes BBB |
| `qtc_hodges_ms` (`II` / `V5` / `II_dwt`) | 13,354* | `388.7 [375.0–404.2]*` | `435.8*` | `II`: `389.2`; `V5`: `387.8`; `II_dwt`: `400.2`; `Bazett`: `400.1`* |
| `sokolow_lyon_uv` (`cornell` / `peguero`) | 13,377 | `2123.5 [1666.7–2656.1]*` | `3697.6*` | `cornell`: `1400.5`; `peguero`: `1790.3`* |

*`*` = initial `v0.3.0` snapshot values (`p_wave_valid = 13,340`, `qt_valid = 13,354`), retained where not reprinted post-patch. Post-patch values synced directly from `artifacts/features_summary.csv`, `artifacts/features_audit.json`, and `data/processed/features_self.parquet` after Step 5 fixes (`Pass 0` R-peak re-centering + `thr_p_on: 0.08 → 0.12`): `p_wave_valid = 13,348`, `qt_valid = 13,356`, `ptfv1_classic_uv_ms` (`n = 13,348`, `3357.2 [1722.8–5342.2]`, `p95 = 9607.8`, `≥4000`: `5,379` [`40.30%`], `≥5000`: `3,793` [`28.42%`], `0`: `445`), `ptfv1_classic_prbase_uv_ms` (`n = 13,348`, `2797.0 [1140.2–5091.0]`, `p95 = 9784.3`, `≥4000`: `4,689` [`35.13%`]), `p_dur_global_ms` (`n = 13,348`, `102.0 [90.0–118.0]`, `p95 = 146.0 ms`), `pr_interval_ms` (`n = 13,343`, `156.0 [140.0–174.0]`, `p95 = 206.0 ms`), `p_macruz_index` median `1.96`, and `p_wave_dispersion_ms` median `52.0 ms`. Post-patch unadjusted median `ptfv1_classic_uv_ms` was `3310.0` (`LAO/LAE=0`) vs. `7469.4 µV·ms` (`LAO/LAE=1`, `~2.26×`); not adjusted for age, sex, or LVH.*

## Step 5: PTB-XL+ Agreement, Outlier Audit & Track B (`src/agreement.py`)

Two-stage workflow: `--inspect` verified exact schemas, units (`feature_description.csv`), signs, and `ecg_id` overlap across `UNIG`, `12SL`, and `ECGDeli`; `--run` computed Pearson `r`, Spearman `ρ`, `MAE`, `RMSE`, Bland-Altman (`bias = self − ref`, `±1.96 SD_diff`, plus empirical 2.5–97.5% intervals and proportional bias), `ICC(2,1)` / `ICC(3,1)`, Cohen's `κ` at clinical cutoffs, and top-10 outlier plots. All audits and decisions run strictly on **Folds 1–8** (`n = 10,605–10,705`; Fold 9 logged separately in CSV; Fold 10 untouched).

![PTFV1 Hero Figure](figures/hero_ptfv1_agreement.png)
![PTB-XL+ Agreement & PTFV1 Distribution](figures/fig2_ptbxl_plus_agreement.png)

### Agreement vs. PTB-XL+ & Inter-Commercial Ceiling (`Folds 1–8`, post-patch)

| Metric | `UNIG vs 12SL` (`r` / `ICC`) | `Self vs 12SL` (`r` / `ρ` / `ICC`) | `Self vs 12SL` `MAE` / `bias` | `Self vs UNIG` (`r` / `ρ` / `ICC`) | `Self vs UNIG` `MAE` / `bias` |
|---|---:|---:|---:|---:|---:|
| `PTFV1` (`P_Term_V1` direct) | `0.481 / 0.471` | `0.487 / 0.490 / 0.383` | `2135.9 / +1844.2` | `0.253 / 0.136 / 0.174` | `2602.4 / +2218.7` |
| `PTFV1` (`PR-base` vs `P_Term_V1`) | — | `0.378 / 0.403 / 0.316` | `2064.0 / +1490.8` | `0.052 / -0.026 / 0.039` | `2583.4 / +1865.1` |
| `PTFV1` (`negprod`, unmasked) | `0.839 / 0.755` | **`0.745 / 0.763 / 0.724`** | **`1538.6 / +719.5`** | `0.651 / 0.694 / 0.612` | `2086.0 / -685.1` |
| `Pneg_amp_V1` (µV) | `0.884 / 0.833` | `0.846 / 0.844 / 0.766` | `17.2 / +14.3` | `0.772 / 0.782 / 0.765` | `14.5 / +2.9` |
| `Pneg_dur_V1` (ms) | `0.630 / 0.557` | `0.450 / 0.514 / 0.407` | `27.0 / +7.9` | `0.414 / 0.464 / 0.375` | `27.6 / -10.8` |
| `P_dur_global` (ms) | `0.511 / 0.510` | `0.307 / 0.357 / 0.268` | `19.1 / -7.2` | `0.248 / 0.325 / 0.223` | `19.8 / -6.5` |
| `P_dur_II` (ms) | — | — | — | `0.338 / 0.463 / 0.328` | `13.3 / -0.2` |
| `P_amp_II` (µV) | `0.937 / 0.833` | `0.911 / 0.943 / 0.905`* | `11.2 / -4.5`* | `0.868 / 0.909 / 0.729` | `30.8 / -28.4` |
| `PR_interval` (ms) | `0.882 / 0.868` | `0.849 / 0.870 / 0.819` | `11.0 / -7.2` | `0.799 / 0.817 / 0.796` | `11.1 / -2.5` |
| `QRS_dur` (ms) | `0.943 / 0.937` | `0.904 / 0.838 / 0.897` | `5.7 / +0.3` | `0.897 / 0.819 / 0.886` | `6.1 / -1.6` |
| `Sokolow-Lyon` (µV) | `0.979 / 0.979` | `0.868 / 0.860 / 0.864` | `221.5 / +62.8` | `0.874 / 0.869 / 0.871` | `207.9 / +48.8` |
| `QT_global` (ms) | `0.930 / 0.929` | `0.898 / 0.932 / 0.660` | `28.0 / -27.0` | `0.904 / 0.930 / 0.657` | `28.8 / -27.8` |
| `QTc_Hodges` (ms) | `0.869 / 0.865` | `0.829 / 0.880 / 0.517` | `27.9 / -26.9` | `0.828 / 0.868 / 0.493` | `28.1 / -27.0` |
| `QTc_Fridericia` / `Bazett` (ms) | — | — | — | `0.832 / 0.878 / 0.496` · `0.854 / 0.896 / 0.542` | `29.4 / -28.2` · `29.7 / -28.4` |
| `HR` (bpm) / `RR_mean` (ms) | — | `0.993 / 0.995 / 0.993` | `0.58 / +0.04` | `0.994 / 0.996 / 0.993` · `0.995 / 0.996 / 0.995` | `0.73 / +0.53` · `5.7 / -0.2` |

*`*` = pre-patch `Self vs 12SL` `P_Amp_II` check (`n = 10,586`). `12SL` Hodges QTc is derived via `QT_Int_Global + 1.75 × (HR_Ventr_Global − 60)`. Secondary lead-level checks: `QT_II_dwt vs UNIG_II` (`r = 0.537`, `bias = -5.3 ms`), `QT_V5_dwt vs UNIG_V5` (`r = 0.564`, `bias = -10.6 ms`), `RR_mean vs ECGDeli` (`r = 0.997`, `ICC = 0.997`, `MAE = 2.8 ms`). Unmasked `PTFV1` cutoff agreement: vs `12SL` `≥4000` `81.23%` (`κ = 0.5944`, `self = 4,278`, `ref = 3,345`), `≥5000` `83.58%` (`κ = 0.5655`, `self = 3,059`, `ref = 2,289`); vs `UNIG` `≥4000` `77.22%` (`κ = 0.5348`, `ref = 4,788`), `≥5000` `77.32%` (`κ = 0.4833`, `ref = 3,813`). Direct `P_Term_V1` `κ` at `≥4000`: `0.4063` (`12SL`), `0.2535` (`UNIG`). Full metrics incl. Fold 9 live in `artifacts/agreement_metrics.csv`.*

### Audit Findings, Resolved Bugs & Locked Decisions

- **Direct `P_Term_V1` masking (`P_Morph_V1 == 2`):** `UNIG` and `12SL` define `P_Term_V1 = P-_Dur_V1 * P-_Amp_V1 if P_Morph_V1 == 2 else 0` (`10,410` zeros in `UNIG`, `10,398` in `12SL`), dropping purely negative V1 P-waves (`3,725` in `UNIG`, `2,132` in `12SL`). Consequently, `9/10` top outliers in both direct `PTFV1` audits were clean negative P-waves with `ref = 0` (`6/10` `LVH/RVH`). On the unmasked `negprod` metric (`|P-_Amp_V1| × P-_Dur_V1`), our `MAE` (`1538.6`) and `bias` (`+719.5 µV·ms`) vs `12SL` sit below the `UNIG–12SL` gap (`MAE = 1724.7`, `bias = +1407.2`). On the `P_Morph_V1 == 2` subset (pre-patch), agreement matched across both references (`UNIG`: `n = 5,957`, `ICC = 0.620`; `12SL`: `n = 6,125`, `ICC = 0.616`).
- **Baseline locked to `pre-P`:** `pre-P` outperformed `PR-base` against both references (`UNIG`: `r = 0.253` vs `0.052`, `κ = 0.254` vs `0.212` at `≥4000`; `12SL`: `r = 0.487` vs `0.378`, `κ = 0.406` vs `0.394`).
- **`P_Amp_II` offset is `UNIG`, not our `200 ms` median filter:** Pre-patch `Self vs 12SL` hit `r = 0.911`, `ICC = 0.905`, `MAE = 11.2 µV`, `bias = -4.5 µV` (tighter than `UNIG vs 12SL`: `ICC = 0.833`, `MAE = 25.5`, `bias = +23.8 µV`). Difference vs `UNIG` was larger for short P-waves (`<100 ms`: `-32.8 µV`) than wide ones (`≥130 ms`: `-22.4 µV`, `corr = 0.1569`), ruling out median-filter flattening.
- **Bug fix 1 — `Pass 0` 8-lead R-peak re-centering (`src/features_ecg.py`):** Visual `QT`/`QTc` outlier plots caught Lead II R-peak detectors locking onto P-waves/small deflections. Scanning all `10,705` Folds 1–8 beats found `18` spikes `≥60 ms` from `t=0` at `≥1.5×` center (`2` `LAO/LAE+`, all Lead II): `13` clear misfires at `8.20–19.22×` (`+118` to `+196 ms`) and `5` borderline BBB/biphasic cases at `1.51–2.30×`. Adding `Pass 0` (`≥60 ms` and `≥4.0×` 8-lead spatial velocity) reduced `≥4.0×` misfires from **`13 → 0`** (5 borderline cases unchanged), lifted audited cases (`11190`, `14336`, `8618`, `10629`) to `beat_qrs_corr_med = 0.9949–0.9984` (e.g., `8618` QT `281.7 → 436.9 ms` vs `UNIG 430.0`; `10629` QT `255.0 → 430.0 ms` vs `452.0`; `11190` QRS `234.0 → 156.0 ms`, `n_beats 4 → 5`), and raised `PR_interval` `r` by `+0.048` on both refs (`UNIG 0.751 → 0.799`, `12SL 0.801 → 0.849`), `QRS_dur` `12SL` `r` to `0.904`, and `QT_global` `UNIG` `r` to `0.904`.
- **Bug fix 2 — Symmetric `thr_p_on` (`0.08 → 0.12`):** `4/10` `P_dur_global_vs_UNIG` outliers (`12829`, `4284`, `19121`, `4165`) showed early `P_on` drift on flat baseline. An F1–8 sweep (`n = 2,133 / 2,116`) confirmed `0.12` improves `P_dur_global` correlation (`UNIG: 0.226 → 0.254`, `12SL: 0.293 → 0.321`; full F1–8 post-patch `r = 0.248 / 0.307`) with `SD` tighter by `1.1–1.2 ms` and modest bias shift (`-2.3 → -7.2 ms` vs `12SL`). Minor trade-off: `Pneg_dur_V1` `ICC` nudged down (`UNIG: 0.384 → 0.375`, `12SL: 0.413 → 0.407`); `PTFV1` logic itself was left untouched.
- **`T_end` tangent method retained (no `+27 ms` offset):** Constant bias vs `UNIG`/`12SL` (`~-27 ms`, `ρ = 0.930–0.932`, `SD = 15.1–16.2 ms`) reflects tangent vs return-to-baseline conventions. An F1–8 sweep (`n = 2,102–2,133`) showed zero-baseline tangent barely moved bias (`-27.5 → -26.7 ms`), while amplitude thresholds cut bias only by inflating `SD` (`thr15: 28.5`, `thr10: 38.3`, `thr05: 57.4 ms`). Remaining visual `QT` outliers were ST-depression `T_pk` locks (`4305`), low-amplitude/U-wave `T_end` extensions (`15256`, `3797`, `19617`, `11728`), and `18093` where `UNIG` missed a clear long T-wave (`self = 538` vs `ref = 340 ms`).
- **Noise labels & `ECGDeli` audit:** `0/50` top outliers across all 5 audited plots carried `STARK`/`NOISY` flags (`QT/QTc` outliers also had `0` `BBB` and `0` `LVH/RVH`). `ECGDeli` showed inflated `*_Global` durations (`P_Dur_Global p50 = 198 ms`, `PR_Int_Global = 272 ms`, `QRS_Dur_Global = 160 ms`, `QT_Int_Global = 504 ms`) and inverted `S_Amp_V1` (`p50 = +0.05 mV` vs `-0.76 mV`), so it is restricted to lead-level/RR checks (`P_DurFull_II`, `QT_Int_II`/`V5`, `RR_Mean_Global`) and excluded from Track B.
- **Strict Track A / Track B separation & hero figure:** **Track A** (`features_self.parquet`, raw-waveform features transferable to external hospital ECGs) stays isolated from **Track B** (`track_b_ptbxl_plus.parquet`, shape `(13377, 1544)`, `unig` + `12sl` `ref_*` columns only as tabular ceiling). `figures/hero_ptfv1_agreement.png` was switched from masked `PTFV1_classic_vs_UNIG` to unmasked `PTFV1_classic_vs_12SL_negprod` (Panel A: `ecg_id = 14399`, clean biphasic `LAO/LAE+`).

## Step 6: Anti-Leakage & Anti-Overfit Protocol (`src/protocol.py`)

All downstream modeling (Steps 7–9) imports `src/protocol.py` as a single enforced entry point rather than reading raw splits directly.

- **Patient-grouped splits & Fold 10 lock:** Zero `patient_id` overlap asserted across `{1..8}`, `{9}`, and `{10}`, and pairwise inside `{1..8}`. `load_track()` drops Fold 10 by default (`include_test=True` requires an explicit non-empty `unlock_reason`, used once in Step 9 and recorded in `artifacts/fold10_unlock_log.json`).
  - Folds 1–8 (CV): `10,705` ECGs, `9,856` patients (`692` multi-ECG) | `y_primary = 219`, `y_aux_lvh = 769`, `y_aux_mi = 1,789`.
  - Fold 9 (Val / Calibration): `1,320` ECGs, `1,238` patients (`70` multi-ECG) | `y_primary = 27`, `y_aux_lvh = 93`, `y_aux_mi = 203`.
  - Fold 10 (Locked Test): `1,352` ECGs, `1,242` patients (`y_primary = 23`, `y_aux_lvh = 96`, `y_aux_mi = 226`).
- **Feature isolation & per-fold Pipelines:** `LEAKAGE_BLACKLIST` blocks IDs, splits, labels, and label-derived flags (`Track A`: `31` clean core features, `0` missing; `Track B`: `1,532` `ref_*` + `age`/`sex` features). Sanitization (`±inf → NaN`), median imputation, `VarianceThreshold(0.0)`, scaling (`RobustScaler`/`StandardScaler`), and `SplineTransformer` fit strictly inside each fold's `sklearn.pipeline.Pipeline` (confirmed `imputer.statistics_` changed between Fold 1 and Fold 2: `True`).
- **Imbalance, calibration & freedom limits:** SMOTE before splitting is disabled (`allow_smote_before_split: false`); models use `class_weight="balanced"` or per-fold `scale_pos_weight`, with post-hoc calibration restricted to Fold 9 (`Platt` for low-count `y_primary`). Tree guard rejects `max_depth > 4`, `min_child_samples < 30` (`min_child_weight < 5.0` for XGBoost), `subsample` outside `[0.70, 0.85]`, `colsample_bytree` outside `[0.60, 0.80]`, and `reg_lambda < 5.0`; Optuna is capped at `35` trials (hard cap `40`) on Folds 1–8 only. `sklearn 1.8` `l1_ratio=0.0` API replaces deprecated `penalty="l2"`.
- **Sparse-aware proxy leakage scan (`F1–8`):** Initial scan flagged `ref_unig_QRS_NotchOn_V1` and `ref_unig_QRS_NotchPeak_V1` (`abs_auroc = 1.0`), verified as ultra-sparse (`56` non-null, `1` positive at `602.0` vs. negative max `586.0`). Requiring `n_pos ≥ 10` and `n_neg ≥ 10` cleared the false alarm (`0` cols `≥ 0.95` on `y_primary`).
- **Protocol smoke CV (Track A, `y_primary`, fixed `L2 C=0.05` + splines — not model selection):** `Train AUROC (mean) = 0.9061`, `CV OOF AUROC = 0.8847` (fold mean `0.8857 ± 0.0209`), `Gap = +0.0214` (`overfit_flag: False`). ECG-level: `AUPRC = 0.1971`, `Brier (raw balanced) = 0.1247`. Patient-level (`n = 9,856`, 100-draw one-ECG-per-patient): `AUROC = 0.8902 [0.8827, 0.8966]`, `AUPRC = 0.2117`, `Brier = 0.1204`.

### Shuffled-Label Sanity Tests (`artifacts/shuffled_label_test.csv`)

`7A` shuffles `y` across Folds 1–8 before 8-fold CV (checks split/overlap leaks); `7B` fits on shuffled Folds 1–8 and scores true Fold 9. Track B linear uses `StandardScaler` + `±10` clipping (`C = 0.01`, `tol = 1e-3`, `max_iter = 300`) for solver convergence.

| Track | Target | Model | `7A` mean CV `AUROC` | `7B` mean F9 `AUROC` | `train_shuf_auroc` (`y_primary` / `y_aux_mi`) |
|---|---|---|---:|---:|---:|
| `Track_A` | `y_primary` | `LinearSpline` | `0.4762` | `0.4955` | `0.5825–0.6032` |
| `Track_A` | `y_primary` | `ConstrainedHGB` | `0.4928` | `0.4821` | `0.9304–0.9419` |
| `Track_A` | `y_aux_mi` | `LinearSpline` | `0.5031` | `0.5654` | `0.5359–0.5433` |
| `Track_A` | `y_aux_mi` | `ConstrainedHGB` | `0.4908` | `0.5256` | `0.7057–0.7265` |
| `Track_B` | `y_primary` | `Linear` (`1,532` cols) | `0.4734` | `0.3531` | `0.9409–0.9585` |
| `Track_B` | `y_primary` | `ConstrainedHGB` (`k=40`) | `0.5320` | `0.4005` | `0.8340–0.8860` |
| `Track_B` | `y_aux_mi` | `Linear` (`1,532` cols) | `0.5094` | `0.4610` | `0.7135–0.7363` |
| `Track_B` | `y_aux_mi` | `ConstrainedHGB` (`k=40`) | `0.4966` | `0.5114` | `0.6430–0.6664` |

> **Note on `15/40` outside classical 95% null CI:** `10/15` misses fell *below* the lower bound rather than systematically above `0.52`—driven mainly by high variance in `7B` (`12/24`, incl. `y_primary` with only `n_pos = 27` on Fold 9 where all `5` misses inverted to `0.2552–0.3626`) and `y_aux_mi` (`n_pos = 203`: `3` below `0.4236–0.4537`, `4` above `0.5535–0.6498`) due to correlated `X–y_true` structure violating the independent-score Wilcoxon null assumption—not leakage (`7A` mean CV AUROCs all sit at `0.4734–0.5320`).

*All `7A` group means sit near chance (`0.4734–0.5320`; `y_aux_mi`: `0.4908–0.5094`). `15 / 40` runs fell outside the classical Wilcoxon 95% null CI (`3 / 16` in `7A`, `12 / 24` in `7B`), largely reflecting correlated `X–y_true` structure on Fold 9 (e.g., `repeat 2` flipped all four `y_primary` models down to `0.2552–0.3626`), not systematic leakage above `0.52`. High `train_shuf_auroc` flags two Step 7 regularization priorities: `ConstrainedHGB` on Track A (`219` positives) and `1,532`-column Track B linear models (`p >> n_pos`).*

## Step 7: Tabular Model Ladder (`src/models_tabular.py`)

Benchmarked five nested feature sets—**FS1** (`PTFV1` continuous + `>4000`/`>5000`, `3` cols), **FS2** (`PTFV1 + age + sex`, `3` cols), **FS3** (full atrial panel + `age/sex`, `14` cols), **FS4** (`FS3 + QTc Hodges + QRS, Tp-e, Sokolow-Lyon, Cornell, Peguero, HR/RR`, `25` cols; transferable Track A), and **FS5** (matched compact `UNIG + 12SL` reference equivalent, `36` cols; Track B ceiling, avoiding Step 6's `1,532`-column `p >> n_pos` trap)—across `Rule`, `LogReg_L2`, `LogReg_Spline` (`ElasticNet/L2` + quantile linear-extrapolated splines + post-spline `StandardScaler`), `CatBoost`, `LightGBM`, `XGBoost` (`30` Optuna trials on Folds 1–8 with overfit penalty `oof_auc − 0.5·max(0, gap − 0.08)`), optional GPU `ResTabularMLP` (2-layer 64-unit `LayerNorm + SiLU + Dropout 0.35`, RTX 4050), and gated `Simple Blend` (nested-calibrated logit average). **Fold 10 remained strictly locked (`fold10_touched = False`).**

![Tabular Ladder Ablation](figures/tabular_ladder_ablation.png)

### Clinical Rule Baselines (`Folds 1–8`)

- **`y_primary` (`LAO/LAE`, `n_pos = 218/10,680` Track A; `219` Track B):** `TrackA PTFV1 > 4000` gave `AUROC = 0.7240` (`sens = 0.8394`, `spec = 0.6086`, `PPV = 0.0428`, `NPV = 0.9945`, `40.1%` flagged); `> 5000` gave `0.7448` (`sens = 0.7661`, `spec = 0.7236`, `PPV = 0.0546`). Continuous `TrackA PTFV1` achieved **`AUROC = 0.8023`, `AUPRC = 0.1155`**, outperforming `UNIG negprod` (`0.7703 / 0.0990`) and beating `12SL negprod` on `AUPRC` (`0.8135 / 0.1054`). On Fold 9 (`27` pos): continuous `AUROC = 0.6703`, `AUPRC = 0.1613` (`>4000`: `sens 0.6667 / spec 0.5930`).
- **`y_aux_lvh` (`LVH`, `n_pos = 769`):** `TrackA Sokolow-Lyon` hit **`AUROC = 0.9063`, `AUPRC = 0.5545`** (`≥3500 µV`: `sens = 0.553`, `spec = 0.967`), vs. `Cornell` (`0.7273 / 0.2087`) and `Peguero` (`0.7229 / 0.1823`). Raw `S_Amp_V1`-only `UNIG`/`12SL` `Sokolow-Lyon` dropped to `0.8430` (`AP = 0.5070`) / `0.8369` (`AP = 0.4996`)—traced to **`QS` complexes in V1** (`S_Amp_V1 == 0/NaN` in `1,419` `UNIG` / `139` `LVH+` and `1,590` `12SL` / `151` `LVH+` ECGs, where deep negative deflections are stored under `Q_Amp_V1`). Using `max(|S_Amp_V1|, |Q_Amp_V1|)` restored `UNIG` to **`0.9029`** and `12SL` to **`0.9023`**, matching Track A.

### Primary Target (`y_primary` — `LAO/LAE`, `219` pos F1–8, `27` pos F9)

| Feature Set | Model | `OOF AUROC` (`Patient`) | `OOF AUPRC` | `Brier_cal` (`ECE`) | `Train−CV Gap` | `Fold 9 AUROC` (`AP`) |
|---|---|---:|---:|---:|---:|---:|
| `FS1` (`3`) | `LogReg_L2` / `LogReg_Spline` | `0.7999` / `0.8130` (`0.8156`) | `0.1147` / `0.1032` | `0.0192` / `0.0191` | `+0.0012` / `+0.0042` | `0.6705` / `0.7644` |
| `FS2` (`3`) | `LogReg_L2` / `LogReg_Spline` | `0.8265` / `0.8385` (`0.8408`) | `0.1139` / `0.1077` | `0.0193` / `0.0191` | `+0.0025` / `+0.0046` | `0.7341` / `0.7923` |
| `FS3` (`14`) | `LogReg_Spline` / `XGBoost` | `0.8758` / `0.8876` (`0.8883`) | `0.1830` / `0.1681` | `0.0183` / `0.0183` | `+0.0189` / `+0.0639` | `0.8288` / `0.8492` |
| `FS4` (`25`, Track A) | `LogReg_L2` | `0.8902` (`0.8954`) | `0.1991` | `0.0183` (`0.0038`) | `+0.0142` | `0.8743` (`0.2625`) |
| `FS4` (`25`, Track A) | `LogReg_Spline` | `0.8928` (`0.8976`) | `0.2019` | `0.0181` (`0.0028`) | `+0.0180` | **`0.8828`** (`0.2505`) |
| `FS4` (`25`, Track A) | `CatBoost` | `0.8970` (`0.8996`) | `0.1904` | `0.0180` (`0.0019`) | `+0.0552` | `0.8680` (`0.1989`) |
| `FS4` (`25`, Track A) | `LightGBM` | `0.9019` (`0.9052`) | `0.1938` | `0.0180` (`0.0022`) | `+0.0646` | `0.8714` (`0.1901`) |
| `FS4` (`25`, Track A) | **`XGBoost`** | **`0.9028`** (`0.9053`) | **`0.2023`** | **`0.0178`** (`0.0014`) | `+0.0738` | `0.8666` (`0.2060`) |
| `FS4` (`25`, Track A) | `ResTabularMLP` (GPU) | `0.8881` (`0.8901`) | `0.1834` | `0.0180` (`0.0023`) | `+0.0701` | `0.8606` (`0.2454`) |
| `FS5` (`36`, Track B) | `LogReg_L2` / **`LogReg_Spline`** | `0.9189` / **`0.9191`** (`0.9208`) | **`0.2625`** / `0.2460` | `0.0175` (`0.0024`) | `+0.0117` / `+0.0136` | **`0.8904`** (`0.3197`) / `0.8883` (`0.3211`) |
| `FS5` (`36`, Track B) | `CatBoost` / `LightGBM` / `XGB` / `MLP` | `0.9138` / `0.9110` / `0.9157` / `0.9046` | `0.237` / `0.232` / `0.221` / `0.208` | `0.0174–0.0177` | `+0.050–0.070` | `0.8736–0.8858` |

*Paired DeLong ablation on `y_primary` (Folds 1–8 OOF): every step of the feature ladder added statistically significant gain (`LogReg_Spline`: `FS2 vs FS1 +0.0255, p = 5.25e-4`; `FS3 vs FS2 +0.0373, p = 1.98e-5`; `FS4 vs FS3 +0.0170, p = 4.70e-3`; best `FS4 XGB` vs `FS1 Spline +0.0898, p = 3.21e-12`; `FS4` vs `FS3 XGB +0.0151, p = 0.0147`). On `FS4`, trees did not reach `p < 0.05` over `LogReg_Spline` (`XGB +0.0100, p = 0.0603`; `LGBM +0.0092, p = 0.0698`; `CatBoost +0.0042, p = 0.3658`; `MLP -0.0047, p = 0.4001`), while `LogReg_Spline` kept ~4× tighter `Train−CV Gap` (`+0.0180` vs `+0.0738`) and top Fold 9 `AUROC` (`0.8828`). Commercial ceiling `FS5` exceeded Track A `FS4` by `+0.0163 AUROC` (`p = 8.30e-3`) and `+0.0602 AUPRC`. `Simple Blend` (`0.30*FS4_Spline + 0.70*FS4_XGB`: `OOF 0.9029`, `p_tree = 0.9335`) was rejected (`ACCEPTED = False`).*

### Interpretable L2 Odds Ratios (`y_primary`, `artifacts/tabular_odds_ratios_y_primary.csv`)

- **FS2 (unconfounded):** `ptfv1_classic_uv_ms` (`IQR = 3608.9 µV·ms`): **`OR = 2.753 [2.640–2.871]`**; `age_clean` (`IQR = 23 yrs`): **`OR = 2.020 [1.874–2.178]`**; `sex` (`1 vs 0`): **`OR = 0.736 [0.677–0.801]`**.
- **FS4 (multivariable L2, `C = 0.01`):** Physiologically aligned positive predictors per 1-IQR: `age_clean` (`2.157`), `ptfv1_area_uv_ms` (`1.668`), `p_dur_global_ms` (`1.517`), `ptfv1_neg_amp_uv` (`1.503`), `ptfv1_classic_uv_ms` (`1.479`), `pr_interval_ms` (`1.418`), `qtc_hodges_ms` (`1.390`), `hr_bpm` (`1.363`), `qrs_dur_ms` (`1.230`), `p_dur_II_ms` (`1.217`), `p_wave_dispersion_ms` (`1.195`), `peguero_uv` (`1.155`). Three inverted signs (`ptfv1_neg_dur_ms = 0.640`, `p_macruz_index = 0.809`, `median_rr_ms = 0.830`) reflect expected collinearity/suppressor effects with co-entered `classic/area/amp`, `p_dur/pr_interval`, and `hr_bpm` rather than protective biology.

### High-Power Auxiliary Benchmarks (`y_aux_lvh` & `y_aux_mi`, `30` Optuna trials, `Folds 1–8`)

| Target (`F1–8` pos / prev) | `FS1` | `FS2` | `FS3` | `FS4` Linear (`Spline`) | `FS4` Best Nonlinear (`AP`, `Gap`, `F9`) | `FS5` Ceiling (`AP`, `F9`) | `FS5 vs FS4` DeLong | Trees vs `Spline` (`FS4`) |
|---|---:|---:|---:|---:|---|---|---|---|
| **`y_primary`** (`219` / `2.05%`) | `0.8130` | `0.8385` | `0.8876` | `0.8928` (`0.202`) | `XGB 0.9028` (`0.202`, `+0.074`, `0.867`) | `Spline 0.9191` (`L2 AP 0.263`, `0.890`) | `+0.0163` (`p=8.3e-3`) | `+0.0100` (`p=0.060`, NS) |
| **`y_aux_lvh`** (`769` / `7.18%`) | `0.6660` | `0.7060` | `0.7383` | `0.9314` (`0.603`) | **`XGB/LGB/Cat 0.9396`** (`XGB AP 0.672`, `+0.029`, `0.944`; `MLP F9 0.948`) | `Cat 0.9133` (`XGB AP 0.605`, `0.895`) | **`-0.0263`** (`p=3.3e-11`)* | **`+0.0083`** (`p=6.3e-6`) |
| **`y_aux_mi`** (`1,789` / `16.71%`) | `0.6287` | `0.6993` | `0.7225` | `0.7611` (`0.353`) | **`XGB 0.8075`** (`AP 0.458`, `+0.077`, `0.821`; `Cat 0.8073`, `AP 0.461`, `+0.069`, `0.826`) | `LGB 0.8127` (`XGB AP 0.521`, `0.828`) | `+0.0052` (`p=0.229`, NS) | **`+0.0465`** (`p=1.2e-39`) |

*Key cross-target takeaways: (1) Sample-size vs. capacity scaling behaved cleanly—linear/spline matched trees on `y_primary` (`219` pos), trees won significantly on `y_aux_lvh` (`769` pos, `+0.0083`), and trees + MLP surged by `+0.043–0.047 AUROC` / `+0.105 AUPRC` on `y_aux_mi` (`1,789` pos). (2) Only `1/66` models tripped `overfit_flag` (`y_aux_mi | FS4 | LightGBM`, `Gap = +0.0824`), and `Simple Blend` was rejected on all 3 targets. (3) `*` On `y_aux_lvh`, Track A's `+0.0263` lead over `FS5` was largely driven by `FS5`'s `S_Amp_V1`-only `Sokolow-Lyon` missing `QS` complexes in V1 (`Q_Amp_V1`), plus `Peguero`/`Tp-e` being Track A-only. (4) Both `FS4` (`0.8075`) and `FS5` (`0.8127`, `p = 0.229`) plateau on `y_aux_mi` because tabular intervals/voltages omit 12-lead Q/ST/T morphology—motivating Step 8 waveform models alongside closing the `0.0163 AUROC` (`0.060 AUPRC`) gap on `y_primary`.*

## Step 8: 500 Hz Deep Sequence & Hybrid Fusion (`src/models_seq.py`)

Trained on an `NVIDIA GeForce RTX 4050 Laptop GPU` (`6.44 GB VRAM`, `bf16` AMP, GPU-resident tensors) with ECG-specific train-only GPU augmentations (`±10 ms` replicate-padded shift, `0.90–1.10×` amplitude scaling, `5–15 µV` Gaussian noise, `0.10–0.30 Hz` sinusoidal drift, `p = 0.25` non-V1 lead dropout; zero vertical flip or time reversal) and **per-lead train-fold normalization** preserving physical `µV` scaling. Early stopping used an **inner rotating fold `es_fold = (val_fold % 8) + 1`** strictly inside Folds 1–8 (multi-task composite score across `target` + `LVH` + `MI` + `STTC` [`2,101` pos F1–8] + `age_z`), keeping **Fold 9 untouched during training/ES** and **Fold 10 strictly locked (`fold10_touched = False`, `fold_10.npy` never opened)**.

- **P-ROI coverage audit (`Folds 1–8`):** Shifting the `D1` crop from `[-320, -20] ms` to **`[0:168]` (`[-350, -14] ms` at `500 Hz`)** eliminated all `P_on` clipping (`10 → 0`; `P_off` clipping `0`). Note: **`10,678 / 10,705` (`99.75%`)** Folds 1–8 ECGs have `qrs_on_idx < 168` (`median 154` / `-42 ms`, `p99.5 = 166`), yielding a **`28.0 ms` median early-QRS onset slice** inside `[0:168]`; `D1` therefore represents an **atrial + QRS-onset ROI** rather than pure isolated P-wave.

![Step 8 Sequence vs Tabular Comparison](figures/seq_vs_tabular_comparison.png)

### Primary Target (`y_primary` — `LAO/LAE`, `3` seeds `[42, 102, 202]`, `4,740.6s`)

| Model | Params / Input | `OOF AUROC` (`Patient`) | `OOF AUPRC` | `Brier_c` (`ECE`) | `Train−CV Gap` | `F9 AUROC` (`AP`) |
|---|---|---:|---:|---:|---:|---:|
| `d1_st` (12L ROI, single-task) | `172K` / `12×168` | `0.8773` (`0.8809`) | `0.1916` | `0.0181` | `+0.0482` | `0.8573` (`0.1978`) |
| `d1_a7` (7L atrial ROI, multi-task) | `172K` / `7×168` | `0.8825` (`0.8816`) | `0.2065` | `0.0179` | `+0.0627` | `0.8672` (`0.1973`) |
| **`d1_mt` (12L ROI, multi-task) ⭐** | `173K` / `12×168` | **`0.8945`** (`0.8960`) | **`0.2067`** | `0.0179` (`0.0024`) | `+0.0561` | `0.8558` (`0.1981`) |
| `d2_cnn` (beat DW-Sep CNN) | `32K` / `12×476` | `0.8008` (`0.8042`) | `0.1051` | `0.0192` | `+0.0749` | `0.8438` (`0.1425`) |
| `d2_xlead` (Cross-Lead Attention) | `82K` / `12×476` | `0.8483` (`0.8528`) | `0.1252` | `0.0188` | `+0.0567` | `0.8629` (`0.1696`) |
| `d2_conf` (beat CNN-Conformer) | `226K` / `12×476` | `0.8768` (`0.8796`) | `0.1752` | `0.0183` (`0.0020`) | `+0.0761` | `0.8771` (`0.2308`) |
| `d3_10s` (10s raw, `250 Hz`) | `321K` / `12×2500` | `0.8591` (`0.8621`) | `0.1629` | `0.0185` (`0.0019`) | **`+0.1022`** `[OVERFIT]` | `0.8951` (`0.2009`) |
| **`D4_Hybrid_LogReg_Logit` 🏆** | `28` (`FS4 + 3 OOF logits`) | **`0.9066`** (**`0.9106`**) | **`0.2232`** | `0.0178` (`0.0020`) | **`+0.0118`** | **`0.8893`** (`0.2882`) |
| `D4_Hybrid_CatBoost_Logit` | `28` (`FS4 + 3 OOF logits`) | **`0.9067`** (`0.9092`) | `0.2201` | **`0.0177`** (`0.0019`) | `+0.0418` | `0.8798` (`0.3087`) |
| *`D4_Hybrid_LogReg_PCA8_d1_mt`†* | *`33` (`FS4 + PCA8`)* | *`0.8791` (`0.8837`)* | *`0.1876`* | *`0.0184` (`0.0031`)* | *`+0.0334`* | *`0.8847` (`0.2640`)* |

*Fixed-`C=0.01` logit-fusion ablation on `y_primary`: `FS4 + d1_mt` (`OOF = 0.9054`, `pt = 0.9092`, `AP = 0.2108`, `Gap = +0.0119`, `F9 = 0.8838`, `F9_AP = 0.2662`); `FS4 + d1_mt + d2_conf` (`0.9049`, `AP = 0.2151`, `F9 = 0.8868`); `FS4 + d1_mt + d2_conf + d3_10s` (`0.9060`, `pt = 0.9100`, `AP = 0.2201`, `Gap = +0.0132`, `F9 = 0.8902`, `F9_AP = 0.2801`).*

- **Paired DeLong tests (`y_primary`, Folds 1–8 OOF):**
  - Multi-task learning (`d1_mt vs d1_st`): **`+0.0172 [0.0043, 0.0301]`** (`p = 8.82e-3`).
  - Full 12 leads vs. 7 atrial leads (`d1_mt vs d1_a7`): **`+0.0120 [0.0014, 0.0226]`** (`p = 0.0261`).
  - Conformer on median beat (`d2_conf vs d2_cnn`): **`+0.0760 [0.0536, 0.0983]`** (`p = 2.68e-11`); cross-lead attention (`d2_xlead vs d2_cnn`): **`+0.0475`** (`p = 1.88e-7`). *(Part of `d2_conf`'s gain reflects higher capacity: `226K` vs. `32K` params.)*
  - Pure DL vs. tabular: `d1_mt` matched `FS4 XGBoost` (`-0.0083`, `p = 0.2718`, higher `AUPRC` `0.2067 vs 0.2023`) while trailing `FS5` (`-0.0246`, `p = 2.55e-3`).
  - **Hybrid Fusion (`D4_Hybrid_CatBoost_Logit`):** Beat `FS4 LogReg_Spline` (**`+0.0139`, `p = 0.0408`**) and best pure DL `d1_mt` (**`+0.0122`, `p = 0.0112`**), numerically edged `FS4 XGBoost` (`+0.0039`, `p = 0.4481`, `+0.0178–0.0209 AUPRC`), and **narrowed the Track A vs. commercial `FS5` ceiling gap to non-significance at α = 0.05** (`-0.0124 [-0.0250, 0.0002]`, `p = 0.0529`, down from `-0.0163`, `p = 8.30e-3`). `D4_Hybrid_LogReg_Logit` is preferred on Track A for its `~3.5×` tighter `Train−CV Gap` (`+0.0118` vs `+0.0418`), higher patient-level AUROC (`0.9106`), higher `OOF AUPRC` (`0.2232`), and top Fold 9 AUROC (`0.8893`).

### High-Power Waveform Validation (`y_aux_mi` — `1,789` pos F1–8, `203` pos F9, `1` seed `42`, `956.0s`)

| Model | `OOF AUROC` (`Patient`) | `OOF AUPRC` | `Brier_c` | `Train−CV Gap` | `F9 AUROC` (`AP`) | Gain vs. `FS5` Ceiling (`0.8127`) |
|---|---:|---:|---:|---:|---:|---|
| `d1_mt` (`12×168`, atrial + QRS-onset*) | `0.9256` (`0.9281`) | `0.7665` | `0.0714` | `+0.0291` | `0.9172` (`0.7502`) | `+0.1129` |
| `d3_10s` (`12×2500`, `250 Hz` 10s) | `0.9447` (`0.9445`) | `0.8201` | `0.0614` | `+0.0414` | `0.9557` (`0.8400`) | `+0.1320` |
| **`d2_conf` (`12×476`, CNN-Conformer)** | **`0.9554`** (`0.9546`) | **`0.8438`** | **`0.0561`** | `+0.0209` | **`0.9579`** (`0.8414`) | **`+0.1427`** (`p = 2.36e-158`) |
| **`D4_Hybrid_LogReg_Logit` 🏆** | **`0.9589`** (`0.9588`) | **`0.8545`** | **`0.0549`** | **`+0.0018`** | **`0.9595`** | **`+0.1462`** (`p = 9.80e-182`) |
| `D4_Hybrid_CatBoost_Logit` | `0.9585` (`0.9585`) | `0.8459` | `0.0553` | `+0.0064` | `0.9587` | `+0.1458` |
| *`D4_Hybrid_LogReg_PCA8_d2_conf`†* | *`0.6427` (`0.6418`)* | *`0.2657`* | *`0.1375`* | *`+0.2965`* | *`0.9564`* | *Excluded (embedding rotation†)* |

*On `y_aux_mi`, raw waveform modeling shattered Step 7's tabular plateau (`FS4 XGBoost 0.8075` / `FS5 LightGBM 0.8127`): `d2_conf` gained **`+0.1479` over `FS4`** (`p = 1.77e-169`) and `D4_Hybrid_LogReg_Logit` added another **`+0.0035` over `d2_conf`** (`p = 4.30e-4`; **`+0.1978` over `FS4 LogReg_Spline`**, `p = 3.46e-280`; **`+0.3339 AUPRC` vs `FS5 XGBoost`**). `*` `d1_mt` reached `0.9256` on `MI` (no label leakage; `F9 = 0.9172`) because `[0:168]` (`[-350, -14] ms`) overlaps early QRS onset in **`10,678 / 10,705` (`99.75%`)** Folds 1–8 ECGs (`qrs_on_idx` median `154` / `-42 ms`, `p99.5 = 166`; **`28.0 ms` median slice**), capturing pathologic **Q-wave onset** (and potentially prior T-wave tails at faster heart rates). `†` **Known PCA artifact (excluded from selection):** pooling penultimate embeddings from independently initialized per-fold networks mixes unaligned coordinate rotations across folds, degrading `OOF` (`y_primary: 0.8791`; `y_aux_mi: 0.6427`, `Gap = +0.2965`) while `Fold 9` averages all 8 models (`0.9564`). Supervised OOF **logit** fusion is rotation-invariant and unaffected.*

- **Paired DeLong tests between waveform models (`y_aux_mi`, Folds 1–8 OOF):** `d2_conf vs d1_mt`: **`+0.0298 [0.0243, 0.0353]`** (`z = 10.671`, `p = 1.39e-26`); `d2_conf vs d3_10s`: **`+0.0107 [0.0064, 0.0149]`** (`z = 4.922`, `p = 8.56e-7`); `d3_10s vs d1_mt`: **`+0.0191 [0.0133, 0.0249]`** (`z = 6.469`, `p = 9.85e-11`). Even on high-power `MI`, the `500 Hz` aligned median beat (`d2_conf`) significantly outperformed the `250 Hz` 10 s raw signal (`d3_10s`).

## Step 9: One-Shot Locked Fold 10 Evaluation, Calibration/DCA & XAI (`src/evaluate_final.py`)

Unlocked **Fold 10 (`N = 1,352` ECGs, `1,242` patients; `y_primary = 23`, `y_aux_lvh = 96`, `y_aux_mi = 226`)** exactly **once** (`artifacts/fold10_unlock_log.json`, runtime `3,201.4s`) with **`D4_Hybrid_LogReg_Logit`** pre-registered as Track A champion before scoring. All confidence intervals use **2,000-sample patient-cluster bootstrap**, probability calibration (`Platt` primary + `Isotonic` sensitivity) is fit strictly on **Fold 9**, and operating thresholds are locked strictly on **Folds 1–8 OOF**. *(Minor `±0.002–0.007` OOF drift in frozen DL retrains vs. Step 8 reflects cuDNN non-determinism.)*

![Final Fold 10 ROC & PR](figures/final_roc_pr_fold10.png)
![Fold 10 Locked ROC, PR & SHAP](figures/fig3_benchmark_roc_shap.png)

### Locked Fold 10 vs. 8-Fold CV Discrimination & Calibration (`y_primary`)

| Model | `F1–8` Fold Mean ± SD (`OOF` / `AP`) | `Fold 10 AUROC [95% CI]` | `Fold 10 AUPRC` | `F10 Brier` (F9 Platt) | `F10 Cal. Slope` |
|---|---|---|---|---:|---:|
| `PTFV1_cont` (single biomarker) | `0.8014 ± 0.0255` (`0.8023` / `0.1155`) | `0.6228 [0.4613–0.7799]` | `0.0663` | — | — |
| `FS4_LogReg_Spline` (Track A) | `0.8937 ± 0.0194` (`0.8928` / `0.2019`) | `0.8105 [0.7329–0.8797]` | `0.0942` | `0.0170` | `0.749` |
| `FS4_XGBoost` (Track A) | `0.9043 ± 0.0189` (`0.9028` / `0.2023`) | `0.8105 [0.7277–0.8921]` | `0.1191` | `0.0161` | `0.827` |
| `FS4_CatBoost` (Track A) | `0.8982 ± 0.0177` (`0.8970` / `0.1904`) | `0.8113 [0.7327–0.8903]` | `0.0959` | `0.0164` | `0.809` |
| **`d1_mt` (`12×168` ROI, 3 seeds)** | `0.8918 ± 0.0234` (`0.8875` / `0.1917`) | **`0.9123 [0.8694–0.9500]`** | **`0.1322`** | **`0.0158`** | `1.195` |
| `d2_conf` (`12×476` beat, 3 seeds) | `0.8811 ± 0.0250` (`0.8789` / `0.1775`) | `0.8800 [0.8114–0.9377]` | `0.1298` | **`0.0158`** | **`1.011`** |
| `d3_10s` (`250 Hz` 10s, 3 seeds) | `0.8617 ± 0.0281` (`0.8587` / `0.1568`) | `0.8518 [0.7625–0.9262]` | `0.1306` | **`0.0158`** | `0.908` |
| `D4_Hybrid_BeatOnly` (`FS4+d1+d2`) | `0.9043 ± 0.0152` (`0.9042` / `0.2177`) | `0.8590 [0.8018–0.9100]` | `0.1003` | `0.0174` | `0.761` |
| **`D4_Hybrid_LogReg_Logit` ★** *(pre-reg)* | **`0.9044 ± 0.0155`** (**`0.9045`** / **`0.2220`**) | **`0.8555 [0.7953–0.9089]`** | `0.0999` | `0.0174` | `0.756` |
| `D4_Hybrid_CatBoost_Logit` | `0.9022 ± 0.0151` (`0.9015` / `0.2160`) | `0.8830 [0.8329–0.9280]` | `0.1190` | `0.0159` | **`0.979`** |
| `FS5_LogReg_Spline` *(Track B ceiling)* | `0.9203 ± 0.0149` (`0.9191` / `0.2460`) | `0.9216 [0.8796–0.9551]` | `0.1419` | `0.0165` | `0.936` |

- **Paired DeLong tests (`artifacts/final_delong_tests.csv`):** Every multivariable/DL model beat continuous `PTFV1` with high significance on **both** Folds 1–8 and locked Fold 10 (`D4_Hybrid_LogReg_Logit vs PTFV1`: F1–8 **`+0.1020`, `p = 1.50e-11`**; Fold 10 **`+0.2327 [0.0952, 0.3703]`, `p = 9.15e-4`**; `d1_mt vs PTFV1`: Fold 10 **`+0.2895 [0.1284, 0.4505]`, `p = 4.27e-4`**; `FS4_XGBoost vs PTFV1`: Fold 10 `+0.1877`, `p = 2.75e-3`). On Fold 10 (`23` pos), pure waveform `d1_mt` (`0.9123`) significantly outperformed the pre-registered `D4_Hybrid_LogReg_Logit` (`0.8555`, `p = 3.83e-3`) because hand-crafted `FS4` dropped to `0.8105` (driven by delineation-sensitive `PTFV1 = 0` / low-voltage cases) and diluted the `C = 0.005` linear stack, whereas `d1_mt` bypassed manual P-wave delineation and closely approached the commercial `FS5` ceiling (`0.9216`).
- **Auxiliary high-power Fold 10 validation (`artifacts/final_fold10_aux_summary.csv`):**
  - **`y_aux_lvh` (`n_pos = 96`):** `FS4_XGBoost` hit **`0.9344 [0.9080–0.9567]`** (`AP = 0.6139`) and `FS4_LogReg_Spline` `0.9234`, maintaining Track A's lead over `FS5_CatBoost` (`0.9111 [0.8827–0.9371]`, `AP = 0.5636`).
  - **`y_aux_mi` (`n_pos = 226`):** `FS4_XGBoost` (`0.8085 [0.7776–0.8368]`, `AP = 0.4549`) and `FS5_LightGBM` (`0.7963`, `AP = 0.4886`) stayed plateaued, while **`d2_conf`** hit **`0.9440 [0.9286–0.9571]`** (`AP = 0.8088`) and **`Hybrid_FS4_d2`** hit **`0.9465 [0.9321–0.9591]`** (`AP = 0.8149`).

### Clinical Decision Metrics at Matched Specificity (`Fold 10`, thresholds locked on `F1–8 OOF`)

![Calibration, DCA & Equal-Specificity](figures/final_calibration_dca.png)

| Operating Point (locked on `F1–8`) | `Rule_PTFV1` (`Sens / Spec / PPV`) | `FS4_XGBoost` | `D4_Hybrid_LogReg ★` | `d1_mt` (500 Hz ROI) | `FS5_LogReg_Spline` |
|---|---|---|---|---|---|
| `PTFV1 > 4000` / `Match_4000` (`~59%` Spec) | `0.696 / 0.592 / 0.029` (`F1 0.055`) | `0.783 / 0.610 / 0.034` | **`0.957 / 0.595 / 0.039`** (`NPV 0.999`) | **`1.000 / 0.582 / 0.040`** (`NPV 1.000`) | `0.957 / 0.615 / 0.041` |
| `PTFV1 > 5000` / `Match_5000` (`~73%` Spec) | `0.565 / 0.736 / 0.036` (`F1 0.067`) | `0.739 / 0.727 / 0.045` | `0.826 / 0.709 / 0.047` (`F1 0.089`) | **`0.957 / 0.700 / 0.052`** (`F1 0.099`) | `0.957 / 0.732 / 0.058` |
| `Spec_80` (`~80%` Spec) | `0.435 / 0.815 / 0.039` (`F1 0.072`) | `0.652 / 0.801 / 0.054` | `0.739 / 0.789 / 0.057` (`F1 0.106`) | **`0.870 / 0.794 / 0.068`** (`F1 0.126`) | `0.913 / 0.809 / 0.076` |
| `Spec_90` (`~90%` Spec) | `0.304 / 0.904 / 0.052` (`F1 0.089`) | `0.435 / 0.917 / 0.083` | `0.522 / 0.904 / 0.086` (`F1 0.148`) | **`0.696 / 0.900 / 0.107`** (`F1 0.186`) | `0.783 / 0.902 / 0.122` |

*At matched `90%` specificity on Fold 10, `D4_Hybrid_LogReg` increased sensitivity from `30.4% → 52.2%` and `d1_mt` more than doubled it to `69.6%` (`PPV 5.2% → 10.7%`, `F1 0.089 → 0.186`). Calibration/DCA (`figures/final_calibration_dca.png`) confirm positive net benefit over both fixed PTFV1 rules and treat-all/none across low-prevalence risk thresholds.*

### Confounder Audit (`PTFV1 vs QTc Hodges`) & Subgroup Sensitivity

![Confounder PTFV1 vs QTc & Subgroups](figures/confounder_ptfv1_qtc_subgroups.png)

- **Atrial–ventricular coupling (`PTFV1` vs. `QTc Hodges`, `artifacts/confounder_ptfv1_qtc.json`):** Statistically significant but weak positive correlation in Folds 1–8 (**`Spearman ρ = 0.0812, p = 4.62e-17`**), persisting after rank-partial adjustment for `age_clean, sex, hr_bpm, is_lvh, is_bbb` (**`partial ρ = 0.0614, p = 2.17e-10`**) and replicating on Fold 10 (**`ρ = 0.0550, p = 0.0435`**). Modest effect size (`ρ < 0.10`) confirms `PTFV1` and `QTc` capture largely complementary axes of remodeling.
- **Subgroup AUROC (`D4_Hybrid_LogReg_Logit`, `artifacts/final_subgroup_auroc.csv`):**
  - **Age:** Markedly stronger in **`Age < 60`** (`F1–8: 0.9713 [0.9572–0.9825], n+ = 70, AP = 0.3769`; `F10: 0.9642 [0.9072–0.9978], n+ = 5`) than **`Age ≥ 60`** (`F1–8: 0.8351 [0.8038–0.8652], n+ = 149`; `F10: 0.7651 [0.6671–0.8594], n+ = 18`), reflecting higher age-related background atrial remodeling in older negatives.
  - **Sex:** Balanced on F1–8 (`Sex=0 [Male]: 0.9023 [n+ = 140]` vs `Sex=1 [Female]: 0.9027 [n+ = 79]`); Fold 10 small-sample split (`Male: 0.9099 [n+ = 12]` vs `Female: 0.7912 [n+ = 11]`).
  - **LVH & BBB sensitivity (resolves Steps 2/7 confounding check):** Performance **improved** when excluding LVH/RVH (**`No LVH/RVH`: `F1–8 = 0.9096 [0.8896–0.9283]` [`n+ = 162`], `F10 = 0.8491` [`n+ = 14`]** vs `LVH = 1`: `F1–8 = 0.8295`, `F10 = 0.7630`), proving models capture genuine atrial signal rather than LVH co-occurrence. Excluding `CLBBB/CRBBB` preserved/slightly lifted AUROC (`F1–8 = 0.9052 [n+ = 174]`; `F10 = 0.8637 [n+ = 22]`). Restricting positives to high-certainty **`y_primary_100`** yielded `F1–8 = 0.9187 [0.8991–0.9365]` (`n+ = 154`) and `F10 = 0.8384` (`n+ = 15`).

### Explainability (SHAP, V1 Grad-CAM / Integrated Gradients) & Fold 10 Error Analysis

![SHAP Summary](figures/xai_shap_summary.png)
![D1_MT V1 Attribution](figures/xai_d1_v1_attribution.png)

- **SHAP feature rankings (`Folds 1–8` OOF, `artifacts/xai_shap_ranks_fs4.csv`):**
  - `FS4_XGBoost` top 7: `#1 ptfv1_neg_amp_uv` (`0.560`), `#2 ptfv1_area_uv_ms` (`0.441`), `#3 age_clean` (`0.375`), `#4 ptfv1_classic_uv_ms` (`0.356`), `#5 p_wave_dispersion_ms` (`0.299`), `#6 p_dur_global_ms` (`0.293`), `#7 qtc_hodges_ms` (`0.250`).
  - `FS4_LogReg_Spline` top 7 (grouped spline basis): `#1 p_dur_global_ms` (`0.470`), `#2 age_clean` (`0.463`), `#3 ptfv1_classic_uv_ms` (`0.374`), `#4 ptfv1_neg_amp_uv` (`0.274`), `#5 qtc_hodges_ms` (`0.252`), `#7 ptfv1_area_uv_ms` (`0.193`). *(Binary `p_iab_*` flags are not in `FS4_COLS`; their continuous drivers `p_dur_global_ms`, `p_wave_dispersion_ms`, and `pr_interval_ms` rank in the top 10.)*
- **`d1_mt` Lead V1 Saliency (`F1–8` OOF `LAO/LAE+`, `n = 219`, `artifacts/xai_d1_attribution_mass.json`):** Using Integrated Gradients against a physical `0 µV` baseline + 1D Grad-CAM (`b3`), **`56.08%` mean / `65.87%` median (`IQR 30.4–77.5%`) of total `|IG_V1|` mass concentrated directly on the terminal negative P-wave deflection (`p_term_neg_v1`)**, while the early QRS-onset slice (`[qrs_on, -14 ms]`) accounted for `27.11%` mean / `19.45%` median (`IQR 8.5–38.2%`), and pre-P (`5.94%`, med `1.02%`), positive/early P (`5.41%`, med `2.81%`), and PR segment (`5.47%`, med `3.36%`) carried minimal weight.
- **Fold 10 error gallery (`5 FP & 5 FN`, `figures/xai_fp_fn_gallery.png`, `artifacts/final_error_cases_fold10.csv`):**
  - **Top 5 FPs** (`ecgs 16748, 19935, 20120, 20224, 7873`; `p_hat = 0.484–0.796`): older patients (`57–87` yrs) with extreme `PTFV1` (`9,594–18,740 µV·ms`) and heavy structural/conduction pathology (`3/5 BBB`, `2/5 MI`, `2/5 STTC`, `1/5 LVH`, `4/5` `QTc 437–475 ms`)—clinically plausible uncoded atrial remodeling/P-distortion rather than random noise.
  - **Top 5 FNs** (`ecgs 12692, 11020, 9063, 4167, 5289`; `p_hat = 0.008–0.013`): `ecg 12692` (`LVH+`) had `PTFV1 = 0.0` and `p_dur_global = 40 ms` (delineation miss), `ecg 5289` had low `PTFV1 = 2330` and `NaN` QTc, and `ecgs 11020, 9063, 4167` were female patients without LVH/BBB/MI/STTC carrying borderline `PTFV1` (`4077–5562 µV·ms`)—explaining why waveform-only `d1_mt` (`0.9123`) proved more resilient than delineation-dependent `FS4` (`0.8105`) on Fold 10.

## Step 10: Publication Figures & Executive One-Pager (`scripts/`)

- **`scripts/make_figures.py`:** Renders three publication-ready, colorblind-safe (Okabe-Ito) figures in both **300 DPI `.png`** and vector **`.svg`** directly from the cached Step 9 outputs (zero retraining):
  - `figures/fig1_v1_ptfv1_anatomy.{png,svg}` — aligned `Lead II` and zoomed `Lead V1` median beats (Normal control vs. real `LAO/LAE+`), hatched terminal negative phase with $D_{\mathrm{neg}}$, $A_{\mathrm{neg}}$, and `PTFV1`, plus `d1_mt` OOF `|IG_V1|` heatmap strip.
  - `figures/fig2_ptbxl_plus_agreement.{png,svg}` — Bland–Altman agreement (`PTFV1 negprod` & `QTc Hodges` vs. `12SL`, bias ± 1.96 SD, `r`, `ICC`, `MAE`) and horizontal violin/box distribution with `4000` / `5000 µV·ms` vertical cutoffs.
  - `figures/fig3_benchmark_roc_shap.{png,svg}` — locked Fold 10 ROC with `PTFV1 > 4000 / 5000` points and paired DeLong p-values, Fold 10 PR + Fold 9 Platt calibration summary, and `FS4 XGBoost` OOF SHAP beeswarm.
- **`scripts/make_one_pager.py`:** Builds `reports/one_pager.pdf` — a single-page A4 Persian/English executive summary designed for clinical collaboration review.

## Repository Structure

```text
├── configs/config.yaml          # Central locked configuration
├── src/                         # Steps 1–9 pipeline modules
├── scripts/                     # make_figures.py, make_one_pager.py
├── artifacts/                     # Tracked CSV/JSON audits, DeLong, SHAP, unlock log
├── figures/                     # fig1–fig3 (300 DPI PNG + SVG) & diagnostic figures
└── reports/one_pager.pdf        # 1-page A4 executive summary (Persian + English labels)
```

## Reproduce (`v1.0.0`)

```bash
# Place PTB-XL in data/raw/ptbxl/ and PTB-XL+ in data/raw/ptbxl_plus/
pip install -r requirements.txt  # If requirements.txt pins a +cuXXX PyTorch wheel (e.g., +cu132), pass --extra-index-url for the matching PyTorch CUDA wheel index or install torch without the +cuXXX suffix
python src/cohort.py --config configs/config.yaml
python src/preprocess.py --config configs/config.yaml
python src/features_ecg.py --config configs/config.yaml
python src/agreement.py --run --config configs/config.yaml
python src/protocol.py --config configs/config.yaml
python src/models_tabular.py --config configs/config.yaml --target y_primary --trials 30
python src/models_tabular.py --config configs/config.yaml --target y_aux_lvh --trials 30
python src/models_tabular.py --config configs/config.yaml --target y_aux_mi --trials 30
python src/models_seq.py --config configs/config.yaml --target y_primary --seeds 3
python src/models_seq.py --config configs/config.yaml --target y_aux_mi --models d1_mt,d2_conf,d3_10s --seeds 1
python src/evaluate_final.py --config configs/config.yaml   # one-shot Fold 10 unlock (--plots-only reuses cache)
python scripts/make_figures.py                              # exports fig1–fig3 (300 DPI PNG + SVG)
python scripts/make_one_pager.py                            # exports reports/one_pager.pdf (1-page A4)
```

*Note: modules under `src/` use direct sibling imports (`import protocol as proto`, etc.), so run them as `python src/<script>.py` from the repository root (or set `PYTHONPATH=src` if invoking via `python -m`).*

Local outputs (gitignored): `data/processed/cohort_primary.csv`, `signals_clean_uv/fold_01..10.npy`, `rpeaks_500hz.npz`, `beats_500hz.npz` (`(13377, 12, 476)`), `features_self.parquet`, `track_b_ptbxl_plus.parquet` (`(13377, 1544)`), `tabular_preds_*.npz`, `seq_preds_*.npz`, `final_eval_cache/`, and `artifacts/outliers/*.png`. Tracked summaries/audits live in `artifacts/` (`final_*`, `fold10_unlock_log.json`, `confounder_ptfv1_qtc.json`, `xai_*`, `seq_*`, `tabular_*`, `split_audit.json`, `shuffled_label_test.csv`, `agreement_*`) and `figures/` (`fig1–fig3.{png,svg}`, `hero_ptfv1_agreement.png`, `tabular_*`, `seq_*`, `final_*`, `confounder_*`, `xai_*`).

## Roadmap

| Step | Scope | Status |
|---|---|---|
| 1–4 | Cohort audit, 500 Hz QC/filtering, median beats, PTFV1/IAB/QTc/LVH | Complete (`v0.3.0`) |
| 5 | Agreement vs. PTB-XL+ (Bland-Altman, ICC, top-10 outlier audit, fixes, Track B, hero figure) | Complete (`v0.5.0`) |
| 6 | Anti-leakage & anti-overfit protocol (`src/protocol.py`, guards, shuffled-label tests) | Complete (`v0.6.0`) |
| 7 | Tabular ladder (`FS1–FS5`: `Rule`, `LogReg/Spline`, `CatBoost`, `LGBM`, `XGB`, `ResMLP`, `Blend`) on `y_primary`, `y_aux_lvh`, `y_aux_mi` | Complete (`v0.7.0`) |
| 8 | 500 Hz deep sequence & hybrid models (`d1_st/mt/a7`, `d2_cnn/conf/xlead`, `d3_10s`, `D4_Hybrid`) on `y_primary` & `y_aux_mi` | Complete (`v0.8.0`) |
| 9 | One-shot frozen Fold 10 eval, 2,000-boot CIs, DeLong, Fold 9 Platt/DCA, confounders/subgroups, SHAP, V1 Grad-CAM/IG & FP/FN gallery | Complete (`v0.9.0`) |
| 10 | 300 DPI PNG + SVG key figures (`fig1–fig3`), 1-page A4 PDF report & final `v1.0.0` README | Complete (`v1.0.0`) |

## Open Checks & Limitations

- `LAO/LAE` labels are PTB-XL ECG statements, not echo `LAVI` or cardiac MRI; external clinical validation against echo-confirmed cohorts is required before any clinical consideration. Fold 10 (`23` post-QC positives) carries wide CIs (`±0.05–0.08` AUROC) and should be interpreted alongside 8-fold CV (`219` positives) and high-power auxiliary targets (`LVH`, `MI`).
- Resolved in Step 5 (`v0.5.0`): `pre-P` vs `PR-base` PTFV1 reference (`pre-P` locked), `~11 ms` / `~27 ms` tangent `QT` / `QTc` gap (methodological tangent vs return-to-baseline; constant `~-27 ms` bias, `SD = 15.1–16.2 ms`, no offset added), and `40 Hz` LP softening check on `Sokolow-Lyon` (`bias = +48.8 / +62.8 µV`, `ICC = 0.871 / 0.864`).
- Resolved in Step 7 (`v0.7.0`): nested-OOF Platt calibration cut `y_primary` Brier from `0.1247 → 0.0178–0.0183` (`ECE = 0.0014–0.0038`); compact matched `FS5` (`36` cols) avoided `1,532`-column `p >> n_pos` overfitting, though `FS5` `Sokolow-Lyon` (`S_Amp_V1`-only) understates `LVH` on `QS` patterns unless `Q_Amp_V1` is included (`0.843/0.837 → 0.903/0.902`).
- Noted in Step 8 (`v0.8.0`): (1) `D1` crop `[0:168]` (`[-350, -14] ms`) removes all `P_on` clipping (`10 → 0`) but overlaps early QRS onset in `10,678 / 10,705` (`99.75%`) Folds 1–8 ECGs (`qrs_on_idx` median `154`, **`28.0 ms` median slice**), explaining `d1_mt`'s `0.9256` on `MI` via Q-wave onset; (2) cross-fold `PCA8` embedding fusion (`D4_Hybrid_LogReg_PCA8_*`) mixes unaligned fold rotations and is excluded in favor of rotation-invariant OOF logit fusion; (3) `d2_conf vs d2_cnn` confounds attention with parameter count (`226K` vs `32K`).
- Resolved / noted in Step 9 (`v0.9.0`): (1) LVH confounding ruled out (`No LVH/RVH` AUROC `0.9096` vs `LVH=1` `0.8295`); (2) `d1_mt` V1 Integrated Gradients confirmed `65.87%` median attribution mass on terminal negative P-wave (`p_term_neg_v1`) and quantified `19.45%` median mass on early QRS onset; (3) on Fold 10 (`23` pos), `d1_mt` (`0.9123`) outperformed the pre-registered `D4_Hybrid_LogReg_Logit` (`0.8555`) because delineation-sensitive `FS4` dropped to `0.8105` (e.g., `FN #1 ecg 12692` with `PTFV1 = 0`, `p_dur = 40 ms`); (4) `Age ≥ 60` (`0.8351` CV / `0.7651` F10) remains harder than `Age < 60` (`0.9713` / `0.9642`) due to age-related background atrial remodeling.
- Remaining delineation items for future external-hospital work: elevated `p_macruz_index` (`1.96`) and `p_wave_dispersion_ms` (`52.0 ms`), `P_dur_global` variance (`r = 0.248–0.307` vs commercial ceiling `0.511`), and rare delineation misses (`FN #1` / `QTc NaN` in `FN #5`).
- Research benchmark only; not intended for clinical diagnosis or patient management.

## License & Contact

MIT License · **Kamyar Entezari** — Bio-AI & ML collaborations  
[GitHub](https://github.com/kamyar-entezari) · [ORCID](https://orcid.org/0009-0008-0516-0376) · [LinkedIn](https://www.linkedin.com/in/kamyar-entezari) · [X](https://x.com/Kamyar_Entezari) · [Email](mailto:k.entezari22@gmail.com)
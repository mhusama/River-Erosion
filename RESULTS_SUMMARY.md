# Jamuna Riverbank Erosion Prediction — Summary of Results (Stages 2A–2E)

**Thesis:** *Explainable AI-Based Riverbank Erosion Prediction in the Jamuna River Using Satellite Imagery*  
**Study Corridor:** Jamuna River 5 km buffer corridor (`EPSG:32645`, `10 m × 10 m` resolution, `21,162 × 6,247` grid, `23,846,135` valid corridor pixels) spanning **Kurigram (1)**, **Gaibandha (2)**, **Jamalpur (3)**, and **Sirajganj (4)**.

---

## 1. Stage 2A — Adaptive Otsu Water Extraction & Morphodynamic Change (2017–2025)
- **Adaptive Otsu MNDWI Thresholds (`outputs/tables/otsu_thresholds_summary.csv`):**
  - Annual Dry-Season (`9` composites): threshold range `0.1428–0.2361` (mean `0.2093`), water extent `360.33–615.04 km²`.
  - Semi-Annual (`18` composites): threshold range `0.1541–0.2862` (mean `0.2263`), water extent `405.56–589.85 km²`.
- **Annual Dry-Season Erosion & Accretion (`outputs/tables/annual_district_erosion_accretion.csv`, 8 transitions):**
  - **Cumulative Corridor Totals (2017–2025):** `1,588.83 km²` eroded, `1,612.31 km²` accreted, net land change `+23.48 km²`.
  - **Peak Erosion Year:** `2017->2018` (`326.14 km²` eroded vs. `148.81 km²` accreted, net `-177.33 km²`).
  - **Peak Accretion Year:** `2018->2019` (`123.42 km²` eroded vs. `331.68 km²` accreted, net `+208.26 km²`).
  - **Cumulative by District (8 annual transitions):**
    - **Kurigram:** `489.43 km²` eroded, `480.45 km²` accreted (`-8.98 km²` net)
    - **Sirajganj:** `469.85 km²` eroded, `496.44 km²` accreted (`+26.59 km²` net)
    - **Jamalpur:** `366.38 km²` eroded, `373.20 km²` accreted (`+6.82 km²` net)
    - **Gaibandha:** `263.17 km²` eroded, `262.22 km²` accreted (`-0.96 km²` net)
- **Semi-Annual Seasonal Asymmetry (`outputs/tables/semiannual_district_erosion_accretion.csv`, 17 transitions):**
  - **Monsoon (`pre -> post`, 9 transitions):** `2,173.31 km²` eroded vs. `1,761.11 km²` accreted (net `-412.19 km²`).
  - **Recession (`post -> pre`, 8 transitions):** `836.57 km²` eroded vs. `1,326.08 km²` accreted (net `+489.51 km²`).

---

## 2. Stage 2B — Leakage-Free ML Datasets
All predictors computed strictly at or before time `t` (`<= t`), excluding future imagery, future water masks, and raw coordinates (`utm_x`, `utm_y`), with `18` fixed numeric predictors (`district_id` stored as `int64`) sampled within `dist_to_water_m <= 1500.0 m`:
- **Annual ML Dataset (`outputs/datasets/annual_ml_dataset.csv`):** `32,000` rows × `30` columns (`8` transitions × `4` districts × `1,000`, `16,000` eroded / `16,000` stable, `0` nulls).
- **Semi-Annual ML Dataset (`outputs/datasets/semiannual_ml_dataset.csv`):** `68,000` rows × `30` columns (`17` transitions × `4` districts × `1,000`, `34,000` eroded / `34,000` stable, `0` nulls).

---

## 3. Stages 2C & 2D — Model Benchmarking, Temporal Validation & Ablations
Models tuned with `RandomizedSearchCV` (`n_iter=20`, `LeaveOneGroupOut` grouped by `year_t`, `roc_auc`) strictly on Development (`year_t <= 2022`), then refitted on `year_t <= 2022` and evaluated on Retrospective Holdout (`year_t >= 2023`).

### Experiment 1: Annual Dry-Season Model Benchmark (`outputs/tables/exp1_model_benchmark.csv`)
Development: `24,000` rows (6 LOYO folds); Holdout (`2024–2025` outcomes): `8,000` rows.

| Model | LOYO ROC-AUC (mean ± std) | Holdout ROC-AUC | Holdout PR-AUC | Holdout F1 | Holdout Prec. | Holdout Rec. | Holdout Bal. Acc. | Holdout Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | `0.8408 ± 0.0346` | **`0.8532`** | **`0.8266`** | `0.7901` | `0.7683` | `0.8133` | **`0.7840`** | **`0.1541`** |
| **XGBoost** | **`0.8424 ± 0.0338`** | `0.8519` | `0.8266` | **`0.7940`** | `0.7527` | **`0.8400`** | `0.7820` | `0.1571` |
| **CatBoost** | `0.8407 ± 0.0351` | `0.8517` | `0.8258` | `0.7873` | **`0.7717`** | `0.8035` | `0.7829` | `0.1549` |
| **RandomForest** | `0.8399 ± 0.0340` | `0.8490` | `0.8192` | `0.7860` | `0.7688` | `0.8040` | `0.7811` | `0.1580` |

- **Best Annual Model Selected:** **LightGBM** (`Holdout ROC-AUC = 0.8532`, `PR-AUC = 0.8266`, `Brier = 0.1541`).

### Experiment 2: Temporal Window Ablation (`outputs/tables/exp2_window_ablation.csv`)
| Window | Best Model | LOYO ROC-AUC (mean ± std) | Holdout ROC-AUC | Holdout PR-AUC | Holdout Brier |
|---|---|---:|---:|---:|---:|
| **Annual Dry-Season** | LightGBM | `0.8408 ± 0.0346` | `0.8532` | `0.8266` | `0.1541` |
| **Semi-Annual Overall** | **CatBoost** | **`0.8831 ± 0.0278`** | **`0.8903`** | **`0.8750`** | **`0.1326`** |
| **Pre->Post Monsoon** | **CatBoost** | `0.8797 ± 0.0372` | `0.8903` | `0.8704` | `0.1320` |
| **Post->Pre Recession** | **CatBoost** | `0.8891 ± 0.0215` | `0.8901` | `0.8814` | `0.1336` |

- **Key Finding:** Shortening the prediction window from Annual (`~365` days) to 45-Day Semi-Annual boosts holdout ROC-AUC by **+0.0371** (`0.8532` -> `0.8903`), improves PR-AUC by **+0.0484**, and lowers fold-to-fold variance (`std 0.0346 -> 0.0278`).

### Experiment 3: CHIRPS Multi-Scale Rainfall Ablation (`outputs/tables/exp3_rainfall_ablation.csv`)
- **Annual Dry-Season:** Removing the 4 CHIRPS rainfall covariates produces virtually identical holdout ROC-AUC (`LightGBM`: `0.8532` with vs. `0.8532` without; `CatBoost`: `0.8517` vs. `0.8542`), because spatially uniform annual rainfall totals carry minimal pixel-level discrimination across a full hydrologic year.
- **45-Day Semi-Annual:** Removing CHIRPS covariates degrades Holdout ROC-AUC and calibration across all 4 models:
  - **CatBoost:** `0.8903` -> `0.8657` (`-0.0246` AUC; Brier `0.1326` -> `0.1485`)
  - **LightGBM:** `0.8871` -> `0.8664` (`-0.0207` AUC; Brier `0.1348` -> `0.1480`)
  - **RandomForest:** `0.8868` -> `0.8637` (`-0.0231` AUC; Brier `0.1351` -> `0.1507`)
  - **XGBoost:** `0.8791` -> `0.8615` (`-0.0176` AUC; Brier `0.1406` -> `0.1509`)
  - **Key Finding:** Multi-scale CHIRPS rainfall is critical for distinguishing seasonal monsoon vs. recession erosion regimes in sub-annual modeling.

---

## 4. Stage 2E — SHAP Explainability & 10m Spatial Risk Maps

### SHAP Global & District-Level Drivers (`LightGBM`, 2024–2025 Holdout, `n = 8,000`)
- **Additivity Verification:** `max |base + sum(shap) - raw_margin| = 1.20e-14`; `max |expit(sum) - predict_proba| = 2.44e-15`.
- **Top 10 Global Features (`outputs/tables/shap_global_importance.csv`):**
  1. `bank_curvature_proxy` (`0.5034`)
  2. `channel_width_proxy` (`0.4921`)
  3. `NDWI` (`0.2267`)
  4. `district_id` (`0.2138`)
  5. `hist_water_freq` (`0.2093`)
  6. `NDVI` (`0.1568`)
  7. `B3` (`0.1103`)
  8. `dist_to_water_m` (`0.0979`)
  9. `B2` (`0.0973`)
  10. `prev_step_eroded` (`0.0968`)
- **Spatial Heterogeneity Across Districts (`outputs/tables/shap_by_district.csv`):**
  - **Upstream (Kurigram & Gaibandha):** Ranked #1 by `bank_curvature_proxy` (`0.5201` & `0.5173`) over `channel_width_proxy` (`0.4548` & `0.4439`), reflecting localized meander/bend attack.
  - **Downstream (Jamalpur & Sirajganj):** Ranked #1 by `channel_width_proxy` (`0.5220` & `0.5478`) over `bank_curvature_proxy` (`0.4520` & `0.5241`), with `hist_water_freq` rising to #3 in Jamalpur (`0.2678`), reflecting braided channel widening and re-erosion of young char deposits.

### 10m Spatial Risk Maps (`outputs/tables/district_risk_area_summary.csv`)
Generated over active land pixels within `1,500 m` of water (`EPSG:32645`, `10 m`, `float32`, `nodata = -1.0`):

| Map / Period | District | Active Land (km²) | High Risk `P ≥ 0.70` (km²) | Moderate `0.40–0.70` (km²) | Low `< 0.40` (km²) | High-Risk Share | Mean Prob. |
|---|---|---:|---:|---:|---:|---:|---:|
| **2024->2025 Validation** | Kurigram | `478.13` | `86.99` | `103.36` | `287.78` | `18.19%` | `0.3641` |
| **2024->2025 Validation** | Gaibandha | `210.55` | `40.97` | `51.04` | `118.54` | `19.46%` | `0.3731` |
| **2024->2025 Validation** | Jamalpur | `567.81` | `44.73` | `146.13` | `376.94` | `7.88%` | `0.3303` |
| **2024->2025 Validation** | Sirajganj | `762.89` | `125.08` | `126.99` | `510.82` | `16.40%` | `0.3436` |
| **2024->2025 Validation** | **Corridor Total** | **`2,019.37`** | **`297.77`** | **`427.52`** | **`1,294.08`** | **`14.75%`** | **`0.3478`** |
| **2025 Baseline** | Kurigram | `471.52` | `92.68` | `127.25` | `251.59` | `19.66%` | `0.3999` |
| **2025 Baseline** | Gaibandha | `208.25` | `44.29` | `60.59` | `103.37` | `21.27%` | `0.4140` |
| **2025 Baseline** | Jamalpur | `530.52` | `54.70` | `99.14` | `376.68` | `10.31%` | `0.2747` |
| **2025 Baseline** | Sirajganj | `758.70` | `107.10` | `103.77` | `547.83` | `14.12%` | `0.2685` |
| **2025 Baseline** | **Corridor Total** | **`1,968.99`** | **`298.77`** | **`390.75`** | **`1,279.47`** | **`15.17%`** | **`0.3170`** |

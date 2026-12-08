# Jamuna Riverbank Erosion Pipeline — Tasks & Files Guide

This guide maps every completed stage (**Stages 2A–2E**) of the thesis pipeline (*"Explainable AI-Based Riverbank Erosion Prediction in the Jamuna River Using Satellite Imagery"*) to the exact scripts, datasets, models, tables, figures, and QGIS rasters in `e:\River_Erosion`.

---

## Quick Directory Map

| Folder / File | What It Contains |
|---|---|
| `Annual Dataset/` | 9 raw annual dry-season Sentinel-2 GeoTIFF composites (`2017`–`2025`, 6 bands: `B2, B3, B4, B8, B11, district_id`, `EPSG:32645`, `10 m`) |
| `Semi Annual Dataset/` | 18 raw semi-annual composites (`premonsoon_2017`..`postmonsoon_2025`, 6 bands, `EPSG:32645`, `10 m`) |
| `jamuna_multiscale_rainfall_2017_2025.csv` | Monthly CHIRPS multi-scale rainfall covariates (`2017-01`..`2025-12`, 108 rows) |
| `jamuna_district_erosion_2017_2025.csv` | Reference district-level erosion/accretion summary table |
| `scripts/` | **Stage 2A** scripts (water extraction & change detection) |
| `src/` | **Stages 2B–2E** modular Python pipeline (`common.py` + `02_`..`04_`) |
| `outputs/water_masks/` | **Stage 2A** binary water masks (`27` GeoTIFFs: `0`=land, `1`=water, `255`=nodata) |
| `outputs/change_maps/` | **Stage 2A** multi-temporal change maps (`25` GeoTIFFs: `0`=stable, `1`=erosion, `2`=accretion, `255`=nodata) |
| `outputs/datasets/` | **Stage 2B** leakage-free tabular ML datasets (`.csv` and `.parquet`) |
| `outputs/models/` | **Stage 2C/2D** refitted models (`.joblib`), `feature_cols.json`, `best_model_metadata.json` |
| `outputs/tables/` | All quantitative summary CSVs and `tuned_hyperparameters.json` (Stages 2A–2E) |
| `outputs/figures/` | Publication-ready 300-DPI validation, ablation, and SHAP plots (`13` PNGs) |
| `outputs/risk_maps/` | **Stage 2E** 10 m spatial erosion probability GeoTIFFs for QGIS (`float32`, `EPSG:32645`) |
| `RESULTS_SUMMARY.md` | Consolidated summary of all numerical results and key findings |

---

## Stage-by-Stage Verification Checklist

### Stage 2A — Water Extraction & Erosion/Accretion Change Detection
- **Scripts to inspect:**
  - `scripts/config.py` — AOI parameters (`EPSG:32645`, `10 m`, `0.0001 km²/px`), band resolver, composite/transition lists
  - `scripts/water_extraction.py` — NDWI/MNDWI/NDVI computation and per-composite adaptive Otsu thresholding
  - `scripts/change_detection.py` — consecutive water mask comparison and district/corridor area tallying
  - `scripts/run_stage2a.py` — CLI entry point (`python scripts/run_stage2a.py`)
- **Outputs to check:**
  - `outputs/water_masks/water_dryseason_{2017..2025}.tif` (9 files) and `water_{premonsoon,postmonsoon}_{2017..2025}.tif` (18 files)
  - `outputs/change_maps/change_annual_{Y}_{Y+1}.tif` (8 files), `change_monsoon_{Y}_pre_to_post.tif` (9 files), `change_recession_{Y}_post_to_{Y+1}_pre.tif` (8 files)
  - `outputs/tables/otsu_thresholds_summary.csv`
  - `outputs/tables/annual_district_erosion_accretion.csv`
  - `outputs/tables/semiannual_district_erosion_accretion.csv`

### Stage 2B — Leakage-Free Feature Engineering
- **Scripts to inspect:**
  - `src/common.py` — shared paths, `FEATURE_COLS` (18 predictors), causal CHIRPS aggregation (`<= t`), strip-parallel `distance_transform_edt` (`water_mask != 1` so `255` nodata is excluded), local fraction sampling
  - `src/02_feature_engineering.py` — strictly causal (`<= t`) feature extraction + stratified active-corridor sampling (`dist_to_water_m <= 1500 m`, `500` eroded + `500` stable per district per transition, `seed=42`)
- **Outputs to check:**
  - `outputs/datasets/annual_ml_dataset.csv` and `outputs/datasets/annual_ml_dataset.parquet` (`32,000` rows × `30` columns)
  - `outputs/datasets/semiannual_ml_dataset.csv` and `outputs/datasets/semiannual_ml_dataset.parquet` (`68,000` rows × `30` columns)

### Stages 2C & 2D — Model Training, Temporal Validation & Ablation Experiments
- **Script to inspect:**
  - `src/03_train_and_validate.py` — `RandomizedSearchCV` (`n_iter=20`, `LeaveOneGroupOut` by `year_t` on `year_t <= 2022`), LOYO-CV stability, `year_t >= 2023` retrospective holdout evaluation, and Experiments 1–3
- **Models to check (`outputs/models/`):**
  - `best_model_metadata.json` — identifies `LightGBM` as winning Annual model (`holdout_roc_auc = 0.853235`)
  - `feature_cols.json` — exact 18-feature (`feature_cols`) and 14-feature (`no_rain_feature_cols`) lists
  - `lightgbm_annual.joblib`, `xgboost_annual.joblib`, `catboost_annual.joblib`, `randomforest_annual.joblib`
  - `lightgbm_semiannual.joblib`, `xgboost_semiannual.joblib`, `catboost_semiannual.joblib`, `randomforest_semiannual.joblib`
- **Tables to check (`outputs/tables/`):**
  - `exp1_model_benchmark.csv` & `exp1_annual_loyo_folds.csv` — Experiment 1 (4-model Annual Dry-Season benchmark)
  - `exp2_window_ablation.csv` & `exp2_semiannual_loyo_folds.csv` — Experiment 2 (Annual vs. 45-Day Semi-Annual Overall / Pre-to-Post Monsoon / Post-to-Pre Recession)
  - `exp3_rainfall_ablation.csv` — Experiment 3 (With vs. Without CHIRPS rainfall covariates on Annual & Semi-Annual)
  - `tuned_hyperparameters.json` — best hyperparameters found for every experiment
- **Figures to check (`outputs/figures/`, 300 DPI):**
  - `fig_roc_pr_curves_2024_2025.png` — side-by-side ROC & Precision-Recall curves (2024–2025 holdout)
  - `fig_loyo_fold_stability.png` — LOYO-CV ROC-AUC stability boxplot + fold dots (`2017–2022` folds)
  - `fig_calibration_curves.png` — reliability calibration curves (2024–2025 holdout)
  - `exp2_window_ablation.png` — Annual vs. Semi-Annual ROC-AUC comparison
  - `exp3_rainfall_ablation.png` — CHIRPS rainfall ablation comparison

### Stage 2E — SHAP Explainability & 10m Spatial Risk Mapping
- **Script to inspect:**
  - `src/04_shap_and_risk_maps.py` — `shap.TreeExplainer` with raw-margin & `expit` additivity verification, global/district/dependence/waterfall plots, and memory-safe row-chunked 10 m GeoTIFF inference
- **SHAP Tables to check (`outputs/tables/`):**
  - `shap_global_importance.csv` — ranked global mean `|SHAP|` importance across all 18 features
  - `shap_by_district.csv` — mean `|SHAP|` and per-district ranks for Kurigram (`1`), Gaibandha (`2`), Jamalpur (`3`), Sirajganj (`4`)
  - `shap_local_case_studies.csv` — UTM coordinates (`utm_x`, `utm_y`), probabilities, and top 3 contributors for the 4 high-risk district case studies
- **SHAP Figures to check (`outputs/figures/`, 300 DPI):**
  - `shap_global_beeswarm.png` & `shap_global_bar.png`
  - `shap_district_comparison.png`
  - `shap_dependence_grid.png` (2×3 grid for top physical & spectral drivers)
  - `shap_waterfall_district_1.png` .. `shap_waterfall_district_4.png`
- **QGIS Risk Maps & Area Summary:**
  - `outputs/risk_maps/jamuna_erosion_prob_2024_to_2025.tif` — retrospective `2024->2025` probability raster (`float32`, `EPSG:32645`, `10 m`, `nodata = -1.0`) to overlay against `outputs/change_maps/change_annual_2024_2025.tif`
  - `outputs/risk_maps/jamuna_erosion_risk_2025_baseline.tif` — forward `2025` susceptibility baseline raster (`float32`, `EPSG:32645`, `10 m`, `nodata = -1.0`)
  - `outputs/tables/district_risk_area_summary.csv` — high (`P >= 0.70`), moderate (`0.40 <= P < 0.70`), and low (`P < 0.40`) risk areas in `km²` per district

---

## Commands to Re-Run Any Stage
Run from `e:\River_Erosion`:
```bash
python scripts/run_stage2a.py
python src/02_feature_engineering.py
python src/03_train_and_validate.py
python src/04_shap_and_risk_maps.py
```

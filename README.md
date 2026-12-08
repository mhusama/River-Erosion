# Explainable AI-Based Riverbank Erosion Prediction in the Jamuna River Using Satellite Imagery

Undergraduate Thesis Pipeline — Bangladesh University of Professionals (BUP)  
**Study Area:** Jamuna River 5 km buffer corridor (`EPSG:32645`, `10 m × 10 m` grid) across **Kurigram (1)**, **Gaibandha (2)**, **Jamalpur (3)**, and **Sirajganj (4)**, `2017–2025`.

---

## Overview

This repository provides a strictly causal, leakage-free geospatial machine learning and Explainable AI (XAI) pipeline for predicting riverbank erosion along the braided Jamuna River from multi-temporal Sentinel-2 imagery and CHIRPS precipitation covariates:

- **Stage 2A (`scripts/`):** Spectral index extraction (`NDWI`, `MNDWI`, `NDVI`), per-composite adaptive Otsu MNDWI water classification, and multi-temporal erosion/accretion change detection across Annual Dry-Season (`2017–2025`) and 45-Day Semi-Annual (`Pre-Monsoon` & `Post-Monsoon`) windows.
- **Stage 2B (`src/02_feature_engineering.py`):** Leakage-free (`<= t`) feature engineering (spectral reflectance/indices, Euclidean distance to channel, 300 m bank curvature proxy, 900 m channel width proxy, cumulative historical inundation frequency, prior-step local erosion rate, and causal CHIRPS covariates) with balanced stratified sampling inside the `<= 1500 m` active bank corridor.
- **Stages 2C–2D (`src/03_train_and_validate.py`):** Equal-budget hyperparameter tuning (`RandomizedSearchCV`, `LeaveOneGroupOut` grouped by `year_t` strictly on `year_t <= 2022`), 6-fold LOYO-CV stability evaluation, independent `2024–2025` retrospective holdout testing (`year_t >= 2023`), and systematic window/rainfall ablations across **Random Forest**, **XGBoost**, **LightGBM**, and **CatBoost**.
- **Stage 2E (`src/04_shap_and_risk_maps.py`):** Exact `TreeExplainer` SHAP global, per-district, dependence, and local waterfall explanations, plus memory-safe row-chunked 10 m GeoTIFF erosion probability mapping for QGIS.
- **Interactive Analysis Notebooks (`notebooks/`):** Executed end-to-end Jupyter notebooks (`01`–`04`) with inline tables and 300-DPI thesis figures.

---

## Key Highlights

- **Annual Dry-Season Holdout (`2024–2025`):** **LightGBM** achieved `ROC-AUC = 0.8532`, `PR-AUC = 0.8266`, `Brier = 0.1541` (`LOYO-CV = 0.8408 ± 0.0346`).
- **Temporal Window Ablation (Exp. 2):** Shortening the prediction window to **45-Day Semi-Annual** boosts holdout `ROC-AUC` to **`0.8903`** (`CatBoost`, `PR-AUC = 0.8750`, `Brier = 0.1326`).
- **Hydrological Ablation (Exp. 3):** Removing CHIRPS rainfall degrades Semi-Annual `ROC-AUC` across all four models (e.g., CatBoost `0.8903 -> 0.8657`), confirming the importance of seasonal precipitation for intra-annual erosion dynamics.
- **Explainable Drivers (SHAP):** Upstream reaches (**Kurigram**, **Gaibandha**) are dominated by `bank_curvature_proxy`, whereas downstream reaches (**Jamalpur**, **Sirajganj**) shift to `channel_width_proxy` and `hist_water_freq`.
- **10 m Spatial Risk Validation (`2024->2025`):** The High-Risk tier (`P >= 0.70`, `14.75%` of active corridor land) captures **`51.18%`** of all observed corridor erosion (`69.08%` in Sirajganj), and `P >= 0.40` captures **`84.57%`**.

See [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) and [TASKS_AND_FILES_GUIDE.md](TASKS_AND_FILES_GUIDE.md) for full numerical tables and file mappings.

---

## Repository Structure

```text
├── scripts/                      # Stage 2A: Otsu water extraction & change detection
├── src/                          # Stages 2B-2E: feature engineering, ML training, SHAP & risk maps
├── notebooks/                    # Executed EDA, feature inspection, benchmark, and SHAP notebooks
├── outputs/
│   ├── datasets/                 # Compact Parquet ML datasets (ready for Stages 2C-2E)
│   ├── figures/                  # 300-DPI publication figures
│   ├── models/                   # Feature schema & winning model metadata
│   └── tables/                   # All CSV benchmark, ablation, SHAP, and area summary tables
├── jamuna_district_erosion_2017_2025.csv
├── jamuna_multiscale_rainfall_2017_2025.csv
├── RESULTS_SUMMARY.md
├── TASKS_AND_FILES_GUIDE.md
├── requirements.txt
└── LICENSE
```

---

## Reproducibility & External Data

Raw 10 m Sentinel-2 GeoTIFF composites (`Annual Dataset/` and `Semi Annual Dataset/`, ~6.1 GB total) and large derived GeoTIFFs (`outputs/water_masks/`, `outputs/change_maps/`, `outputs/risk_maps/`) exceed GitHub's 100 MB file limit and are excluded via `.gitignore` (archived separately on Zenodo / Google Earth Engine — *add DOI link here once published*).

### 1. Environment Setup
```bash
git clone https://github.com/mhusama/River-Erosion.git
cd River-Erosion
pip install -r requirements.txt
```

### 2. Re-Run ML Training, Ablations & SHAP Directly (No Raw Imagery Needed)
Because the precomputed tabular ML datasets (`outputs/datasets/*.parquet`) are included in this repository, you can immediately reproduce Stages 2C–2D and Notebooks `02`–`03`:
```bash
python src/03_train_and_validate.py
```

### 3. Full End-to-End Raster Pipeline (After Placing Raw GeoTIFFs)
Place the raw Sentinel-2 composites under `Annual Dataset/` and `Semi Annual Dataset/`, then run:
```bash
python scripts/run_stage2a.py
python src/02_feature_engineering.py
python src/03_train_and_validate.py
python src/04_shap_and_risk_maps.py
```

---

## License
Code in this repository is released under the [MIT License](LICENSE).

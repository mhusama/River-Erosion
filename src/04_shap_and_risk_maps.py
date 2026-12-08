"""
Stage 2E: SHAP Explainability & 10-Meter Spatial Erosion Risk Mapping.

1. SHAP Explainable AI (on the Best-Performing Annual Model & 2024-2025 Holdout):
   - Uses shap.TreeExplainer on year_t >= 2023 test samples, verifying exact
     additivity against model raw margin outputs (and expit probabilities).
   - Outputs (300 DPI figures + CSV tables):
       * shap_global_beeswarm.png, shap_global_bar.png, shap_global_importance.csv
       * shap_by_district.csv, shap_district_comparison.png
       * shap_dependence_grid.png (2x3 grid of top 6 physical/spectral drivers)
       * shap_waterfall_district_{1..4}.png, shap_local_case_studies.csv

2. 10-Meter Spatial Erosion Probability Risk Maps (for QGIS):
   - Memory-safe (< 2 GB RAM) row-chunked inference over valid land pixels within
     dist_to_water_m <= 1500.0 m (water=0/nodata/outside buffer assigned -1.0).
   - Exports LZW-compressed float32 GeoTIFFs (EPSG:32645, 10 m):
       * outputs/risk_maps/jamuna_erosion_prob_2024_to_2025.tif (retrospective)
       * outputs/risk_maps/jamuna_erosion_risk_2025_baseline.tif (2025 baseline)
   - Exports outputs/tables/district_risk_area_summary.csv quantifying high (>=0.70),
     moderate (0.40-0.70), and low (<0.40) risk areas in km^2 per district.
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
import shap
from scipy.ndimage import uniform_filter
from scipy.special import expit

from common import (
    CHANGE_MAPS_DIR,
    CHUNK_ROWS,
    CORRIDOR_MAX_DIST_M,
    DATASETS_DIR,
    DISTRICT_NAMES,
    EPS,
    FIGURES_DIR,
    HIGH_RISK_PROB_THRESHOLD,
    MODELS_DIR,
    NODATA_UINT8,
    PIXEL_AREA_KM2,
    RAINFALL_CSV,
    RISK_MAPS_DIR,
    RISK_NODATA_FLOAT32,
    TABLES_DIR,
    VALID_DISTRICT_IDS,
    WATER_LAND,
    WATER_MASKS_DIR,
    WATER_WATER,
    compute_causal_rainfall_features,
    compute_dist_to_water_m,
    compute_spectral_features_from_bands,
    ensure_pipeline_dirs,
    get_annual_composites,
    iter_row_windows,
    load_static_district_band,
    resolve_band_indices,
)

warnings.filterwarnings("ignore", category=UserWarning)

MODERATE_RISK_PROB_THRESHOLD = 0.40


def _load_best_model_and_features() -> tuple[str, object, list[str]]:
    """Load the winning Annual model and exact feature column order from outputs/models/."""
    meta_path = MODELS_DIR / "best_model_metadata.json"
    feat_path = MODELS_DIR / "feature_cols.json"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(feat_path, "r", encoding="utf-8") as f:
        feat_meta = json.load(f)

    best_name = str(meta["best_annual_model"])
    feature_cols = list(feat_meta["feature_cols"])
    model_path = MODELS_DIR / f"{best_name.lower()}_annual.joblib"
    model = joblib.load(model_path)

    print(f"Loaded winning model: {best_name} ({model_path.name}) with {len(feature_cols)} features.", flush=True)
    return best_name, model, feature_cols


def _compute_and_verify_shap(
    model_name: str,
    model: object,
    X: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """
    Compute TreeExplainer SHAP values for the positive erosion class and verify
    additivity against raw margin outputs (or probability outputs for RF).
    """
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X)
    expected = explainer.expected_value

    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
        base_val = float(np.ravel(expected)[1])
    elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
        shap_vals = raw_shap[:, :, 1].astype(np.float64)
        base_val = float(np.ravel(expected)[1])
    else:
        shap_vals = np.asarray(raw_shap, dtype=np.float64)
        base_val = float(np.ravel(expected)[0])

    recon_sum = base_val + shap_vals.sum(axis=1)
    probs = model.predict_proba(X)[:, 1]

    if model_name == "RandomForest":
        margin_err = float(np.max(np.abs(recon_sum - probs)))
        prob_err = margin_err
    else:
        if model_name == "LightGBM":
            raw_margin = model.predict(X, raw_score=True)
        elif model_name == "XGBoost":
            raw_margin = model.predict(X, output_margin=True)
        elif model_name == "CatBoost":
            raw_margin = model.predict(X, prediction_type="RawFormulaVal")
        else:
            raw_margin = recon_sum
        margin_err = float(np.max(np.abs(recon_sum - raw_margin)))
        prob_err = float(np.max(np.abs(expit(recon_sum) - probs)))

    print(
        f"SHAP additivity verified: max |base + sum(shap) - raw_margin| = {margin_err:.2e}, "
        f"max |expit(sum) - predict_proba| = {prob_err:.2e}",
        flush=True,
    )
    if prob_err > 1e-3:
        raise RuntimeError(f"SHAP additivity check failed (prob_err={prob_err})")

    return shap_vals, base_val


def run_shap_explainability(model_name: str, model: object, feature_cols: list[str]) -> None:
    """Generate global, per-district, dependence, and local SHAP explanations."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    ann_csv = DATASETS_DIR / "annual_ml_dataset.csv"
    ann_pq = DATASETS_DIR / "annual_ml_dataset.parquet"
    df = pd.read_csv(ann_csv) if ann_csv.exists() else pd.read_parquet(ann_pq)
    df["district_id"] = df["district_id"].astype(np.int64)
    test_df = df.loc[df["year_t"] >= 2023].copy().reset_index(drop=True)

    X_test = test_df[feature_cols]
    y_test = test_df["target_erosion"].to_numpy()
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n=== Stage 2E.1: SHAP Explainability ({model_name}, n={len(test_df)} holdout pixels) ===", flush=True)
    shap_vals, base_val = _compute_and_verify_shap(model_name, model, X_test)

    # 1. Global Feature Importance (Beeswarm + Bar + CSV)
    plt.figure(figsize=(9.2, 6.8), dpi=300)
    shap.summary_plot(shap_vals, X_test, max_display=len(feature_cols), show=False)
    plt.title(f"Global SHAP Summary Beeswarm ({model_name}, 2024–2025 Holdout)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.6, 6.4), dpi=300)
    shap.summary_plot(shap_vals, X_test, plot_type="bar", max_display=len(feature_cols), show=False)
    plt.title(f"Global Mean |SHAP| Feature Importance ({model_name}, 2024–2025 Holdout)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_vals).mean(axis=0)
    global_imp_df = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    global_imp_df.insert(0, "rank", np.arange(1, len(global_imp_df) + 1))
    global_imp_df.to_csv(TABLES_DIR / "shap_global_importance.csv", index=False)

    # 2. Per-District Driver Comparison
    dist_rows = []
    for dist_id in VALID_DISTRICT_IDS:
        mask = (test_df["district_id"] == dist_id).to_numpy()
        d_imp = np.abs(shap_vals[mask]).mean(axis=0)
        order = np.argsort(-d_imp)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(feature_cols) + 1)
        for j, feat in enumerate(feature_cols):
            dist_rows.append({
                "district_id": dist_id,
                "district_name": DISTRICT_NAMES[dist_id],
                "feature": feat,
                "mean_abs_shap": float(d_imp[j]),
                "rank": int(ranks[j]),
                "n_samples": int(mask.sum()),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(TABLES_DIR / "shap_by_district.csv", index=False)

    top10_feats = global_imp_df["feature"].head(10).tolist()
    fig, ax = plt.subplots(figsize=(9.4, 6.2), dpi=300)
    sns.barplot(
        data=dist_df.loc[dist_df["feature"].isin(top10_feats)],
        x="mean_abs_shap",
        y="feature",
        hue="district_name",
        order=top10_feats,
        ax=ax,
    )
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.set_ylabel("")
    ax.set_title("Spatial Driver Comparison Across Jamuna Corridor Districts (2024–2025)")
    ax.legend(title="District", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_district_comparison.png", dpi=300)
    plt.close(fig)

    # 3. Feature Dependence Grid (2x3)
    rain_candidates = [c for c in ("max_weekly_7day_mm", "total_rain_mm", "max_daily_1day_mm", "heavy_rain_days_gt20mm") if c in feature_cols]
    top_rain = max(rain_candidates, key=lambda c: float(global_imp_df.loc[global_imp_df["feature"] == c, "mean_abs_shap"].iloc[0]))
    dep_drivers = [
        "dist_to_water_m",
        "hist_water_freq",
        "bank_curvature_proxy",
        "channel_width_proxy",
        "MNDWI",
        top_rain,
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), dpi=300)
    for ax_sub, feat in zip(axes.flat, dep_drivers):
        shap.dependence_plot(
            feat,
            shap_vals,
            X_test,
            interaction_index="auto",
            ax=ax_sub,
            show=False,
            alpha=0.45,
            dot_size=10,
        )
        ax_sub.axhline(0.0, color="k", linestyle="--", lw=0.8, alpha=0.6)
        ax_sub.set_title(f"SHAP Dependence: {feat}", fontsize=10.5)
    fig.suptitle(f"SHAP Feature Dependence for Top Physical & Spectral Drivers ({model_name})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "shap_dependence_grid.png", dpi=300)
    plt.close(fig)

    # 4. Local Case Studies (4 high-risk eroded sites, 1 per district)
    local_rows = []
    for dist_id in VALID_DISTRICT_IDS:
        dist_name = DISTRICT_NAMES[dist_id]
        cand_mask = (test_df["district_id"] == dist_id) & (test_df["target_erosion"] == 1)
        cand_idx = np.flatnonzero(cand_mask.to_numpy())
        best_idx = int(cand_idx[np.argmax(probs[cand_idx])])

        exp_single = shap.Explanation(
            values=shap_vals[best_idx],
            base_values=base_val,
            data=X_test.iloc[best_idx].to_numpy(),
            feature_names=feature_cols,
        )
        plt.figure(figsize=(8.8, 5.8), dpi=300)
        shap.plots.waterfall(exp_single, max_display=12, show=False)
        row_meta = test_df.iloc[best_idx]
        plt.title(
            f"{dist_name} (District {dist_id}) — {row_meta['transition']} | P={probs[best_idx]:.3f}",
            fontsize=11,
        )
        plt.tight_layout()
        plt.savefig(
            FIGURES_DIR / f"shap_waterfall_district_{dist_id}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # Record top 3 local contributors for easy thesis reporting
        top_contrib_idx = np.argsort(-np.abs(shap_vals[best_idx]))[:3]
        top_drivers_str = "; ".join(
            f"{feature_cols[j]}={X_test.iloc[best_idx, j]:.3f} (SHAP={shap_vals[best_idx, j]:+.3f})"
            for j in top_contrib_idx
        )
        local_rows.append({
            "district_id": dist_id,
            "district_name": dist_name,
            "transition": row_meta["transition"],
            "utm_x": float(row_meta["utm_x"]),
            "utm_y": float(row_meta["utm_y"]),
            "target_erosion": int(y_test[best_idx]),
            "predicted_prob": round(float(probs[best_idx]), 6),
            "base_value_log_odds": round(float(base_val), 6),
            "shap_sum_log_odds": round(float(shap_vals[best_idx].sum()), 6),
            "top_3_contributors": top_drivers_str,
        })

    pd.DataFrame(local_rows).to_csv(TABLES_DIR / "shap_local_case_studies.csv", index=False)
    print(f"Saved SHAP figures -> {FIGURES_DIR} and tables -> {TABLES_DIR}", flush=True)


def _build_cumulative_water_counts(upto_year: int) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate uint8 water and valid counts from dryseason 2017 up to upto_year inclusive."""
    composites = [c for c in get_annual_composites() if c["year"] <= upto_year]
    cum_water = None
    cum_valid = None
    for comp in composites:
        with rasterio.open(comp["water_mask_path"]) as src:
            w = src.read(1)
        if cum_water is None:
            cum_water = np.zeros(w.shape, dtype=np.uint8)
            cum_valid = np.zeros(w.shape, dtype=np.uint8)
        cum_water += (w == WATER_WATER).astype(np.uint8)
        cum_valid += (w != NODATA_UINT8).astype(np.uint8)
    return cum_water, cum_valid


def _chunked_normalized_fraction(
    event_mask: np.ndarray,
    valid_mask: np.ndarray,
    r0: int,
    r1: int,
    size: int,
) -> np.ndarray:
    """
    Compute exact normalized local fraction on rows [r0:r1] using a padded halo
    so memory remains minimal (< 2 GB total) without allocating full-raster float32 maps.
    """
    h = event_mask.shape[0]
    pad = size // 2 + 2
    pr0 = max(0, r0 - pad)
    pr1 = min(h, r1 + pad)

    num = uniform_filter(event_mask[pr0:pr1].astype(np.float32), size=size, mode="constant", cval=0.0)
    den = uniform_filter(valid_mask[pr0:pr1].astype(np.float32), size=size, mode="constant", cval=0.0)

    s0, s1 = r0 - pr0, r1 - pr0
    num_s = num[s0:s1]
    den_s = den[s0:s1]
    out = np.zeros_like(num_s, dtype=np.float32)
    np.divide(num_s, den_s, out=out, where=den_s > EPS)
    return out


def _generate_risk_map(
    model: object,
    feature_cols: list[str],
    year_t: int,
    map_label: str,
    prev_change_path: Path,
    out_tif_path: Path,
    rainfall_df: pd.DataFrame,
    district_band: np.ndarray,
) -> list[dict]:
    """
    Run memory-safe row-chunked inference over valid land pixels within
    dist_to_water_m <= 1500.0 m and export LZW-compressed float32 GeoTIFF.
    """
    t0 = time.perf_counter()
    input_tif = next(c["input_path"] for c in get_annual_composites() if c["year"] == year_t)
    mask_t_path = WATER_MASKS_DIR / f"water_dryseason_{year_t}.tif"

    print(f"\n[Risk Map] Generating {out_tif_path.name} (baseline dryseason_{year_t}) ...", flush=True)

    with rasterio.open(mask_t_path) as src_mask:
        water_t = src_mask.read(1)
    valid_t = water_t != NODATA_UINT8
    is_water_t = water_t == WATER_WATER

    dist_to_water_m = compute_dist_to_water_m(water_t)
    cum_water, cum_valid = _build_cumulative_water_counts(upto_year=year_t)

    with rasterio.open(prev_change_path) as src_prev:
        prev_change = src_prev.read(1)
    prev_eroded_event = prev_change == 1
    prev_valid = prev_change != NODATA_UINT8
    del prev_change
    gc.collect()

    rain_cov = compute_causal_rainfall_features(
        rainfall_df=rainfall_df,
        dataset="annual",
        season="dryseason",
        year_t=year_t,
    )

    stats = {
        d: {"corridor_px": 0, "high_px": 0, "mod_px": 0, "low_px": 0, "prob_sum": 0.0}
        for d in VALID_DISTRICT_IDS
    }

    with rasterio.open(input_tif) as src_in:
        band_map = resolve_band_indices(src_in)
        height, width = src_in.height, src_in.width

        profile = src_in.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=RISK_NODATA_FLOAT32,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )

        with rasterio.open(out_tif_path, "w", **profile) as dst:
            dst.set_band_description(1, "erosion_probability")
            for win in iter_row_windows(height, width, chunk_rows=CHUNK_ROWS):
                r0, r1 = win.row_off, win.row_off + win.height
                w_chunk = water_t[r0:r1, :]
                d_chunk = dist_to_water_m[r0:r1, :]
                dist_id_chunk = district_band[r0:r1, :]

                active = (
                    (w_chunk == WATER_LAND)
                    & (d_chunk <= CORRIDOR_MAX_DIST_M)
                    & (dist_id_chunk >= 1)
                    & (dist_id_chunk <= 4)
                )
                out_chunk = np.full(w_chunk.shape, RISK_NODATA_FLOAT32, dtype=np.float32)

                if np.any(active):
                    b2 = src_in.read(band_map["B2"], window=win)[active]
                    b3 = src_in.read(band_map["B3"], window=win)[active]
                    b4 = src_in.read(band_map["B4"], window=win)[active]
                    b8 = src_in.read(band_map["B8"], window=win)[active]
                    b11 = src_in.read(band_map["B11"], window=win)[active]
                    spec = compute_spectral_features_from_bands(b2, b3, b4, b8, b11)

                    bank_curv_chunk = _chunked_normalized_fraction(is_water_t, valid_t, r0, r1, size=61)
                    chan_width_chunk = _chunked_normalized_fraction(is_water_t, valid_t, r0, r1, size=181)
                    prev_eroded_chunk = _chunked_normalized_fraction(prev_eroded_event, prev_valid, r0, r1, size=61)

                    cw_act = cum_water[r0:r1, :][active].astype(np.float32)
                    cv_act = np.maximum(cum_valid[r0:r1, :][active], 1).astype(np.float32)
                    hist_act = cw_act / cv_act

                    n_act = int(b2.size)
                    feat_dict = {
                        "B2": spec["B2"],
                        "B3": spec["B3"],
                        "B4": spec["B4"],
                        "B8": spec["B8"],
                        "B11": spec["B11"],
                        "NDWI": spec["NDWI"],
                        "MNDWI": spec["MNDWI"],
                        "NDVI": spec["NDVI"],
                        "dist_to_water_m": d_chunk[active],
                        "bank_curvature_proxy": bank_curv_chunk[active],
                        "channel_width_proxy": chan_width_chunk[active],
                        "hist_water_freq": hist_act,
                        "prev_step_eroded": prev_eroded_chunk[active],
                        "district_id": dist_id_chunk[active].astype(np.int64),
                        "total_rain_mm": np.full(n_act, rain_cov["total_rain_mm"], dtype=np.float32),
                        "max_weekly_7day_mm": np.full(n_act, rain_cov["max_weekly_7day_mm"], dtype=np.float32),
                        "max_daily_1day_mm": np.full(n_act, rain_cov["max_daily_1day_mm"], dtype=np.float32),
                        "heavy_rain_days_gt20mm": np.full(n_act, rain_cov["heavy_rain_days_gt20mm"], dtype=np.float32),
                    }
                    X_chunk = pd.DataFrame(feat_dict)[feature_cols]
                    probs = model.predict_proba(X_chunk)[:, 1].astype(np.float32)
                    out_chunk[active] = probs

                    act_dist = dist_id_chunk[active]
                    for dist_id in VALID_DISTRICT_IDS:
                        dm = act_dist == dist_id
                        if not np.any(dm):
                            continue
                        p_d = probs[dm]
                        high = p_d >= HIGH_RISK_PROB_THRESHOLD
                        mod = (p_d >= MODERATE_RISK_PROB_THRESHOLD) & (~high)
                        low = p_d < MODERATE_RISK_PROB_THRESHOLD

                        stats[dist_id]["corridor_px"] += int(dm.sum())
                        stats[dist_id]["high_px"] += int(high.sum())
                        stats[dist_id]["mod_px"] += int(mod.sum())
                        stats[dist_id]["low_px"] += int(low.sum())
                        stats[dist_id]["prob_sum"] += float(p_d.sum(dtype=np.float64))

                dst.write(out_chunk, 1, window=win)

    del water_t, valid_t, is_water_t, dist_to_water_m, cum_water, cum_valid, prev_eroded_event, prev_valid
    gc.collect()

    rows = []
    tot_corr = tot_high = tot_mod = tot_low = 0
    tot_psum = 0.0

    for dist_id in VALID_DISTRICT_IDS:
        st = stats[dist_id]
        tot_corr += st["corridor_px"]
        tot_high += st["high_px"]
        tot_mod += st["mod_px"]
        tot_low += st["low_px"]
        tot_psum += st["prob_sum"]

        rows.append({
            "map_label": map_label,
            "risk_map_file": out_tif_path.name,
            "baseline_year": year_t,
            "district_id": dist_id,
            "district_name": DISTRICT_NAMES[dist_id],
            "active_corridor_land_km2": round(st["corridor_px"] * PIXEL_AREA_KM2, 4),
            "high_risk_km2_ge_070": round(st["high_px"] * PIXEL_AREA_KM2, 4),
            "moderate_risk_km2_040_070": round(st["mod_px"] * PIXEL_AREA_KM2, 4),
            "low_risk_km2_lt_040": round(st["low_px"] * PIXEL_AREA_KM2, 4),
            "high_risk_pct": round(100.0 * st["high_px"] / max(st["corridor_px"], 1), 2),
            "mean_predicted_prob": round(st["prob_sum"] / max(st["corridor_px"], 1), 4),
        })

    rows.append({
        "map_label": map_label,
        "risk_map_file": out_tif_path.name,
        "baseline_year": year_t,
        "district_id": 0,
        "district_name": "Corridor_Total",
        "active_corridor_land_km2": round(tot_corr * PIXEL_AREA_KM2, 4),
        "high_risk_km2_ge_070": round(tot_high * PIXEL_AREA_KM2, 4),
        "moderate_risk_km2_040_070": round(tot_mod * PIXEL_AREA_KM2, 4),
        "low_risk_km2_lt_040": round(tot_low * PIXEL_AREA_KM2, 4),
        "high_risk_pct": round(100.0 * tot_high / max(tot_corr, 1), 2),
        "mean_predicted_prob": round(tot_psum / max(tot_corr, 1), 4),
    })

    elapsed = time.perf_counter() - t0
    print(
        f"    Saved -> {out_tif_path.name} | Active land = {tot_corr * PIXEL_AREA_KM2:.2f} km^2 | "
        f"High risk (P>=0.70) = {tot_high * PIXEL_AREA_KM2:.2f} km^2 ({100.0 * tot_high / max(tot_corr, 1):.2f}%) | "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return rows


def run_spatial_risk_mapping(model: object, feature_cols: list[str]) -> None:
    """Generate 10m QGIS risk maps for 2024->2025 validation and 2025 baseline."""
    print("\n=== Stage 2E.2: 10-Meter Spatial Erosion Probability Risk Maps ===", flush=True)
    rainfall_df = pd.read_csv(RAINFALL_CSV)
    district_band = load_static_district_band()

    rows_2024 = _generate_risk_map(
        model=model,
        feature_cols=feature_cols,
        year_t=2024,
        map_label="Retrospective_2024_to_2025",
        prev_change_path=CHANGE_MAPS_DIR / "change_annual_2023_2024.tif",
        out_tif_path=RISK_MAPS_DIR / "jamuna_erosion_prob_2024_to_2025.tif",
        rainfall_df=rainfall_df,
        district_band=district_band,
    )
    rows_2025 = _generate_risk_map(
        model=model,
        feature_cols=feature_cols,
        year_t=2025,
        map_label="Forward_Baseline_2025",
        prev_change_path=CHANGE_MAPS_DIR / "change_annual_2024_2025.tif",
        out_tif_path=RISK_MAPS_DIR / "jamuna_erosion_risk_2025_baseline.tif",
        rainfall_df=rainfall_df,
        district_band=district_band,
    )

    summary_df = pd.DataFrame(rows_2024 + rows_2025)
    out_csv = TABLES_DIR / "district_risk_area_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"Saved district risk area summary -> {out_csv}", flush=True)


def main() -> None:
    ensure_pipeline_dirs()
    model_name, model, feature_cols = _load_best_model_and_features()
    run_shap_explainability(model_name, model, feature_cols)
    run_spatial_risk_mapping(model, feature_cols)
    print("\nStage 2E completed successfully.", flush=True)


if __name__ == "__main__":
    main()

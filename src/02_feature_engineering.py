"""
Stage 2B: Leakage-Free Feature Engineering for Jamuna Riverbank Erosion Prediction.

Builds two strictly causal tabular ML datasets:
  1. Annual Dry-Season transitions (2017->2018 through 2024->2025; 8 transitions)
  2. 45-Day Semi-Annual transitions (pre<->post monsoon across 2017-2025; 17 transitions)

Strict Temporal Causality:
  For any transition (t -> t_next), all predictor features are computed strictly
  from observations at or before time t (<= t):
    - Spectral bands & indices at t (B2, B3, B4, B8, B11, NDWI, MNDWI, NDVI)
    - Spatial & geomorphic proxies at t (dist_to_water_m, bank_curvature_proxy, channel_width_proxy)
    - Historical river behavior <= t (hist_water_freq up to t inclusive; prev_step_eroded from t-1->t)
    - Spatial context (numeric district_id 1..4; utm_x, utm_y stored for traceability)
    - Auxiliary CHIRPS rainfall covariates aggregated strictly <= t

Outputs:
  - outputs/datasets/annual_ml_dataset.parquet (+ .csv)
  - outputs/datasets/semiannual_ml_dataset.parquet (+ .csv)
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy

from common import (
    CORRIDOR_MAX_DIST_M,
    DATASETS_DIR,
    FEATURE_COLS,
    NODATA_UINT8,
    RAINFALL_CSV,
    RANDOM_SEED,
    SAMPLES_PER_CLASS_PER_DISTRICT,
    VALID_DISTRICT_IDS,
    WATER_LAND,
    WATER_WATER,
    compute_causal_rainfall_features,
    compute_dist_to_water_m,
    compute_spectral_features_from_bands,
    ensure_pipeline_dirs,
    get_annual_transitions,
    get_semiannual_transitions,
    iter_row_windows,
    load_static_district_band,
    resolve_band_indices,
    sample_local_fraction_at_points,
)


def _sample_corridor_pixels(
    water_t: np.ndarray,
    water_next: np.ndarray,
    dist_to_water_m: np.ndarray,
    district_band: np.ndarray,
    rng: np.random.Generator,
    n_per_class: int = SAMPLES_PER_CLASS_PER_DISTRICT,
    max_dist_m: float = CORRIDOR_MAX_DIST_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample balanced stratified (eroded, stable) land pixels within max_dist_m
    of the active river channel per district.

    Returns (rows, cols, targets) sorted by row for fast chunked raster reads.
    """
    eligible = (
        (water_t == WATER_LAND)
        & ((water_next == WATER_LAND) | (water_next == WATER_WATER))
        & (dist_to_water_m <= max_dist_m)
        & (district_band >= 1)
        & (district_band <= 4)
    )

    sampled_flat_indices = []
    width = water_t.shape[1]

    for dist_id in VALID_DISTRICT_IDS:
        dist_mask = eligible & (district_band == dist_id)
        eroded_idx = np.flatnonzero(dist_mask & (water_next == WATER_WATER))
        stable_idx = np.flatnonzero(dist_mask & (water_next == WATER_LAND))

        n_er = min(n_per_class, eroded_idx.size)
        n_st = min(n_per_class, stable_idx.size)

        if n_er < n_per_class or n_st < n_per_class:
            print(
                f"    [WARN] District {dist_id}: available eroded={eroded_idx.size}, "
                f"stable={stable_idx.size} (< {n_per_class}). Sampling all available.",
                flush=True,
            )

        if n_er > 0:
            chosen_er = rng.choice(eroded_idx, size=n_er, replace=False)
            sampled_flat_indices.append(chosen_er)
        if n_st > 0:
            chosen_st = rng.choice(stable_idx, size=n_st, replace=False)
            sampled_flat_indices.append(chosen_st)

    if not sampled_flat_indices:
        raise RuntimeError("No eligible land pixels found within active corridor.")

    all_flat = np.sort(np.concatenate(sampled_flat_indices))
    rows, cols = np.divmod(all_flat, width)
    targets = (water_next[rows, cols] == WATER_WATER).astype(np.int8)
    return rows.astype(np.int32), cols.astype(np.int32), targets


def _extract_spectral_at_points(
    tif_path: Path,
    rows: np.ndarray,
    cols: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Read Sentinel-2 bands chunk-by-chunk and extract scaled reflectance + spectral indices
    only at the sampled (rows, cols) pixel locations to keep memory usage minimal.
    """
    n_pts = rows.size
    out = {
        name: np.empty(n_pts, dtype=np.float32)
        for name in ("B2", "B3", "B4", "B8", "B11", "NDWI", "MNDWI", "NDVI")
    }

    with rasterio.open(tif_path) as src:
        band_map = resolve_band_indices(src)
        height, width = src.height, src.width

        for win in iter_row_windows(height, width):
            r0 = win.row_off
            r1 = r0 + win.height
            in_win = (rows >= r0) & (rows < r1)
            if not np.any(in_win):
                continue

            local_r = rows[in_win] - r0
            local_c = cols[in_win]

            b2 = src.read(band_map["B2"], window=win)[local_r, local_c]
            b3 = src.read(band_map["B3"], window=win)[local_r, local_c]
            b4 = src.read(band_map["B4"], window=win)[local_r, local_c]
            b8 = src.read(band_map["B8"], window=win)[local_r, local_c]
            b11 = src.read(band_map["B11"], window=win)[local_r, local_c]

            spec = compute_spectral_features_from_bands(b2, b3, b4, b8, b11)
            for k, vals in spec.items():
                out[k][in_win] = vals

        utm_x, utm_y = xy(src.transform, rows, cols, offset="center")

    out["utm_x"] = np.asarray(utm_x, dtype=np.float64)
    out["utm_y"] = np.asarray(utm_y, dtype=np.float64)
    return out


def build_dataset(
    dataset_name: str,
    transitions: list[dict],
    district_band: np.ndarray,
    rainfall_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build a strictly causal, corridor-sampled tabular ML dataset."""
    rng = np.random.default_rng(seed)
    height, width = district_band.shape

    cum_water_count = np.zeros((height, width), dtype=np.uint8)
    cum_valid_count = np.zeros((height, width), dtype=np.uint8)

    transition_frames = []
    total = len(transitions)

    for idx, tr in enumerate(transitions, start=1):
        t0 = time.perf_counter()
        print(
            f"[{dataset_name.upper()} {idx}/{total}] Processing transition {tr['transition']} ({tr['season_phase']}) ...",
            flush=True,
        )

        with rasterio.open(tr["mask_t"]) as src_t, rasterio.open(tr["mask_next"]) as src_next:
            water_t = src_t.read(1)
            water_next = src_next.read(1)

        # Update cumulative inundation history up to t inclusive (NEVER using t_next)
        valid_t = water_t != NODATA_UINT8
        cum_water_count += (water_t == WATER_WATER).astype(np.uint8)
        cum_valid_count += valid_t.astype(np.uint8)

        # Compute distance to nearest water strictly at time t (parallelized)
        dist_to_water_m = compute_dist_to_water_m(water_t)

        # Sample balanced corridor land pixels
        rows, cols, targets = _sample_corridor_pixels(
            water_t=water_t,
            water_next=water_next,
            dist_to_water_m=dist_to_water_m,
            district_band=district_band,
            rng=rng,
        )

        # Extract spatial & historical values strictly at sampled coordinates
        dist_vals = dist_to_water_m[rows, cols]
        is_water_t = water_t == WATER_WATER
        curv_vals = sample_local_fraction_at_points(is_water_t, valid_t, rows, cols, size=61)
        width_vals = sample_local_fraction_at_points(is_water_t, valid_t, rows, cols, size=181)
        hist_vals = (
            cum_water_count[rows, cols].astype(np.float32)
            / np.maximum(cum_valid_count[rows, cols], 1).astype(np.float32)
        )
        district_vals = district_band[rows, cols].astype(np.int32)

        del water_t, water_next, valid_t, is_water_t, dist_to_water_m
        gc.collect()

        # Previous transition local erosion rate (from t-1 -> t), 0.0 for initial 2017 step
        if idx == 1:
            prev_eroded_vals = np.zeros(rows.size, dtype=np.float32)
        else:
            prev_change_path = transitions[idx - 2]["change_map_out"]
            with rasterio.open(prev_change_path) as src_prev:
                prev_change = src_prev.read(1)
            prev_eroded_vals = sample_local_fraction_at_points(
                prev_change == 1, prev_change != NODATA_UINT8, rows, cols, size=61
            )
            del prev_change
            gc.collect()

        # Extract spectral bands/indices + UTM coordinates strictly at t
        spec_and_xy = _extract_spectral_at_points(tr["input_t"], rows, cols)

        # Causal CHIRPS rainfall covariates <= t
        rain_cov = compute_causal_rainfall_features(
            rainfall_df=rainfall_df,
            dataset=tr["dataset"],
            season=tr["season_from"],
            year_t=tr["year_t"],
        )

        df_tr = pd.DataFrame({
            "dataset": tr["dataset"],
            "season_phase": tr["season_phase"],
            "transition": tr["transition"],
            "label_from": tr["label_from"],
            "label_to": tr["label_to"],
            "year_t": np.int32(tr["year_t"]),
            "year_next": np.int32(tr["year_next"]),
            "row": rows,
            "col": cols,
            "utm_x": spec_and_xy["utm_x"],
            "utm_y": spec_and_xy["utm_y"],
            "B2": spec_and_xy["B2"],
            "B3": spec_and_xy["B3"],
            "B4": spec_and_xy["B4"],
            "B8": spec_and_xy["B8"],
            "B11": spec_and_xy["B11"],
            "NDWI": spec_and_xy["NDWI"],
            "MNDWI": spec_and_xy["MNDWI"],
            "NDVI": spec_and_xy["NDVI"],
            "dist_to_water_m": dist_vals,
            "bank_curvature_proxy": curv_vals,
            "channel_width_proxy": width_vals,
            "hist_water_freq": hist_vals,
            "prev_step_eroded": prev_eroded_vals,
            "district_id": district_vals,
            "total_rain_mm": np.float32(rain_cov["total_rain_mm"]),
            "max_weekly_7day_mm": np.float32(rain_cov["max_weekly_7day_mm"]),
            "max_daily_1day_mm": np.float32(rain_cov["max_daily_1day_mm"]),
            "heavy_rain_days_gt20mm": np.float32(rain_cov["heavy_rain_days_gt20mm"]),
            "target_erosion": targets.astype(np.int8),
        })

        # Sanity verification: no NaN/Inf in any ML predictor
        if not np.isfinite(df_tr[FEATURE_COLS].to_numpy()).all():
            raise ValueError(f"Non-finite feature values detected in {tr['transition']}")

        n_pos = int((df_tr["target_erosion"] == 1).sum())
        n_neg = int((df_tr["target_erosion"] == 0).sum())
        elapsed = time.perf_counter() - t0
        print(
            f"    Sampled {len(df_tr)} rows (eroded={n_pos}, stable={n_neg}) | "
            f"rain={rain_cov['total_rain_mm']:.1f} mm | {elapsed:.1f}s",
            flush=True,
        )
        transition_frames.append(df_tr)

    full_df = pd.concat(transition_frames, ignore_index=True)
    return full_df


def run_feature_engineering(datasets: tuple[str, ...] = ("annual", "semiannual")) -> None:
    """Generate and export Annual and/or Semi-Annual ML datasets."""
    ensure_pipeline_dirs()
    rainfall_df = pd.read_csv(RAINFALL_CSV)
    district_band = load_static_district_band()
    print(
        f"Loaded static district band {district_band.shape} and rainfall table ({len(rainfall_df)} months).",
        flush=True,
    )

    if "annual" in datasets:
        annual_df = build_dataset(
            dataset_name="annual",
            transitions=get_annual_transitions(),
            district_band=district_band,
            rainfall_df=rainfall_df,
            seed=RANDOM_SEED,
        )
        pq_path = DATASETS_DIR / "annual_ml_dataset.parquet"
        csv_path = DATASETS_DIR / "annual_ml_dataset.csv"
        annual_df.to_parquet(pq_path, index=False)
        annual_df.to_csv(csv_path, index=False)
        print(f"Saved Annual ML dataset ({len(annual_df)} rows) -> {pq_path} & {csv_path}\n", flush=True)

    if "semiannual" in datasets:
        semi_df = build_dataset(
            dataset_name="semiannual",
            transitions=get_semiannual_transitions(),
            district_band=district_band,
            rainfall_df=rainfall_df,
            seed=RANDOM_SEED + 100,
        )
        pq_path = DATASETS_DIR / "semiannual_ml_dataset.parquet"
        csv_path = DATASETS_DIR / "semiannual_ml_dataset.csv"
        semi_df.to_parquet(pq_path, index=False)
        semi_df.to_csv(csv_path, index=False)
        print(f"Saved Semi-Annual ML dataset ({len(semi_df)} rows) -> {pq_path} & {csv_path}\n", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2B: Leakage-Free Feature Engineering")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["annual", "semiannual"],
        default=["annual", "semiannual"],
        help="Which ML dataset(s) to generate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_feature_engineering(datasets=tuple(dict.fromkeys(args.datasets)))

"""
Shared configuration, schemas, temporal splits, and spatial/spectral helpers
for Stages 2B through 2E of the Jamuna Riverbank Erosion Prediction pipeline.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, uniform_filter

# =============================================================================
# 1. PATHS & CONSTANTS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNUAL_DIR = PROJECT_ROOT / "Annual Dataset"
SEMIANNUAL_DIR = PROJECT_ROOT / "Semi Annual Dataset"
RAINFALL_CSV = PROJECT_ROOT / "jamuna_multiscale_rainfall_2017_2025.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
WATER_MASKS_DIR = OUTPUT_DIR / "water_masks"
CHANGE_MAPS_DIR = OUTPUT_DIR / "change_maps"
DATASETS_DIR = OUTPUT_DIR / "datasets"
MODELS_DIR = OUTPUT_DIR / "models"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
RISK_MAPS_DIR = OUTPUT_DIR / "risk_maps"

YEARS = list(range(2017, 2026))  # 2017..2025
RANDOM_SEED = 42

SCALE_FACTOR = 10000.0
EPS = 1e-6
PIXEL_RES_M = 10.0
PIXEL_AREA_KM2 = 0.0001  # 10 m x 10 m = 100 m^2 = 0.0001 km^2
CHUNK_ROWS = 2048

NODATA_UINT8 = 255
WATER_LAND = 0
WATER_WATER = 1

CHANGE_STABLE = 0
CHANGE_EROSION = 1
CHANGE_ACCRETION = 2

CORRIDOR_MAX_DIST_M = 1500.0
SAMPLES_PER_CLASS_PER_DISTRICT = 500
HIGH_RISK_PROB_THRESHOLD = 0.70
RISK_NODATA_FLOAT32 = -1.0

DISTRICT_NAMES = {
    1: "Kurigram",
    2: "Gaibandha",
    3: "Jamalpur",
    4: "Sirajganj",
}
VALID_DISTRICT_IDS = tuple(sorted(DISTRICT_NAMES.keys()))

# Fixed Common Feature Set (18 numeric features across all 4 models)
SPECTRAL_FEATURES = ["B2", "B3", "B4", "B8", "B11", "NDWI", "MNDWI", "NDVI"]
GEOMORPHIC_FEATURES = ["dist_to_water_m", "bank_curvature_proxy", "channel_width_proxy"]
HISTORICAL_FEATURES = ["hist_water_freq", "prev_step_eroded"]
CONTEXT_FEATURES = ["district_id"]
RAINFALL_FEATURES = [
    "total_rain_mm",
    "max_weekly_7day_mm",
    "max_daily_1day_mm",
    "heavy_rain_days_gt20mm",
]

FEATURE_COLS = (
    SPECTRAL_FEATURES
    + GEOMORPHIC_FEATURES
    + HISTORICAL_FEATURES
    + CONTEXT_FEATURES
    + RAINFALL_FEATURES
)
NO_RAIN_FEATURE_COLS = (
    SPECTRAL_FEATURES
    + GEOMORPHIC_FEATURES
    + HISTORICAL_FEATURES
    + CONTEXT_FEATURES
)


def ensure_pipeline_dirs() -> None:
    """Create all output directories for Stages 2B-2E."""
    for d in (DATASETS_DIR, MODELS_DIR, TABLES_DIR, FIGURES_DIR, RISK_MAPS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. COMPOSITE & TRANSITION METADATA
# =============================================================================
def get_annual_composites() -> list[dict]:
    """Chronological Annual Dry-Season composites (2017..2025)."""
    return [
        {
            "dataset": "annual",
            "season": "dryseason",
            "year": y,
            "composite_id": f"dryseason_{y}",
            "input_path": ANNUAL_DIR / f"jamuna_dryseason_{y}.tif",
            "water_mask_path": WATER_MASKS_DIR / f"water_dryseason_{y}.tif",
        }
        for y in YEARS
    ]


def get_semiannual_composites() -> list[dict]:
    """Chronological Semi-Annual composites (premonsoon_2017..postmonsoon_2025)."""
    records = []
    for y in YEARS:
        for season in ("premonsoon", "postmonsoon"):
            records.append({
                "dataset": "semiannual",
                "season": season,
                "year": y,
                "composite_id": f"{season}_{y}",
                "input_path": SEMIANNUAL_DIR / f"jamuna_{season}_{y}.tif",
                "water_mask_path": WATER_MASKS_DIR / f"water_{season}_{y}.tif",
            })
    return records


def get_annual_transitions() -> list[dict]:
    """Annual transitions (2017->2018 .. 2024->2025)."""
    transitions = []
    for y in range(2017, 2025):
        transitions.append({
            "dataset": "annual",
            "season_phase": "annual_dryseason",
            "season_from": "dryseason",
            "year_t": y,
            "year_next": y + 1,
            "label_from": f"dryseason_{y}",
            "label_to": f"dryseason_{y + 1}",
            "transition": f"{y}->{y + 1}",
            "input_t": ANNUAL_DIR / f"jamuna_dryseason_{y}.tif",
            "mask_t": WATER_MASKS_DIR / f"water_dryseason_{y}.tif",
            "mask_next": WATER_MASKS_DIR / f"water_dryseason_{y + 1}.tif",
            "change_map_out": CHANGE_MAPS_DIR / f"change_annual_{y}_{y + 1}.tif",
        })
    return transitions


def get_semiannual_transitions() -> list[dict]:
    """Chronological Semi-Annual transitions across 2017..2025."""
    transitions = []
    for y in YEARS:
        transitions.append({
            "dataset": "semiannual",
            "season_phase": "monsoon",
            "season_from": "premonsoon",
            "year_t": y,
            "year_next": y,
            "label_from": f"premonsoon_{y}",
            "label_to": f"postmonsoon_{y}",
            "transition": f"{y}_pre->{y}_post",
            "input_t": SEMIANNUAL_DIR / f"jamuna_premonsoon_{y}.tif",
            "mask_t": WATER_MASKS_DIR / f"water_premonsoon_{y}.tif",
            "mask_next": WATER_MASKS_DIR / f"water_postmonsoon_{y}.tif",
            "change_map_out": CHANGE_MAPS_DIR / f"change_monsoon_{y}_pre_to_post.tif",
        })
        if y < 2025:
            transitions.append({
                "dataset": "semiannual",
                "season_phase": "recession",
                "season_from": "postmonsoon",
                "year_t": y,
                "year_next": y + 1,
                "label_from": f"postmonsoon_{y}",
                "label_to": f"premonsoon_{y + 1}",
                "transition": f"{y}_post->{y + 1}_pre",
                "input_t": SEMIANNUAL_DIR / f"jamuna_postmonsoon_{y}.tif",
                "mask_t": WATER_MASKS_DIR / f"water_postmonsoon_{y}.tif",
                "mask_next": WATER_MASKS_DIR / f"water_premonsoon_{y + 1}.tif",
                "change_map_out": CHANGE_MAPS_DIR / f"change_recession_{y}_post_to_{y + 1}_pre.tif",
            })
    return transitions


# =============================================================================
# 3. RASTER BAND RESOLUTION & DISTRICT SOURCE
# =============================================================================
def resolve_band_indices(src: rasterio.DatasetReader) -> dict[str, int]:
    """
    Resolve 1-based band indices from raster band descriptions, with fallback
    for 6-band (B2, B3, B4, B8, B11, district_id) and 9-band 2017 schemas.
    """
    desc = tuple(d.strip() if d else "" for d in (src.descriptions or ()))
    if all(name in desc for name in ("B2", "B3", "B4", "B8", "B11")):
        mapping = {name: desc.index(name) + 1 for name in ("B2", "B3", "B4", "B8", "B11")}
        if "district_id" in desc:
            mapping["district_id"] = desc.index("district_id") + 1
        return mapping

    if src.count == 6:
        return {"B2": 1, "B3": 2, "B4": 3, "B8": 4, "B11": 5, "district_id": 6}
    if src.count == 9:
        # Legacy 9-band 2017 schema: B4, B3, B2, B8, B11, NDWI, MNDWI, NDVI, Water
        return {"B4": 1, "B3": 2, "B2": 3, "B8": 4, "B11": 5}

    raise ValueError(f"Unsupported band schema in {src.name}: count={src.count}, descriptions={desc}")


def load_static_district_band() -> np.ndarray:
    """Load the static uint8 district_id raster (values 1..4 inside AOI)."""
    candidates = [
        ANNUAL_DIR / "jamuna_dryseason_2018.tif",
        ANNUAL_DIR / "jamuna_dryseason_2017.tif",
    ]
    for path in candidates:
        if path.exists():
            with rasterio.open(path) as src:
                bmap = resolve_band_indices(src)
                if "district_id" in bmap:
                    return src.read(bmap["district_id"]).astype(np.uint8)
    raise FileNotFoundError("No composite GeoTIFF with a 'district_id' band was found.")


# =============================================================================
# 4. CAUSAL RAINFALL AGGREGATION (STRICTLY <= t)
# =============================================================================
def compute_causal_rainfall_features(
    rainfall_df: pd.DataFrame,
    dataset: str,
    season: str,
    year_t: int,
) -> dict[str, float]:
    """
    Aggregate CHIRPS rainfall covariates strictly up to time t (<= t).

    Temporal windows:
      - annual (dryseason_Y, Jan-Feb of year Y):
          Preceding 12-month hydrologic cycle Mar(Y-1)..Feb(Y) (or Jan-Feb 2017 for Y=2017).
      - semiannual premonsoon_Y (Mar-Apr of year Y):
          Preceding recession/dry period Nov(Y-1)..Mar(Y) (or Jan-Mar 2017 for Y=2017).
      - semiannual postmonsoon_Y (Oct-Nov of year Y):
          Preceding monsoon period Apr(Y)..Oct(Y).
    """
    ym = rainfall_df["year"] * 100 + rainfall_df["month"]
    if dataset == "annual":
        start_ym = 201701 if year_t == 2017 else (year_t - 1) * 100 + 3
        end_ym = year_t * 100 + 2
    elif dataset == "semiannual" and season == "premonsoon":
        start_ym = 201701 if year_t == 2017 else (year_t - 1) * 100 + 11
        end_ym = year_t * 100 + 3
    elif dataset == "semiannual" and season == "postmonsoon":
        start_ym = year_t * 100 + 4
        end_ym = year_t * 100 + 10
    else:
        raise ValueError(f"Unsupported dataset/season: {dataset}/{season}")

    sub = rainfall_df.loc[(ym >= start_ym) & (ym <= end_ym)]
    if sub.empty:
        raise ValueError(f"No rainfall rows found for {dataset}/{season}/{year_t} ({start_ym}..{end_ym})")

    return {
        "total_rain_mm": float(sub["monthly_total_mm"].sum()),
        "max_weekly_7day_mm": float(sub["max_weekly_7day_mm"].max()),
        "max_daily_1day_mm": float(sub["max_daily_1day_mm"].max()),
        "heavy_rain_days_gt20mm": float(sub["heavy_rain_days_gt20mm"].sum()),
    }


# =============================================================================
# 5. SPATIAL, GEOMORPHIC, AND SPECTRAL FEATURE HELPERS
# =============================================================================
def normalized_local_fraction(
    event_mask: np.ndarray,
    valid_mask: np.ndarray,
    size: int,
) -> np.ndarray:
    """
    Compute local mean of a boolean event_mask over a square window of `size`,
    normalized by valid pixel density so nodata (255) boundaries do not bias results.
    Uses overlapped row-strip parallelism for multi-core speedup with identical output.
    """
    h = event_mask.shape[0]
    n_workers = min(8, os.cpu_count() or 4)
    step = (h + n_workers - 1) // n_workers
    pad = size // 2 + 2
    out = np.zeros(event_mask.shape, dtype=np.float32)

    def _run_strip(i: int) -> None:
        r0 = i * step
        r1 = min(h, (i + 1) * step)
        if r0 >= r1:
            return
        pr0 = max(0, r0 - pad)
        pr1 = min(h, r1 + pad)
        num = uniform_filter(
            event_mask[pr0:pr1].astype(np.float32), size=size, mode="constant", cval=0.0
        )
        den = uniform_filter(
            valid_mask[pr0:pr1].astype(np.float32), size=size, mode="constant", cval=0.0
        )
        s0, s1 = r0 - pr0, r1 - pr0
        num_s = num[s0:s1]
        den_s = den[s0:s1]
        res = np.zeros_like(num_s, dtype=np.float32)
        np.divide(num_s, den_s, out=res, where=den_s > EPS)
        out[r0:r1] = res

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_run_strip, range(n_workers)))
    return out


def compute_dist_to_water_m(
    water_mask: np.ndarray,
    max_exact_dist_m: float = CORRIDOR_MAX_DIST_M,
) -> np.ndarray:
    """
    Euclidean distance (in meters) from each pixel to the nearest water pixel (water == 1).
    Uses (water_mask != WATER_WATER) so nodata (255) outside the corridor is never treated as water.
    Parallelized across overlapped row strips (exact for all distances <= max_exact_dist_m).
    """
    non_water = water_mask != WATER_WATER
    h = water_mask.shape[0]
    n_workers = min(8, os.cpu_count() or 4)
    step = (h + n_workers - 1) // n_workers
    pad = int(np.ceil(max_exact_dist_m / PIXEL_RES_M)) + 10
    out = np.empty(water_mask.shape, dtype=np.float32)

    def _run_strip(i: int) -> None:
        r0 = i * step
        r1 = min(h, (i + 1) * step)
        if r0 >= r1:
            return
        pr0 = max(0, r0 - pad)
        pr1 = min(h, r1 + pad)
        dist_px = distance_transform_edt(non_water[pr0:pr1])
        out[r0:r1] = (dist_px[r0 - pr0 : r1 - pr0] * PIXEL_RES_M).astype(np.float32)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_run_strip, range(n_workers)))
    return out


def sample_local_fraction_at_points(
    event_mask: np.ndarray,
    valid_mask: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    size: int,
) -> np.ndarray:
    """
    Compute exact normalized local fraction (event_mask / valid_mask) inside a square
    `size x size` window centered at each (row, col) point without filtering the full raster.
    """
    half = size // 2
    h, w = event_mask.shape
    out = np.zeros(rows.size, dtype=np.float32)
    for idx in range(rows.size):
        r = int(rows[idx])
        c = int(cols[idx])
        r0 = max(0, r - half)
        r1 = min(h, r + half + 1)
        c0 = max(0, c - half)
        c1 = min(w, c + half + 1)
        den = int(np.count_nonzero(valid_mask[r0:r1, c0:c1]))
        if den > 0:
            num = int(np.count_nonzero(event_mask[r0:r1, c0:c1]))
            out[idx] = num / den
    return out


def compute_spectral_features_from_bands(
    b2: np.ndarray,
    b3: np.ndarray,
    b4: np.ndarray,
    b8: np.ndarray,
    b11: np.ndarray,
) -> dict[str, np.ndarray]:
    """Scale Sentinel-2 bands (/ 10000.0) and compute NDWI, MNDWI, NDVI."""
    b2_f = b2.astype(np.float32) / SCALE_FACTOR
    b3_f = b3.astype(np.float32) / SCALE_FACTOR
    b4_f = b4.astype(np.float32) / SCALE_FACTOR
    b8_f = b8.astype(np.float32) / SCALE_FACTOR
    b11_f = b11.astype(np.float32) / SCALE_FACTOR

    ndwi = (b3_f - b8_f) / (b3_f + b8_f + EPS)
    mndwi = (b3_f - b11_f) / (b3_f + b11_f + EPS)
    ndvi = (b8_f - b4_f) / (b8_f + b4_f + EPS)

    return {
        "B2": b2_f,
        "B3": b3_f,
        "B4": b4_f,
        "B8": b8_f,
        "B11": b11_f,
        "NDWI": ndwi.astype(np.float32),
        "MNDWI": mndwi.astype(np.float32),
        "NDVI": ndvi.astype(np.float32),
    }


def iter_row_windows(height: int, width: int, chunk_rows: int = CHUNK_ROWS) -> Iterable[Window]:
    """Yield row-strip rasterio Windows covering the full raster."""
    for row_off in range(0, height, chunk_rows):
        n_rows = min(chunk_rows, height - row_off)
        yield Window(col_off=0, row_off=row_off, width=width, height=n_rows)

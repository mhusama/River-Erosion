"""
Stage 2A (Part 1): Spectral Indices & Adaptive Otsu Water Classification.

Computes NDWI, MNDWI, and NDVI from scaled Sentinel-2 GeoTIFF composites,
determines per-composite adaptive MNDWI Otsu thresholds on valid pixels,
exports LZW-compressed uint8 water masks (1=water, 0=land, 255=nodata),
and logs thresholds and spectral/area statistics to CSV.
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from skimage.filters import threshold_otsu

from config import (
    CHUNK_ROWS,
    EPS,
    NODATA_UINT8,
    PIXEL_AREA_KM2,
    SCALE_FACTOR,
    TABLES_DIR,
    WATER_LAND,
    WATER_WATER,
    ensure_output_dirs,
    get_annual_composites,
    get_semiannual_composites,
    resolve_band_indices,
)


def _iter_row_windows(height: int, width: int, chunk_rows: int = CHUNK_ROWS):
    """Yield row-strip rasterio Windows covering the full raster."""
    for row_off in range(0, height, chunk_rows):
        n_rows = min(chunk_rows, height - row_off)
        yield Window(col_off=0, row_off=row_off, width=width, height=n_rows)


def _compute_indices_chunk(
    b3: np.ndarray,
    b4: np.ndarray,
    b8: np.ndarray,
    b11: np.ndarray,
    nodata_val: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unscale reflectance bands to float32 and compute NDWI, MNDWI, NDVI,
    plus boolean validity mask where not ((B3 <= 0) & (B8 <= 0)).
    """
    valid = ~((b3 <= 0) & (b8 <= 0))
    if nodata_val is not None:
        valid &= (b3 != nodata_val) & (b8 != nodata_val) & (b11 != nodata_val)

    b3_f = b3.astype(np.float32) / SCALE_FACTOR
    b4_f = b4.astype(np.float32) / SCALE_FACTOR
    b8_f = b8.astype(np.float32) / SCALE_FACTOR
    b11_f = b11.astype(np.float32) / SCALE_FACTOR

    ndwi = (b3_f - b8_f) / (b3_f + b8_f + EPS)
    mndwi = (b3_f - b11_f) / (b3_f + b11_f + EPS)
    ndvi = (b8_f - b4_f) / (b8_f + b4_f + EPS)

    return ndwi, mndwi, ndvi, valid


def process_composite(record: dict) -> dict:
    """
    Compute spectral indices, adaptive Otsu threshold on valid MNDWI,
    and write classified binary water mask GeoTIFF for a single composite.
    """
    in_path: Path = record["input_path"]
    out_path: Path = record["water_mask_path"]

    if not in_path.exists():
        raise FileNotFoundError(f"Missing input composite: {in_path}")

    with rasterio.open(in_path) as src:
        band_idx = resolve_band_indices(src)
        height, width = src.height, src.width
        nodata_val = src.nodata

        # Pass 1: Compute NDWI/MNDWI/NDVI chunk-by-chunk, collect valid MNDWI
        # for exact Otsu thresholding, and accumulate spectral index means.
        valid_mndwi_chunks = []
        valid_pixel_count = 0
        ndwi_sum = 0.0
        mndwi_sum = 0.0
        ndvi_sum = 0.0

        for win in _iter_row_windows(height, width):
            b3 = src.read(band_idx["B3"], window=win)
            b4 = src.read(band_idx["B4"], window=win)
            b8 = src.read(band_idx["B8"], window=win)
            b11 = src.read(band_idx["B11"], window=win)

            ndwi, mndwi, ndvi, valid = _compute_indices_chunk(b3, b4, b8, b11, nodata_val)
            n_valid = int(np.count_nonzero(valid))

            if n_valid > 0:
                valid_mndwi_chunks.append(mndwi[valid])
                valid_pixel_count += n_valid
                ndwi_sum += float(ndwi[valid].sum(dtype=np.float64))
                mndwi_sum += float(mndwi[valid].sum(dtype=np.float64))
                ndvi_sum += float(ndvi[valid].sum(dtype=np.float64))

        if valid_pixel_count == 0:
            raise ValueError(f"No valid pixels found in {in_path}")

        valid_mndwi = np.concatenate(valid_mndwi_chunks)
        del valid_mndwi_chunks

        otsu_thresh = float(threshold_otsu(valid_mndwi))
        mndwi_mean = mndwi_sum / valid_pixel_count
        ndwi_mean = ndwi_sum / valid_pixel_count
        ndvi_mean = ndvi_sum / valid_pixel_count

        del valid_mndwi
        gc.collect()

        # Pass 2: Classify MNDWI > otsu_thresh chunk-by-chunk and stream to GeoTIFF
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="uint8",
            count=1,
            nodata=NODATA_UINT8,
            compress="lzw",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )

        water_pixels = 0
        land_pixels = 0

        with rasterio.open(out_path, "w", **profile) as dst:
            dst.set_band_description(1, "water_mask")
            for win in _iter_row_windows(height, width):
                b3 = src.read(band_idx["B3"], window=win)
                b8 = src.read(band_idx["B8"], window=win)
                b11 = src.read(band_idx["B11"], window=win)

                valid = ~((b3 <= 0) & (b8 <= 0))
                if nodata_val is not None:
                    valid &= (b3 != nodata_val) & (b8 != nodata_val) & (b11 != nodata_val)

                b3_f = b3.astype(np.float32) / SCALE_FACTOR
                b11_f = b11.astype(np.float32) / SCALE_FACTOR
                mndwi = (b3_f - b11_f) / (b3_f + b11_f + EPS)

                mask = np.full(mndwi.shape, NODATA_UINT8, dtype=np.uint8)
                is_water = valid & (mndwi > otsu_thresh)
                is_land = valid & (~is_water)

                mask[is_land] = WATER_LAND
                mask[is_water] = WATER_WATER

                water_pixels += int(np.count_nonzero(is_water))
                land_pixels += int(np.count_nonzero(is_land))

                dst.write(mask, 1, window=win)

    gc.collect()

    return {
        "dataset": record["dataset"],
        "season": record["season"],
        "year": record["year"],
        "composite_id": record["composite_id"],
        "input_file": in_path.name,
        "output_mask_file": out_path.name,
        "otsu_mndwi_threshold": round(otsu_thresh, 6),
        "valid_pixels": valid_pixel_count,
        "water_pixels": water_pixels,
        "land_pixels": land_pixels,
        "water_km2": round(water_pixels * PIXEL_AREA_KM2, 4),
        "land_km2": round(land_pixels * PIXEL_AREA_KM2, 4),
        "water_pct": round(100.0 * water_pixels / valid_pixel_count, 4),
        "mean_ndwi": round(ndwi_mean, 6),
        "mean_mndwi": round(mndwi_mean, 6),
        "mean_ndvi": round(ndvi_mean, 6),
    }


def run_water_extraction(datasets: tuple[str, ...] = ("annual", "semiannual")) -> pd.DataFrame:
    """Run Otsu water classification for requested datasets and save summary CSV."""
    ensure_output_dirs()
    records = []
    if "annual" in datasets:
        records.extend(get_annual_composites())
    if "semiannual" in datasets:
        records.extend(get_semiannual_composites())

    summary_rows = []
    total = len(records)
    for idx, rec in enumerate(records, start=1):
        print(f"[Water Extraction {idx}/{total}] Processing {rec['input_path'].name} ...")
        row = process_composite(rec)
        summary_rows.append(row)
        print(
            f"    Otsu MNDWI threshold = {row['otsu_mndwi_threshold']:.4f} | "
            f"Water = {row['water_km2']:.2f} km^2 ({row['water_pct']:.2f}%)"
        )

    df = pd.DataFrame(summary_rows)
    out_csv = TABLES_DIR / "otsu_thresholds_summary.csv"

    # If running a subset, merge with existing summary CSV when present
    if out_csv.exists() and set(datasets) != {"annual", "semiannual"}:
        existing = pd.read_csv(out_csv)
        existing = existing[~existing["dataset"].isin(datasets)]
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(out_csv, index=False)
    print(f"Saved Otsu threshold summary -> {out_csv}")
    return df


if __name__ == "__main__":
    run_water_extraction()

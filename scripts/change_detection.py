"""
Stage 2A (Part 2): Multi-Temporal Riverbank Erosion & Accretion Change Detection.

Compares consecutive binary water masks on mutually valid pixels:
  - 0 (Stable):    unchanged land (0->0) or unchanged water (1->1)
  - 1 (Erosion):   land (0) -> water (1)
  - 2 (Accretion): water (1) -> land (0)
  - 255 (Nodata):  invalid in either composite

Exports LZW-compressed uint8 change-map GeoTIFFs and district/corridor-wide
summary tables in km^2 (1 pixel = 0.0001 km^2).
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from config import (
    ANNUAL_DIR,
    CHANGE_ACCRETION,
    CHANGE_EROSION,
    CHANGE_STABLE,
    CHUNK_ROWS,
    DISTRICT_NAMES,
    NODATA_UINT8,
    PIXEL_AREA_KM2,
    REFERENCE_DISTRICT_TIF,
    TABLES_DIR,
    VALID_DISTRICT_IDS,
    WATER_LAND,
    WATER_WATER,
    ensure_output_dirs,
    get_annual_transitions,
    get_semiannual_transitions,
    resolve_band_indices,
)


def _locate_district_source() -> tuple[Path, int]:
    """Locate a GeoTIFF containing the static district_id band."""
    candidates = [
        REFERENCE_DISTRICT_TIF,
        ANNUAL_DIR / "jamuna_dryseason_2018.tif",
        ANNUAL_DIR / "jamuna_dryseason_2017.tif",
    ]
    for path in candidates:
        if path.exists():
            with rasterio.open(path) as src:
                band_map = resolve_band_indices(src)
                if "district_id" in band_map:
                    return path, band_map["district_id"]
    raise FileNotFoundError("Could not locate any GeoTIFF containing the 'district_id' band.")


def _iter_row_windows(height: int, width: int, chunk_rows: int = CHUNK_ROWS):
    """Yield row-strip rasterio Windows covering the full raster."""
    for row_off in range(0, height, chunk_rows):
        n_rows = min(chunk_rows, height - row_off)
        yield Window(col_off=0, row_off=row_off, width=width, height=n_rows)


def process_transition(
    transition: dict,
    district_tif_path: Path,
    district_band_idx: int,
) -> list[dict]:
    """
    Compute change-map GeoTIFF and per-district + corridor statistics for one pair.
    Reads and writes in row-strip chunks so memory stays minimal.
    """
    mask_from_path: Path = transition["mask_from"]
    mask_to_path: Path = transition["mask_to"]
    out_change_path: Path = transition["change_map_path"]

    if not mask_from_path.exists():
        raise FileNotFoundError(f"Missing start water mask: {mask_from_path}")
    if not mask_to_path.exists():
        raise FileNotFoundError(f"Missing end water mask: {mask_to_path}")

    # Accumulate pixel counts per district_id (1..4) and change class (0, 1, 2)
    counts = {
        dist_id: {CHANGE_STABLE: 0, CHANGE_EROSION: 0, CHANGE_ACCRETION: 0}
        for dist_id in VALID_DISTRICT_IDS
    }

    with (
        rasterio.open(mask_from_path) as src_from,
        rasterio.open(mask_to_path) as src_to,
        rasterio.open(district_tif_path) as src_dist,
    ):
        if (src_from.height, src_from.width) != (src_to.height, src_to.width):
            raise ValueError(f"Dimension mismatch: {mask_from_path} vs {mask_to_path}")
        if src_from.transform != src_to.transform or src_from.crs != src_to.crs:
            raise ValueError(f"Grid/CRS mismatch: {mask_from_path} vs {mask_to_path}")

        height, width = src_from.height, src_from.width
        profile = src_from.profile.copy()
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

        with rasterio.open(out_change_path, "w", **profile) as dst:
            dst.set_band_description(1, "change_class")
            for win in _iter_row_windows(height, width):
                w_from = src_from.read(1, window=win)
                w_to = src_to.read(1, window=win)
                dist = src_dist.read(district_band_idx, window=win)

                mutually_valid = (w_from != NODATA_UINT8) & (w_to != NODATA_UINT8)
                erosion = mutually_valid & (w_from == WATER_LAND) & (w_to == WATER_WATER)
                accretion = mutually_valid & (w_from == WATER_WATER) & (w_to == WATER_LAND)

                change_chunk = np.full(w_from.shape, NODATA_UINT8, dtype=np.uint8)
                change_chunk[mutually_valid] = CHANGE_STABLE
                change_chunk[erosion] = CHANGE_EROSION
                change_chunk[accretion] = CHANGE_ACCRETION

                dst.write(change_chunk, 1, window=win)

                # Tally counts per district using fast vectorized bincount
                aoi_valid = mutually_valid & (dist >= 1) & (dist <= 4)
                if np.any(aoi_valid):
                    encoded = dist[aoi_valid].astype(np.int32) * 4 + change_chunk[aoi_valid].astype(np.int32)
                    bc = np.bincount(encoded, minlength=20)
                    for dist_id in VALID_DISTRICT_IDS:
                        base = dist_id * 4
                        counts[dist_id][CHANGE_STABLE] += int(bc[base + CHANGE_STABLE])
                        counts[dist_id][CHANGE_EROSION] += int(bc[base + CHANGE_EROSION])
                        counts[dist_id][CHANGE_ACCRETION] += int(bc[base + CHANGE_ACCRETION])

    gc.collect()

    rows = []
    corridor_stable = 0
    corridor_erosion = 0
    corridor_accretion = 0

    for dist_id in VALID_DISTRICT_IDS:
        st = counts[dist_id][CHANGE_STABLE]
        er = counts[dist_id][CHANGE_EROSION]
        ac = counts[dist_id][CHANGE_ACCRETION]
        corridor_stable += st
        corridor_erosion += er
        corridor_accretion += ac

        er_km2 = er * PIXEL_AREA_KM2
        ac_km2 = ac * PIXEL_AREA_KM2
        net_km2 = ac_km2 - er_km2  # Positive = net accretion (land gain); negative = net erosion

        rows.append({
            "period_type": transition["period_type"],
            "season_phase": transition["season_phase"],
            "year_from": transition["year_from"],
            "year_to": transition["year_to"],
            "transition": transition["transition"],
            "district_id": dist_id,
            "district_name": DISTRICT_NAMES[dist_id],
            "eroded_km2": round(er_km2, 4),
            "accreted_km2": round(ac_km2, 4),
            "net_change_km2": round(net_km2, 4),
            "eroded_pixels": er,
            "accreted_pixels": ac,
            "stable_pixels": st,
            "valid_aoi_pixels": st + er + ac,
            "change_map_file": out_change_path.name,
        })

    # Corridor-wide total row (sum across the 4 districts)
    corr_er_km2 = corridor_erosion * PIXEL_AREA_KM2
    corr_ac_km2 = corridor_accretion * PIXEL_AREA_KM2
    corr_net_km2 = corr_ac_km2 - corr_er_km2

    rows.append({
        "period_type": transition["period_type"],
        "season_phase": transition["season_phase"],
        "year_from": transition["year_from"],
        "year_to": transition["year_to"],
        "transition": transition["transition"],
        "district_id": 0,
        "district_name": "Corridor_Total",
        "eroded_km2": round(corr_er_km2, 4),
        "accreted_km2": round(corr_ac_km2, 4),
        "net_change_km2": round(corr_net_km2, 4),
        "eroded_pixels": corridor_erosion,
        "accreted_pixels": corridor_accretion,
        "stable_pixels": corridor_stable,
        "valid_aoi_pixels": corridor_stable + corridor_erosion + corridor_accretion,
        "change_map_file": out_change_path.name,
    })

    return rows


def _run_transition_batch(
    transitions: list[dict],
    output_csv: Path,
    district_tif_path: Path,
    district_band_idx: int,
) -> pd.DataFrame:
    """Process a list of transitions and save the resulting summary table."""
    all_rows = []
    total = len(transitions)
    for idx, tr in enumerate(transitions, start=1):
        print(f"[Change Detection {idx}/{total}] {tr['transition']} ({tr['season_phase']}) ...")
        rows = process_transition(tr, district_tif_path, district_band_idx)
        all_rows.extend(rows)

        corridor_row = rows[-1]
        print(
            f"    Corridor: Eroded = {corridor_row['eroded_km2']:.2f} km^2 | "
            f"Accreted = {corridor_row['accreted_km2']:.2f} km^2 | "
            f"Net = {corridor_row['net_change_km2']:+.2f} km^2"
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved summary table -> {output_csv}")
    return df


def run_change_detection(datasets: tuple[str, ...] = ("annual", "semiannual")) -> dict[str, pd.DataFrame]:
    """Run annual and/or semi-annual erosion/accretion change detection."""
    ensure_output_dirs()
    district_tif_path, district_band_idx = _locate_district_source()
    print(f"Using static district_id band ({district_band_idx}) from: {district_tif_path.name}")

    results = {}
    if "annual" in datasets:
        annual_transitions = get_annual_transitions()
        annual_csv = TABLES_DIR / "annual_district_erosion_accretion.csv"
        results["annual"] = _run_transition_batch(
            annual_transitions, annual_csv, district_tif_path, district_band_idx
        )

    if "semiannual" in datasets:
        semiannual_transitions = get_semiannual_transitions()
        semiannual_csv = TABLES_DIR / "semiannual_district_erosion_accretion.csv"
        results["semiannual"] = _run_transition_batch(
            semiannual_transitions, semiannual_csv, district_tif_path, district_band_idx
        )

    return results


if __name__ == "__main__":
    run_change_detection()

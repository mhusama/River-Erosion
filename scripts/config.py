"""
Configuration and dataset discovery for Stage 2A:
Water Extraction & Multi-Temporal Erosion/Accretion Change Detection.

Study area: Jamuna River 5 km buffer corridor (Kurigram, Gaibandha, Jamalpur, Sirajganj)
CRS / Resolution: EPSG:32645, 10 m x 10 m (1 pixel = 0.0001 km^2)
"""

from pathlib import Path

# =============================================================================
# 1. INPUT & OUTPUT PATHS (Configure here if directory layout changes)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNUAL_DIR = PROJECT_ROOT / "Annual Dataset"
SEMIANNUAL_DIR = PROJECT_ROOT / "Semi Annual Dataset"

# Fallback reference raster for static district_id if an older 9-band 2017 TIF is used
REFERENCE_DISTRICT_TIF = ANNUAL_DIR / "jamuna_dryseason_2018.tif"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
WATER_MASKS_DIR = OUTPUT_DIR / "water_masks"
CHANGE_MAPS_DIR = OUTPUT_DIR / "change_maps"
TABLES_DIR = OUTPUT_DIR / "tables"

# =============================================================================
# 2. STUDY PARAMETERS & CONSTANTS
# =============================================================================
YEARS = list(range(2017, 2026))  # 2017..2025

SCALE_FACTOR = 10000.0
EPS = 1e-6
PIXEL_AREA_KM2 = 0.0001  # 10 m x 10 m = 100 m^2 = 0.0001 km^2

NODATA_UINT8 = 255
WATER_LAND = 0
WATER_WATER = 1

CHANGE_STABLE = 0
CHANGE_EROSION = 1    # Land (0) -> Water (1)
CHANGE_ACCRETION = 2  # Water (1) -> Land (0)

# Processing chunk size (multiple of 256 for aligned tiled GeoTIFF writes)
CHUNK_ROWS = 2048

DISTRICT_NAMES = {
    1: "Kurigram",
    2: "Gaibandha",
    3: "Jamalpur",
    4: "Sirajganj",
}
VALID_DISTRICT_IDS = tuple(sorted(DISTRICT_NAMES.keys()))


def ensure_output_dirs() -> None:
    """Create output directories if they do not already exist."""
    WATER_MASKS_DIR.mkdir(parents=True, exist_ok=True)
    CHANGE_MAPS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def get_annual_composites() -> list[dict]:
    """Return ordered metadata records for Annual Dry-Season composites (2017-2025)."""
    records = []
    for year in YEARS:
        tif_path = ANNUAL_DIR / f"jamuna_dryseason_{year}.tif"
        records.append({
            "dataset": "annual",
            "season": "dryseason",
            "year": year,
            "composite_id": f"dryseason_{year}",
            "input_path": tif_path,
            "water_mask_path": WATER_MASKS_DIR / f"water_dryseason_{year}.tif",
        })
    return records


def get_semiannual_composites() -> list[dict]:
    """Return chronologically ordered metadata for Semi-Annual composites (2017-2025)."""
    records = []
    for year in YEARS:
        for season in ("premonsoon", "postmonsoon"):
            tif_path = SEMIANNUAL_DIR / f"jamuna_{season}_{year}.tif"
            records.append({
                "dataset": "semiannual",
                "season": season,
                "year": year,
                "composite_id": f"{season}_{year}",
                "input_path": tif_path,
                "water_mask_path": WATER_MASKS_DIR / f"water_{season}_{year}.tif",
            })
    return records


def get_annual_transitions() -> list[dict]:
    """Return consecutive annual dry-season transition pairs (2017->2018 .. 2024->2025)."""
    transitions = []
    for y_start in range(2017, 2025):
        y_end = y_start + 1
        transitions.append({
            "period_type": "annual",
            "season_phase": "annual_dryseason",
            "year_from": y_start,
            "year_to": y_end,
            "label_from": f"dryseason_{y_start}",
            "label_to": f"dryseason_{y_end}",
            "transition": f"{y_start}->{y_end}",
            "mask_from": WATER_MASKS_DIR / f"water_dryseason_{y_start}.tif",
            "mask_to": WATER_MASKS_DIR / f"water_dryseason_{y_end}.tif",
            "change_map_path": CHANGE_MAPS_DIR / f"change_annual_{y_start}_{y_end}.tif",
        })
    return transitions


def get_semiannual_transitions() -> list[dict]:
    """
    Return chronological semi-annual transitions:
      - Monsoon: premonsoon_Y -> postmonsoon_Y (2017..2025)
      - Recession/Dry: postmonsoon_Y -> premonsoon_{Y+1} (2017..2024)
    """
    transitions = []
    for y in range(2017, 2026):
        transitions.append({
            "period_type": "semiannual",
            "season_phase": "monsoon",
            "year_from": y,
            "year_to": y,
            "label_from": f"premonsoon_{y}",
            "label_to": f"postmonsoon_{y}",
            "transition": f"{y}_pre->{y}_post",
            "mask_from": WATER_MASKS_DIR / f"water_premonsoon_{y}.tif",
            "mask_to": WATER_MASKS_DIR / f"water_postmonsoon_{y}.tif",
            "change_map_path": CHANGE_MAPS_DIR / f"change_monsoon_{y}_pre_to_post.tif",
        })
        if y < 2025:
            transitions.append({
                "period_type": "semiannual",
                "season_phase": "recession",
                "year_from": y,
                "year_to": y + 1,
                "label_from": f"postmonsoon_{y}",
                "label_to": f"premonsoon_{y + 1}",
                "transition": f"{y}_post->{y + 1}_pre",
                "mask_from": WATER_MASKS_DIR / f"water_postmonsoon_{y}.tif",
                "mask_to": WATER_MASKS_DIR / f"water_premonsoon_{y + 1}.tif",
                "change_map_path": CHANGE_MAPS_DIR / f"change_recession_{y}_post_to_{y + 1}_pre.tif",
            })
    return transitions


def resolve_band_indices(src) -> dict[str, int]:
    """
    Resolve 1-based band indices from raster band descriptions, with fallback
    for 6-band (B2, B3, B4, B8, B11, district_id) and 9-band 2017 schemas.
    """
    desc = tuple(d.strip() if d else "" for d in (src.descriptions or ()))
    if all(name in desc for name in ("B3", "B4", "B8", "B11")):
        mapping = {name: desc.index(name) + 1 for name in ("B2", "B3", "B4", "B8", "B11") if name in desc}
        if "district_id" in desc:
            mapping["district_id"] = desc.index("district_id") + 1
        return mapping

    if src.count == 6:
        return {"B2": 1, "B3": 2, "B4": 3, "B8": 4, "B11": 5, "district_id": 6}
    if src.count == 9:
        # Legacy 2017 schema: B4, B3, B2, B8, B11, NDWI, MNDWI, NDVI, Water
        return {"B4": 1, "B3": 2, "B2": 3, "B8": 4, "B11": 5}

    raise ValueError(f"Unsupported band schema in {src.name}: count={src.count}, descriptions={desc}")

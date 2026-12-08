"""
Entry-point runner for Stage 2A:
  1. Spectral Indices & Adaptive Otsu Water Classification
  2. Multi-Temporal Erosion & Accretion Change Detection

Usage:
  python scripts/run_stage2a.py
  python scripts/run_stage2a.py --datasets annual
  python scripts/run_stage2a.py --datasets semiannual --skip-water
"""

import argparse
import time

from change_detection import run_change_detection
from water_extraction import run_water_extraction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2A: Jamuna River Water Extraction & Erosion/Accretion Change Detection"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["annual", "semiannual"],
        default=["annual", "semiannual"],
        help="Which dataset(s) to process (default: annual semiannual).",
    )
    parser.add_argument(
        "--skip-water",
        action="store_true",
        help="Skip water extraction if water masks already exist.",
    )
    parser.add_argument(
        "--skip-change",
        action="store_true",
        help="Skip change detection and only generate water masks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = tuple(dict.fromkeys(args.datasets))
    t0 = time.perf_counter()

    if not args.skip_water:
        print("=== Stage 2A.1: Water Extraction (Otsu MNDWI) ===")
        run_water_extraction(datasets=datasets)

    if not args.skip_change:
        print("\n=== Stage 2A.2: Erosion & Accretion Change Detection ===")
        run_change_detection(datasets=datasets)

    elapsed = time.perf_counter() - t0
    print(f"\nStage 2A completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()

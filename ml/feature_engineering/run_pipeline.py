"""
Feature engineering pipeline runner — runs all 4 steps in sequence for a date range.

Steps:
    1. compute_currents  — SSH → geostrophic U/V
    2. interpolate_sparse — Argo/Spray → gridded temp/salinity (IDW)
    3. build_graph        — sensor observations → PyG Data object
    4. build_targets      — CalCOFI DO → 72h labels attached to graph

Usage:
    python run_pipeline.py --date 2024-01-15 --days 7
    python run_pipeline.py --date 2024-01-15 --local   # local ./data/ mode
"""
import argparse
from datetime import date, timedelta

from compute_currents import process_day as compute_currents
from interpolate_sparse import process_day as interpolate_sparse
from build_graph import process_day as build_graph
from build_targets import process_day as build_targets


def run_all(target_date: date, local: bool = False):
    print(f"\n{'='*60}")
    print(f"Feature engineering pipeline: {target_date}")
    print(f"{'='*60}")

    # Step 1 — Currents (must run before graph)
    print("\n[Step 1/4] Computing geostrophic currents...")
    try:
        compute_currents(target_date, local=local)
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    # Step 2 — Spatial interpolation (independent of currents)
    print("\n[Step 2/4] IDW interpolation of Argo/Spray...")
    try:
        interpolate_sparse(target_date, local=local)
    except Exception as e:
        print(f"  SKIP: {e}")

    # Step 3 — Build graph (needs currents)
    print("\n[Step 3/4] Building PyTorch Geometric graph...")
    try:
        result = build_graph(target_date, local=local)
        if result["nodes"] == 0:
            print("  No graph produced — skipping targets step.")
            return
    except Exception as e:
        print(f"  ERROR: {e}")
        return

    # Step 4 — Build targets (needs graph, uses CalCOFI from T+3)
    print("\n[Step 4/4] Attaching 72h DO labels...")
    # build_targets operates on input_date = target_date - 3 days
    # so that the labels land on target_date
    label_input_date = target_date - timedelta(days=3)
    try:
        build_targets(label_input_date, local=local)
    except Exception as e:
        print(f"  ERROR: {e}")

    print(f"\n Done: {target_date}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today() - timedelta(days=1)),
                        help="End date to process (YYYY-MM-DD). Default: yesterday.")
    parser.add_argument("--days", type=int, default=1,
                        help="Number of days to process going back from --date.")
    parser.add_argument("--local", action="store_true",
                        help="Use local ./data/ instead of S3.")
    args = parser.parse_args()

    start = date.fromisoformat(args.date)
    for i in range(args.days):
        d = start - timedelta(days=i)
        run_all(d, local=args.local)


if __name__ == "__main__":
    main()

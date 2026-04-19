"""
Phase 3b — Spatial IDW interpolation for Argo/Spray point observations.

Reads point observations from:
    s3://3sharks1blue-features/source=argo/
    s3://3sharks1blue-features/source=spray/

For each day: applies Inverse Distance Weighting (IDW, power=2) to grid
temperature and salinity onto the same SSH grid resolution (HYCOM GoM grid).

IDW formula:  z(x) = Σ(w_i * z_i) / Σ(w_i),   w_i = 1 / d_i^p

Output: gridded temp/salinity Parquet to:
    s3://3sharks1blue-features/derived/interpolated/

Usage:
    python interpolate_sparse.py [--date YYYY-MM-DD] [--local]
"""
import argparse
import io
import json
import os
from datetime import date, timedelta
from typing import Optional

import boto3
import numpy as np
import pandas as pd

FEATURES_BUCKET = "3sharks1blue-features"
INTERP_PREFIX = "derived/interpolated"

# HYCOM GoM grid bounds (matches ingest_ssh)
LAT_MIN, LAT_MAX, LAT_STEP = 18.0, 31.0, 0.04
LON_MIN, LON_MAX, LON_STEP = -98.0, -80.0, 0.04
IDW_POWER = 2
MAX_INFLUENCE_KM = 300.0  # ignore observations farther than this


def _make_grid():
    lats = np.arange(LAT_MIN, LAT_MAX + LAT_STEP / 2, LAT_STEP)
    lons = np.arange(LON_MIN, LON_MAX + LON_STEP / 2, LON_STEP)
    return lats, lons


def _haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance (km). All inputs in degrees."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def idw_interpolate(
    obs_lat: np.ndarray,
    obs_lon: np.ndarray,
    obs_values: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    power: float = IDW_POWER,
    max_dist_km: float = MAX_INFLUENCE_KM,
) -> np.ndarray:
    """
    IDW interpolation from scattered observations onto a regular grid.

    Returns:
        grid (n_lat, n_lon) of interpolated values; NaN where no obs within max_dist_km.
    """
    n_lat, n_lon = len(grid_lats), len(grid_lons)
    result = np.full((n_lat, n_lon), np.nan)

    # Build grid coordinate arrays
    glon_2d, glat_2d = np.meshgrid(grid_lons, grid_lats)  # both (n_lat, n_lon)

    for k, (olat, olon, oval) in enumerate(zip(obs_lat, obs_lon, obs_values)):
        if np.isnan(oval):
            continue
        dist = _haversine_km(glat_2d, glon_2d, olat, olon)  # (n_lat, n_lon)
        mask = dist <= max_dist_km

        # Avoid division by zero at exact observation location
        dist_safe = np.where(dist == 0, 1e-9, dist)
        w = np.where(mask, 1.0 / dist_safe**power, 0.0)

        # Accumulate weighted sum and weight sum
        if k == 0:
            w_sum = np.zeros((n_lat, n_lon))
            wz_sum = np.zeros((n_lat, n_lon))
        w_sum += w
        wz_sum += w * oval

    if "w_sum" not in dir():
        return result  # no observations at all

    valid = w_sum > 0
    result[valid] = wz_sum[valid] / w_sum[valid]
    return result


def _load_source_parquet(s3_client, source: str, y: int, m: int, d: int) -> pd.DataFrame:
    prefix = f"source={source}/year={y}/month={m}/day={d}/"
    paginator = s3_client.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=FEATURES_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                keys.append(obj["Key"])
    if not keys:
        return pd.DataFrame()
    frames = []
    for key in keys:
        resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=key)
        frames.append(pd.read_parquet(io.BytesIO(resp["Body"].read())))
    return pd.concat(frames, ignore_index=True)


def _load_source_local(source: str, y: int, m: int, d: int) -> pd.DataFrame:
    import glob
    path = f"./data/source={source}/year={y}/month={m}/day={d}/*.parquet"
    files = glob.glob(path)
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def process_day(target_date: date, local: bool = False) -> dict:
    y, m, d = target_date.year, target_date.month, target_date.day
    s3_client = None if local else boto3.client("s3")
    lats, lons = _make_grid()

    # Load Argo + Spray observations
    frames = []
    for source in ("argo", "spray"):
        if local:
            df = _load_source_local(source, y, m, d)
        else:
            df = _load_source_parquet(s3_client, source, y, m, d)
        if not df.empty:
            frames.append(df)

    if not frames:
        print(f"[interpolate_sparse] No Argo/Spray data for {target_date}, skipping.")
        return {"date": str(target_date), "records": 0}

    obs = pd.concat(frames, ignore_index=True)
    obs = obs.dropna(subset=["lat", "lon"])
    print(f"[interpolate_sparse] {len(obs)} observations for {target_date}")

    rows = []
    for variable, col in [("temperature_c", "temperature_c"), ("salinity_psu", "salinity_psu")]:
        if col not in obs.columns:
            continue
        valid = obs.dropna(subset=[col])
        if valid.empty:
            continue

        grid = idw_interpolate(
            valid["lat"].values,
            valid["lon"].values,
            valid[col].values,
            lats,
            lons,
        )

        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                val = grid[i, j]
                if not np.isnan(val):
                    rows.append({
                        "date": str(target_date),
                        "lat": lat,
                        "lon": lon,
                        "variable": variable,
                        "value": float(val),
                        "year": y,
                        "month": m,
                        "day": d,
                    })

    if not rows:
        print(f"  No interpolated values produced.")
        return {"date": str(target_date), "records": 0}

    out_df = pd.DataFrame(rows)
    out_key = f"{INTERP_PREFIX}/year={y}/month={m}/day={d}/interp_{target_date}.parquet"
    buf = io.BytesIO()
    out_df.to_parquet(buf, index=False)
    buf.seek(0)

    if local:
        import pathlib
        local_path = f"./data/{out_key}"
        pathlib.Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(buf.read())
        print(f"  Saved locally: {local_path}")
    else:
        s3_client.put_object(
            Bucket=FEATURES_BUCKET,
            Key=out_key,
            Body=buf.read(),
            ContentType="application/octet-stream",
        )
        print(f"  Saved: s3://{FEATURES_BUCKET}/{out_key}")

    stats = {
        "date": str(target_date),
        "obs_count": len(obs),
        "records": len(out_df),
        "variables": out_df["variable"].unique().tolist(),
    }
    print(f"  Stats: {json.dumps(stats)}")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today() - timedelta(days=1)))
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()

    start = date.fromisoformat(args.date)
    for i in range(args.days):
        d = start - timedelta(days=i)
        try:
            process_day(d, local=args.local)
        except Exception as e:
            print(f"  ERROR {d}: {e}")


if __name__ == "__main__":
    main()

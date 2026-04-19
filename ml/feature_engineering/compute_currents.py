"""
Phase 3a — Geostrophic current computation from SSH.

Reads SSH Parquet from s3://3sharks1blue-features/source=hycom/,
applies finite-difference geostrophic equations:
    u = -(g/f) * d(eta)/dy
    v =  (g/f) * d(eta)/dx
    f = 2 * omega * sin(lat)   [Coriolis parameter]

Outputs U/V current velocity fields to:
    s3://3sharks1blue-features/derived/currents/

Usage:
    python compute_currents.py [--date YYYY-MM-DD] [--local]
    --local  : read/write local ./data/ instead of S3 (for testing)
"""
import argparse
import io
import json
import os
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd

# ── Physical constants ────────────────────────────────────────────────────────
G = 9.81          # m/s²
OMEGA = 7.2921e-5  # Earth rotation rate, rad/s

FEATURES_BUCKET = "3sharks1blue-features"
SSH_PREFIX = "source=hycom"
CURRENTS_PREFIX = "derived/currents"


def coriolis(lat_deg: np.ndarray) -> np.ndarray:
    """Compute Coriolis parameter f = 2*omega*sin(lat)."""
    return 2.0 * OMEGA * np.sin(np.radians(lat_deg))


def geostrophic_currents(
    ssh: np.ndarray, lats: np.ndarray, lons: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute geostrophic U/V from SSH grid.

    Args:
        ssh:  2D array (n_lat, n_lon), sea surface height in metres.
        lats: 1D array of latitudes  (degrees N), length n_lat.
        lons: 1D array of longitudes (degrees E), length n_lon.

    Returns:
        u: 2D array (n_lat, n_lon) — eastward velocity  (m/s)
        v: 2D array (n_lat, n_lon) — northward velocity (m/s)

    Boundary rows/columns are set to NaN (no centred difference possible).
    """
    n_lat, n_lon = ssh.shape

    # Distances between grid cells (metres)
    # dlat: degrees → metres (~111,320 m/°)
    dlat_m = np.diff(lats) * 111320.0                           # shape (n_lat-1,)
    # dlon: depends on latitude
    dlon_m = np.diff(lons)[np.newaxis, :] * 111320.0 * np.cos(np.radians(lats[:, np.newaxis]))
    # dlon_m shape: (n_lat, n_lon-1)

    f = coriolis(lats)  # shape (n_lat,)

    u = np.full_like(ssh, np.nan)
    v = np.full_like(ssh, np.nan)

    # d(eta)/dy via centred finite difference (lat direction = y)
    # u = -(g/f) * d(eta)/dy
    for i in range(1, n_lat - 1):
        dy = (dlat_m[i - 1] + dlat_m[i]) / 2.0  # average spacing (centred)
        deta_dy = (ssh[i + 1, :] - ssh[i - 1, :]) / (2.0 * dy)
        fi = f[i]
        # Avoid division by zero near equator (|lat| < 5°)
        if abs(fi) < 1e-10:
            continue
        u[i, :] = -(G / fi) * deta_dy

    # d(eta)/dx via centred finite difference (lon direction = x)
    # v = (g/f) * d(eta)/dx
    for j in range(1, n_lon - 1):
        dx_col = (dlon_m[:, j - 1] + dlon_m[:, j]) / 2.0  # shape (n_lat,)
        deta_dx = (ssh[:, j + 1] - ssh[:, j - 1]) / 2.0
        with np.errstate(invalid="ignore", divide="ignore"):
            v[:, j] = (G / f) * (deta_dx / dx_col)

    return u, v


def _load_ssh_parquet_s3(s3_client, year: int, month: int, day: int) -> pd.DataFrame:
    prefix = f"{SSH_PREFIX}/year={year}/month={month}/day={day}/"
    paginator = s3_client.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=FEATURES_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                keys.append(obj["Key"])
    if not keys:
        raise FileNotFoundError(f"No SSH Parquet found under s3://{FEATURES_BUCKET}/{prefix}")

    frames = []
    for key in keys:
        resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=key)
        frames.append(pd.read_parquet(io.BytesIO(resp["Body"].read())))
    return pd.concat(frames, ignore_index=True)


def _load_ssh_parquet_local(year: int, month: int, day: int) -> pd.DataFrame:
    path = f"./data/source=hycom/year={year}/month={month}/day={day}/"
    import glob
    files = glob.glob(path + "*.parquet")
    if not files:
        raise FileNotFoundError(f"No SSH Parquet found at {path}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def process_day(target_date: date, local: bool = False) -> dict:
    """
    Compute geostrophic currents for a single day.

    Returns a summary dict with stats.
    """
    y, m, d = target_date.year, target_date.month, target_date.day
    s3_client = None if local else boto3.client("s3")

    print(f"[compute_currents] Loading SSH for {target_date}...")
    if local:
        df = _load_ssh_parquet_local(y, m, d)
    else:
        df = _load_ssh_parquet_s3(s3_client, y, m, d)

    # SSH Parquet has columns: lat, lon, ssh_m (plus metadata)
    # Pivot into 2D grid
    df = df.dropna(subset=["lat", "lon", "ssh_m"]).copy()
    lats = np.sort(df["lat"].unique())
    lons = np.sort(df["lon"].unique())

    n_lat, n_lon = len(lats), len(lons)
    ssh_grid = np.full((n_lat, n_lon), np.nan)

    lat_idx = {v: i for i, v in enumerate(lats)}
    lon_idx = {v: i for i, v in enumerate(lons)}
    for _, row in df.iterrows():
        i = lat_idx[row["lat"]]
        j = lon_idx[row["lon"]]
        ssh_grid[i, j] = row["ssh_m"]

    print(f"  Grid shape: {ssh_grid.shape}, NaN fraction: {np.isnan(ssh_grid).mean():.2%}")

    u, v = geostrophic_currents(ssh_grid, lats, lons)

    # Build output DataFrame
    rows = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            if not (np.isnan(u[i, j]) and np.isnan(v[i, j])):
                rows.append({
                    "date": str(target_date),
                    "lat": lat,
                    "lon": lon,
                    "u_ms": float(u[i, j]) if not np.isnan(u[i, j]) else None,
                    "v_ms": float(v[i, j]) if not np.isnan(v[i, j]) else None,
                    "speed_ms": float(np.sqrt(u[i, j]**2 + v[i, j]**2))
                        if not (np.isnan(u[i, j]) or np.isnan(v[i, j])) else None,
                    "year": y,
                    "month": m,
                    "day": d,
                })
    out_df = pd.DataFrame(rows)

    out_key = f"{CURRENTS_PREFIX}/year={y}/month={m}/day={d}/currents_{target_date}.parquet"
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
        "grid_shape": [n_lat, n_lon],
        "records": len(out_df),
        "u_mean_ms": float(np.nanmean(u)),
        "v_mean_ms": float(np.nanmean(v)),
        "speed_max_ms": float(np.nanmax(np.sqrt(u**2 + v**2))),
    }
    print(f"  Stats: {json.dumps(stats)}")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today() - timedelta(days=1)),
                        help="Date to process (YYYY-MM-DD). Default: yesterday.")
    parser.add_argument("--days", type=int, default=1,
                        help="Number of days to process going back from --date.")
    parser.add_argument("--local", action="store_true",
                        help="Use local ./data/ instead of S3.")
    args = parser.parse_args()

    start = date.fromisoformat(args.date)
    for i in range(args.days):
        d = start - timedelta(days=i)
        try:
            process_day(d, local=args.local)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")


if __name__ == "__main__":
    main()

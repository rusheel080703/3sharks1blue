"""
Historical backfill — pulls Argo + CCE data for past N days and runs the
full pipeline (ingest → normalize → ETL → feature engineering) per day.

This generates enough daily graph snapshots for the ST-GCN training window.

Usage:
    source .venv/bin/activate
    python run_backfill.py --days 30
"""
import argparse
import importlib.util
import io
import json
import os
import sys
import traceback
from datetime import datetime, date, timedelta, timezone

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

# Pre-import pipeline modules once (avoid subprocess overhead per day)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml", "feature_engineering"))
import build_graph as _bg
import build_targets as _bt

os.environ.setdefault("RAW_BUCKET_NAME", "3sharks1blue-raw")
os.environ.setdefault("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")
os.environ.setdefault("FEATURES_BUCKET_NAME", "3sharks1blue-features")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

RAW_BUCKET       = "3sharks1blue-raw"
PROCESSED_BUCKET = "3sharks1blue-processed"
FEATURES_BUCKET  = "3sharks1blue-features"

s3 = boto3.client("s3", region_name="us-east-1")

ERDDAP_BASE = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json"
CCE_FIELDS = "time,latitude,longitude,pres,temp,psal,doxy,chla,nitrate"
LAT_MIN, LAT_MAX = 18.0, 50.0
LON_MIN, LON_MAX = -130.0, -80.0

MEASUREMENT_COLS = [
    "temperature_c", "salinity_psu", "sla_m", "ssh_m",
    "dissolved_oxygen_umol_kg", "chlorophyll_ug_l", "pressure_dbar",
    "current_u_ms", "current_v_ms", "nitrate_umol_kg", "nitrate_umol_l", "ph",
]


def _s3_key_exists(bucket, key):
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def ingest_day(day: datetime) -> list[dict]:
    """Fetch Argo+CCE data for a 24h window ending at `day`."""
    since = (day - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
    until = day.strftime("%Y-%m-%dT%H:%M:%SZ")

    url = (
        f"{ERDDAP_BASE}?{CCE_FIELDS}"
        f"&latitude%3E={LAT_MIN}&latitude%3C={LAT_MAX}"
        f"&longitude%3E={LON_MIN}&longitude%3C={LON_MAX}"
        f"&time%3E={since}&time%3C={until}"
    )
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        rows = data["table"]["rows"]
        col_names = data["table"]["columnNames"]
        records = []
        for row in rows:
            r = dict(zip(col_names, row))
            records.append({
                "source": "cce",
                "timestamp": r.get("time"),
                "location": {
                    "lat": r.get("latitude"),
                    "lon": r.get("longitude"),
                    "depth_m": r.get("pres"),
                },
                "measurements": {
                    "temperature_c": r.get("temp"),
                    "salinity_psu": r.get("psal"),
                    "dissolved_oxygen_umol_kg": r.get("doxy"),
                    "chlorophyll_ug_l": r.get("chla"),
                    "nitrate_umol_kg": r.get("nitrate"),
                },
                "quality_flags": {},
                "metadata": {"platform": "argo_float", "region": "cce"},
            })
        return records
    except Exception as e:
        print(f"    ERDDAP error: {e}")
        return []


def store_raw(records: list[dict], day: datetime) -> str:
    key = f"cce-moorings/{day.strftime('%Y/%m/%d')}/cce_{day.strftime('%Y%m%dT%H%M%S')}_backfill.jsonl"
    body = "\n".join(json.dumps(r) for r in records)
    s3.put_object(Bucket=RAW_BUCKET, Key=key, Body=body.encode(), ContentType="application/x-ndjson")
    return key


def normalize_and_etl(records: list[dict], day: datetime) -> pd.DataFrame:
    """Flatten records directly to a DataFrame (skip writing intermediate files)."""
    rows = []
    for r in records:
        loc  = r.get("location") or {}
        meas = r.get("measurements") or {}
        ts   = r.get("timestamp")
        rows.append({
            "source":    r.get("source", "cce"),
            "timestamp": ts,
            "lat":       loc.get("lat"),
            "lon":       loc.get("lon"),
            "depth_m":   loc.get("depth_m"),
            "temperature_c":            meas.get("temperature_c"),
            "salinity_psu":             meas.get("salinity_psu"),
            "dissolved_oxygen_umol_kg": meas.get("dissolved_oxygen_umol_kg"),
            "chlorophyll_ug_l":         meas.get("chlorophyll_ug_l"),
            "nitrate_umol_kg":          meas.get("nitrate_umol_kg"),
            "sla_m": None, "ssh_m": None,
            "pressure_dbar": loc.get("depth_m"),
            "current_u_ms": None, "current_v_ms": None, "ph": None,
        })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    meas_present = [c for c in MEASUREMENT_COLS if c in df.columns]
    all_null = df[meas_present].isnull().all(axis=1)
    df = df[~all_null & df["timestamp"].notna()].copy()
    df["year"]  = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day"]   = df["timestamp"].dt.day
    return df


def write_parquet(df: pd.DataFrame, source: str, day: datetime) -> str:
    df = df.copy()
    df["year"]  = day.year
    df["month"] = day.month
    df["day"]   = day.day
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    buf.seek(0)
    key = (
        f"source={source}/year={day.year}/month={day.month}/day={day.day}/"
        f"{source}_{day.strftime('%Y%m%d')}.parquet"
    )
    s3.put_object(Bucket=FEATURES_BUCKET, Key=key, Body=buf.getvalue(),
                  ContentType="application/octet-stream")
    return key


def run_feature_engineering(date_str: str) -> bool:
    """Build graph for one date in-process (no subprocess overhead)."""
    try:
        target = date.fromisoformat(date_str)
        result = _bg.process_day(target, local=False)
        print(f"    Graph: {result['nodes']} nodes, {result['edges']} edges")
        # Attach labels if prior graph exists
        try:
            _bt.process_day(target, local=False)
        except Exception:
            pass
        return result["nodes"] > 0
    except Exception as e:
        print(f"    ERROR in build_graph: {e}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30, help="Days to backfill")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip dates that already have a graph in S3")
    args = parser.parse_args()

    now = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    dates = [now - timedelta(days=i) for i in range(args.days, 0, -1)]

    print(f"\n3sharks1blue — Historical Backfill")
    print(f"Backfilling {args.days} days: {dates[0].date()} → {dates[-1].date()}")
    print(f"Bucket: {FEATURES_BUCKET}\n")

    ok, skipped, failed = 0, 0, 0

    for day in dates:
        date_str = day.strftime("%Y-%m-%d")
        graph_key = f"graphs/year={day.year}/month={day.month}/day={day.day}/graph_{date_str}.pt"

        if args.skip_existing and _s3_key_exists(FEATURES_BUCKET, graph_key):
            print(f"  {date_str}  SKIP (graph already exists)")
            skipped += 1
            continue

        print(f"  {date_str}  fetching...", end="", flush=True)
        records = ingest_day(day)

        if not records:
            print(f"  no data")
            failed += 1
            continue

        print(f"  {len(records)} records", end="", flush=True)

        # Store raw
        try:
            raw_key = store_raw(records, day)
        except Exception as e:
            print(f"  raw S3 error: {e}")
            failed += 1
            continue

        # Normalize + ETL → Parquet in features bucket
        try:
            df = normalize_and_etl(records, day)
            if df.empty:
                print(f"  no valid records after normalize")
                failed += 1
                continue
            pq_key = write_parquet(df, "cce", day)
            print(f"  → parquet ({len(df)} rows)")
        except Exception as e:
            print(f"  ETL error: {e}")
            traceback.print_exc()
            failed += 1
            continue

        # Feature engineering (builds graph .pt)
        print(f"    building graph...", end="", flush=True)
        success = run_feature_engineering(date_str)
        if success:
            print(f"  graph saved")
            ok += 1
        else:
            print(f"  feature engineering failed")
            failed += 1

    print(f"\n{'='*60}")
    print(f"  BACKFILL SUMMARY")
    print(f"{'='*60}")
    print(f"  OK      : {ok}")
    print(f"  Skipped : {skipped}")
    print(f"  Failed  : {failed}")
    print(f"\n  Graphs → s3://{FEATURES_BUCKET}/graphs/")
    print()

"""
Local ETL — replaces the AWS Glue job for local runs.

Reads normalized JSONL from s3://3sharks1blue-processed/normalized/,
flattens nested schema, writes Parquet to s3://3sharks1blue-features/
partitioned by source/year/month/day.

Usage:
    source .venv/bin/activate
    python run_etl.py
"""
import io
import os
from datetime import datetime, timezone

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROCESSED_BUCKET = os.environ.get("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")
FEATURES_BUCKET  = os.environ.get("FEATURES_BUCKET_NAME",  "3sharks1blue-features")
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

s3 = boto3.client("s3", region_name=REGION)

MEASUREMENT_COLS = [
    "temperature_c", "salinity_psu", "sla_m", "ssh_m",
    "dissolved_oxygen_umol_kg", "chlorophyll_ug_l", "pressure_dbar",
    "current_u_ms", "current_v_ms", "nitrate_umol_kg", "nitrate_umol_l", "ph",
]


def list_normalized_keys() -> list[str]:
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=PROCESSED_BUCKET, Prefix="normalized/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".jsonl"):
                keys.append(obj["Key"])
    return keys


def read_jsonl_from_s3(key: str) -> pd.DataFrame:
    obj = s3.get_object(Bucket=PROCESSED_BUCKET, Key=key)
    lines = obj["Body"].read().decode().splitlines()
    import json
    records = [json.loads(l) for l in lines if l.strip()]
    return pd.DataFrame(records)


def flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten nested location + measurements dicts into columns."""
    rows = []
    for _, row in df.iterrows():
        loc  = row.get("location")   or {}
        meas = row.get("measurements") or {}
        meta = row.get("metadata")   or {}
        flat = {
            "source":    row.get("source"),
            "timestamp": row.get("timestamp"),
            "lat":       loc.get("lat"),
            "lon":       loc.get("lon"),
            "depth_m":   loc.get("depth_m"),
            "temperature_c":              meas.get("temperature_c"),
            "salinity_psu":               meas.get("salinity_psu"),
            # hycom normalize stores sla_m; feature engineering expects ssh_m
            "sla_m":                      meas.get("sla_m"),
            "ssh_m":                      meas.get("ssh_m") or meas.get("sla_m"),
            "dissolved_oxygen_umol_kg":   meas.get("dissolved_oxygen_umol_kg"),
            "chlorophyll_ug_l":           meas.get("chlorophyll_ug_l"),
            "pressure_dbar":              meas.get("pressure_dbar"),
            "current_u_ms":               meas.get("current_u_ms"),
            "current_v_ms":               meas.get("current_v_ms"),
            "nitrate_umol_kg":            meas.get("nitrate_umol_kg"),
            "nitrate_umol_l":             meas.get("nitrate_umol_l"),
            "ph":                         meas.get("ph"),
        }
        rows.append(flat)

    result = pd.DataFrame(rows)
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")

    # Drop rows where all measurements are null
    meas_present = [c for c in MEASUREMENT_COLS if c in result.columns]
    all_null = result[meas_present].isnull().all(axis=1)
    result = result[~all_null].copy()

    result["year"]  = result["timestamp"].dt.year
    result["month"] = result["timestamp"].dt.month
    result["day"]   = result["timestamp"].dt.day
    return result


def write_parquet_to_s3(df: pd.DataFrame, source: str):
    """Write each (source, year, month, day) partition as a Parquet file."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    buf.seek(0)

    # Use first timestamp date for partition key (all records in one file share date)
    sample = df.iloc[0]
    key = (
        f"source={source}/"
        f"year={int(sample['year'])}/"
        f"month={int(sample['month'])}/"
        f"day={int(sample['day'])}/"
        f"{source}_{int(sample['year'])}{int(sample['month']):02d}{int(sample['day']):02d}.parquet"
    )
    s3.put_object(
        Bucket=FEATURES_BUCKET, Key=key,
        Body=buf.getvalue(), ContentType="application/octet-stream",
    )
    return key


if __name__ == "__main__":
    print(f"\n3sharks1blue — Local ETL (JSONL → Parquet)")
    print(f"Time      : {datetime.now(timezone.utc).isoformat()}")
    print(f"Processed : s3://{PROCESSED_BUCKET}/normalized/")
    print(f"Features  : s3://{FEATURES_BUCKET}/")

    keys = list_normalized_keys()
    print(f"\nFound {len(keys)} normalized JSONL files.\n")

    total_records = 0
    written_keys = []

    for key in keys:
        print(f"  Processing: {key}")
        try:
            raw_df = read_jsonl_from_s3(key)
            if raw_df.empty:
                print(f"    Empty — skipping.")
                continue

            flat_df = flatten(raw_df)
            if flat_df.empty:
                print(f"    No valid records after flattening — skipping.")
                continue

            # Group by source+date partition and write each separately
            for (source, year, month, day), grp in flat_df.groupby(["source", "year", "month", "day"]):
                out_key = write_parquet_to_s3(grp.reset_index(drop=True), source)
                print(f"    {len(grp)} records → s3://{FEATURES_BUCKET}/{out_key}")
                total_records += len(grp)
                written_keys.append(out_key)

        except Exception as e:
            import traceback
            print(f"    ERROR: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  ETL SUMMARY")
    print(f"{'='*60}")
    print(f"  Files processed : {len(keys)}")
    print(f"  Parquet files   : {len(written_keys)}")
    print(f"  Total records   : {total_records:,}")
    print(f"  Output          : s3://{FEATURES_BUCKET}/")
    print()

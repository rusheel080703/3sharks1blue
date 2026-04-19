"""
CalCOFI ingestion — calcofi.io API → S3 raw.

Trigger: EventBridge daily.
Fetches cast+bottle data for the most recent CalCOFI cruise if not already stored.
Data is published after quarterly cruises.

Source: https://api.calcofi.io/cruises + /castdata
"""
import csv
import io
import json
import os
import boto3
import requests
from datetime import datetime, timezone

API_BASE = "https://api.calcofi.io"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]
s3 = boto3.client("s3")


def _parse_row(row: dict, cruise_id: str) -> dict:
    def _f(key):
        v = row.get(key, "").strip()
        return float(v) if v else None

    return {
        "source": "calcofi",
        "timestamp": row.get("DATE_TIME_UTC", "").strip(),
        "location": {
            "lat": _f("LAT_DEC"),
            "lon": _f("LON_DEC"),
            "depth_m": _f("DEPTH"),
        },
        "measurements": {
            "temperature_c": _f("TEMPAVE"),
            "salinity_psu": _f("SALTAVE_CORR"),
            "dissolved_oxygen_umol_kg": _f("OXAVEUM_STACORR"),
            "chlorophyll_ug_l": _f("ESTCHL_STACORR"),
            "ph": _f("PH"),
        },
        "quality_flags": {},
        "metadata": {"cruise_id": cruise_id, "cast_id": row.get("CAST_ID", "")},
    }


def handler(event, context):
    stored = []

    try:
        # Get recent cruise list
        resp = requests.get(f"{API_BASE}/cruises", timeout=30)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        cruises = list(reader)

        if not cruises:
            print("No cruises found.")
            return {"statusCode": 200, "stored": []}

        # Process the most recent cruise only (avoid Lambda timeout)
        cruise = cruises[0]
        cruise_id = cruise["CRUISEID"]
        date_beg = cruise["DATE_BEG"]
        year, month, day = date_beg.split("-")
        key = f"calcofi/{year}/{month}/{day}/{cruise_id}.json"

        # Skip if already ingested
        try:
            s3.head_object(Bucket=RAW_BUCKET, Key=key)
            print(f"Already stored: {key}")
            return {"statusCode": 200, "stored": [], "skipped": True}
        except Exception:
            pass

        print(f"Fetching CalCOFI cruise {cruise_id}...")
        r2 = requests.get(f"{API_BASE}/castdata", timeout=120, params={"cruise_id": cruise_id})
        r2.raise_for_status()

        reader2 = csv.DictReader(io.StringIO(r2.text))
        records = []
        for row in reader2:
            try:
                records.append(_parse_row(row, cruise_id))
            except Exception:
                continue

        body = json.dumps(records).encode()
        s3.put_object(
            Bucket=RAW_BUCKET,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        print(f"Stored {len(records)} CalCOFI records → s3://{RAW_BUCKET}/{key}")
        stored.append(key)

    except Exception as e:
        print(f"Failed to ingest CalCOFI: {e}")

    return {"statusCode": 200, "stored": stored}

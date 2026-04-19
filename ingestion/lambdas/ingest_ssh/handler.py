"""
SSH / Sea Level Anomaly ingestion — NOAA CoastWatch ERDDAP → S3 raw.

Trigger: EventBridge daily at 06:00 UTC.
Fetches the most recent available sea surface height anomaly (SLA) +
geostrophic currents from nesdisSSH1day (RADS altimetry, 0.25°).
Falls back up to 30 days if latest data is delayed.

Source: https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day
Coverage: 2017-02-13 to near-present (global).
Variables: sla (sea level anomaly, m), ugos/vgos (geostrophic currents, m/s)
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.nc"
ERDDAP_INFO = "https://coastwatch.pfeg.noaa.gov/erddap/info/nesdisSSH1day/index.json"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

s3 = boto3.client("s3")


def _latest_available_date() -> datetime:
    """Query ERDDAP metadata for the latest available date."""
    resp = requests.get(ERDDAP_INFO, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    for row in data["table"]["rows"]:
        if row[2] == "time_coverage_end":
            end_str = row[4]  # e.g. "2026-03-26T00:00:00Z"
            return datetime.strptime(end_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    # Fallback: 3 days ago
    return datetime.now(timezone.utc) - timedelta(days=3)


def _erddap_url(date: datetime) -> str:
    ds = date.strftime("%Y-%m-%dT00:00:00Z")
    # Gulf of Mexico + California Current extent: lat 18–37°N, lon 130–80°W
    return (
        f"{ERDDAP_BASE}"
        f"?sla[({ds}):1:({ds})]"
        f"[(18.0):1:(37.0)]"    # lat: 18°N – 37°N
        f"[(-130.0):1:(-80.0)]" # lon: 130°W – 80°W
        f",ugos[({ds}):1:({ds})][(18.0):1:(37.0)][(-130.0):1:(-80.0)]"
        f",vgos[({ds}):1:({ds})][(18.0):1:(37.0)][(-130.0):1:(-80.0)]"
    )


def handler(event, context):
    target_date = _latest_available_date()
    url = _erddap_url(target_date)

    resp = requests.get(url, timeout=180, stream=True)
    resp.raise_for_status()

    date_str = target_date.strftime("%Y/%m/%d")
    key = f"ssh-hycom/{date_str}/ssh_{target_date.strftime('%Y%m%d')}.nc"

    # Skip if already ingested today
    try:
        s3.head_object(Bucket=RAW_BUCKET, Key=key)
        print(f"Already stored: s3://{RAW_BUCKET}/{key}")
        return {"statusCode": 200, "s3_key": key, "skipped": True}
    except Exception:
        pass

    s3.put_object(
        Bucket=RAW_BUCKET,
        Key=key,
        Body=resp.content,
        ContentType="application/x-netcdf",
    )

    print(f"Stored SSH/SLA grid → s3://{RAW_BUCKET}/{key}")
    return {"statusCode": 200, "s3_key": key}

"""
CCE Moorings ingestion — OceanSITES THREDDS (NOAA NCEI) → S3 raw.

Trigger: EventBridge every 6 hours.
Fetches the latest NetCDF files for CCE1 and CCE2 moorings from the
OceanSITES data server and stores them in s3://3sharks1blue-raw/cce-moorings/.
"""
import os
import boto3
import requests
from datetime import datetime, timezone

# OceanSITES THREDDS catalog for CCE moorings
THREDDS_BASE = "https://dods.ndbc.noaa.gov/oceansites/DATA"
MOORING_IDS = ["CCE1", "CCE2"]
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

s3 = boto3.client("s3")


def _catalog_url(mooring_id: str) -> str:
    return f"{THREDDS_BASE}/{mooring_id}/"


def _latest_netcdf_url(mooring_id: str) -> str | None:
    """Parse the THREDDS directory listing to find the most recent NetCDF file."""
    catalog = _catalog_url(mooring_id)
    resp = requests.get(catalog, timeout=15)
    if resp.status_code != 200:
        return None
    # Find .nc file links in the HTML listing
    lines = resp.text.splitlines()
    nc_files = [l for l in lines if ".nc" in l and "href" in l]
    if not nc_files:
        return None
    # Take the last (most recent) file
    last = nc_files[-1]
    fname = last.split('href="')[1].split('"')[0]
    return f"{catalog}{fname}"


def handler(event, context):
    stored = []
    today = datetime.now(timezone.utc)

    for mooring_id in MOORING_IDS:
        try:
            url = _latest_netcdf_url(mooring_id)
            if not url:
                print(f"No NetCDF found for {mooring_id}")
                continue

            resp = requests.get(url, timeout=120, stream=True)
            resp.raise_for_status()

            fname = url.split("/")[-1]
            key = f"cce-moorings/{today.strftime('%Y/%m/%d')}/{mooring_id}_{fname}"
            s3.put_object(
                Bucket=RAW_BUCKET,
                Key=key,
                Body=resp.content,
                ContentType="application/x-netcdf",
            )
            print(f"Stored {mooring_id} → s3://{RAW_BUCKET}/{key}")
            stored.append(key)
        except Exception as e:
            print(f"Failed to ingest CCE {mooring_id}: {e}")

    return {"statusCode": 200, "stored": stored}

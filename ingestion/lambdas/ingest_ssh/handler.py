"""
SSH / HYCOM Gulf of Mexico ingestion — NOAA CoastWatch ERDDAP → S3 raw.

Trigger: EventBridge daily at 06:00 UTC.
Fetches yesterday's sea surface height grid from HYCOM GoM (hycom_gom310S)
and stores it as NetCDF in s3://3sharks1blue-raw/ssh-hycom/YYYY/MM/DD/.

Source: https://coastwatch.pfeg.noaa.gov/erddap/griddap/hycom_gom310S
No account or download required — free public REST API.
"""
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/hycom_gom310S.nc"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

s3 = boto3.client("s3")


def _erddap_url(date: datetime) -> str:
    ds = date.strftime("%Y-%m-%dT00:00:00Z")
    de = date.strftime("%Y-%m-%dT23:59:59Z")
    # Request SSH (surf_el) over the full Gulf of Mexico extent
    return (
        f"{ERDDAP_BASE}"
        f"?surf_el[({ds}):1:({de})]"
        f"[(18.0):1:(31.0)]"   # lat: 18°N – 31°N
        f"[(-98.0):1:(-80.0)]" # lon: 98°W – 80°W
    )


def handler(event, context):
    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    url = _erddap_url(yesterday)

    resp = requests.get(url, timeout=120, stream=True)
    resp.raise_for_status()

    date_str = yesterday.strftime("%Y/%m/%d")
    key = f"ssh-hycom/{date_str}/hycom_gom_ssh_{yesterday.strftime('%Y%m%d')}.nc"

    s3.put_object(
        Bucket=RAW_BUCKET,
        Key=key,
        Body=resp.content,
        ContentType="application/x-netcdf",
    )

    print(f"Stored SSH grid → s3://{RAW_BUCKET}/{key}")
    return {"statusCode": 200, "s3_key": key}

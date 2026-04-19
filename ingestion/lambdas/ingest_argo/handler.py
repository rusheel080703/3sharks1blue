"""
Argo Floats ingestion — IFREMER ERDDAP → S3 raw.

Trigger: EventBridge every 1 hour.
Fetches profiles updated in the last hour and stores them as JSONL
in s3://3sharks1blue-raw/argo/YYYY/MM/DD/.
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

ERDDAP_BASE = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

s3 = boto3.client("s3")


def _erddap_url(since: datetime) -> str:
    ts = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = "time,latitude,longitude,pres,temp,psal"
    return f"{ERDDAP_BASE}?{fields}&time>={ts}&orderBy(%22time%22)"


def handler(event, context):
    since = datetime.now(timezone.utc) - timedelta(hours=1)
    url = _erddap_url(since)

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    col_names = data["table"]["columnNames"]
    rows = data["table"]["rows"]

    if not rows:
        print("No new Argo profiles in the last hour.")
        return {"statusCode": 200, "records": 0}

    records = []
    for row in rows:
        r = dict(zip(col_names, row))
        records.append({
            "source": "argo",
            "timestamp": r.get("time"),
            "location": {
                "lat": r.get("latitude"),
                "lon": r.get("longitude"),
                "depth_m": r.get("pres"),
            },
            "measurements": {
                "temperature_c": r.get("temp"),
                "salinity_psu": r.get("psal"),
                "pressure_dbar": r.get("pres"),
            },
        })

    now = datetime.now(timezone.utc)
    key = f"argo/{now.strftime('%Y/%m/%d')}/argo_{now.strftime('%Y%m%dT%H%M%S')}.jsonl"
    body = "\n".join(json.dumps(r) for r in records)

    s3.put_object(Bucket=RAW_BUCKET, Key=key, Body=body.encode(), ContentType="application/x-ndjson")
    print(f"Stored {len(records)} Argo records → s3://{RAW_BUCKET}/{key}")
    return {"statusCode": 200, "records": len(records), "s3_key": key}

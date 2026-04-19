"""
Spray Gliders ingestion — IOOS Glider DAC ERDDAP → S3 raw.

Trigger: EventBridge every 6 hours.
Fetches glider profiles updated in the last 6 hours and stores
them as JSONL in s3://3sharks1blue-raw/spray-gliders/YYYY/MM/DD/.
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]
s3 = boto3.client("s3")


def _get_active_datasets() -> list[str]:
    search_url = (
        "https://gliders.ioos.us/erddap/search/index.json"
        "?searchFor=spray&page=1&itemsPerPage=50"
    )
    resp = requests.get(search_url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    col = data["table"]["columnNames"].index("Dataset ID")
    return [row[col] for row in data["table"]["rows"]]


def _erddap_url(dataset_id: str, since: datetime) -> str:
    base = f"https://gliders.ioos.us/erddap/tabledap/{dataset_id}.json"
    ts = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = "time,latitude,longitude,depth,temperature,salinity"
    return f"{base}?{fields}&time>={ts}&orderBy(%22time%22)"


def handler(event, context):
    since = datetime.now(timezone.utc) - timedelta(hours=6)
    dataset_ids = _get_active_datasets()

    all_records = []
    for dataset_id in dataset_ids:
        try:
            resp = requests.get(_erddap_url(dataset_id, since), timeout=30)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
            col_names = data["table"]["columnNames"]
            for row in data["table"]["rows"]:
                r = dict(zip(col_names, row))
                all_records.append({
                    "source": "spray",
                    "timestamp": r.get("time"),
                    "location": {"lat": r.get("latitude"), "lon": r.get("longitude"), "depth_m": r.get("depth")},
                    "measurements": {"temperature_c": r.get("temperature"), "salinity_psu": r.get("salinity")},
                    "metadata": {"dataset_id": dataset_id},
                })
        except Exception as e:
            print(f"Skipping {dataset_id}: {e}")

    if not all_records:
        print("No new Spray profiles.")
        return {"statusCode": 200, "records": 0}

    now = datetime.now(timezone.utc)
    key = f"spray-gliders/{now.strftime('%Y/%m/%d')}/spray_{now.strftime('%Y%m%dT%H%M%S')}.jsonl"
    body = "\n".join(json.dumps(r) for r in all_records)
    s3.put_object(Bucket=RAW_BUCKET, Key=key, Body=body.encode(), ContentType="application/x-ndjson")
    print(f"Stored {len(all_records)} Spray records → s3://{RAW_BUCKET}/{key}")
    return {"statusCode": 200, "records": len(all_records), "s3_key": key}

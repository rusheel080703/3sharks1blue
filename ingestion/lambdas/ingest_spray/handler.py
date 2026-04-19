"""
Spray Gliders ingestion — SprayData ERDDAP → Kinesis stream.

Trigger: EventBridge every 6 hours.
Fetches glider profiles updated in the last 6 hours from the IOOS
Glider DAC ERDDAP and puts each record onto the `ocean-realtime` stream.
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

# IOOS Glider DAC — public ERDDAP with Spray and other gliders
ERDDAP_BASE = "https://gliders.ioos.us/erddap/tabledap/sp064-20210503T1527.json"
# In production, enumerate dataset IDs dynamically from the catalog
STREAM_NAME = os.environ["KINESIS_STREAM_NAME"]

kinesis = boto3.client("kinesis")


def _erddap_url(dataset_id: str, since: datetime) -> str:
    base = f"https://gliders.ioos.us/erddap/tabledap/{dataset_id}.json"
    ts = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = "time,latitude,longitude,depth,temperature,salinity,conductivity"
    return f"{base}?{fields}&time>={ts}&orderBy(%22time%22)"


def _get_active_datasets() -> list[str]:
    """Query the ERDDAP catalog for active Spray glider datasets."""
    search_url = (
        "https://gliders.ioos.us/erddap/search/index.json"
        "?searchFor=spray&page=1&itemsPerPage=50"
    )
    resp = requests.get(search_url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    col = data["table"]["columnNames"].index("Dataset ID")
    return [row[col] for row in data["table"]["rows"]]


def handler(event, context):
    since = datetime.now(timezone.utc) - timedelta(hours=6)
    dataset_ids = _get_active_datasets()

    total = 0
    for dataset_id in dataset_ids:
        try:
            url = _erddap_url(dataset_id, since)
            resp = requests.get(url, timeout=30)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()

            col_names = data["table"]["columnNames"]
            rows = data["table"]["rows"]

            records = []
            for row in rows:
                r = dict(zip(col_names, row))
                payload = {
                    "source": "spray",
                    "timestamp": r.get("time"),
                    "location": {
                        "lat": r.get("latitude"),
                        "lon": r.get("longitude"),
                        "depth_m": r.get("depth"),
                    },
                    "measurements": {
                        "temperature_c": r.get("temperature"),
                        "salinity_psu": r.get("salinity"),
                    },
                    "metadata": {"dataset_id": dataset_id},
                }
                records.append({
                    "Data": json.dumps(payload).encode(),
                    "PartitionKey": dataset_id,
                })

            for i in range(0, len(records), 500):
                kinesis.put_records(StreamName=STREAM_NAME, Records=records[i:i + 500])

            total += len(records)
        except Exception as e:
            print(f"Skipping {dataset_id}: {e}")

    print(f"Pushed {total} Spray records to Kinesis.")
    return {"statusCode": 200, "records_pushed": total}

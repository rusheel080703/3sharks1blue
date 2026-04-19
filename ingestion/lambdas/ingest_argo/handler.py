"""
Argo Floats ingestion — IFREMER ERDDAP → Kinesis stream.

Trigger: EventBridge every 1 hour.
Fetches profiles updated in the last hour and puts each record onto
the `ocean-realtime` Kinesis stream.
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

ERDDAP_BASE = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json"
STREAM_NAME = os.environ["KINESIS_STREAM_NAME"]

kinesis = boto3.client("kinesis")


def _erddap_url(since: datetime) -> str:
    ts = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Fetch key profile variables updated since `ts`
    fields = "time,latitude,longitude,pres,temp,psal"
    constraint = f"&time>={ts}"
    return f"{ERDDAP_BASE}?{fields}{constraint}&orderBy(%22time%22)"


def handler(event, context):
    since = datetime.now(timezone.utc) - timedelta(hours=1)
    url = _erddap_url(since)

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    col_names = data["table"]["columnNames"]
    rows = data["table"]["rows"]

    records = []
    for row in rows:
        record = dict(zip(col_names, row))
        payload = {
            "source": "argo",
            "timestamp": record.get("time"),
            "location": {
                "lat": record.get("latitude"),
                "lon": record.get("longitude"),
                "depth_m": record.get("pres"),  # pressure in dbar ≈ depth in m
            },
            "measurements": {
                "temperature_c": record.get("temp"),
                "salinity_psu": record.get("psal"),
                "pressure_dbar": record.get("pres"),
            },
        }
        records.append({
            "Data": json.dumps(payload).encode(),
            "PartitionKey": str(record.get("latitude", "0")),
        })

    if not records:
        print("No new Argo profiles in the last hour.")
        return {"statusCode": 200, "records_pushed": 0}

    # Kinesis PutRecords accepts up to 500 records per call
    for i in range(0, len(records), 500):
        kinesis.put_records(StreamName=STREAM_NAME, Records=records[i:i + 500])

    print(f"Pushed {len(records)} Argo records to Kinesis.")
    return {"statusCode": 200, "records_pushed": len(records)}

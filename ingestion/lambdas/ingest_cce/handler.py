"""
CCE / California Current Ecosystem ingestion — Argo GDAC ERDDAP → S3 raw.

Trigger: EventBridge every 6 hours.
Fetches Argo float profiles (including dissolved oxygen) from the California
Current + Gulf of Mexico region (18–50°N, 130–80°W) over the last 6 hours.

Source: https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats
Variables: time, latitude, longitude, pres, temp, psal, doxy, chla, nitrate

Note: Previously attempted OceanSITES CCE mooring THREDDS (dods.ndbc.noaa.gov),
which returned 404. Using IFREMER Argo GDAC ERDDAP as the CCE data source.
"""
import json
import os
import boto3
import requests
from datetime import datetime, timedelta, timezone

ERDDAP_BASE = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

# CCE + Gulf of Mexico domain
LAT_MIN, LAT_MAX = 18.0, 50.0
LON_MIN, LON_MAX = -130.0, -80.0

FIELDS = "time,latitude,longitude,pres,temp,psal,doxy,chla,nitrate"

s3 = boto3.client("s3")


def handler(event, context):
    now = datetime.now(timezone.utc)
    since = (now - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    until = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    # ERDDAP URL-encoded constraints
    url = (
        f"{ERDDAP_BASE}?{FIELDS}"
        f"&latitude%3E={LAT_MIN}&latitude%3C={LAT_MAX}"
        f"&longitude%3E={LON_MIN}&longitude%3C={LON_MAX}"
        f"&time%3E={since}&time%3C={until}"
    )

    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        rows = data["table"]["rows"]

        if not rows:
            print(f"No Argo profiles in CCE region since {since}.")
            return {"statusCode": 200, "records": 0}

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
                    "depth_m": r.get("pres"),  # pressure ≈ depth in dbar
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

        key = f"cce-moorings/{now.strftime('%Y/%m/%d')}/cce_{now.strftime('%Y%m%dT%H%M%S')}.jsonl"
        body = "\n".join(json.dumps(r) for r in records)
        s3.put_object(
            Bucket=RAW_BUCKET,
            Key=key,
            Body=body.encode(),
            ContentType="application/x-ndjson",
        )
        print(f"Stored {len(records)} CCE/Argo records → s3://{RAW_BUCKET}/{key}")
        return {"statusCode": 200, "records": len(records), "s3_key": key}

    except Exception as e:
        print(f"Failed to ingest CCE data: {e}")
        return {"statusCode": 500, "error": str(e)}

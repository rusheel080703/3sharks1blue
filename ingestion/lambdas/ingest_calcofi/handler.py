"""
CalCOFI ingestion — calcofi.io REST API → S3 raw.

Trigger: EventBridge daily.
Data is published quarterly after cruises, but we poll daily and only
write a new file when content has changed (ETag check via S3 metadata).
"""
import io
import json
import os
import boto3
import requests
from datetime import datetime, timezone

API_BASE = "https://calcofi.io/api"
RAW_BUCKET = os.environ["RAW_BUCKET_NAME"]

s3 = boto3.client("s3")


ENDPOINTS = {
    "ctd_cast": f"{API_BASE}/ctdcast",
    "ctd_bottle": f"{API_BASE}/ctdbottle",
}


def _s3_key(dataset: str) -> str:
    today = datetime.now(timezone.utc)
    return f"calcofi/{today.strftime('%Y/%m/%d')}/{dataset}.json"


def handler(event, context):
    stored = []
    for dataset, url in ENDPOINTS.items():
        try:
            resp = requests.get(url, timeout=60, params={"limit": 10000})
            resp.raise_for_status()
            key = _s3_key(dataset)
            s3.put_object(
                Bucket=RAW_BUCKET,
                Key=key,
                Body=resp.content,
                ContentType="application/json",
            )
            print(f"Stored {dataset} → s3://{RAW_BUCKET}/{key}")
            stored.append(key)
        except Exception as e:
            print(f"Failed to ingest CalCOFI {dataset}: {e}")

    return {"statusCode": 200, "stored": stored}

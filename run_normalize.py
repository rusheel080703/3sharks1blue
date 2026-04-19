"""
Local normalize runner — processes all raw files in S3 through the normalize Lambda.

Usage:
    source .venv/bin/activate
    python run_normalize.py [--prefix argo/ cce-moorings/ ...]
"""
import argparse
import importlib.util
import os
import sys
import traceback
from datetime import datetime, timezone

os.environ.setdefault("RAW_BUCKET_NAME", "3sharks1blue-raw")
os.environ.setdefault("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
# Disable trigger_inference invocation locally (no Lambda endpoint)
os.environ.setdefault("TRIGGER_INFERENCE_FUNCTION_NAME", "")

import boto3

LAMBDA_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingestion", "lambdas")

def _load_normalize():
    path = os.path.join(LAMBDA_BASE, "normalize", "handler.py")
    spec = importlib.util.spec_from_file_location("normalize_handler", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def make_s3_event(bucket: str, key: str) -> dict:
    return {
        "Records": [{
            "s3": {
                "bucket": {"name": bucket},
                "object": {"key": key},
            }
        }]
    }

def list_all_raw_keys(bucket: str, prefixes: list[str]) -> list[str]:
    s3 = boto3.client("s3", region_name="us-east-1")
    keys = []
    for prefix in prefixes:
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
    return keys

ALL_PREFIXES = ["argo/", "cce-moorings/", "calcofi/", "spray-gliders/", "ssh-hycom/"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", nargs="+", default=ALL_PREFIXES,
                        help="S3 key prefixes to normalize")
    args = parser.parse_args()

    raw_bucket = os.environ["RAW_BUCKET_NAME"]
    processed_bucket = os.environ["PROCESSED_BUCKET_NAME"]

    print(f"\n3sharks1blue — Normalize Runner")
    print(f"Time     : {datetime.now(timezone.utc).isoformat()}")
    print(f"Raw      : s3://{raw_bucket}/")
    print(f"Processed: s3://{processed_bucket}/")
    print(f"Prefixes : {', '.join(args.prefix)}")

    keys = list_all_raw_keys(raw_bucket, args.prefix)
    print(f"\nFound {len(keys)} raw files to normalize.\n")

    normalize = _load_normalize()

    ok, skipped, failed = 0, 0, 0
    for key in keys:
        print(f"  Normalizing: {key}")
        try:
            event = make_s3_event(raw_bucket, key)
            normalize.handler(event, None)
            ok += 1
        except Exception as e:
            err = str(e)
            if "NoSuchKey" in err:
                print(f"    SKIP (not found)")
                skipped += 1
            else:
                print(f"    ERROR: {err}")
                traceback.print_exc()
                failed += 1

    print(f"\n{'='*60}")
    print(f"  NORMALIZE SUMMARY")
    print(f"{'='*60}")
    print(f"  OK      : {ok}")
    print(f"  Skipped : {skipped}")
    print(f"  Failed  : {failed}")
    print(f"\n  Output → s3://{processed_bucket}/normalized/")
    print()

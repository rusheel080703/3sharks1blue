"""
Local ingestion runner — mirrors all 5 Lambda ingestors.

Usage:
    source .venv/bin/activate
    python run_ingestion.py [--sources argo cce calcofi spray ssh]
"""
import argparse
import importlib.util
import json
import os
import sys
import traceback
from datetime import datetime, timezone

# ── env vars the Lambda handlers expect ────────────────────────────────────────
os.environ.setdefault("RAW_BUCKET_NAME", "3sharks1blue-raw")
os.environ.setdefault("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

LAMBDA_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingestion", "lambdas")

SOURCE_DIR = {
    "argo": "ingest_argo",
    "cce": "ingest_cce",
    "calcofi": "ingest_calcofi",
    "spray": "ingest_spray",
    "ssh": "ingest_ssh",
}


def _load_handler(source: str):
    """Dynamically load handler.py from the lambda directory."""
    dir_name = SOURCE_DIR[source]
    handler_path = os.path.join(LAMBDA_BASE, dir_name, "handler.py")
    spec = importlib.util.spec_from_file_location(f"{dir_name}_handler", handler_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(source: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  Ingesting: {source.upper()}")
    print(f"{'='*60}")
    try:
        mod = _load_handler(source)
        result = mod.handler({}, None)
        print(f"  Result: {json.dumps(result, indent=2)}")
        return result
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        return {"error": str(e)}


def print_summary(results: dict):
    print(f"\n{'='*60}")
    print("  INGESTION SUMMARY")
    print(f"{'='*60}")
    for source, result in results.items():
        if "error" in result:
            status = f"FAILED — {result['error'][:80]}"
        elif result.get("skipped"):
            status = f"SKIPPED (already up to date) → {result.get('s3_key', '')}"
        elif result.get("records", 0) == 0 and not result.get("stored"):
            status = "NO NEW DATA"
        else:
            count = result.get("records") or len(result.get("stored", []))
            key = result.get("s3_key") or (result.get("stored") or [""])[0]
            status = f"OK — {count} records → s3://3sharks1blue-raw/{key}"
        print(f"  {source:<12} {status}")

    s3_errors = [s for s, r in results.items() if "AccessDenied" in str(r.get("error", ""))]
    if s3_errors:
        print()
        print("  NOTE: S3 AccessDenied detected. The bucket 3sharks1blue-raw lives in")
        print("  a different AWS account. The bucket owner needs to grant cross-account")
        print("  access to arn:aws:iam::030926981941:root")
    print()


ALL_SOURCES = ["argo", "cce", "calcofi", "spray", "ssh"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ocean data ingestion locally")
    parser.add_argument(
        "--sources", nargs="+", choices=ALL_SOURCES, default=ALL_SOURCES,
        help="Which sources to ingest (default: all)"
    )
    args = parser.parse_args()

    print(f"\n3sharks1blue — Local Ingestion Runner")
    print(f"Time  : {datetime.now(timezone.utc).isoformat()}")
    print(f"Bucket: {os.environ['RAW_BUCKET_NAME']}")
    print(f"Sources: {', '.join(args.sources)}")

    results = {}
    for source in args.sources:
        results[source] = run(source)

    print_summary(results)

"""
Normalize Lambda — triggered by S3 ObjectCreated on 3sharks1blue-raw.

Reads a raw file, detects its source from the S3 key prefix, parses
source-specific formats, and writes normalized JSON records to
s3://3sharks1blue-processed/normalized/source=<name>/YYYY/MM/DD/.
"""
import io
import json
import os
import urllib.parse
from datetime import datetime, timezone

import boto3

PROCESSED_BUCKET = os.environ["PROCESSED_BUCKET_NAME"]
TRIGGER_FUNCTION = os.environ.get("TRIGGER_INFERENCE_FUNCTION_NAME")
s3 = boto3.client("s3")
lambda_client = boto3.client("lambda")


# ── Source-specific parsers ────────────────────────────────────────────────────

def _parse_argo(raw: bytes, key: str) -> list[dict]:
    """Raw is JSON from ERDDAP tabledap."""
    data = json.loads(raw)
    col_names = data["table"]["columnNames"]
    records = []
    for row in data["table"]["rows"]:
        r = dict(zip(col_names, row))
        records.append({
            "source": "argo",
            "timestamp": r.get("time"),
            "location": {"lat": r.get("latitude"), "lon": r.get("longitude"), "depth_m": r.get("pres")},
            "measurements": {"temperature_c": r.get("temp"), "salinity_psu": r.get("psal"), "pressure_dbar": r.get("pres")},
            "quality_flags": {},
            "metadata": {"raw_key": key},
        })
    return records


def _parse_calcofi(raw: bytes, key: str) -> list[dict]:
    """Raw is JSON list from NOAA CoastWatch ERDDAP (siocalcofiHydroBottle)."""
    data = json.loads(raw)
    rows = data if isinstance(data, list) else data.get("data", [])
    records = []
    for r in rows:
        records.append({
            "source": "calcofi",
            "timestamp": r.get("time") or r.get("date") or r.get("Date"),
            "location": {
                "lat": r.get("latitude") or r.get("lat_dec") or r.get("Lat_Dec"),
                "lon": r.get("longitude") or r.get("lon_dec") or r.get("Lon_Dec"),
                "depth_m": r.get("depthm") or r.get("depth_m") or r.get("Depthm"),
            },
            "measurements": {
                "temperature_c": r.get("t_degc") or r.get("t_deg_c") or r.get("T_degC"),
                "salinity_psu": r.get("salinity") or r.get("Salnty"),
                "dissolved_oxygen_umol_kg": r.get("o2ml_l") or r.get("o2") or r.get("O2ml_L"),
                "chlorophyll_ug_l": r.get("chlora") or r.get("chlorophyll"),
                "ph": r.get("ph1") or r.get("ph") or r.get("pH1"),
            },
            "quality_flags": {},
            "metadata": {"raw_key": key},
        })
    return records


def _parse_hycom(raw: bytes, key: str) -> list[dict]:
    """Raw is NetCDF from nesdisSSH1day — flatten SLA grid to point records."""
    import netCDF4 as nc
    import numpy as np

    ds = nc.Dataset("in-memory", memory=raw)
    times = nc.num2date(ds.variables["time"][:], ds.variables["time"].units)
    lats = ds.variables["latitude"][:]
    lons = ds.variables["longitude"][:]
    # Use sla (sea level anomaly); ugos/vgos may also be present
    ssh_var = "sla" if "sla" in ds.variables else "surf_el"
    ssh = ds.variables[ssh_var][:]  # shape: (time, lat, lon)

    records = []
    for ti, t in enumerate(times):
        for li, lat in enumerate(lats):
            for lo, lon in enumerate(lons):
                val = float(ssh[ti, li, lo])
                if np.ma.is_masked(ssh[ti, li, lo]):
                    continue
                records.append({
                    "source": "hycom",
                    "timestamp": t.isoformat(),
                    "location": {"lat": float(lat), "lon": float(lon), "depth_m": 0.0},
                    "measurements": {"sla_m": val},
                    "quality_flags": {},
                    "metadata": {"raw_key": key},
                })
    ds.close()
    return records


def _parse_spray(raw: bytes, key: str) -> list[dict]:
    """Raw is JSON from ERDDAP (same structure as Argo)."""
    data = json.loads(raw)
    col_names = data["table"]["columnNames"]
    records = []
    for row in data["table"]["rows"]:
        r = dict(zip(col_names, row))
        records.append({
            "source": "spray",
            "timestamp": r.get("time"),
            "location": {"lat": r.get("latitude"), "lon": r.get("longitude"), "depth_m": r.get("depth")},
            "measurements": {"temperature_c": r.get("temperature"), "salinity_psu": r.get("salinity")},
            "quality_flags": {},
            "metadata": {"raw_key": key},
        })
    return records


def _parse_cce(raw: bytes, key: str) -> list[dict]:
    """Raw is JSONL from IFREMER Argo GDAC (California Current region floats)."""
    records = []
    for line in raw.decode().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        records.append(r)  # already in normalized schema from ingest_cce
    return records


PARSERS = {
    "argo": _parse_argo,
    "calcofi": _parse_calcofi,
    "ssh-hycom": _parse_hycom,
    "spray-gliders": _parse_spray,
    "cce-moorings": _parse_cce,
}

SOURCE_LABEL = {
    "argo": "argo",
    "calcofi": "calcofi",
    "ssh-hycom": "hycom",
    "spray-gliders": "spray",
    "cce-moorings": "cce",
}


def handler(event, context):
    for record in event["Records"]:
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])

        # Detect source from key prefix  e.g. "argo/2024/01/01/file.json"
        prefix = key.split("/")[0]
        parser = PARSERS.get(prefix)
        if not parser:
            print(f"Unknown prefix '{prefix}' for key {key} — skipping.")
            continue

        raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()

        try:
            records = parser(raw, key)
        except Exception as e:
            print(f"Parse error for {key}: {e}")
            continue

        if not records:
            print(f"No records parsed from {key}")
            continue

        source_label = SOURCE_LABEL[prefix]
        today = datetime.now(timezone.utc).strftime("%Y/%m/%d")
        fname = key.replace("/", "_").replace(".json", "").replace(".nc", "") + "_normalized.jsonl"
        out_key = f"normalized/source={source_label}/{today}/{fname}"

        body = "\n".join(json.dumps(r) for r in records)
        s3.put_object(
            Bucket=PROCESSED_BUCKET,
            Key=out_key,
            Body=body.encode(),
            ContentType="application/x-ndjson",
        )
        print(f"Normalized {len(records)} records → s3://{PROCESSED_BUCKET}/{out_key}")

        # For CCE mooring files: invoke trigger_inference Lambda asynchronously
        if prefix == "cce-moorings" and TRIGGER_FUNCTION:
            try:
                lambda_client.invoke(
                    FunctionName=TRIGGER_FUNCTION,
                    InvocationType="Event",   # async, fire-and-forget
                    Payload=json.dumps(event).encode(),
                )
                print(f"Invoked {TRIGGER_FUNCTION} for CCE file {key}")
            except Exception as e:
                print(f"Failed to invoke trigger_inference: {e}")

    return {"statusCode": 200}

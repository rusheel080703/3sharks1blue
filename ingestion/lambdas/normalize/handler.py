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
s3 = boto3.client("s3")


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
    """Raw is JSON from calcofi.io API."""
    data = json.loads(raw)
    rows = data if isinstance(data, list) else data.get("data", [])
    records = []
    for r in rows:
        records.append({
            "source": "calcofi",
            "timestamp": r.get("date") or r.get("Date"),
            "location": {
                "lat": r.get("lat_dec") or r.get("Lat_Dec"),
                "lon": r.get("lon_dec") or r.get("Lon_Dec"),
                "depth_m": r.get("depth_m") or r.get("Depthm"),
            },
            "measurements": {
                "temperature_c": r.get("t_deg_c") or r.get("T_degC"),
                "salinity_psu": r.get("salinity") or r.get("Salnty"),
                "dissolved_oxygen_umol_kg": r.get("o2") or r.get("O2ml_L"),
                "chlorophyll_ug_l": r.get("chlorophyll"),
                "ph": r.get("ph") or r.get("pH1"),
            },
            "quality_flags": {},
            "metadata": {"raw_key": key},
        })
    return records


def _parse_hycom(raw: bytes, key: str) -> list[dict]:
    """Raw is NetCDF — read with netCDF4 and flatten grid to point records."""
    import netCDF4 as nc
    import numpy as np

    ds = nc.Dataset("in-memory", memory=raw)
    times = nc.num2date(ds.variables["time"][:], ds.variables["time"].units)
    lats = ds.variables["lat"][:]
    lons = ds.variables["lon"][:]
    ssh = ds.variables["surf_el"][:]  # shape: (time, lat, lon)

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
                    "measurements": {"ssh_m": val},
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
    """Raw is NetCDF from OceanSITES — extract available variables."""
    import netCDF4 as nc
    import numpy as np

    ds = nc.Dataset("in-memory", memory=raw)
    times = nc.num2date(ds.variables["TIME"][:], ds.variables["TIME"].units)
    lat = float(ds.variables["LATITUDE"][0]) if "LATITUDE" in ds.variables else None
    lon = float(ds.variables["LONGITUDE"][0]) if "LONGITUDE" in ds.variables else None

    def _get(name):
        return ds.variables[name][:] if name in ds.variables else None

    temp = _get("TEMP")
    psal = _get("PSAL")
    doxy = _get("DOXY")
    ph   = _get("PHPH")

    records = []
    for i, t in enumerate(times):
        records.append({
            "source": "cce",
            "timestamp": t.isoformat(),
            "location": {"lat": lat, "lon": lon, "depth_m": None},
            "measurements": {
                "temperature_c": float(temp[i]) if temp is not None and not np.ma.is_masked(temp[i]) else None,
                "salinity_psu": float(psal[i]) if psal is not None and not np.ma.is_masked(psal[i]) else None,
                "dissolved_oxygen_umol_kg": float(doxy[i]) if doxy is not None and not np.ma.is_masked(doxy[i]) else None,
                "ph": float(ph[i]) if ph is not None and not np.ma.is_masked(ph[i]) else None,
            },
            "quality_flags": {},
            "metadata": {"raw_key": key},
        })
    ds.close()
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

    return {"statusCode": 200}

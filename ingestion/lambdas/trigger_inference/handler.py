"""
Phase 6d — Inference Trigger Lambda.

Triggered when new CCE mooring data lands in:
    s3://3sharks1blue-raw/cce-moorings/YYYY/MM/DD/

Workflow:
    1. Parse the new CCE mooring file to extract latest sensor readings.
    2. Build a single-node graph snapshot from the CCE observation.
    3. Back-fill a window of T=7 daily graph snapshots from the features bucket.
    4. Call the SageMaker endpoint '3sharks1blue-inference'.
    5. If any predicted DO < HYPOXIA_THRESHOLD (2.0 mg/L ≈ 62.5 μmol/kg):
       → Write an alert JSON to s3://3sharks1blue-processed/alerts/

Environment variables (set by CDK):
    ENDPOINT_NAME         — SageMaker endpoint name
    FEATURES_BUCKET_NAME  — '3sharks1blue-features'
    PROCESSED_BUCKET_NAME — '3sharks1blue-processed'
"""
import io
import json
import os
import urllib.parse
from datetime import date, timedelta, datetime, timezone

import boto3

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "3sharks1blue-inference")
FEATURES_BUCKET = os.environ.get("FEATURES_BUCKET_NAME", "3sharks1blue-features")
PROCESSED_BUCKET = os.environ.get("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")

HYPOXIA_THRESHOLD_MGL = 2.0        # mg/L
HYPOXIA_THRESHOLD_UMOL = 62.5      # μmol/kg
TEMPORAL_WINDOW = 7                # days of history to send to model

s3 = boto3.client("s3")
sm_runtime = boto3.client("sagemaker-runtime")

# 6 node features expected by the model (in order)
FEATURE_COLS = [
    "temperature_c", "salinity_psu", "dissolved_oxygen_umol_kg",
    "pressure_dbar", "chlorophyll_ug_l", "ph"
]


def _parse_cce_record(raw: bytes) -> dict | None:
    """
    Parse a raw CCE mooring JSONL file and return the latest observation
    as a feature vector dict.
    """
    try:
        import netCDF4 as nc
        import numpy as np

        ds = nc.Dataset("in-memory", memory=raw)
        times = nc.num2date(ds.variables["TIME"][:], ds.variables["TIME"].units)
        lat = float(ds.variables["LATITUDE"][0]) if "LATITUDE" in ds.variables else None
        lon = float(ds.variables["LONGITUDE"][0]) if "LONGITUDE" in ds.variables else None

        def _get(name):
            v = ds.variables.get(name)
            if v is None:
                return None
            vals = v[:]
            last = vals[-1]
            return float(last) if not np.ma.is_masked(last) else None

        record = {
            "timestamp": str(times[-1]),
            "lat": lat,
            "lon": lon,
            "temperature_c": _get("TEMP"),
            "salinity_psu": _get("PSAL"),
            "dissolved_oxygen_umol_kg": _get("DOXY"),
            "pressure_dbar": None,
            "chlorophyll_ug_l": None,
            "ph": _get("PHPH"),
        }
        ds.close()
        return record

    except Exception as e:
        print(f"[trigger] Could not parse CCE NetCDF: {e}")
        # Try parsing as normalized JSONL fallback
        try:
            lines = raw.decode().strip().split("\n")
            last = json.loads(lines[-1])
            m = last.get("measurements", {})
            loc = last.get("location", {})
            return {
                "timestamp": last.get("timestamp"),
                "lat": loc.get("lat"),
                "lon": loc.get("lon"),
                "temperature_c": m.get("temperature_c"),
                "salinity_psu": m.get("salinity_psu"),
                "dissolved_oxygen_umol_kg": m.get("dissolved_oxygen_umol_kg"),
                "pressure_dbar": m.get("pressure_dbar"),
                "chlorophyll_ug_l": m.get("chlorophyll_ug_l"),
                "ph": m.get("ph"),
            }
        except Exception as e2:
            print(f"[trigger] JSONL fallback also failed: {e2}")
            return None


def _load_graph_snapshot(target_date: date) -> dict | None:
    """
    Load a graph .pt file from S3 and convert it to the JSON format
    expected by the inference endpoint.
    """
    try:
        import torch

        key = (f"graphs/year={target_date.year}/month={target_date.month}/"
               f"day={target_date.day}/graph_{target_date}.pt")
        resp = s3.get_object(Bucket=FEATURES_BUCKET, Key=key)
        graph = torch.load(io.BytesIO(resp["Body"].read()), weights_only=False)

        return {
            "x": graph.x.tolist(),
            "edge_index": graph.edge_index.tolist(),
            "edge_attr": graph.edge_attr.tolist() if graph.edge_attr is not None else [],
            "pos": graph.pos.tolist() if graph.pos is not None else [],
        }
    except Exception as e:
        print(f"[trigger] Could not load graph for {target_date}: {e}")
        return None


def _build_cce_snapshot(cce_record: dict) -> dict:
    """
    Build a minimal single-node graph snapshot from a CCE observation.
    Used when historical graph snapshots are unavailable.
    """
    features = [cce_record.get(col) or 0.0 for col in FEATURE_COLS]
    return {
        "x": [features],
        "edge_index": [[], []],
        "edge_attr": [],
        "pos": [[cce_record.get("lat", 0.0), cce_record.get("lon", 0.0)]],
    }


def _build_window(cce_record: dict, trigger_date: date) -> list[dict]:
    """
    Build T=7 daily graph snapshots ending at trigger_date.
    Falls back to CCE-only single-node snapshot for missing days.
    """
    snapshots = []
    for i in range(TEMPORAL_WINDOW - 1, -1, -1):
        d = trigger_date - timedelta(days=i)
        snap = _load_graph_snapshot(d)
        if snap is None:
            snap = _build_cce_snapshot(cce_record)
        snapshots.append(snap)
    return snapshots


def _invoke_endpoint(snapshots: list[dict]) -> dict:
    """Call the SageMaker inference endpoint."""
    payload = json.dumps({"snapshots": snapshots})
    response = sm_runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=payload,
    )
    return json.loads(response["Body"].read())


def _write_alert(alert: dict):
    """Persist alert JSON to s3://3sharks1blue-processed/alerts/."""
    now = datetime.now(timezone.utc)
    key = f"alerts/{now.strftime('%Y/%m/%d')}/alert_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    s3.put_object(
        Bucket=PROCESSED_BUCKET,
        Key=key,
        Body=json.dumps(alert, indent=2).encode(),
        ContentType="application/json",
    )
    print(f"[trigger] ALERT written → s3://{PROCESSED_BUCKET}/{key}")
    return key


def handler(event, context):
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])

        # Only process CCE mooring files
        if not key.startswith("cce-moorings/"):
            continue

        print(f"[trigger] Processing: s3://{bucket}/{key}")

        # ── 1. Read + parse the new CCE file ──────────────────────────────────
        raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        cce_record = _parse_cce_record(raw)
        if cce_record is None:
            print(f"[trigger] Could not parse CCE file {key}, skipping.")
            continue

        print(f"[trigger] CCE reading: DO={cce_record.get('dissolved_oxygen_umol_kg')} μmol/kg, "
              f"T={cce_record.get('temperature_c')}°C, "
              f"lat={cce_record.get('lat')}, lon={cce_record.get('lon')}")

        # ── 2. Build input window ─────────────────────────────────────────────
        # Extract date from key path e.g. cce-moorings/2024/01/15/file.nc
        parts = key.split("/")
        try:
            trigger_date = date(int(parts[1]), int(parts[2]), int(parts[3]))
        except (IndexError, ValueError):
            trigger_date = date.today()

        snapshots = _build_window(cce_record, trigger_date)
        print(f"[trigger] Built window of {len(snapshots)} snapshots for {trigger_date}")

        # ── 3. Call SageMaker endpoint ────────────────────────────────────────
        try:
            result = _invoke_endpoint(snapshots)
        except Exception as e:
            print(f"[trigger] Endpoint invocation failed: {e}")
            continue

        print(f"[trigger] Inference result: "
              f"{result['node_count']} nodes, "
              f"{result.get('hypoxia_count', 0)} hypoxia flags, "
              f"model_version={result.get('model_version')}")

        # ── 4. Check for hypoxia and write alert ──────────────────────────────
        if result.get("hypoxia_count", 0) > 0:
            predictions = result.get("predictions", [])
            min_do = min(predictions) if predictions else None
            positions = result.get("positions", [])

            # Find worst node (lowest DO)
            worst_idx = predictions.index(min_do) if predictions else None
            worst_pos = positions[worst_idx] if (worst_idx is not None and
                                                  worst_idx < len(positions)) else None

            alert = {
                "alert_id": f"hypoxia_{trigger_date}_{datetime.now(timezone.utc).strftime('%H%M%S')}",
                "type": "HYPOXIA",
                "severity": "HIGH" if min_do < 31.25 else "MEDIUM",  # <1.0 mg/L = HIGH
                "trigger_date": str(trigger_date),
                "trigger_source": "cce_mooring",
                "source_file": key,
                "cce_current_do_umol": cce_record.get("dissolved_oxygen_umol_kg"),
                "cce_location": {
                    "lat": cce_record.get("lat"),
                    "lon": cce_record.get("lon"),
                },
                "predicted_min_do_umol": min_do,
                "predicted_min_do_mgl": round(min_do * 0.032, 3) if min_do else None,
                "hypoxia_threshold_umol": HYPOXIA_THRESHOLD_UMOL,
                "hypoxia_node_count": result.get("hypoxia_count"),
                "total_node_count": result.get("node_count"),
                "worst_zone": {
                    "lat": worst_pos[0] if worst_pos else None,
                    "lon": worst_pos[1] if worst_pos else None,
                    "predicted_do_umol": min_do,
                },
                "model_version": result.get("model_version"),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "message": (
                    f"Hypoxia predicted in {result.get('hypoxia_count')} zones. "
                    f"Minimum predicted DO: {round(min_do * 0.032, 2) if min_do else 'N/A'} mg/L "
                    f"(threshold: {HYPOXIA_THRESHOLD_MGL} mg/L). "
                    f"Recommend redirecting vessels from affected zones."
                ),
            }
            alert_key = _write_alert(alert)
            print(f"[trigger] Hypoxia alert: {alert['alert_id']} — "
                  f"min DO={alert.get('predicted_min_do_mgl')} mg/L")
        else:
            print(f"[trigger] No hypoxia detected. All predicted DO above threshold.")

    return {"statusCode": 200}

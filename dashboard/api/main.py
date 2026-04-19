"""
Phase 7a — Dashboard Backend API (FastAPI).

Deployed as AWS Lambda via Mangum, or run locally with uvicorn.

Endpoints:
    GET  /health                         — liveness check
    GET  /predictions?date=YYYY-MM-DD    — GNN predictions as GeoJSON
    GET  /ssh?date=YYYY-MM-DD            — SSH grid as GeoJSON (for map layer)
    GET  /alerts/latest                  — latest hypoxia alert from S3
    GET  /alerts/history?limit=20        — recent alert list
    GET  /lineage?run_id=<id>            — Impulse model lineage JSON
    GET  /lineage/runs                   — list available lineage run IDs
    POST /simulate                       — simulate a mooring reading, run inference

Local dev:
    cd dashboard/api
    uvicorn main:app --reload --port 8000

Lambda deploy:
    Packaged via CDK as a Lambda function (Python 3.12).
    Handler: main.handler  (Mangum wraps FastAPI → Lambda proxy)
"""
import io
import json
import os
from datetime import date, timedelta
from typing import Optional

import boto3
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from pydantic import BaseModel

load_dotenv()

app = FastAPI(
    title="3sharks1blue API",
    description="Ocean Dead Zone Prediction — ML-powered marine hazard monitoring",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURES_BUCKET = os.getenv("FEATURES_BUCKET_NAME", "3sharks1blue-features")
PROCESSED_BUCKET = os.getenv("PROCESSED_BUCKET_NAME", "3sharks1blue-processed")
ENDPOINT_NAME = os.getenv("ENDPOINT_NAME", "3sharks1blue-inference")

s3 = boto3.client("s3")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _s3_list(bucket: str, prefix: str) -> list[str]:
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def _s3_read_json(bucket: str, key: str) -> dict | list:
    resp = s3.get_object(Bucket=bucket, Key=key)
    return json.loads(resp["Body"].read())


def _load_graph_for_date(target_date: date) -> Optional[dict]:
    """
    Load a graph .pt and convert to GeoJSON FeatureCollection for the map.
    Returns None if no graph exists for this date.
    """
    try:
        import torch
        key = (f"graphs/year={target_date.year}/month={target_date.month}/"
               f"day={target_date.day}/graph_{target_date}.pt")
        resp = s3.get_object(Bucket=FEATURES_BUCKET, Key=key)
        graph = torch.load(io.BytesIO(resp["Body"].read()), weights_only=False)

        features = []
        n = graph.num_nodes
        x = graph.x.tolist() if graph.x is not None else [[0] * 6] * n
        pos = graph.pos.tolist() if graph.pos is not None else [[0, 0]] * n
        y = graph.y.squeeze(1).tolist() if (graph.y is not None) else [None] * n
        sources = graph.sources if hasattr(graph, "sources") else ["unknown"] * n

        for i in range(n):
            lat, lon = pos[i][0], pos[i][1]
            feats = x[i]
            do_pred = y[i]
            is_hypoxic = (do_pred is not None and do_pred < 62.5)
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "node_id": i,
                    "source": sources[i] if i < len(sources) else "unknown",
                    "temperature_c": feats[0],
                    "salinity_psu": feats[1],
                    "dissolved_oxygen_umol_kg": feats[2],
                    "pressure_dbar": feats[3],
                    "chlorophyll_ug_l": feats[4],
                    "ph": feats[5],
                    "predicted_do_umol": do_pred,
                    "predicted_do_mgl": round(do_pred * 0.032, 3) if do_pred else None,
                    "is_hypoxic": is_hypoxic,
                    "risk_level": (
                        "HIGH" if (do_pred and do_pred < 31.25) else
                        "MEDIUM" if (do_pred and do_pred < 62.5) else
                        "LOW"
                    ),
                },
            })

        return {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {
                "date": str(target_date),
                "node_count": n,
                "hypoxic_count": sum(1 for f in features if f["properties"]["is_hypoxic"]),
                "model_version": getattr(graph, "date", str(target_date)),
            },
        }
    except Exception as e:
        return None


def _load_ssh_for_date(target_date: date) -> Optional[dict]:
    """Load SSH grid Parquet and return as GeoJSON for the animation layer."""
    try:
        import pandas as pd
        prefix = (f"derived/currents/year={target_date.year}/"
                  f"month={target_date.month}/day={target_date.day}/")
        keys = _s3_list(FEATURES_BUCKET, prefix)
        if not keys:
            return None

        frames = []
        for key in keys[:1]:  # first file is enough for visualization
            resp = s3.get_object(Bucket=FEATURES_BUCKET, Key=key)
            frames.append(pd.read_parquet(io.BytesIO(resp["Body"].read())))
        df = frames[0]

        features = []
        for _, row in df.iterrows():
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [row["lon"], row["lat"]]},
                "properties": {
                    "u_ms": row.get("u_ms"),
                    "v_ms": row.get("v_ms"),
                    "speed_ms": row.get("speed_ms"),
                },
            })
        return {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {"date": str(target_date)},
        }
    except Exception:
        return None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "3sharks1blue-api"}


@app.get("/predictions")
def get_predictions(
    prediction_date: str = Query(
        default=None,
        alias="date",
        description="YYYY-MM-DD. Defaults to most recent available.",
    )
):
    """
    Returns GNN node predictions as GeoJSON FeatureCollection.
    Each feature is a sensor node with predicted DO, risk level, and position.
    """
    if prediction_date:
        target = date.fromisoformat(prediction_date)
    else:
        # Walk back up to 30 days to find most recent graph
        target = date.today()
        for _ in range(30):
            result = _load_graph_for_date(target)
            if result is not None:
                break
            target -= timedelta(days=1)
        else:
            raise HTTPException(404, "No prediction data found in the last 30 days.")

    result = _load_graph_for_date(target)
    if result is None:
        raise HTTPException(404, f"No predictions for date {prediction_date}.")

    # Attach Gemini status summary if no active alert
    try:
        from nlg import generate_status_summary
        node_props = [f["properties"] for f in result["features"]]
        result["nlg_summary"] = generate_status_summary(node_props)
    except Exception:
        result["nlg_summary"] = None

    return result


@app.get("/ssh")
def get_ssh(
    ssh_date: str = Query(default=None, alias="date", description="YYYY-MM-DD")
):
    """Returns geostrophic current vectors as GeoJSON for the map arrow layer."""
    target = date.fromisoformat(ssh_date) if ssh_date else date.today() - timedelta(days=1)
    result = _load_ssh_for_date(target)
    if result is None:
        raise HTTPException(404, f"No SSH/current data for date {ssh_date}.")
    return result


@app.get("/alerts/latest")
def get_latest_alert():
    """
    Returns the most recent hypoxia alert JSON.
    Polls this endpoint every 30s from the frontend alert panel.
    """
    today = date.today()
    for days_back in range(7):
        d = today - timedelta(days=days_back)
        prefix = f"alerts/{d.strftime('%Y/%m/%d')}/"
        keys = _s3_list(PROCESSED_BUCKET, prefix)
        if keys:
            # Most recent file by key name (timestamp-ordered)
            latest_key = sorted(keys)[-1]
            alert = _s3_read_json(PROCESSED_BUCKET, latest_key)

            # Attach Gemini report
            try:
                from nlg import generate_hazard_report
                alert["nlg_report"] = generate_hazard_report(alert)
            except Exception:
                alert["nlg_report"] = alert.get("message")

            return alert

    return {"status": "clear", "message": "No active hypoxia alerts in the last 7 days."}


@app.get("/alerts/history")
def get_alert_history(limit: int = Query(default=20, ge=1, le=100)):
    """Returns the N most recent alert records."""
    all_keys = []
    today = date.today()
    for days_back in range(30):
        d = today - timedelta(days=days_back)
        prefix = f"alerts/{d.strftime('%Y/%m/%d')}/"
        all_keys.extend(_s3_list(PROCESSED_BUCKET, prefix))
        if len(all_keys) >= limit:
            break

    alerts = []
    for key in sorted(all_keys, reverse=True)[:limit]:
        try:
            alerts.append(_s3_read_json(PROCESSED_BUCKET, key))
        except Exception:
            continue
    return {"alerts": alerts, "count": len(alerts)}


@app.get("/lineage")
def get_lineage(run_id: str = Query(default=None, description="Impulse run ID")):
    """
    Returns model lineage JSON for the Lineage Panel.
    If run_id is omitted, returns the most recent run.
    """
    if run_id is None:
        runs_prefix = "models/lineage/"
        keys = _s3_list(FEATURES_BUCKET, runs_prefix)
        run_ids = sorted({k.split("/")[2] for k in keys if len(k.split("/")) > 2}, reverse=True)
        if not run_ids:
            raise HTTPException(404, "No lineage data found.")
        run_id = run_ids[0]

    try:
        summary = _s3_read_json(FEATURES_BUCKET, f"models/lineage/{run_id}/summary.json")
    except Exception:
        summary = {}

    try:
        iterations = _s3_read_json(FEATURES_BUCKET, f"models/lineage/{run_id}/iterations.json")
    except Exception:
        iterations = []

    try:
        importance = _s3_read_json(FEATURES_BUCKET, f"models/lineage/{run_id}/feature_importance.json")
    except Exception:
        importance = []

    return {
        "run_id": run_id,
        "summary": summary,
        "iterations": iterations,
        "feature_importance": importance,
    }


@app.get("/lineage/runs")
def list_lineage_runs():
    """Lists all available Impulse run IDs."""
    keys = _s3_list(FEATURES_BUCKET, "models/lineage/")
    run_ids = sorted({k.split("/")[2] for k in keys if len(k.split("/")) > 2}, reverse=True)
    return {"run_ids": run_ids}


class SimulateRequest(BaseModel):
    temperature_c: float = 15.0
    salinity_psu: float = 33.5
    dissolved_oxygen_umol_kg: float = 50.0   # below threshold to demo alert
    pressure_dbar: float = 10.0
    chlorophyll_ug_l: float = 1.5
    ph: float = 7.9
    lat: float = 33.5
    lon: float = -118.2
    date: Optional[str] = None


@app.post("/simulate")
def simulate(req: SimulateRequest):
    """
    Accept simulated mooring values, run inference via SageMaker,
    return updated predictions + alert if threshold crossed.
    This powers the live demo 'trigger' button on the dashboard.
    """
    import boto3 as _boto3

    target_date = date.fromisoformat(req.date) if req.date else date.today()
    features = [
        req.temperature_c,
        req.salinity_psu,
        req.dissolved_oxygen_umol_kg,
        req.pressure_dbar,
        req.chlorophyll_ug_l,
        req.ph,
    ]

    # Build a minimal T=7 window: 6 padding snapshots + 1 live snapshot
    single_node_snap = {
        "x": [features],
        "edge_index": [[], []],
        "edge_attr": [],
        "pos": [[req.lat, req.lon]],
    }
    snapshots = [single_node_snap] * 7

    # Try to replace with real historical graphs where available
    for i in range(6, -1, -1):
        d = target_date - timedelta(days=i)
        real = _load_graph_for_date(d)
        if real and real.get("features"):
            # Convert GeoJSON back to snapshot format
            n = len(real["features"])
            x_rows = []
            pos_rows = []
            for f in real["features"]:
                p = f["properties"]
                x_rows.append([
                    p.get("temperature_c") or 0,
                    p.get("salinity_psu") or 0,
                    p.get("dissolved_oxygen_umol_kg") or 0,
                    p.get("pressure_dbar") or 0,
                    p.get("chlorophyll_ug_l") or 0,
                    p.get("ph") or 0,
                ])
                coords = f["geometry"]["coordinates"]
                pos_rows.append([coords[1], coords[0]])  # lat, lon
            snapshots[6 - i] = {
                "x": x_rows,
                "edge_index": [[], []],
                "edge_attr": [],
                "pos": pos_rows,
            }

    # Call SageMaker
    try:
        sm = _boto3.client("sagemaker-runtime")
        response = sm.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"snapshots": snapshots}),
        )
        result = json.loads(response["Body"].read())
    except Exception as e:
        # Fallback: mock response for demo when endpoint not yet deployed
        pred_do = req.dissolved_oxygen_umol_kg * 0.9  # simulate slight decline
        result = {
            "predictions": [pred_do],
            "node_count": 1,
            "hypoxia_flags": [pred_do < 62.5],
            "hypoxia_count": 1 if pred_do < 62.5 else 0,
            "positions": [[req.lat, req.lon]],
            "model_version": "mock",
            "_note": f"SageMaker unavailable ({e}), using mock prediction.",
        }

    # Generate Gemini report if hypoxic
    nlg_report = None
    if result.get("hypoxia_count", 0) > 0:
        min_do = min(result.get("predictions", [req.dissolved_oxygen_umol_kg]))
        mock_alert = {
            "severity": "HIGH" if min_do < 31.25 else "MEDIUM",
            "predicted_min_do_umol": min_do,
            "predicted_min_do_mgl": round(min_do * 0.032, 3),
            "cce_current_do_umol": req.dissolved_oxygen_umol_kg,
            "cce_location": {"lat": req.lat, "lon": req.lon},
            "worst_zone": {"lat": req.lat, "lon": req.lon, "predicted_do_umol": min_do},
            "hypoxia_node_count": result.get("hypoxia_count"),
            "total_node_count": result.get("node_count"),
        }
        try:
            from nlg import generate_hazard_report
            nlg_report = generate_hazard_report(mock_alert)
        except Exception:
            pass

    return {
        "input": req.model_dump(),
        "prediction": result,
        "hypoxia_detected": result.get("hypoxia_count", 0) > 0,
        "nlg_report": nlg_report,
    }


# Lambda handler (Mangum wraps FastAPI for API Gateway / Function URL)
handler = Mangum(app, lifespan="off")

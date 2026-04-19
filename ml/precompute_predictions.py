"""
Precompute predictions from trained model and export as GeoJSON to S3.

Runs after training/evaluation (outside Lambda) to produce lightweight
GeoJSON files that the dashboard Lambda can read without needing torch.

Output: s3://3sharks1blue-features/geojson/year=/month=/day=/predictions.json

Usage:
    python precompute_predictions.py --run_id 20240115T120000 \
        --start 2024-01-01 --end 2024-01-31

    python precompute_predictions.py --run_id 20240115T120000 --local
"""
import argparse
import io
import json
import os
import sys
from datetime import date, timedelta

import boto3
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "model"))
from gnn_model import STGCN
from ocean_dataset import OceanGraphDataset

FEATURES_BUCKET = "3sharks1blue-features"
CHECKPOINTS_PREFIX = "models/checkpoints"
GEOJSON_PREFIX = "geojson"
HYPOXIA_THRESHOLD = 62.5  # μmol/kg


def load_checkpoint(run_id, local=False):
    key = f"{CHECKPOINTS_PREFIX}/{run_id}/best.pt"
    if local:
        return torch.load(f"stgcn_{run_id}_best.pt", map_location="cpu", weights_only=False)
    s3 = boto3.client("s3")
    resp = s3.get_object(Bucket=FEATURES_BUCKET, Key=key)
    return torch.load(io.BytesIO(resp["Body"].read()), map_location="cpu", weights_only=False)


def graph_to_geojson(graph, predictions, target_date: date) -> dict:
    """Convert a PyG graph + model predictions to a GeoJSON FeatureCollection."""
    n = graph.num_nodes
    pos = graph.pos.tolist() if graph.pos is not None else [[0, 0]] * n
    x = graph.x.tolist() if graph.x is not None else [[0] * 6] * n
    sources = graph.sources if hasattr(graph, "sources") else ["unknown"] * n
    pred_list = predictions.squeeze(1).tolist()

    features = []
    for i in range(n):
        lat, lon = pos[i][0], pos[i][1]
        feats = x[i]
        do_pred = pred_list[i]
        is_hypoxic = do_pred < HYPOXIA_THRESHOLD
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "node_id": i,
                "source": sources[i] if i < len(sources) else "unknown",
                "temperature_c": round(feats[0], 3),
                "salinity_psu": round(feats[1], 3),
                "dissolved_oxygen_umol_kg": round(feats[2], 3),
                "pressure_dbar": round(feats[3], 3),
                "chlorophyll_ug_l": round(feats[4], 3),
                "ph": round(feats[5], 3),
                "predicted_do_umol": round(do_pred, 3),
                "predicted_do_mgl": round(do_pred * 0.032, 4),
                "is_hypoxic": is_hypoxic,
                "risk_level": (
                    "HIGH" if do_pred < 31.25 else
                    "MEDIUM" if do_pred < 62.5 else
                    "LOW"
                ),
            },
        })

    hypoxic = sum(1 for f in features if f["properties"]["is_hypoxic"])
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "date": str(target_date),
            "node_count": n,
            "hypoxic_count": hypoxic,
            "model_version": run_id if "run_id" in dir() else "unknown",
        },
    }


def precompute_date(model, cfg, target_date: date, local: bool, s3_client) -> bool:
    """Run inference on one date's graph and upload GeoJSON. Returns True if succeeded."""
    y, m, d = target_date.year, target_date.month, target_date.day

    # Load graph window ending on this date
    window = cfg.get("temporal_window", 7)
    snapshots = []
    try:
        for i in range(window - 1, -1, -1):
            snap_date = target_date - timedelta(days=i)
            key = (f"graphs/year={snap_date.year}/month={snap_date.month}/"
                   f"day={snap_date.day}/graph_{snap_date}.pt")
            if local:
                path = f"./data/{key}"
                if not os.path.exists(path):
                    return False
                snap = torch.load(path, weights_only=False)
            else:
                resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=key)
                snap = torch.load(io.BytesIO(resp["Body"].read()), weights_only=False)
            snapshots.append(snap)
    except Exception as e:
        print(f"  Skip {target_date}: {e}")
        return False

    if len(snapshots) < window:
        print(f"  Skip {target_date}: only {len(snapshots)}/{window} snapshots available.")
        return False

    model.eval()
    with torch.no_grad():
        preds = model(snapshots)  # (N, 1)

    last_snap = snapshots[-1]
    geojson = graph_to_geojson(last_snap, preds, target_date)
    payload = json.dumps(geojson).encode()

    out_key = f"{GEOJSON_PREFIX}/year={y}/month={m}/day={d}/predictions.json"
    if local:
        import pathlib
        path = f"./data/{out_key}"
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(payload)
    else:
        s3_client.put_object(
            Bucket=FEATURES_BUCKET, Key=out_key,
            Body=payload, ContentType="application/json"
        )

    hypoxic = geojson["metadata"]["hypoxic_count"]
    print(f"  {target_date}: {geojson['metadata']['node_count']} nodes, "
          f"{hypoxic} hypoxic → {'s3://'+FEATURES_BUCKET+'/' if not local else './data/'}{out_key}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--start", default=str(date.today() - timedelta(days=30)))
    parser.add_argument("--end", default=str(date.today()))
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()

    global run_id
    run_id = args.run_id
    s3 = None if args.local else boto3.client("s3")

    print(f"[precompute] Loading checkpoint {run_id}...")
    ckpt = load_checkpoint(run_id, local=args.local)
    cfg = ckpt["config"]

    model = STGCN(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  Config: {cfg}")

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    current = start
    ok, skipped = 0, 0
    while current <= end:
        if precompute_date(model, cfg, current, args.local, s3):
            ok += 1
        else:
            skipped += 1
        current += timedelta(days=1)

    print(f"\n[precompute] Done: {ok} dates exported, {skipped} skipped.")


if __name__ == "__main__":
    main()

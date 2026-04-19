"""
Phase 3d — Target label construction for GNN training.

Aligns CalCOFI station dissolved oxygen (DO) readings to nearest graph nodes
(within 50 km) and creates 72-hour-ahead (3-day) DO labels.

Steps:
1. Load CalCOFI Parquet for day T+3 (the target)
2. Load graph .pt for day T (the input)
3. For each CalCOFI DO reading, find nearest node in graph T
4. If within 50 km, attach DO label to that node
5. Save augmented graph (with .y tensor) back to same S3 prefix

Output: overwrites graph_YYYY-MM-DD.pt with .y attribute populated.
        Also writes a separate labels_YYYY-MM-DD.parquet for inspection.

Usage:
    python build_targets.py [--date YYYY-MM-DD] [--local]
    --date: the INPUT date (graph T). Labels come from T+3.
"""
import argparse
import io
import os
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

FEATURES_BUCKET = "3sharks1blue-features"
GRAPHS_PREFIX = "graphs"
MAX_LABEL_DIST_KM = 50.0
HORIZON_DAYS = 3  # 72 hours ahead


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _load_graph(s3_client, y: int, m: int, d: int, local: bool) -> Data | None:
    key = f"{GRAPHS_PREFIX}/year={y}/month={m}/day={d}/graph_{y:04d}-{m:02d}-{d:02d}.pt"
    if local:
        path = f"./data/{key}"
        if not os.path.exists(path):
            return None
        return torch.load(path, weights_only=False)
    else:
        try:
            resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=key)
            buf = io.BytesIO(resp["Body"].read())
            return torch.load(buf, weights_only=False)
        except s3_client.exceptions.NoSuchKey:
            return None
        except Exception as e:
            print(f"  Could not load graph: {e}")
            return None


def _save_graph(s3_client, graph: Data, y: int, m: int, d: int, local: bool):
    key = f"{GRAPHS_PREFIX}/year={y}/month={m}/day={d}/graph_{y:04d}-{m:02d}-{d:02d}.pt"
    buf = io.BytesIO()
    torch.save(graph, buf)
    buf.seek(0)
    if local:
        import pathlib
        local_path = f"./data/{key}"
        pathlib.Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(buf.read())
    else:
        s3_client.put_object(
            Bucket=FEATURES_BUCKET,
            Key=key,
            Body=buf.read(),
            ContentType="application/octet-stream",
        )


def _load_calcofi_parquet(s3_client, y: int, m: int, d: int, local: bool) -> pd.DataFrame:
    prefix = f"source=calcofi/year={y}/month={m}/day={d}/"
    if local:
        import glob
        files = glob.glob(f"./data/{prefix}**/*.parquet", recursive=True)
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        paginator = s3_client.get_paginator("list_objects_v2")
        frames = []
        for page in paginator.paginate(Bucket=FEATURES_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".parquet"):
                    resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=obj["Key"])
                    frames.append(pd.read_parquet(io.BytesIO(resp["Body"].read())))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def process_day(input_date: date, local: bool = False) -> dict:
    """
    Attach 72h DO labels to the graph for input_date.
    Labels are taken from CalCOFI data for input_date + 3 days.
    """
    label_date = input_date + timedelta(days=HORIZON_DAYS)
    y, m, d = input_date.year, input_date.month, input_date.day
    ly, lm, ld = label_date.year, label_date.month, label_date.day

    s3_client = None if local else boto3.client("s3")

    # ── Load graph for input_date ──────────────────────────────────────────────
    graph = _load_graph(s3_client, y, m, d, local)
    if graph is None:
        print(f"[build_targets] No graph for {input_date}, skipping.")
        return {"date": str(input_date), "labelled_nodes": 0}

    n = graph.num_nodes
    print(f"[build_targets] Graph {input_date}: {n} nodes. "
          f"Loading CalCOFI labels from {label_date}...")

    # ── Load CalCOFI DO data for label_date ───────────────────────────────────
    calcofi_df = _load_calcofi_parquet(s3_client, ly, lm, ld, local)

    if calcofi_df.empty:
        print(f"  No CalCOFI data for {label_date} — initialising y as NaN.")
        graph.y = torch.full((n, 1), float("nan"), dtype=torch.float)
        _save_graph(s3_client, graph, y, m, d, local)
        return {"date": str(input_date), "labelled_nodes": 0}

    # Filter to rows with DO readings
    do_col = "dissolved_oxygen_umol_kg"
    if do_col not in calcofi_df.columns:
        print(f"  Column '{do_col}' missing from CalCOFI data.")
        graph.y = torch.full((n, 1), float("nan"), dtype=torch.float)
        _save_graph(s3_client, graph, y, m, d, local)
        return {"date": str(input_date), "labelled_nodes": 0}

    calcofi_df = calcofi_df.dropna(subset=["lat", "lon", do_col])
    if calcofi_df.empty:
        print(f"  No valid DO readings in CalCOFI for {label_date}.")
        graph.y = torch.full((n, 1), float("nan"), dtype=torch.float)
        _save_graph(s3_client, graph, y, m, d, local)
        return {"date": str(input_date), "labelled_nodes": 0}

    # ── Spatial join: assign nearest CalCOFI DO to graph nodes ───────────────
    node_lats = graph.pos[:, 0].numpy()  # (N,)
    node_lons = graph.pos[:, 1].numpy()  # (N,)

    y_labels = np.full(n, float("nan"), dtype=np.float32)
    label_records = []

    calcofi_lats = calcofi_df["lat"].values
    calcofi_lons = calcofi_df["lon"].values
    calcofi_do = calcofi_df[do_col].values

    labelled = 0
    for i in range(n):
        dists = _haversine_km(node_lats[i], node_lons[i], calcofi_lats, calcofi_lons)
        nearest_idx = int(np.argmin(dists))
        nearest_dist = dists[nearest_idx]
        if nearest_dist <= MAX_LABEL_DIST_KM:
            do_val = float(calcofi_do[nearest_idx])
            y_labels[i] = do_val
            labelled += 1
            label_records.append({
                "node_idx": i,
                "node_lat": float(node_lats[i]),
                "node_lon": float(node_lons[i]),
                "calcofi_lat": float(calcofi_lats[nearest_idx]),
                "calcofi_lon": float(calcofi_lons[nearest_idx]),
                "dist_km": float(nearest_dist),
                "do_umol_kg": do_val,
                "input_date": str(input_date),
                "label_date": str(label_date),
            })

    graph.y = torch.tensor(y_labels, dtype=torch.float).unsqueeze(1)  # (N, 1)
    graph.y_date = str(label_date)
    graph.horizon_days = HORIZON_DAYS

    print(f"  Labelled {labelled}/{n} nodes with DO values "
          f"(max dist {MAX_LABEL_DIST_KM} km, "
          f"{calcofi_df.shape[0]} CalCOFI readings available).")

    # ── Save augmented graph ───────────────────────────────────────────────────
    _save_graph(s3_client, graph, y, m, d, local)
    print(f"  Saved augmented graph for {input_date}.")

    # ── Save label inspection parquet ─────────────────────────────────────────
    if label_records:
        labels_df = pd.DataFrame(label_records)
        labels_key = (f"{GRAPHS_PREFIX}/year={y}/month={m}/day={d}/"
                      f"labels_{input_date}.parquet")
        buf = io.BytesIO()
        labels_df.to_parquet(buf, index=False)
        buf.seek(0)
        if local:
            import pathlib
            local_path = f"./data/{labels_key}"
            pathlib.Path(local_path).parent.mkdir(parents=True, exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(buf.read())
        else:
            s3_client.put_object(
                Bucket=FEATURES_BUCKET,
                Key=labels_key,
                Body=buf.read(),
                ContentType="application/octet-stream",
            )

    return {
        "date": str(input_date),
        "label_date": str(label_date),
        "labelled_nodes": labelled,
        "total_nodes": n,
        "calcofi_readings": len(calcofi_df),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today() - timedelta(days=4)),
                        help="Input date (graph date). Labels from date+3.")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()

    start = date.fromisoformat(args.date)
    for i in range(args.days):
        d = start - timedelta(days=i)
        try:
            result = process_day(d, local=args.local)
            print(f"  Result: {result}")
        except Exception as e:
            print(f"  ERROR {d}: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()

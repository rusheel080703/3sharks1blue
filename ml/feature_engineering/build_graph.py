"""
Phase 3c — Graph construction for the ST-GCN.

For each day, builds a PyTorch Geometric Data object:
    Nodes (V): each active sensor observation (Argo, Spray, CCE mooring)
    Node features: [temperature_c, salinity_psu, dissolved_oxygen, pressure_dbar,
                    chlorophyll_ug_l, ph]   → shape (N, 6)
    Edges (E): connect nodes where:
        1. Distance < 200 km
        2. Geostrophic current vector is directionally aligned with the edge
           (dot product of current vector with displacement vector ≥ 0)
    Edge weights: magnitude of geostrophic current at the source node (m/s)

Output: .pt files to s3://3sharks1blue-features/graphs/YYYY/MM/DD/

Usage:
    python build_graph.py [--date YYYY-MM-DD] [--local]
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
MAX_EDGE_DIST_KM = 200.0
NODE_FEATURE_COLS = ["temperature_c", "salinity_psu", "dissolved_oxygen_umol_kg",
                     "pressure_dbar", "chlorophyll_ug_l", "ph"]
SENSOR_SOURCES = ("argo", "spray", "cce")


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _load_parquet_s3(s3_client, prefix: str) -> pd.DataFrame:
    paginator = s3_client.get_paginator("list_objects_v2")
    frames = []
    for page in paginator.paginate(Bucket=FEATURES_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                resp = s3_client.get_object(Bucket=FEATURES_BUCKET, Key=obj["Key"])
                frames.append(pd.read_parquet(io.BytesIO(resp["Body"].read())))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_parquet_local(prefix: str) -> pd.DataFrame:
    import glob
    files = glob.glob(f"./data/{prefix}/**/*.parquet", recursive=True)
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _nearest_current(lat: float, lon: float, currents_df: pd.DataFrame):
    """Return u_ms, v_ms from the nearest grid cell in the currents DataFrame."""
    if currents_df.empty:
        return 0.0, 0.0
    dists = _haversine_km(currents_df["lat"].values, currents_df["lon"].values, lat, lon)
    idx = int(np.argmin(dists))
    row = currents_df.iloc[idx]
    u = row.get("u_ms", 0.0) or 0.0
    v = row.get("v_ms", 0.0) or 0.0
    return float(u), float(v)


def build_graph(nodes_df: pd.DataFrame, currents_df: pd.DataFrame, target_date: date) -> Data:
    """
    Build a PyTorch Geometric Data object.

    nodes_df must have: lat, lon, and at least some of NODE_FEATURE_COLS.
    currents_df must have: lat, lon, u_ms, v_ms.
    """
    # ── Subsample nodes for tractable graph size ──────────────────────────────
    MAX_NODES = int(os.environ.get("BUILD_GRAPH_MAX_NODES", "1000"))
    if len(nodes_df) > MAX_NODES:
        nodes_df = nodes_df.sample(n=MAX_NODES, random_state=42).reset_index(drop=True)
    else:
        nodes_df = nodes_df.reset_index(drop=True)
    n = len(nodes_df)

    # ── Node features ─────────────────────────────────────────────────────────
    feat = np.zeros((n, len(NODE_FEATURE_COLS)), dtype=np.float32)
    for j, col in enumerate(NODE_FEATURE_COLS):
        if col in nodes_df.columns:
            vals = nodes_df[col].values
            feat[:, j] = np.where(np.isnan(vals.astype(float)), 0.0, vals.astype(float))

    # ── Attach current vectors to each node (vectorised nearest-grid lookup) ──
    node_u = np.zeros(n, dtype=np.float64)
    node_v = np.zeros(n, dtype=np.float64)
    if not currents_df.empty:
        c_lats = currents_df["lat"].values
        c_lons = currents_df["lon"].values
        c_u    = currents_df["u_ms"].fillna(0).values if "u_ms" in currents_df.columns else np.zeros(len(currents_df))
        c_v    = currents_df["v_ms"].fillna(0).values if "v_ms" in currents_df.columns else np.zeros(len(currents_df))
        # Batch nearest-neighbour: (n_nodes, n_grid) distance matrix, take argmin per row
        n_lats = nodes_df["lat"].values[:, np.newaxis]   # (n, 1)
        n_lons = nodes_df["lon"].values[:, np.newaxis]
        dist_nc = _haversine_km(n_lats, n_lons, c_lats[np.newaxis, :], c_lons[np.newaxis, :])
        nearest = np.argmin(dist_nc, axis=1)             # (n,)
        node_u = c_u[nearest]
        node_v = c_v[nearest]

    # ── Edge construction (fully vectorised) ──────────────────────────────────
    lats = nodes_df["lat"].values.astype(float)
    lons = nodes_df["lon"].values.astype(float)

    edge_src, edge_dst, edge_attr = [], [], []

    lat_i = lats[:, np.newaxis]
    lon_i = lons[:, np.newaxis]
    dist_mat = _haversine_km(lat_i, lon_i, lats[np.newaxis, :], lons[np.newaxis, :])
    np.fill_diagonal(dist_mat, np.inf)
    close_i, close_j = np.where(dist_mat < MAX_EDGE_DIST_KM)

    if len(close_i) > 0:
        ii_arr = close_i
        jj_arr = close_j

        # Displacement vectors (Cartesian approximation)
        dy = (lats[jj_arr] - lats[ii_arr]) * 111320.0
        dx = (lons[jj_arr] - lons[ii_arr]) * 111320.0 * np.cos(np.radians(lats[ii_arr]))

        # Current vectors at source nodes
        cu = node_u[ii_arr]
        cv = node_v[ii_arr]
        speed = np.sqrt(cu**2 + cv**2)   # (n_pairs,)

        # No-current mask: connect all close neighbours
        no_current = speed < 1e-9

        # Current mask: directional alignment filter
        dot = cu * dx + cv * dy
        disp_mag = np.sqrt(dx**2 + dy**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_theta = np.where(disp_mag > 0, dot / (speed * disp_mag + 1e-12), 0.0)
        aligned = cos_theta >= 0.0

        keep = no_current | aligned
        edge_src = ii_arr[keep].tolist()
        edge_dst = jj_arr[keep].tolist()
        edge_attr = np.where(no_current[keep], 0.0, speed[keep]).tolist()

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_weight = torch.tensor(edge_attr, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros(0, dtype=torch.float)

    data = Data(
        x=torch.tensor(feat, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_weight,
        pos=torch.tensor(np.stack([lats, lons], axis=1), dtype=torch.float),
        num_nodes=n,
    )
    data.date = str(target_date)
    data.node_ids = nodes_df.index.tolist()
    data.feature_names = NODE_FEATURE_COLS
    data.sources = nodes_df["source"].tolist() if "source" in nodes_df.columns else []

    print(f"  Graph: {n} nodes, {edge_index.shape[1]} edges, "
          f"feature shape {data.x.shape}")
    return data


def process_day(target_date: date, local: bool = False) -> dict:
    y, m, d = target_date.year, target_date.month, target_date.day
    s3_client = None if local else boto3.client("s3")

    # ── Load sensor observations ───────────────────────────────────────────────
    frames = []
    for source in SENSOR_SOURCES:
        prefix = f"source={source}/year={y}/month={m}/day={d}/"
        df = _load_parquet_local(prefix) if local else _load_parquet_s3(s3_client, prefix)
        if not df.empty:
            if "source" not in df.columns:
                df["source"] = source
            frames.append(df)

    if not frames:
        print(f"[build_graph] No sensor data for {target_date}, skipping.")
        return {"date": str(target_date), "nodes": 0, "edges": 0}

    nodes_df = pd.concat(frames, ignore_index=True)
    nodes_df = nodes_df.dropna(subset=["lat", "lon"])

    # ── Load geostrophic currents ──────────────────────────────────────────────
    curr_prefix = f"derived/currents/year={y}/month={m}/day={d}/"
    currents_df = _load_parquet_local(curr_prefix) if local else _load_parquet_s3(s3_client, curr_prefix)
    if currents_df.empty:
        print(f"  WARNING: No currents for {target_date} — edges will use distance-only.")

    # ── Build graph ────────────────────────────────────────────────────────────
    print(f"[build_graph] Building graph for {target_date} "
          f"({len(nodes_df)} nodes)...")
    graph = build_graph(nodes_df, currents_df, target_date)

    # ── Serialize + upload ─────────────────────────────────────────────────────
    out_key = f"{GRAPHS_PREFIX}/year={y}/month={m}/day={d}/graph_{target_date}.pt"
    buf = io.BytesIO()
    torch.save(graph, buf)
    buf.seek(0)

    if local:
        import pathlib
        local_path = f"./data/{out_key}"
        pathlib.Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(buf.read())
        print(f"  Saved locally: {local_path}")
    else:
        s3_client.put_object(
            Bucket=FEATURES_BUCKET,
            Key=out_key,
            Body=buf.read(),
            ContentType="application/octet-stream",
        )
        print(f"  Saved: s3://{FEATURES_BUCKET}/{out_key}")

    return {
        "date": str(target_date),
        "nodes": graph.num_nodes,
        "edges": int(graph.edge_index.shape[1]),
        "feature_shape": list(graph.x.shape),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today() - timedelta(days=1)))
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


if __name__ == "__main__":
    main()

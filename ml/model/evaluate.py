"""
Phase 4d — Evaluation script for the trained ST-GCN.

Loads the best checkpoint from S3 (or local), runs on the held-out test set,
and outputs:
    - R², MSE, RMSE overall and per source type
    - prediction vs ground truth scatter plot (saved as PNG)
    - per-node error map (lat/lon → absolute error)

Usage:
    python evaluate.py --run_id 20240115T120000 --start 2023-01-01 --end 2024-12-31
    python evaluate.py --checkpoint ./stgcn_best.pt --local --start 2024-01-01 --end 2024-01-31
"""
import argparse
import io
import json
import math
import os

import boto3
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch_geometric.data import Data

from gnn_model import STGCN, r2_score
from ocean_dataset import OceanGraphDataset

FEATURES_BUCKET = "3sharks1blue-features"
CHECKPOINTS_PREFIX = "models/checkpoints"


def load_checkpoint(run_id: str = None, checkpoint_path: str = None, local: bool = False) -> dict:
    if checkpoint_path and os.path.exists(checkpoint_path):
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if run_id:
        key = f"{CHECKPOINTS_PREFIX}/{run_id}/best.pt"
        if local:
            path = f"stgcn_{run_id}_best.pt"
            return torch.load(path, map_location="cpu", weights_only=False)
        else:
            resp = boto3.client("s3").get_object(Bucket=FEATURES_BUCKET, Key=key)
            buf = io.BytesIO(resp["Body"].read())
            return torch.load(buf, map_location="cpu", weights_only=False)
    raise ValueError("Provide either --run_id or --checkpoint path.")


def evaluate(
    checkpoint: dict,
    start: str,
    end: str,
    local: bool = False,
    output_dir: str = ".",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = checkpoint["config"]
    run_id = checkpoint.get("run_id", "unknown")

    print(f"[evaluate] Run ID: {run_id}")
    print(f"  Best epoch: {checkpoint['epoch']}, val_R²: {checkpoint.get('val_r2', 'N/A')}")
    print(f"  Config: {json.dumps(cfg, indent=2)}")

    # ── Rebuild model ─────────────────────────────────────────────────────────
    model = STGCN(**cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # ── Load test split ───────────────────────────────────────────────────────
    full_ds = OceanGraphDataset(
        start=start, end=end,
        window=cfg["temporal_window"],
        local=local,
    )
    _, _, test_ds = full_ds.split()
    print(f"  Test samples: {len(test_ds)}")

    if len(test_ds) == 0:
        print("  No test samples. Widen date range.")
        return

    # ── Inference ─────────────────────────────────────────────────────────────
    all_preds, all_targets = [], []
    all_lats, all_lons, all_sources = [], [], []

    with torch.no_grad():
        for i in range(len(test_ds)):
            snapshots, y = test_ds[i]
            snaps_dev = [s.to(device) for s in snapshots]
            y_dev = y.to(device)

            pred = model(snaps_dev)  # (N, 1)

            mask = ~torch.isnan(y_dev)
            if mask.sum() == 0:
                continue

            all_preds.append(pred[mask].cpu())
            all_targets.append(y_dev[mask].cpu())

            # Positional info for spatial error map
            last_snap = snapshots[-1]
            if hasattr(last_snap, "pos") and last_snap.pos is not None:
                all_lats.extend(last_snap.pos[mask.cpu(), 0].tolist())
                all_lons.extend(last_snap.pos[mask.cpu(), 1].tolist())
            if hasattr(last_snap, "sources"):
                src = last_snap.sources
                masked_idx = mask.cpu().nonzero(as_tuple=True)[0].tolist()
                for idx in masked_idx:
                    all_sources.append(src[idx] if idx < len(src) else "unknown")

    if not all_preds:
        print("  No labelled nodes in test set — cannot evaluate.")
        return

    preds_t = torch.cat(all_preds, dim=0).squeeze()
    targets_t = torch.cat(all_targets, dim=0).squeeze()

    # ── Metrics ───────────────────────────────────────────────────────────────
    mse = float(((preds_t - targets_t) ** 2).mean())
    rmse = math.sqrt(mse)
    r2 = r2_score(preds_t.unsqueeze(1), targets_t.unsqueeze(1))
    mae = float((preds_t - targets_t).abs().mean())

    print(f"\n  === Test Set Metrics ===")
    print(f"  R²:   {r2:.4f}  (target > 0.85: {'PASS' if r2 > 0.85 else 'FAIL'})")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  N (labelled nodes): {len(preds_t)}")

    metrics = {"r2": r2, "mse": mse, "rmse": rmse, "mae": mae, "n": len(preds_t)}

    # Per-source breakdown
    if all_sources:
        source_df = pd.DataFrame({
            "pred": preds_t.numpy(),
            "target": targets_t.numpy(),
            "source": all_sources,
        })
        print("\n  === Per-Source Metrics ===")
        for src, grp in source_df.groupby("source"):
            src_p = torch.tensor(grp["pred"].values).unsqueeze(1)
            src_t = torch.tensor(grp["target"].values).unsqueeze(1)
            src_r2 = r2_score(src_p, src_t)
            src_mse = float(((src_p - src_t)**2).mean())
            print(f"  {src:12s} — R²={src_r2:.4f}, MSE={src_mse:.4f}, n={len(grp)}")
            metrics[f"r2_{src}"] = src_r2
            metrics[f"mse_{src}"] = src_mse

    # ── Scatter plot: predicted vs ground truth ───────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(targets_t.numpy(), preds_t.numpy(), alpha=0.3, s=4, c="#1f77b4")
    lo = min(targets_t.min().item(), preds_t.min().item())
    hi = max(targets_t.max().item(), preds_t.max().item())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="1:1 line")
    ax.set_xlabel("Observed DO (μmol/kg)")
    ax.set_ylabel("Predicted DO (μmol/kg)")
    ax.set_title(f"ST-GCN 72h DO Prediction\nR²={r2:.3f}  RMSE={rmse:.3f}")
    ax.legend()
    scatter_path = os.path.join(output_dir, f"scatter_{run_id}.png")
    plt.tight_layout()
    plt.savefig(scatter_path, dpi=150)
    plt.close()
    print(f"\n  Scatter plot: {scatter_path}")

    # ── Spatial error map ─────────────────────────────────────────────────────
    if all_lats and all_lons:
        errors = (preds_t - targets_t).abs().numpy()
        fig, ax = plt.subplots(figsize=(12, 6))
        sc = ax.scatter(all_lons, all_lats, c=errors, cmap="YlOrRd",
                        s=8, alpha=0.7, vmin=0, vmax=np.percentile(errors, 95))
        plt.colorbar(sc, ax=ax, label="|Error| DO (μmol/kg)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Node-level Absolute Error — {run_id}")
        map_path = os.path.join(output_dir, f"error_map_{run_id}.png")
        plt.tight_layout()
        plt.savefig(map_path, dpi=150)
        plt.close()
        print(f"  Error map:    {map_path}")

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    metrics_path = os.path.join(output_dir, f"metrics_{run_id}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics JSON: {metrics_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", default=None, help="Checkpoint run ID (timestamp string).")
    parser.add_argument("--checkpoint", default=None, help="Path to local .pt checkpoint.")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--output_dir", default="./eval_output")
    args = parser.parse_args()

    ckpt = load_checkpoint(
        run_id=args.run_id,
        checkpoint_path=args.checkpoint,
        local=args.local,
    )
    evaluate(
        checkpoint=ckpt,
        start=args.start,
        end=args.end,
        local=args.local,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

"""
Phase 4c — Training script for the ST-GCN.

Training strategy:
    - Adam optimizer
    - Cosine annealing LR scheduler
    - Early stopping on val MSE (patience=10)
    - Best checkpoint saved to s3://3sharks1blue-features/models/checkpoints/

Usage:
    # Full S3 training
    python train.py --start 2023-01-01 --end 2024-12-31

    # Local quick test (2 epochs, small date range)
    python train.py --start 2024-01-01 --end 2024-01-14 --local --epochs 2

SageMaker entry point: uses SM_HP_* env vars if present (see sagemaker_train.py).
"""
import argparse
import io
import json
import math
import os
import time
from datetime import datetime

import boto3
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from gnn_model import STGCN, masked_mse_loss, r2_score
from ocean_dataset import OceanGraphDataset, collate_fn

FEATURES_BUCKET = "3sharks1blue-features"
CHECKPOINTS_PREFIX = "models/checkpoints"


def _save_checkpoint(state: dict, run_id: str, epoch: int, local: bool, local_dir: str = "."):
    fname = f"stgcn_{run_id}_epoch{epoch:03d}.pt"
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    if local:
        path = os.path.join(local_dir, fname)
        with open(path, "wb") as f:
            f.write(buf.read())
        return path
    else:
        key = f"{CHECKPOINTS_PREFIX}/{run_id}/{fname}"
        boto3.client("s3").put_object(
            Bucket=FEATURES_BUCKET,
            Key=key,
            Body=buf.read(),
            ContentType="application/octet-stream",
        )
        return f"s3://{FEATURES_BUCKET}/{key}"


def _save_best_checkpoint(state: dict, run_id: str, local: bool, local_dir: str = "."):
    fname = f"stgcn_{run_id}_best.pt"
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    if local:
        path = os.path.join(local_dir, fname)
        with open(path, "wb") as f:
            f.write(buf.read())
        print(f"  Best checkpoint saved locally: {path}")
        return path
    else:
        key = f"{CHECKPOINTS_PREFIX}/{run_id}/best.pt"
        boto3.client("s3").put_object(
            Bucket=FEATURES_BUCKET,
            Key=key,
            Body=buf.read(),
            ContentType="application/octet-stream",
        )
        print(f"  Best checkpoint → s3://{FEATURES_BUCKET}/{key}")
        return f"s3://{FEATURES_BUCKET}/{key}"


def run_epoch(model, samples, optimizer, train: bool, device):
    """
    Run one epoch over a list of (snapshots, y) pairs.
    Returns avg_loss, avg_r2.
    """
    model.train(train)
    total_loss = 0.0
    all_preds, all_targets = [], []

    for snapshots, y in samples:
        # Move snapshots to device
        snaps_dev = []
        for snap in snapshots:
            snaps_dev.append(snap.to(device))
        y_dev = y.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            pred = model(snaps_dev)           # (N, 1)
            loss = masked_mse_loss(pred, y_dev)
            if train and loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        total_loss += loss.item()
        all_preds.append(pred.detach())
        all_targets.append(y_dev.detach())

    avg_loss = total_loss / max(len(samples), 1)
    all_preds_t = torch.cat(all_preds, dim=0)
    all_targets_t = torch.cat(all_targets, dim=0)
    avg_r2 = r2_score(all_preds_t, all_targets_t)
    return avg_loss, avg_r2


def train(
    start: str,
    end: str,
    hidden_dim: int = 128,
    temporal_dim: int = 128,
    num_gcn_layers: int = 3,
    temporal_window: int = 7,
    gru_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 5e-4,
    epochs: int = 100,
    patience: int = 10,
    batch_size: int = 1,   # graph sizes vary per day — default 1
    local: bool = False,
    cache_dir: str = None,
    checkpoint_every: int = 10,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    print(f"[train] Run ID: {run_id}")
    print(f"  Device: {device}, epochs: {epochs}, patience: {patience}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    full_ds = OceanGraphDataset(
        start=start, end=end,
        window=temporal_window,
        local=local,
        cache_dir=cache_dir,
    )
    if len(full_ds) == 0:
        print("ERROR: No samples in dataset. Check date range and graph availability.")
        return

    train_ds, val_ds, test_ds = full_ds.split()
    print(f"  Splits — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    # Flatten samples for simple iteration (no DataLoader — variable graph sizes)
    train_samples = [train_ds[i] for i in range(len(train_ds))]
    val_samples = [val_ds[i] for i in range(len(val_ds))]

    # ── Model ─────────────────────────────────────────────────────────────────
    model = STGCN(
        in_channels=6,
        hidden_dim=hidden_dim,
        temporal_dim=temporal_dim,
        num_gcn_layers=num_gcn_layers,
        temporal_window=temporal_window,
        gru_layers=gru_layers,
        dropout=dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_r2 = run_epoch(model, train_samples, optimizer, train=True, device=device)
        val_loss, val_r2 = run_epoch(model, val_samples, optimizer, train=False, device=device)
        scheduler.step()

        elapsed = time.time() - t0
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_r2": round(train_r2, 4) if not math.isnan(train_r2) else None,
            "val_r2": round(val_r2, 4) if not math.isnan(val_r2) else None,
            "lr": round(scheduler.get_last_lr()[0], 8),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(record)
        print(f"  Epoch {epoch:03d}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
              f"val_R²={val_r2:.4f}, lr={record['lr']:.2e}, {elapsed:.1f}s")

        # Periodic checkpoint
        if epoch % checkpoint_every == 0:
            _save_checkpoint(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(), "val_loss": val_loss,
                 "config": {
                     "hidden_dim": hidden_dim, "temporal_dim": temporal_dim,
                     "num_gcn_layers": num_gcn_layers, "temporal_window": temporal_window,
                     "gru_layers": gru_layers, "dropout": dropout,
                 }},
                run_id, epoch, local
            )

        # Best model tracking
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_r2": val_r2,
                "train_loss": train_loss,
                "run_id": run_id,
                "config": {
                    "in_channels": 6,
                    "hidden_dim": hidden_dim,
                    "temporal_dim": temporal_dim,
                    "num_gcn_layers": num_gcn_layers,
                    "temporal_window": temporal_window,
                    "gru_layers": gru_layers,
                    "dropout": dropout,
                },
            }
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(patience={patience}, best val_loss={best_val_loss:.4f})")
                break

    # ── Save best checkpoint ──────────────────────────────────────────────────
    if best_state:
        ckpt_path = _save_best_checkpoint(best_state, run_id, local)

        # Save training history alongside checkpoint
        hist_key = f"{CHECKPOINTS_PREFIX}/{run_id}/history.json"
        hist_json = json.dumps(history, indent=2).encode()
        if local:
            with open(f"history_{run_id}.json", "wb") as f:
                f.write(hist_json)
        else:
            boto3.client("s3").put_object(
                Bucket=FEATURES_BUCKET, Key=hist_key,
                Body=hist_json, ContentType="application/json"
            )

        print(f"\n[train] Done. Best epoch={best_state['epoch']}, "
              f"val_loss={best_state['val_loss']:.4f}, "
              f"val_R²={best_state.get('val_r2', 'N/A')}")
        print(f"  Target R² > 0.85: {'PASS' if (best_state.get('val_r2') or 0) > 0.85 else 'not yet'}")
        return best_state, history

    print("[train] No model trained (no val improvement detected).")
    return None, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--temporal_dim", type=int, default=128)
    parser.add_argument("--num_gcn_layers", type=int, default=3)
    parser.add_argument("--temporal_window", type=int, default=7)
    parser.add_argument("--gru_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--cache_dir", default=None)
    args = parser.parse_args()

    train(
        start=args.start,
        end=args.end,
        hidden_dim=args.hidden_dim,
        temporal_dim=args.temporal_dim,
        num_gcn_layers=args.num_gcn_layers,
        temporal_window=args.temporal_window,
        gru_layers=args.gru_layers,
        dropout=args.dropout,
        learning_rate=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        local=args.local,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()

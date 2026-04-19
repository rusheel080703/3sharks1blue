"""
Phase 5b — Feature importance analysis via permutation testing.

Ranks the 6 node features by their impact on val R² using
permutation feature importance: for each feature, randomly shuffle
its values across nodes and measure the drop in performance.

Also integrates with Impulse MLE Agent's feature selection API
to let the agent propose which features to drop before retraining.

Output:
    - Ranked feature importance table (printed + saved as JSON)
    - Recommendation: which features to keep vs. drop
    - Optionally triggers a retrain with the reduced feature set

Usage:
    python feature_importance.py --run_id 20240115T120000
    python feature_importance.py --checkpoint ./stgcn_best.pt --local
"""
import argparse
import io
import json
import os
import sys

import boto3
import numpy as np
import torch

# Allow imports from ml/model/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from gnn_model import STGCN, r2_score
from ocean_dataset import OceanGraphDataset

FEATURES_BUCKET = "3sharks1blue-features"
CHECKPOINTS_PREFIX = "models/checkpoints"
LINEAGE_PREFIX = "models/lineage"

ALL_FEATURES = [
    "temperature_c",
    "salinity_psu",
    "dissolved_oxygen_umol_kg",
    "pressure_dbar",
    "chlorophyll_ug_l",
    "ph",
]
# Drop threshold: if permuting a feature causes < 0.01 drop in R², it's low-importance
IMPORTANCE_DROP_THRESHOLD = 0.01


def load_checkpoint(run_id=None, checkpoint_path=None, local=False) -> dict:
    if checkpoint_path and os.path.exists(checkpoint_path):
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    key = f"{CHECKPOINTS_PREFIX}/{run_id}/best.pt"
    if local:
        return torch.load(f"stgcn_{run_id}_best.pt", map_location="cpu", weights_only=False)
    resp = boto3.client("s3").get_object(Bucket=FEATURES_BUCKET, Key=key)
    return torch.load(io.BytesIO(resp["Body"].read()), map_location="cpu", weights_only=False)


def _baseline_r2(model, val_samples, device) -> float:
    """Compute R² on val samples without any permutation."""
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for snapshots, y in val_samples:
            snaps_dev = [s.to(device) for s in snapshots]
            pred = model(snaps_dev)
            mask = ~torch.isnan(y.to(device))
            if mask.sum() == 0:
                continue
            all_preds.append(pred[mask].cpu())
            all_targets.append(y.to(device)[mask].cpu())
    if not all_preds:
        return float("nan")
    p = torch.cat(all_preds)
    t = torch.cat(all_targets)
    return r2_score(p.unsqueeze(1), t.unsqueeze(1))


def _permuted_r2(model, val_samples, device, feature_idx: int, n_repeats: int = 3) -> float:
    """
    Compute average R² when feature `feature_idx` is randomly shuffled.
    Lower score = higher importance.
    """
    model.eval()
    scores = []
    for _ in range(n_repeats):
        all_preds, all_targets = [], []
        with torch.no_grad():
            for snapshots, y in val_samples:
                # Permute the target feature across all nodes in all snapshots
                perturbed = []
                for snap in snapshots:
                    s = snap.clone()
                    perm = torch.randperm(s.x.shape[0])
                    s.x[:, feature_idx] = s.x[perm, feature_idx]
                    perturbed.append(s.to(device))
                pred = model(perturbed)
                mask = ~torch.isnan(y.to(device))
                if mask.sum() == 0:
                    continue
                all_preds.append(pred[mask].cpu())
                all_targets.append(y.to(device)[mask].cpu())
        if all_preds:
            p = torch.cat(all_preds)
            t = torch.cat(all_targets)
            scores.append(r2_score(p.unsqueeze(1), t.unsqueeze(1)))
    return float(np.mean(scores)) if scores else float("nan")


def compute_importance(
    checkpoint: dict,
    val_samples: list,
    n_repeats: int = 3,
    local: bool = False,
) -> list[dict]:
    """
    Run permutation importance for all 6 features.

    Returns list of dicts sorted by importance (most important first):
        [{"feature": str, "baseline_r2": float, "permuted_r2": float,
          "importance": float, "rank": int}]
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = checkpoint["config"]
    model = STGCN(**cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"[feature_importance] Computing baseline R²...")
    baseline = _baseline_r2(model, val_samples, device)
    print(f"  Baseline R² = {baseline:.4f}")

    results = []
    for i, feat in enumerate(ALL_FEATURES):
        print(f"  Permuting feature [{i}] {feat} ({n_repeats} repeats)...")
        perm_r2 = _permuted_r2(model, val_samples, device, feature_idx=i, n_repeats=n_repeats)
        importance = baseline - perm_r2  # positive = feature matters
        results.append({
            "feature": feat,
            "feature_idx": i,
            "baseline_r2": round(baseline, 4),
            "permuted_r2": round(perm_r2, 4) if not np.isnan(perm_r2) else None,
            "importance": round(importance, 4) if not np.isnan(perm_r2) else None,
        })
        print(f"    permuted R² = {perm_r2:.4f}  importance = {importance:+.4f}")

    # Sort by importance descending
    results.sort(key=lambda x: x["importance"] or 0, reverse=True)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank

    return results


def recommend_features(importance_results: list[dict]) -> tuple[list, list]:
    """
    Return (features_to_keep, features_to_drop) based on importance threshold.
    Always keep at least the top 3 features.
    """
    keep, drop = [], []
    for r in importance_results:
        imp = r["importance"] or 0
        rank = r["rank"]
        if rank <= 3 or imp >= IMPORTANCE_DROP_THRESHOLD:
            keep.append(r["feature"])
        else:
            drop.append(r["feature"])
    return keep, drop


def save_importance(results: list, run_id: str, local: bool = False) -> str:
    """Persist importance results to S3 or local."""
    payload = json.dumps(results, indent=2).encode()
    key = f"{LINEAGE_PREFIX}/{run_id}/feature_importance.json"
    if local:
        import pathlib
        path = f"./data/{key}"
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(payload)
        return path
    else:
        boto3.client("s3").put_object(
            Bucket=FEATURES_BUCKET, Key=key,
            Body=payload, ContentType="application/json"
        )
        return f"s3://{FEATURES_BUCKET}/{key}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()

    ckpt = load_checkpoint(run_id=args.run_id, checkpoint_path=args.checkpoint, local=args.local)
    run_id = ckpt.get("run_id", args.run_id or "unknown")

    # Load val split
    full_ds = OceanGraphDataset(
        start=args.start, end=args.end,
        window=ckpt["config"]["temporal_window"],
        local=args.local,
    )
    _, val_ds, _ = full_ds.split()
    val_samples = [val_ds[i] for i in range(len(val_ds))]

    results = compute_importance(ckpt, val_samples, n_repeats=args.repeats, local=args.local)
    keep, drop = recommend_features(results)

    print(f"\n  === Feature Importance Ranking ===")
    print(f"  {'Rank':<5} {'Feature':<30} {'Importance':>10}  {'Permuted R²':>12}")
    for r in results:
        print(f"  {r['rank']:<5} {r['feature']:<30} "
              f"{(r['importance'] or 0):>+10.4f}  {(r['permuted_r2'] or 0):>12.4f}")

    print(f"\n  Keep ({len(keep)}): {keep}")
    print(f"  Drop ({len(drop)}): {drop}")

    path = save_importance(results, run_id, local=args.local)
    print(f"\n  Saved to: {path}")


if __name__ == "__main__":
    main()

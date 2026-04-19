"""
Phase 5c — Model Lineage Logger.

Records every Impulse MLE iteration (config, metrics, selected features)
to s3://3sharks1blue-features/models/lineage/ as a structured JSON log.

This JSON is read by the dashboard's "Model Lineage" panel to show judges
how the model improved across iterations.

Schema of each lineage entry:
    {
        "run_id":          str   — timestamp-based unique ID
        "iteration":       int   — sequential Impulse iteration number
        "timestamp":       str   — ISO UTC
        "config":          dict  — hyperparameters used in this run
        "features_used":   list  — node feature names (subset of all 6)
        "features_dropped": list — features excluded by feature selection
        "metrics": {
            "val_loss":    float
            "val_r2":      float
            "train_loss":  float
            "best_epoch":  int
        }
        "status":          str   — "running" | "completed" | "failed"
        "is_best":         bool  — True only for the best iteration so far
        "impulse_trial_id": str  — Impulse's own trial identifier (if available)
    }

Usage:
    logger = LineageLogger(run_id="my_experiment")
    entry_id = logger.log(iteration=1, config={...}, metrics={...}, features_used=[...])
    logger.mark_best(entry_id)
    logger.finalize()
"""
import io
import json
import os
from datetime import datetime, timezone
from typing import Optional

import boto3

FEATURES_BUCKET = "3sharks1blue-features"
LINEAGE_PREFIX = "models/lineage"

ALL_FEATURES = [
    "temperature_c",
    "salinity_psu",
    "dissolved_oxygen_umol_kg",
    "pressure_dbar",
    "chlorophyll_ug_l",
    "ph",
]


class LineageLogger:
    """
    Accumulates Impulse MLE iteration records and persists them to S3.

    Args:
        run_id:   experiment identifier (used as filename stem)
        local:    if True, write to ./lineage/ instead of S3
    """

    def __init__(self, run_id: str, local: bool = False):
        self.run_id = run_id
        self.local = local
        self.s3 = None if local else boto3.client("s3")
        self.entries: list[dict] = []
        self._best_entry_id: Optional[str] = None

    def log(
        self,
        iteration: int,
        config: dict,
        metrics: dict,
        features_used: Optional[list] = None,
        status: str = "completed",
        impulse_trial_id: Optional[str] = None,
    ) -> str:
        """
        Record one Impulse iteration.

        Args:
            iteration:        sequential iteration number (1-based)
            config:           hyperparameter dict (hidden_dim, lr, etc.)
            metrics:          dict with val_loss, val_r2, train_loss, best_epoch
            features_used:    list of feature names used in this run
                              (default = all 6 features)
            status:           "running" | "completed" | "failed"
            impulse_trial_id: trial ID from Impulse platform (optional)

        Returns:
            entry_id: unique string identifier for this entry
        """
        if features_used is None:
            features_used = ALL_FEATURES[:]
        features_dropped = [f for f in ALL_FEATURES if f not in features_used]

        entry_id = f"{self.run_id}_iter{iteration:03d}"
        entry = {
            "entry_id": entry_id,
            "run_id": self.run_id,
            "iteration": iteration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": config,
            "features_used": features_used,
            "features_dropped": features_dropped,
            "metrics": {
                "val_loss": metrics.get("val_loss"),
                "val_r2": metrics.get("val_r2"),
                "train_loss": metrics.get("train_loss"),
                "best_epoch": metrics.get("best_epoch"),
            },
            "status": status,
            "is_best": False,
            "impulse_trial_id": impulse_trial_id,
        }
        self.entries.append(entry)
        self._flush()
        print(f"[lineage] iter={iteration:03d}  val_R²={metrics.get('val_r2', 'N/A'):.4f}"
              f"  val_loss={metrics.get('val_loss', 'N/A'):.4f}"
              f"  features={len(features_used)}/6"
              f"  status={status}")
        return entry_id

    def mark_best(self, entry_id: str):
        """Mark one entry as the best model so far. Clears previous best."""
        for e in self.entries:
            e["is_best"] = e["entry_id"] == entry_id
        self._best_entry_id = entry_id
        self._flush()
        print(f"[lineage] Best model: {entry_id}")

    def get_best(self) -> Optional[dict]:
        """Return the entry dict for the current best model."""
        if self._best_entry_id is None:
            return None
        for e in self.entries:
            if e["entry_id"] == self._best_entry_id:
                return e
        return None

    def finalize(self) -> str:
        """
        Write a finalized summary alongside the per-iteration log.
        Returns the S3/local path of the summary file.
        """
        if not self.entries:
            return ""

        best = self.get_best() or max(
            self.entries,
            key=lambda e: e["metrics"].get("val_r2") or float("-inf"),
        )

        summary = {
            "run_id": self.run_id,
            "finalized_at": datetime.now(timezone.utc).isoformat(),
            "total_iterations": len(self.entries),
            "best_entry_id": best["entry_id"],
            "best_config": best["config"],
            "best_features": best["features_used"],
            "best_metrics": best["metrics"],
            "all_val_r2": [
                {"iteration": e["iteration"], "val_r2": e["metrics"].get("val_r2")}
                for e in self.entries
            ],
        }

        key = f"{LINEAGE_PREFIX}/{self.run_id}/summary.json"
        self._write(key, json.dumps(summary, indent=2).encode())
        print(f"[lineage] Summary written → {self._path(key)}")
        return self._path(key)

    def _flush(self):
        """Write/overwrite the full iterations log to S3/local."""
        key = f"{LINEAGE_PREFIX}/{self.run_id}/iterations.json"
        self._write(key, json.dumps(self.entries, indent=2).encode())

    def _write(self, key: str, data: bytes):
        if self.local:
            import pathlib
            path = f"./data/{key}"
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        else:
            self.s3.put_object(
                Bucket=FEATURES_BUCKET,
                Key=key,
                Body=data,
                ContentType="application/json",
            )

    def _path(self, key: str) -> str:
        if self.local:
            return f"./data/{key}"
        return f"s3://{FEATURES_BUCKET}/{key}"

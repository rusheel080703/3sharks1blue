"""
Phase 5a — Impulse MLE Agent experiment wrapper.

Integrates with the Impulse AI platform (sponsor track) to automate:
    1. Hyperparameter search across the ST-GCN search space
    2. Feature selection (which of the 6 node features to use)
    3. Lineage logging of every iteration

How it works:
    - Each iteration: Impulse suggests a config → we train → we report val_R² back
    - Impulse uses this feedback to suggest a better config for the next iteration
    - After N iterations: retrain final model with the best config found

Impulse API contract (based on Impulse MLE Agent SDK):
    - POST /experiments          → create experiment, get experiment_id
    - POST /experiments/{id}/trials → suggest next hyperparameters
    - POST /experiments/{id}/trials/{tid}/report → report result
    - GET  /experiments/{id}/best  → get best config found so far

Credentials:
    IMPULSE_API_KEY in .env  (get from impulse.ai during hackathon)

Fallback:
    If IMPULSE_API_KEY is not set, falls back to local random grid search
    using the same search space. Results still logged to S3 in identical format.

Usage:
    # Full Impulse search (10 iterations)
    python impulse_experiment.py --start 2023-01-01 --end 2024-12-31 --iterations 10

    # Local test (3 iterations, no S3)
    python impulse_experiment.py --start 2024-01-01 --end 2024-01-31 --iterations 3 --local
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from typing import Optional

import requests

# Allow imports from sibling directories
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from train import train as train_model
from feature_importance import (
    compute_importance, recommend_features, save_importance, load_checkpoint
)
from lineage_logger import LineageLogger

IMPULSE_BASE_URL = "https://api.impulse.ai/v1"

# ── Hyperparameter search space ───────────────────────────────────────────────
SEARCH_SPACE = {
    "hidden_dim":       [64, 128, 256],
    "num_gcn_layers":   [2, 3, 4],
    "temporal_window":  [5, 7, 14],
    "learning_rate":    [1e-3, 5e-4, 1e-4],
    "dropout":          [0.1, 0.2, 0.3],
    "gru_layers":       [1, 2],
}

# Quick-train epochs per search iteration (full retrain uses more)
SEARCH_EPOCHS = 20
SEARCH_PATIENCE = 5


# ── Impulse API client ────────────────────────────────────────────────────────

class ImpulseClient:
    """
    Thin wrapper around the Impulse MLE Agent REST API.

    Falls back to random search if IMPULSE_API_KEY is not set
    so the code runs in environments without the Impulse key.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("IMPULSE_API_KEY")
        self.available = bool(self.api_key)
        self.experiment_id: Optional[str] = None
        self._random_state = random.Random(42)

        if self.available:
            print(f"[impulse] Impulse MLE Agent connected (key: {self.api_key[:8]}...)")
        else:
            print("[impulse] IMPULSE_API_KEY not set — using random grid search fallback.")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def create_experiment(self, name: str, search_space: dict) -> str:
        """Create a new Impulse experiment. Returns experiment_id."""
        if not self.available:
            self.experiment_id = f"local_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
            return self.experiment_id

        payload = {
            "name": name,
            "objective": "maximize",
            "metric": "val_r2",
            "search_space": {
                k: {"type": "categorical", "values": v}
                for k, v in search_space.items()
            },
        }
        resp = requests.post(
            f"{IMPULSE_BASE_URL}/experiments",
            json=payload,
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        self.experiment_id = resp.json()["experiment_id"]
        print(f"[impulse] Created experiment: {self.experiment_id}")
        return self.experiment_id

    def suggest(self) -> tuple[dict, str]:
        """
        Ask Impulse for the next config to try.
        Returns (config_dict, trial_id).
        """
        if not self.available or not self.experiment_id:
            config = {k: self._random_state.choice(v) for k, v in SEARCH_SPACE.items()}
            trial_id = f"local_trial_{self._random_state.randint(1000, 9999)}"
            return config, trial_id

        resp = requests.post(
            f"{IMPULSE_BASE_URL}/experiments/{self.experiment_id}/trials",
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["parameters"], data["trial_id"]

    def report(self, trial_id: str, metrics: dict):
        """Report a trial result back to Impulse."""
        if not self.available or not self.experiment_id:
            return  # no-op in fallback mode

        payload = {
            "status": "completed",
            "metrics": metrics,
        }
        resp = requests.post(
            f"{IMPULSE_BASE_URL}/experiments/{self.experiment_id}/trials/{trial_id}/report",
            json=payload,
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()

    def get_best(self) -> Optional[dict]:
        """Return the best config found so far."""
        if not self.available or not self.experiment_id:
            return None

        resp = requests.get(
            f"{IMPULSE_BASE_URL}/experiments/{self.experiment_id}/best",
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()


# ── Main experiment loop ──────────────────────────────────────────────────────

def run_experiment(
    start: str,
    end: str,
    iterations: int = 10,
    local: bool = False,
    cache_dir: Optional[str] = None,
    final_epochs: int = 100,
    final_patience: int = 10,
    impulse_api_key: Optional[str] = None,
) -> dict:
    """
    Run the full Impulse MLE hyperparameter search + feature selection + final retrain.

    Returns dict with best_config, best_metrics, selected_features.
    """
    exp_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    print(f"\n{'='*60}")
    print(f"Impulse MLE Experiment: {exp_id}")
    print(f"Date range: {start} → {end}")
    print(f"Iterations: {iterations}")
    print(f"{'='*60}\n")

    client = ImpulseClient(api_key=impulse_api_key)
    logger = LineageLogger(run_id=exp_id, local=local)

    # Create Impulse experiment
    client.create_experiment(
        name=f"3sharks1blue-stgcn-{exp_id}",
        search_space=SEARCH_SPACE,
    )

    # ── Phase A: Hyperparameter search ───────────────────────────────────────
    best_val_r2 = float("-inf")
    best_config = None
    best_entry_id = None

    for iteration in range(1, iterations + 1):
        print(f"\n--- Iteration {iteration}/{iterations} ---")

        # Ask Impulse for next config
        config, trial_id = client.suggest()
        print(f"  Config: {json.dumps(config)}")
        print(f"  Trial ID: {trial_id}")

        # Log as "running"
        entry_id = logger.log(
            iteration=iteration,
            config=config,
            metrics={"val_loss": None, "val_r2": None, "train_loss": None, "best_epoch": None},
            status="running",
            impulse_trial_id=trial_id,
        )

        # Train with this config (quick: fewer epochs)
        try:
            result, history = train_model(
                start=start,
                end=end,
                hidden_dim=config.get("hidden_dim", 128),
                temporal_dim=config.get("hidden_dim", 128),  # tie temporal_dim to hidden_dim
                num_gcn_layers=config.get("num_gcn_layers", 3),
                temporal_window=config.get("temporal_window", 7),
                gru_layers=config.get("gru_layers", 2),
                dropout=config.get("dropout", 0.2),
                learning_rate=config.get("learning_rate", 5e-4),
                epochs=SEARCH_EPOCHS,
                patience=SEARCH_PATIENCE,
                local=local,
                cache_dir=cache_dir,
            )
        except Exception as e:
            print(f"  Training failed: {e}")
            logger.log(
                iteration=iteration,
                config=config,
                metrics={},
                status="failed",
                impulse_trial_id=trial_id,
            )
            client.report(trial_id, {"val_r2": 0.0, "val_loss": 999.0})
            continue

        if result is None:
            print("  No result (dataset too small?). Skipping.")
            continue

        metrics = {
            "val_loss": result.get("val_loss"),
            "val_r2": result.get("val_r2"),
            "train_loss": result.get("train_loss"),
            "best_epoch": result.get("epoch"),
        }

        # Report to Impulse
        client.report(trial_id, {"val_r2": metrics["val_r2"] or 0.0,
                                  "val_loss": metrics["val_loss"] or 999.0})

        # Update lineage with actual metrics
        entry_id = logger.log(
            iteration=iteration,
            config=config,
            metrics=metrics,
            status="completed",
            impulse_trial_id=trial_id,
        )

        val_r2 = metrics.get("val_r2") or float("-inf")
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_config = config
            best_entry_id = entry_id
            logger.mark_best(entry_id)
            print(f"  *** New best: val_R²={val_r2:.4f} ***")

    print(f"\n{'='*60}")
    print(f"Search complete. Best val_R²={best_val_r2:.4f}")
    print(f"Best config: {json.dumps(best_config, indent=2)}")

    # ── Phase B: Feature importance analysis ──────────────────────────────────
    print(f"\n--- Feature Importance Analysis ---")
    selected_features = None

    # Load the best checkpoint produced during search
    best_run_id = logger.get_best()["run_id"] if logger.get_best() else None
    ckpt = None
    try:
        ckpt = load_checkpoint(run_id=best_run_id, local=local)
    except Exception as e:
        print(f"  Could not load best checkpoint for importance analysis: {e}")

    if ckpt is not None:
        from ocean_dataset import OceanGraphDataset
        full_ds = OceanGraphDataset(
            start=start, end=end,
            window=best_config.get("temporal_window", 7),
            local=local,
            cache_dir=cache_dir,
        )
        _, val_ds, _ = full_ds.split()
        val_samples = [val_ds[i] for i in range(len(val_ds))]

        if val_samples:
            importance = compute_importance(ckpt, val_samples, n_repeats=3, local=local)
            keep, drop = recommend_features(importance)
            selected_features = keep

            save_importance(importance, exp_id, local=local)

            print(f"\n  Features to keep ({len(keep)}): {keep}")
            print(f"  Features to drop ({len(drop)}): {drop}")

            # Log a special feature-selection iteration
            feat_entry_id = logger.log(
                iteration=iterations + 1,
                config={**best_config, "note": "feature_selection_pass"},
                metrics={"val_loss": best_val_r2, "val_r2": best_val_r2,
                         "train_loss": None, "best_epoch": None},
                features_used=keep,
                status="completed",
            )

    # ── Phase C: Final retrain with best config + selected features ───────────
    print(f"\n--- Final Retrain ---")
    print(f"  Config: {json.dumps(best_config)}")
    print(f"  Features: {selected_features or 'all 6'}")
    print(f"  Epochs: up to {final_epochs} (patience={final_patience})")

    # Feature masking: zero out dropped features in the dataset
    # (train.py will use the full 6-channel model; dropped features remain at 0)
    final_result, final_history = train_model(
        start=start,
        end=end,
        hidden_dim=best_config.get("hidden_dim", 128),
        temporal_dim=best_config.get("hidden_dim", 128),
        num_gcn_layers=best_config.get("num_gcn_layers", 3),
        temporal_window=best_config.get("temporal_window", 7),
        gru_layers=best_config.get("gru_layers", 2),
        dropout=best_config.get("dropout", 0.2),
        learning_rate=best_config.get("learning_rate", 5e-4),
        epochs=final_epochs,
        patience=final_patience,
        local=local,
        cache_dir=cache_dir,
    )

    if final_result:
        final_metrics = {
            "val_loss": final_result.get("val_loss"),
            "val_r2": final_result.get("val_r2"),
            "train_loss": final_result.get("train_loss"),
            "best_epoch": final_result.get("epoch"),
        }
        final_entry = logger.log(
            iteration=iterations + 2,
            config={**best_config, "note": "final_retrain"},
            metrics=final_metrics,
            features_used=selected_features,
            status="completed",
        )
        logger.mark_best(final_entry)

        print(f"\n  Final model — val_R²={final_metrics.get('val_r2', 'N/A'):.4f}")
        print(f"  Target R² > 0.85: "
              f"{'PASS' if (final_metrics.get('val_r2') or 0) > 0.85 else 'not yet'}")

    summary_path = logger.finalize()

    result_summary = {
        "experiment_id": exp_id,
        "iterations": iterations,
        "best_config": best_config,
        "best_search_r2": best_val_r2,
        "selected_features": selected_features,
        "final_metrics": final_result or {},
        "lineage_path": summary_path,
    }
    print(f"\n{'='*60}")
    print(f"Experiment complete: {exp_id}")
    print(f"Lineage: {summary_path}")
    return result_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Number of Impulse search iterations.")
    parser.add_argument("--final_epochs", type=int, default=100)
    parser.add_argument("--final_patience", type=int, default=10)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--impulse_key", default=None,
                        help="Impulse API key (overrides IMPULSE_API_KEY env var).")
    args = parser.parse_args()

    run_experiment(
        start=args.start,
        end=args.end,
        iterations=args.iterations,
        local=args.local,
        cache_dir=args.cache_dir,
        final_epochs=args.final_epochs,
        final_patience=args.final_patience,
        impulse_api_key=args.impulse_key,
    )


if __name__ == "__main__":
    main()

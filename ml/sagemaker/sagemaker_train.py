"""
Phase 6a — SageMaker Training Entry Point.

SageMaker mounts training data from S3 onto the container at SM_CHANNEL_TRAINING.
Hyperparameters are passed as SM_HP_* environment variables.
The final model artifact is saved to SM_MODEL_DIR (SageMaker tars this and uploads to S3).

How to launch a training job:
    aws sagemaker create-training-job \
        --training-job-name 3sharks1blue-$(date +%s) \
        --algorithm-specification TrainingImage=...,TrainingInputMode=File \
        --hyper-parameters hidden_dim=128,num_gcn_layers=3,temporal_window=7 \
        --input-data-config '[{"ChannelName":"training","DataSource":{"S3DataSource":{"S3Uri":"s3://3sharks1blue-features/graphs/","S3DataType":"S3Prefix"}}}]' \
        --output-data-config S3OutputPath=s3://3sharks1blue-features/models/sagemaker/ \
        --resource-config InstanceType=ml.m5.2xlarge,InstanceCount=1,VolumeSizeInGB=30 \
        --role-arn arn:aws:iam::782998891728:role/SageMakerExecutionRole
"""
import json
import os
import sys

# SageMaker injects these at runtime
SM_MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
SM_CHANNEL_TRAINING = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
SM_OUTPUT_DATA_DIR = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")


def _hp(name: str, default, cast=str):
    """Read a SageMaker hyperparameter from env (SM_HP_<NAME>)."""
    val = os.environ.get(f"SM_HP_{name.upper()}", None)
    return cast(val) if val is not None else default


def main():
    # ── Hyperparameters from SageMaker ────────────────────────────────────────
    hidden_dim = _hp("hidden_dim", 128, int)
    temporal_dim = _hp("temporal_dim", hidden_dim, int)
    num_gcn_layers = _hp("num_gcn_layers", 3, int)
    temporal_window = _hp("temporal_window", 7, int)
    gru_layers = _hp("gru_layers", 2, int)
    dropout = _hp("dropout", 0.2, float)
    learning_rate = _hp("learning_rate", 5e-4, float)
    epochs = _hp("epochs", 100, int)
    patience = _hp("patience", 10, int)
    start = _hp("start", "2023-01-01")
    end = _hp("end", "2024-12-31")

    print(f"[sagemaker_train] Hyperparameters:")
    print(f"  hidden_dim={hidden_dim}, temporal_dim={temporal_dim}")
    print(f"  num_gcn_layers={num_gcn_layers}, temporal_window={temporal_window}")
    print(f"  gru_layers={gru_layers}, dropout={dropout}, lr={learning_rate}")
    print(f"  epochs={epochs}, patience={patience}")
    print(f"  date range: {start} → {end}")
    print(f"  SM_CHANNEL_TRAINING: {SM_CHANNEL_TRAINING}")
    print(f"  SM_MODEL_DIR: {SM_MODEL_DIR}")

    # Graphs are mounted at SM_CHANNEL_TRAINING — symlink so our dataset code finds them
    local_graphs = os.path.join(SM_CHANNEL_TRAINING, "graphs")
    data_dir = "./data/graphs"
    if os.path.isdir(local_graphs) and not os.path.exists(data_dir):
        os.makedirs("./data", exist_ok=True)
        os.symlink(local_graphs, data_dir)
        print(f"  Linked {local_graphs} → {data_dir}")

    # Add ml/model to path so train.py imports work
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
    from train import train as train_model

    # ── Train ─────────────────────────────────────────────────────────────────
    result, history = train_model(
        start=start,
        end=end,
        hidden_dim=hidden_dim,
        temporal_dim=temporal_dim,
        num_gcn_layers=num_gcn_layers,
        temporal_window=temporal_window,
        gru_layers=gru_layers,
        dropout=dropout,
        learning_rate=learning_rate,
        epochs=epochs,
        patience=patience,
        local=True,           # reads from ./data/ (mounted channel)
        cache_dir=None,
        checkpoint_every=10,
    )

    if result is None:
        print("ERROR: Training produced no result.")
        sys.exit(1)

    # ── Save model artifact to SM_MODEL_DIR ───────────────────────────────────
    import torch
    os.makedirs(SM_MODEL_DIR, exist_ok=True)

    # Re-load the best local checkpoint and save to SM_MODEL_DIR
    run_id = result.get("run_id", "unknown")
    local_best = f"stgcn_{run_id}_best.pt"
    if os.path.exists(local_best):
        import shutil
        dest = os.path.join(SM_MODEL_DIR, "model.pt")
        shutil.copy(local_best, dest)
        print(f"[sagemaker_train] Saved model artifact → {dest}")
    else:
        # Reconstruct and save directly from result state dict
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
        from gnn_model import STGCN
        model = STGCN(
            in_channels=6,
            hidden_dim=hidden_dim,
            temporal_dim=temporal_dim,
            num_gcn_layers=num_gcn_layers,
            temporal_window=temporal_window,
            gru_layers=gru_layers,
            dropout=dropout,
        )
        model.load_state_dict(result["model_state"])
        dest = os.path.join(SM_MODEL_DIR, "model.pt")
        torch.save({
            "model_state": model.state_dict(),
            "config": {
                "in_channels": 6,
                "hidden_dim": hidden_dim,
                "temporal_dim": temporal_dim,
                "num_gcn_layers": num_gcn_layers,
                "temporal_window": temporal_window,
                "gru_layers": gru_layers,
                "dropout": dropout,
            },
            "val_r2": result.get("val_r2"),
            "val_loss": result.get("val_loss"),
            "epoch": result.get("epoch"),
            "run_id": run_id,
        }, dest)
        print(f"[sagemaker_train] Saved reconstructed model → {dest}")

    # Save training history for CloudWatch / evaluation
    os.makedirs(SM_OUTPUT_DATA_DIR, exist_ok=True)
    hist_path = os.path.join(SM_OUTPUT_DATA_DIR, "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    # Emit final metrics as SageMaker metric definitions (parsed from stdout)
    print(f"val_r2={result.get('val_r2', 0):.6f};")
    print(f"val_loss={result.get('val_loss', 999):.6f};")
    print(f"best_epoch={result.get('epoch', 0)};")
    print("[sagemaker_train] Done.")


if __name__ == "__main__":
    main()

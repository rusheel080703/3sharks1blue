"""
Phase 6b — SageMaker Inference Handler.

SageMaker calls these four functions to serve predictions:
    model_fn     — load the model from disk
    input_fn     — deserialize the incoming request body
    predict_fn   — run the forward pass
    output_fn    — serialize the prediction to return

Request format (JSON):
    {
        "snapshots": [
            {
                "x":           [[f0, f1, f2, f3, f4, f5], ...],  // (N, 6)
                "edge_index":  [[src, ...], [dst, ...]],          // (2, E)
                "edge_attr":   [w0, w1, ...],                     // (E,)
                "pos":         [[lat, lon], ...]                  // (N, 2)
            },
            ...  // T snapshots total (T = temporal_window)
        ]
    }

Response format (JSON):
    {
        "predictions":    [do_0, do_1, ...],   // (N,) predicted DO μmol/kg
        "node_count":     N,
        "hypoxia_flags":  [false, true, ...],  // true where DO < threshold
        "model_version":  "run_id"
    }

Hypoxia threshold: 62.5 μmol/kg ≈ 2.0 mg/L O₂
"""
import io
import json
import os
import sys

import torch
from torch_geometric.data import Data

HYPOXIA_THRESHOLD_UMOL = 62.5   # μmol/kg ≈ 2.0 mg/L dissolved oxygen


def model_fn(model_dir: str):
    """Load model from SM_MODEL_DIR/model.pt."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
    from gnn_model import STGCN

    model_path = os.path.join(model_dir, "model.pt")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    cfg = checkpoint["config"]
    model = STGCN(**cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Attach metadata for output_fn
    model._run_id = checkpoint.get("run_id", "unknown")
    model._config = cfg

    print(f"[inference] Loaded model run_id={model._run_id}, "
          f"val_R²={checkpoint.get('val_r2', 'N/A')}")
    return model


def input_fn(request_body: str, request_content_type: str = "application/json"):
    """Deserialize request body into a list of PyG Data snapshots."""
    if request_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {request_content_type}")

    payload = json.loads(request_body)
    snapshots_raw = payload.get("snapshots", [])

    if not snapshots_raw:
        raise ValueError("Request must contain at least one snapshot in 'snapshots'.")

    snapshots = []
    for s in snapshots_raw:
        x = torch.tensor(s["x"], dtype=torch.float)                    # (N, 6)
        edge_index = torch.tensor(s["edge_index"], dtype=torch.long)   # (2, E)
        edge_attr = torch.tensor(s.get("edge_attr", []), dtype=torch.float)  # (E,)
        pos_raw = s.get("pos", [])
        pos = torch.tensor(pos_raw, dtype=torch.float) if pos_raw else None  # (N, 2)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr if edge_attr.numel() > 0 else None,
            pos=pos,
            num_nodes=x.shape[0],
        )
        snapshots.append(data)

    return snapshots


def predict_fn(snapshots: list, model) -> dict:
    """Run forward pass and return prediction dict."""
    with torch.no_grad():
        pred = model(snapshots)  # (N, 1)

    pred_vals = pred.squeeze(1).tolist()  # (N,)
    hypoxia_flags = [v < HYPOXIA_THRESHOLD_UMOL for v in pred_vals]

    # Include node positions if available
    last_snap = snapshots[-1]
    positions = []
    if last_snap.pos is not None:
        positions = last_snap.pos.tolist()

    return {
        "predictions": pred_vals,
        "node_count": len(pred_vals),
        "hypoxia_flags": hypoxia_flags,
        "hypoxia_count": sum(hypoxia_flags),
        "positions": positions,
        "model_version": getattr(model, "_run_id", "unknown"),
        "threshold_umol": HYPOXIA_THRESHOLD_UMOL,
    }


def output_fn(prediction_dict: dict, accept: str = "application/json") -> tuple[str, str]:
    """Serialize predictions to JSON response."""
    return json.dumps(prediction_dict), "application/json"

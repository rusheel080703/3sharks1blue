"""
Phase 4a — Spatio-Temporal Graph Convolutional Network (ST-GCN).

Architecture:
    Input: T=7 daily graph snapshots, each node has 6 features
           [temperature_c, salinity_psu, dissolved_oxygen, pressure_dbar,
            chlorophyll_ug_l, ph]

    Spatial encoder (per timestep):
        GCNConv(6 → hidden_dim) + ReLU + BatchNorm  ×  num_gcn_layers
        Edge weights (current speed) used in convolution.

    Temporal encoder (over T snapshots):
        GRU(hidden_dim → temporal_dim, num_layers=2)
        Takes the sequence of spatial embeddings per node.

    Prediction head:
        Linear(temporal_dim → 64) + ReLU + Dropout
        Linear(64 → 1)   →  predicted DO (μmol/kg) per node

    Loss: MSE computed only on nodes that have a non-NaN label.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, BatchNorm


class SpatialEncoder(nn.Module):
    """GCN layers that embed node features for a single graph snapshot."""

    def __init__(self, in_channels: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        dims = [in_channels] + [hidden_dim] * num_layers
        for i in range(num_layers):
            self.convs.append(GCNConv(dims[i], dims[i + 1]))
            self.norms.append(BatchNorm(dims[i + 1]))
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight=None):
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index, edge_weight=edge_weight)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # (N, hidden_dim)


class STGCN(nn.Module):
    """
    Spatio-Temporal GCN for 72-hour dissolved oxygen prediction.

    Args:
        in_channels:      number of input node features (default 6)
        hidden_dim:       spatial GCN hidden dimension
        temporal_dim:     GRU hidden dimension
        num_gcn_layers:   number of GCNConv layers per timestep
        temporal_window:  T — number of daily snapshots in the input sequence
        gru_layers:       number of stacked GRU layers
        dropout:          dropout probability
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 128,
        temporal_dim: int = 128,
        num_gcn_layers: int = 3,
        temporal_window: int = 7,
        gru_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.temporal_window = temporal_window
        self.spatial_enc = SpatialEncoder(in_channels, hidden_dim, num_gcn_layers, dropout)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=temporal_dim,
            num_layers=gru_layers,
            batch_first=False,   # input: (T, N, hidden_dim)
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(temporal_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, snapshots: list) -> torch.Tensor:
        """
        Args:
            snapshots: list of T torch_geometric.data.Data objects, each with:
                       .x           (N, in_channels)
                       .edge_index  (2, E)
                       .edge_attr   (E,) — current speed as edge weight

        Returns:
            pred: (N, 1) predicted DO for the last snapshot's nodes
        """
        spatial_embs = []
        for snap in snapshots:
            edge_w = snap.edge_attr if (snap.edge_attr is not None and snap.edge_attr.numel() > 0) else None
            emb = self.spatial_enc(snap.x, snap.edge_index, edge_weight=edge_w)
            spatial_embs.append(emb)  # (N, hidden_dim)

        # Stack into sequence: (T, N, hidden_dim)
        seq = torch.stack(spatial_embs, dim=0)
        # GRU: output (T, N, temporal_dim), hn (gru_layers, N, temporal_dim)
        gru_out, _ = self.gru(seq)
        # Use last timestep's hidden state
        last = gru_out[-1]  # (N, temporal_dim)
        pred = self.head(last)  # (N, 1)
        return pred


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE computed only on nodes with non-NaN targets."""
    mask = ~torch.isnan(target)
    if mask.sum() == 0:
        return torch.tensor(0.0, requires_grad=True)
    return F.mse_loss(pred[mask], target[mask])


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    """R² computed on labelled nodes."""
    mask = ~torch.isnan(target)
    if mask.sum() < 2:
        return float("nan")
    p = pred[mask].detach().cpu().float()
    t = target[mask].detach().cpu().float()
    ss_res = ((t - p) ** 2).sum()
    ss_tot = ((t - t.mean()) ** 2).sum()
    return float(1.0 - ss_res / (ss_tot + 1e-8))

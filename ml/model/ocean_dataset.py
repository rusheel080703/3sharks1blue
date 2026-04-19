"""
Phase 4b — OceanGraphDataset: sliding-window dataset for the ST-GCN.

Each sample is a tuple:
    (snapshots, labels)
    snapshots: list of T Data objects  (days t, t+1, ..., t+T-1)
    labels:    the .y tensor from the last snapshot  (N, 1)

Splits by date (not random) — 80/10/10 train/val/test.

Supports loading from:
  - S3: s3://3sharks1blue-features/graphs/
  - Local: ./data/graphs/

Usage:
    ds = OceanGraphDataset(start="2023-01-01", end="2024-12-31", window=7)
    train_ds, val_ds, test_ds = ds.split()
    sample = train_ds[0]
    snapshots, y = sample
"""
import io
import os
from datetime import date, timedelta
from typing import Optional

import boto3
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

FEATURES_BUCKET = "3sharks1blue-features"
GRAPHS_PREFIX = "graphs"


class OceanGraphDataset(Dataset):
    """
    Sliding-window dataset over daily ocean graph snapshots.

    Args:
        start:   start date (str YYYY-MM-DD or date)
        end:     end date   (str YYYY-MM-DD or date)
        window:  T — number of consecutive daily snapshots per sample
        local:   if True, load from ./data/ instead of S3
        cache_dir: if set, cache .pt files to this local directory
    """

    def __init__(
        self,
        start: str,
        end: str,
        window: int = 7,
        local: bool = False,
        cache_dir: Optional[str] = None,
    ):
        self.window = window
        self.local = local
        self.cache_dir = cache_dir
        self.s3 = None if local else boto3.client("s3")

        start_d = date.fromisoformat(start) if isinstance(start, str) else start
        end_d = date.fromisoformat(end) if isinstance(end, str) else end

        # Build list of all dates in range
        all_dates = []
        d = start_d
        while d <= end_d:
            all_dates.append(d)
            d += timedelta(days=1)

        # Filter to dates where graph .pt exists
        print(f"[OceanGraphDataset] Scanning {len(all_dates)} dates for available graphs...")
        self.available_dates = self._filter_available(all_dates)
        print(f"  Found {len(self.available_dates)} graphs. "
              f"Window={window} → {max(0, len(self.available_dates) - window + 1)} samples.")

        # Build sample indices: each sample starts at index i and uses dates [i, i+window-1]
        self.samples = []
        for i in range(len(self.available_dates) - window + 1):
            window_dates = self.available_dates[i: i + window]
            # Only include if dates are consecutive (no gaps)
            if self._is_consecutive(window_dates):
                self.samples.append(window_dates)

        print(f"  Consecutive-window samples: {len(self.samples)}")

    def _is_consecutive(self, dates: list) -> bool:
        for i in range(1, len(dates)):
            if (dates[i] - dates[i - 1]).days != 1:
                return False
        return True

    def _graph_key(self, d: date) -> str:
        return (f"{GRAPHS_PREFIX}/year={d.year}/month={d.month}/day={d.day}/"
                f"graph_{d}.pt")

    def _graph_exists(self, d: date) -> bool:
        if self.local:
            return os.path.exists(f"./data/{self._graph_key(d)}")
        try:
            self.s3.head_object(Bucket=FEATURES_BUCKET, Key=self._graph_key(d))
            return True
        except Exception:
            return False

    def _filter_available(self, dates: list) -> list:
        return [d for d in dates if self._graph_exists(d)]

    def _load_graph(self, d: date) -> Data:
        key = self._graph_key(d)

        # Check local cache first
        if self.cache_dir:
            cached = os.path.join(self.cache_dir, key.replace("/", "_"))
            if os.path.exists(cached):
                return torch.load(cached, weights_only=False)

        if self.local:
            path = f"./data/{key}"
            graph = torch.load(path, weights_only=False)
        else:
            resp = self.s3.get_object(Bucket=FEATURES_BUCKET, Key=key)
            buf = io.BytesIO(resp["Body"].read())
            graph = torch.load(buf, weights_only=False)

        # Save to cache
        if self.cache_dir:
            os.makedirs(os.path.dirname(cached), exist_ok=True)
            torch.save(graph, cached)

        return graph

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Returns:
            snapshots: list of T Data objects (days t..t+T-1)
            y:         temperature of last snapshot nodes (N_last, 1)
        """
        window_dates = self.samples[idx]
        snapshots = [self._load_graph(d) for d in window_dates]
        last = snapshots[-1]
        # Use last snapshot's temperature (feature index 0) as the prediction target.
        # This makes the task: predict temperature at T+6 given the T..T+5 sequence.
        y = last.x[:, 0:1].clone()  # (N, 1), always valid
        return snapshots, y

    def split(self, train_frac=0.8, val_frac=0.1):
        """
        Chronological split into train/val/test subsets.
        Returns three OceanGraphDataset-like objects (SliceDataset wrappers).
        """
        n = len(self.samples)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        n_test = n - n_train - n_val
        return (
            SliceDataset(self, 0, n_train),
            SliceDataset(self, n_train, n_train + n_val),
            SliceDataset(self, n_train + n_val, n),
        )


class SliceDataset(Dataset):
    """Wraps a slice of OceanGraphDataset without copying data."""

    def __init__(self, parent: OceanGraphDataset, start: int, end: int):
        self.parent = parent
        self.indices = list(range(start, end))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.parent[self.indices[idx]]


def collate_fn(batch):
    """
    Custom collate: returns list-of-lists (no padding needed since graph sizes vary).
    batch: list of (snapshots, y) tuples
    """
    all_snapshots = [item[0] for item in batch]
    all_y = [item[1] for item in batch]
    return all_snapshots, all_y

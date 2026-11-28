"""Synthetic and cached packing datasets for flow matching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from packoml.data.coupling import sample_prior_vogel, vogel_spiral
from packoml.data.normalize import (
    coords_from_unit_disk,
    quality_score,
    unit_disk_from_coords,
    reference_pair_distance,
)


class SyntheticPackingDataset(Dataset):
    """In-memory (u0, u1, q) tuples for training smoke tests."""

    def __init__(
        self,
        n: int,
        size: int = 256,
        seed: int = 0,
    ) -> None:
        self.n = n
        self.size = size
        rng = np.random.default_rng(seed)
        self.samples = []
        d_ref = reference_pair_distance(n)
        for i in range(size):
            u0 = vogel_spiral(n, jitter=0.4 * d_ref, rng=rng)
            noise = rng.normal(scale=0.08 * d_ref, size=u0.shape)
            u1 = u0 + noise
            rad = np.linalg.norm(u1, axis=1, keepdims=True)
            u1 = np.where(rad > 1, u1 / np.maximum(rad, 1e-8), u1)
            from packoml.data.normalize import radius_from_unit_disk

            r = radius_from_unit_disk(u1)
            q = quality_score(r, n)
            self.samples.append((u0.astype(np.float32), u1.astype(np.float32), float(q)))

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        u0, u1, q = self.samples[idx]
        return {
            "u0": torch.tensor(u0),
            "u1": torch.tensor(u1),
            "q": torch.tensor(q),
            "n": self.n,
            "d_ref": reference_pair_distance(self.n),
        }


def collate_pad(batch: list[dict]) -> dict:
    """Assume fixed N within batch."""
    u0 = torch.stack([b["u0"] for b in batch])
    u1 = torch.stack([b["u1"] for b in batch])
    q = torch.stack([b["q"] for b in batch])
    n = batch[0]["n"]
    d_ref = batch[0]["d_ref"]
    return {"u0": u0, "u1": u1, "q": q, "n": n, "d_ref": d_ref}


def load_hdf5_packings(path: Path) -> list[dict]:
    try:
        import h5py
    except ImportError:
        return []
    if not path.exists():
        return []
    out = []
    with h5py.File(path, "r") as f:
        for key in f.keys():
            grp = f[key]
            out.append(
                {
                    "u": grp["u"][:],
                    "q": float(grp.attrs.get("q", 0.0)),
                    "n": int(grp.attrs["n"]),
                }
            )
    return out
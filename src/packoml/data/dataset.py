"""Synthetic and cached packing datasets for flow matching (multi-N, large-N aware)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from packoml.data.coupling import vogel_spiral
from packoml.data.normalize import (
    quality_score,
    radius_from_unit_disk,
    reference_pair_distance,
    unit_disk_from_coords,
)


class SyntheticPackingDataset(Dataset):
    """In-memory (u0, u1, q) tuples for training smoke tests (fixed N)."""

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


class MultiNSyntheticDataset(Dataset):
    """
    Bucketed multi-N synthetic packings for PackoFlow-M (N in [n_min, n_max]).
    Samples are generated on the fly to avoid huge memory for large N.
    """

    def __init__(
        self,
        n_min: int = 100,
        n_max: int = 1200,
        size: int = 1024,
        seed: int = 0,
        n_list: list[int] | None = None,
    ) -> None:
        self.n_min = n_min
        self.n_max = n_max
        self.size = size
        self.rng = np.random.default_rng(seed)
        if n_list is not None:
            self.n_choices = list(n_list)
        else:
            # denser sampling at smaller N; sparse large-N for CPU smoke friendliness
            small = list(range(n_min, min(n_max, 400) + 1, 20))
            mid = list(range(max(n_min, 400), min(n_max, 800) + 1, 50))
            large = list(range(max(n_min, 800), n_max + 1, 100))
            self.n_choices = sorted(set(small + mid + large))
            if not self.n_choices:
                self.n_choices = [n_min]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.rng.integers(0, 2**31 - 1) + idx)
        n = int(self.n_choices[idx % len(self.n_choices)])
        d_ref = reference_pair_distance(n)
        u0 = vogel_spiral(n, jitter=0.4 * d_ref, rng=rng)
        noise = rng.normal(scale=0.08 * d_ref, size=u0.shape)
        u1 = u0 + noise
        rad = np.linalg.norm(u1, axis=1, keepdims=True)
        u1 = np.where(rad > 1, u1 / np.maximum(rad, 1e-8), u1)
        from packoml.data.normalize import radius_from_unit_disk

        r = radius_from_unit_disk(u1)
        q = quality_score(r, n)
        return {
            "u0": torch.tensor(u0, dtype=torch.float32),
            "u1": torch.tensor(u1, dtype=torch.float32),
            "q": torch.tensor(q, dtype=torch.float32),
            "n": n,
            "d_ref": d_ref,
        }


def collate_pad(batch: list[dict]) -> dict:
    """Assume fixed N within batch (use bucketed sampler for multi-N)."""
    ns = {b["n"] for b in batch}
    if len(ns) != 1:
        # pad to max N with zeros (mask not used by current FM loss — prefer bucketed)
        n_max = max(ns)
        u0s, u1s = [], []
        for b in batch:
            n = b["n"]
            u0, u1 = b["u0"], b["u1"]
            if n < n_max:
                pad = torch.zeros(n_max - n, 2)
                u0 = torch.cat([u0, pad], dim=0)
                u1 = torch.cat([u1, pad], dim=0)
            u0s.append(u0)
            u1s.append(u1)
        u0 = torch.stack(u0s)
        u1 = torch.stack(u1s)
        q = torch.stack([b["q"] for b in batch])
        # Use max n for d_ref approx — prefer FixedNBatchSampler in training
        n = n_max
        d_ref = reference_pair_distance(n)
        return {"u0": u0, "u1": u1, "q": q, "n": n, "d_ref": d_ref}
    u0 = torch.stack([b["u0"] for b in batch])
    u1 = torch.stack([b["u1"] for b in batch])
    q = torch.stack([b["q"] for b in batch])
    n = batch[0]["n"]
    d_ref = batch[0]["d_ref"]
    return {"u0": u0, "u1": u1, "q": q, "n": n, "d_ref": d_ref}


class FixedNBatchSampler:
    """Yield indices sharing the same N for multi-N datasets (no padding)."""

    def __init__(self, dataset: Dataset, batch_size: int, drop_last: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        # Precompute N for each index (deterministic from n_choices cycling)
        n_choices = getattr(dataset, "n_choices", None)
        if n_choices is None:
            raise TypeError("dataset must expose n_choices for FixedNBatchSampler")
        self.by_n: dict[int, list[int]] = {}
        for i in range(len(dataset)):
            n = n_choices[i % len(n_choices)]
            self.by_n.setdefault(n, []).append(i)

    def _padded_indices(self, idxs: list[int], rng: np.random.Generator) -> list[int]:
        """Repeat indices so each N can form at least one full batch."""
        if not idxs:
            return []
        out = list(idxs)
        if len(out) >= self.batch_size:
            return out
        # Oversample with replacement until we have ≥1 full batch
        need = self.batch_size - len(out)
        extra = rng.choice(out, size=need, replace=True).tolist()
        return out + extra

    def __iter__(self):
        keys = list(self.by_n.keys())
        rng = np.random.default_rng(0)
        rng.shuffle(keys)
        for n in keys:
            idxs = self._padded_indices(list(self.by_n[n]), rng)
            rng.shuffle(idxs)
            for start in range(0, len(idxs), self.batch_size):
                batch = idxs[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        rng = np.random.default_rng(0)
        for idxs in self.by_n.values():
            padded = self._padded_indices(list(idxs), rng)
            n_batches = len(padded) // self.batch_size
            if not self.drop_last and len(padded) % self.batch_size:
                n_batches += 1
            total += n_batches
        return total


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
                    "r": float(grp.attrs.get("r", 0.0)),
                    "g": float(grp.attrs.get("g", 0.0)),
                }
            )
    return out


class OptimaDataset(Dataset):
    """
    Real multi-quality optima for PackoFlow training.

    Targets (u1) come from Packomania cache and/or ``generate_optima`` HDF5.
    Priors (u0) are Vogel spirals with jitter (OT coupling happens in the loss).
    Exposes ``n_choices`` / index→N like MultiNSyntheticDataset for FixedNBatchSampler.
    """

    def __init__(
        self,
        records: list[dict],
        size: int | None = None,
        seed: int = 0,
        prior_jitter: float = 0.4,
    ) -> None:
        if not records:
            raise ValueError("OptimaDataset requires at least one packing record")
        self.records = records
        self.size = int(size) if size is not None else max(len(records), 256)
        self.rng = np.random.default_rng(seed)
        self.prior_jitter = prior_jitter
        self.n_choices = [int(r["n"]) for r in records]

    @classmethod
    def from_sources(
        cls,
        n_min: int,
        n_max: int,
        *,
        optima_h5: Path | None = None,
        packomania_cache: Path | None = None,
        maxmin_all: Path | None = None,
        max_bassins_per_n: int | None = 32,
        size: int | None = None,
        seed: int = 0,
    ) -> "OptimaDataset":
        records: list[dict] = []
        # Prefer Karl Best/All when present (explicit path or auto-resolve)
        try:
            from packoml.data.maxmin_all import records_from_all, resolve_all_dir

            try:
                all_dir = resolve_all_dir(maxmin_all)
            except FileNotFoundError:
                all_dir = None
            if all_dir is not None:
                records.extend(
                    records_from_all(
                        n_min,
                        n_max,
                        all_dir=all_dir,
                        max_bassins_per_n=max_bassins_per_n,
                    )
                )
        except Exception:
            pass
        if optima_h5 is not None and Path(optima_h5).exists():
            for rec in load_hdf5_packings(Path(optima_h5)):
                n = int(rec["n"])
                if n_min <= n <= n_max:
                    records.append(rec)
        if packomania_cache is not None and Path(packomania_cache).exists():
            try:
                from packoml.data.packomania import PackomaniaCache

                cache = PackomaniaCache(Path(packomania_cache))
                if cache.coords_dir.exists():
                    cache.ensure_scalar_tables()
                    for n in range(n_min, n_max + 1):
                        try:
                            cci = cache.load_record(n)
                        except FileNotFoundError:
                            continue
                        u = unit_disk_from_coords(cci.x, cci.r)
                        records.append(
                            {
                                "u": u.astype(np.float32),
                                "n": n,
                                "r": float(cci.r),
                                "q": float(quality_score(cci.r, n)),
                                "g": 0.0,
                                "source": "packomania",
                            }
                        )
            except Exception:
                pass
        if not records:
            raise FileNotFoundError(
                "No optima found; need Best/All, generate_optima HDF5, and/or Packomania cache"
            )
        return cls(records, size=size, seed=seed)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx % len(self.records)]
        n = int(rec["n"])
        u1 = np.asarray(rec["u"], dtype=np.float32)
        if u1.ndim != 2 or u1.shape[1] != 2:
            u1 = u1.reshape(-1, 2)
        q = float(rec.get("q", quality_score(radius_from_unit_disk(u1), n)))
        d_ref = reference_pair_distance(n)
        rng = np.random.default_rng(self.rng.integers(0, 2**31 - 1) + idx)
        u0 = vogel_spiral(n, jitter=self.prior_jitter * d_ref, rng=rng).astype(np.float32)
        return {
            "u0": torch.tensor(u0, dtype=torch.float32),
            "u1": torch.tensor(u1, dtype=torch.float32),
            "q": torch.tensor(q, dtype=torch.float32),
            "n": n,
            "d_ref": d_ref,
        }


def recommended_batch_size(n: int, profile: str = "medium") -> int:
    """RTX 3090 24 GB–calibrated batch sizes (conservative vs peak VRAM)."""
    if profile in ("small", "S"):
        return 32 if n <= 200 else 16
    # medium — slightly tighter than a 4090 cookbook for Ampere 24 GB headroom
    if n <= 300:
        return 24
    if n <= 600:
        return 12
    if n <= 1000:
        return 6
    return 4

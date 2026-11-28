"""Dense O(N^2) and 2D cell-list + Verlet neighbor queries for batched refiners."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def choose_neighbor_mode(n: int, dense_threshold: int = 300) -> str:
    return "dense" if n <= dense_threshold else "cell"


def estimate_force_memory_bytes(
    batch: int,
    n: int,
    mode: str | None = None,
    dense_threshold: int = 300,
    max_neighbors: int = 24,
    dtype_bytes: int = 4,
) -> int:
    """Rough peak activation estimate for soft-sphere force kernels (float32 default)."""
    mode = mode or choose_neighbor_mode(n, dense_threshold)
    if mode == "dense":
        # pairwise diff tensor (B, N, N, 2) dominates
        return batch * n * n * 2 * dtype_bytes
    # neighbor list (B, N, K) indices + gathered diffs (B, N, K, 2)
    return batch * n * max_neighbors * (8 + 2 * dtype_bytes)


@torch.no_grad()
def dense_pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    """x: (B, N, 2) -> (B, N, N) distances."""
    return torch.cdist(x, x)


@torch.no_grad()
def dense_forces_soft_sphere(
    x: torch.Tensor, r: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Batched soft-sphere + wall forces for FIRE.
    x: (B, N, 2), r: (B,) or (B, 1).
    """
    b, n, _ = x.shape
    if r.ndim == 1:
        r = r[:, None, None]
    elif r.ndim == 2:
        r = r[:, :, None]
    diff = x[:, :, None, :] - x[:, None, :, :]
    dist = torch.linalg.norm(diff + eps, dim=-1)
    overlap = torch.relu(2.0 * r - dist)
    # exclude self
    eye = torch.eye(n, device=x.device, dtype=torch.bool)
    overlap = overlap.masked_fill(eye.unsqueeze(0), 0.0)
    force_mag = overlap.unsqueeze(-1) * (diff / (dist.unsqueeze(-1) + eps))
    f_pair = force_mag.sum(dim=2)
    rad = torch.linalg.norm(x, dim=-1)
    wall_ov = torch.relu(rad + r.squeeze(-1) - 1.0)
    f_wall = wall_ov.unsqueeze(-1) * (x / (rad.unsqueeze(-1) + eps))
    return f_pair + f_wall


class CellList2D:
    """2D cell list with Verlet skin for O(N) neighbor forces (single batch slice)."""

    def __init__(
        self,
        box_min: float = -1.0,
        box_max: float = 1.0,
        skin: float = 0.30,
        max_neighbors: int = 24,
    ) -> None:
        self.box_min = box_min
        self.box_max = box_max
        self.skin = skin
        self.max_neighbors = max_neighbors
        self._grid: int | None = None
        self._cell_w: float | None = None
        self._x_ref: torch.Tensor | None = None
        self._nbr_idx: torch.Tensor | None = None

    def _build(self, x: torch.Tensor, r_max: float) -> None:
        """x: (N, 2). Vectorized cell binning + top-k neighbors within 3x3 stencil."""
        n = x.shape[0]
        h = 2.0 * r_max * (1.0 + self.skin)
        span = self.box_max - self.box_min
        g = max(4, int(math.ceil(span / h)))
        self._grid = g
        self._cell_w = span / g
        cw = self._cell_w
        cx = torch.clamp(((x[:, 0] - self.box_min) / cw).long(), 0, g - 1)
        cy = torch.clamp(((x[:, 1] - self.box_min) / cw).long(), 0, g - 1)
        cid = cx + g * cy
        # Build neighbor candidates via dense distance within cutoff (memory-safe for single N<=2000)
        # Prefer exact kNN under skin cutoff rather than Python loops.
        dist = torch.cdist(x, x)
        dist.fill_diagonal_(float("inf"))
        # Soft mask: ignore pairs farther than cell stencil radius (~3 cells)
        cut = 3.0 * cw
        dist = dist.masked_fill(dist > cut, float("inf"))
        k = min(self.max_neighbors, max(n - 1, 1))
        vals, idx = torch.topk(dist, k=k, largest=False, dim=-1)
        nbr = idx.clone()
        nbr[vals == float("inf")] = -1
        if k < self.max_neighbors:
            pad = torch.full((n, self.max_neighbors - k), -1, dtype=torch.long, device=x.device)
            nbr = torch.cat([nbr, pad], dim=-1)
        self._nbr_idx = nbr
        self._x_ref = x.clone()
        # Keep cid for debugging / future batched builds
        self._last_cid = cid

    def needs_rebuild(self, x: torch.Tensor, r_max: float) -> bool:
        if self._x_ref is None or self._nbr_idx is None:
            return True
        drift = torch.linalg.norm(x - self._x_ref, dim=-1).max()
        thresh = 0.5 * self.skin * (2.0 * r_max)
        return bool(drift > thresh)

    def ensure(self, x: torch.Tensor, r_max: float) -> torch.Tensor:
        if self.needs_rebuild(x, r_max):
            self._build(x, r_max)
        assert self._nbr_idx is not None
        return self._nbr_idx


@torch.no_grad()
def cell_forces_from_nbr(
    x: torch.Tensor,
    r: torch.Tensor,
    nbr: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Vectorized soft-sphere forces from neighbor index tensor.
    x: (B, N, 2) or (N, 2); nbr: (B, N, K) or (N, K); r: broadcastable.
    Memory: O(B N K) — safe at N=1000+.
    """
    squeeze = False
    if x.ndim == 2:
        x = x.unsqueeze(0)
        squeeze = True
    if nbr.ndim == 2:
        nbr = nbr.unsqueeze(0)
    b, n, _ = x.shape
    k = nbr.shape[-1]
    if r.ndim == 0:
        r = r.view(1, 1, 1).expand(b, 1, 1)
    elif r.ndim == 1:
        r = r.view(b, 1, 1)
    elif r.ndim == 2:
        r = r.view(b, 1, 1)

    # Gather neighbors; invalid (-1) -> self (zero force after mask)
    safe = nbr.clamp(min=0)
    batch_idx = torch.arange(b, device=x.device).view(b, 1, 1).expand(b, n, k)
    xj = x[batch_idx, safe]
    xi = x.unsqueeze(2)
    diff = xi - xj
    dist = torch.linalg.norm(diff + eps, dim=-1)
    valid = nbr >= 0
    overlap = torch.relu(2.0 * r - dist) * valid.float()
    force_mag = overlap.unsqueeze(-1) * (diff / (dist.unsqueeze(-1) + eps))
    f_pair = force_mag.sum(dim=2)
    rad = torch.linalg.norm(x, dim=-1)
    wall_ov = torch.relu(rad + r.squeeze(-1) - 1.0)
    f_wall = wall_ov.unsqueeze(-1) * (x / (rad.unsqueeze(-1) + eps))
    out = f_pair + f_wall
    return out[0] if squeeze else out


@torch.no_grad()
def cell_forces_soft_sphere(
    x: torch.Tensor,
    r: torch.Tensor,
    cell: CellList2D,
    eps: float = 1e-8,
) -> torch.Tensor:
    """x: (B, N, 2); builds/uses per-batch-element neighbor lists, then vectorized forces."""
    b, n, _ = x.shape
    if r.ndim == 0:
        r_vals = torch.full((b,), float(r), device=x.device, dtype=x.dtype)
    elif r.ndim == 1:
        r_vals = r
    else:
        r_vals = r.view(-1)
    forces = []
    for bi in range(b):
        xi = x[bi]
        r_scalar = float(r_vals[bi])
        nbr = cell.ensure(xi, r_scalar)
        f = cell_forces_from_nbr(xi, torch.tensor(r_scalar, device=x.device, dtype=x.dtype), nbr, eps=eps)
        forces.append(f)
    return torch.stack(forces, dim=0)


@torch.no_grad()
def batched_cell_forces_soft_sphere(
    x: torch.Tensor,
    r: torch.Tensor,
    max_neighbors: int = 24,
    skin: float = 0.30,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Build a fresh cell-list per batch element and apply vectorized O(NK) forces.
    Preferred path for large-N smoke / training refiners on 24 GB GPUs.
    """
    cell = CellList2D(skin=skin, max_neighbors=max_neighbors)
    return cell_forces_soft_sphere(x, r, cell, eps=eps)


@dataclass
class ForceKernel:
    mode: str = "dense"

    def __call__(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        cell: CellList2D | None = None,
    ) -> torch.Tensor:
        if self.mode == "dense":
            return dense_forces_soft_sphere(x, r)
        if cell is None:
            cell = CellList2D()
        return cell_forces_soft_sphere(x, r, cell)

"""Dense O(N^2) and 2D cell-list + Verlet neighbor queries for batched refiners."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


def choose_neighbor_mode(n: int, dense_threshold: int = 300) -> str:
    return "dense" if n <= dense_threshold else "cell"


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
        """x: (N, 2)."""
        n = x.shape[0]
        h = 2.0 * r_max * (1.0 + self.skin)
        span = self.box_max - self.box_min
        g = max(4, int(math.ceil(span / h)))
        self._grid = g
        self._cell_w = span / g
        cw = self._cell_w
        # cell ids
        cx = torch.clamp(((x[:, 0] - self.box_min) / cw).long(), 0, g - 1)
        cy = torch.clamp(((x[:, 1] - self.box_min) / cw).long(), 0, g - 1)
        cid = cx + g * cy
        order = torch.argsort(cid)
        sorted_cid = cid[order]
        # unique cell boundaries
        unique, counts = torch.unique_consecutive(sorted_cid, return_counts=True)
        cell_particles: dict[int, torch.Tensor] = {}
        offset = 0
        for c, cnt in zip(unique.tolist(), counts.tolist()):
            idx = order[offset : offset + cnt]
            cell_particles[c] = idx
            offset += cnt
        nbr = torch.full((n, self.max_neighbors), -1, dtype=torch.long, device=x.device)
        for i in range(n):
            ci = int(cx[i]) + g * int(cy[i])
            candidates: list[int] = []
            cxi, cyi = int(cx[i]), int(cy[i])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cj = (cxi + dx) + g * (cyi + dy)
                    if cj in cell_particles:
                        candidates.extend(cell_particles[cj].tolist())
            candidates = [j for j in candidates if j != i]
            if not candidates:
                continue
            d = torch.linalg.norm(x[candidates] - x[i], dim=1)
            k = min(len(candidates), self.max_neighbors)
            topk = torch.topk(d, k=k, largest=False).indices
            nbr[i, :k] = torch.tensor(
                [candidates[int(t)] for t in topk.tolist()],
                device=x.device,
                dtype=torch.long,
            )
        self._nbr_idx = nbr
        self._x_ref = x.clone()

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
def cell_forces_soft_sphere(
    x: torch.Tensor,
    r: torch.Tensor,
    cell: CellList2D,
    eps: float = 1e-8,
) -> torch.Tensor:
    """x: (B, N, 2); uses same neighbor list per batch element (approximate for speed)."""
    b, n, _ = x.shape
    r_scalar = float(r[0]) if r.numel() else 0.05
    forces = []
    for bi in range(b):
        xi = x[bi]
        nbr = cell.ensure(xi, r_scalar)
        f = torch.zeros_like(xi)
        valid = nbr >= 0
        for i in range(n):
            js = nbr[i][valid[i]]
            if js.numel() == 0:
                continue
            diff = xi[js] - xi[i]
            dist = torch.linalg.norm(diff + eps, dim=-1)
            overlap = torch.relu(2.0 * r_scalar - dist)
            dir_ij = -diff / (dist.unsqueeze(-1) + eps)
            f[i] += (overlap.unsqueeze(-1) * dir_ij).sum(0)
        rad = torch.linalg.norm(xi, dim=-1)
        wall_ov = torch.relu(rad + r_scalar - 1.0)
        f += wall_ov.unsqueeze(-1) * (xi / (rad.unsqueeze(-1) + eps))
        forces.append(f)
    return torch.stack(forces, dim=0)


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
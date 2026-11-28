"""O(2)-invariant node/edge features: RBF, wall, hexatic |psi_6|, radial rings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def k_nn_graph(u: torch.Tensor, k: int = 16) -> torch.Tensor:
    """u: (B, N, 2) -> edge_index (2, E) batched as list per batch in caller."""
    dist = torch.cdist(u, u)
    b, n, _ = u.shape
    knn = dist.topk(k + 1, dim=-1, largest=False).indices[:, :, 1:]
    return knn


def hexatic_order(u: torch.Tensor, k: int = 6) -> torch.Tensor:
    """|psi_6(i)| O(2)-invariant per node, (B, N)."""
    b, n, _ = u.shape
    knn = k_nn_graph(u, k=k)
    ui = u.unsqueeze(2)
    uj = torch.gather(u.unsqueeze(1).expand(b, n, n, 2), 2, knn.unsqueeze(-1).expand(b, n, k, 2))
    diff = uj - ui
    theta = torch.atan2(diff[..., 1], diff[..., 0])
    phase = torch.exp(1j * 6 * theta.to(torch.complex64))
    psi = phase.mean(dim=2).abs()
    return psi.real


def radial_ring_pool(h: torch.Tensor, u: torch.Tensor, n_rings: int = 8) -> torch.Tensor:
    """O(N) concentric ring pooling of scalars h: (B, N, C) -> (B, n_rings, C)."""
    rad = torch.linalg.norm(u, dim=-1)
    b, n, c = h.shape
    edges = torch.linspace(0, 1, n_rings + 1, device=h.device)
    out = []
    for m in range(n_rings):
        mask = (rad >= edges[m]) & (rad < edges[m + 1])
        masked = h * mask.unsqueeze(-1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        out.append(masked.sum(dim=1) / denom.squeeze(1))
    return torch.stack(out, dim=1)


class GaussianRBF(nn.Module):
    def __init__(self, n_centers: int = 16, d_min: float = 0.5, d_max: float = 3.0):
        super().__init__()
        centers = torch.linspace(d_min, d_max, n_centers)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / (centers[1] - centers[0]).clamp(min=1e-3) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        d = d.unsqueeze(-1)
        return torch.exp(-self.gamma * (d - self.centers) ** 2)


def node_invariants(u: torch.Tensor, d_ref: float, k: int = 6) -> torch.Tensor:
    """Build initial scalar node features (B, N, F)."""
    rad = torch.linalg.norm(u, dim=-1)
    wall = (1.0 - rad) / d_ref
    layer = torch.exp(-wall / 1.5)
    u_hat = u / (rad.unsqueeze(-1) + 1e-8)
    psi6 = hexatic_order(u, k=k)
    knn = k_nn_graph(u, k=k)
    dist = torch.cdist(u, u)
    d_mean = dist.gather(2, knn).mean(dim=2) / d_ref
    # Strictly O(2)-invariant scalars only (no u_hat components).
    return torch.stack([rad, wall, layer, psi6, d_mean], dim=-1)


def edge_invariants(u: torch.Tensor, edge_j: torch.Tensor, d_ref: float) -> torch.Tensor:
    """u (B,N,2), edge_j (B,N,K) neighbor indices -> (B,N,K,F_e)."""
    b, n, _ = u.shape
    k = edge_j.shape[2]
    ui = u.unsqueeze(2).expand(b, n, k, 2)
    uj = torch.gather(u.unsqueeze(1).expand(b, n, n, 2), 2, edge_j.unsqueeze(-1).expand(b, n, k, 2))
    diff = uj - ui
    d = torch.linalg.norm(diff, dim=-1) / d_ref
    e_hat = diff / (torch.linalg.norm(diff, dim=-1, keepdim=True) + 1e-8)
    ui_hat = ui / (torch.linalg.norm(ui, dim=-1, keepdim=True) + 1e-8)
    uj_hat = uj / (torch.linalg.norm(uj, dim=-1, keepdim=True) + 1e-8)
    align_i = (ui_hat * e_hat).sum(-1)
    align_j = (uj_hat * (-e_hat)).sum(-1)
    align_uu = (ui_hat * uj_hat).sum(-1)
    return torch.stack([d, align_i, align_j, align_uu], dim=-1)
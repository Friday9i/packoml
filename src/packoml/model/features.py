"""O(2)-invariant node/edge features: RBF, wall, hexatic |psi_6|, radial rings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# math is used by largest_cavity_point / ring edges


def _gather_points(u: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather (B, N, 2) by (B, N, K) indices -> (B, N, K, 2) without O(N^2) expand."""
    b, n, k = idx.shape
    batch_idx = torch.arange(b, device=u.device).view(b, 1, 1).expand(b, n, k)
    return u[batch_idx, idx]


def k_nn_graph(u: torch.Tensor, k: int = 16) -> torch.Tensor:
    """u: (B, N, 2) -> neighbor indices (B, N, k). Uses cdist; O(N^2) distances only."""
    dist = torch.cdist(u, u)
    b, n, _ = u.shape
    k_eff = min(k, max(n - 1, 1))
    knn = dist.topk(k_eff + 1, dim=-1, largest=False).indices[:, :, 1 : k_eff + 1]
    if k_eff < k:
        pad = knn[:, :, :1].expand(b, n, k - k_eff)
        knn = torch.cat([knn, pad], dim=-1)
    return knn


def hexatic_order(u: torch.Tensor, k: int = 6) -> torch.Tensor:
    """|psi_6(i)| O(2)-invariant per node, (B, N)."""
    b, n, _ = u.shape
    knn = k_nn_graph(u, k=k)
    ui = u.unsqueeze(2)
    uj = _gather_points(u, knn)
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
    """u (B,N,2), edge_j (B,N,K) neighbor indices -> (B,N,K,F_e). Memory-safe gather."""
    b, n, _ = u.shape
    k = edge_j.shape[2]
    ui = u.unsqueeze(2).expand(b, n, k, 2)
    uj = _gather_points(u, edge_j)
    diff = uj - ui
    d = torch.linalg.norm(diff, dim=-1) / d_ref
    e_hat = diff / (torch.linalg.norm(diff, dim=-1, keepdim=True) + 1e-8)
    ui_hat = ui / (torch.linalg.norm(ui, dim=-1, keepdim=True) + 1e-8)
    uj_hat = uj / (torch.linalg.norm(uj, dim=-1, keepdim=True) + 1e-8)
    align_i = (ui_hat * e_hat).sum(-1)
    align_j = (uj_hat * (-e_hat)).sum(-1)
    align_uu = (ui_hat * uj_hat).sum(-1)
    return torch.stack([d, align_i, align_j, align_uu], dim=-1)


def largest_cavity_point(u: torch.Tensor, n_candidates: int = 64, seed: int = 0) -> torch.Tensor:
    """
    Approximate largest cavity in the unit disk for N±1 insertion.
    u: (N, 2) -> (2,) insertion site maximizing min distance to existing points and wall.
    """
    if u.ndim == 3:
        u = u[0]
    n = u.shape[0]
    device = u.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    # Candidate set: midpoints of far pairs + random disk samples
    dist = torch.cdist(u, u)
    dist.fill_diagonal_(-1.0)
    flat = dist.view(-1)
    k = min(n_candidates // 2, max(n * (n - 1) // 2, 1))
    top = torch.topk(flat, k=k).indices
    i = top // n
    j = top % n
    mids = 0.5 * (u[i] + u[j])
    ang = torch.rand(n_candidates // 2, generator=gen, device=device) * (2 * math.pi)
    rad = torch.sqrt(torch.rand(n_candidates // 2, generator=gen, device=device)) * 0.95
    rnd = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], dim=-1)
    cands = torch.cat([mids, rnd], dim=0)
    d_pts = torch.cdist(cands, u).min(dim=1).values
    d_wall = 1.0 - torch.linalg.norm(cands, dim=-1)
    score = torch.minimum(d_pts, d_wall)
    return cands[int(score.argmax())]
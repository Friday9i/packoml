"""Thin MLP score S(U) for soft-force guiding inside FIRE.

Does not predict centers — only ranks packings. Higher S = preferred.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _node_feats(u: torch.Tensor, k: int = 6) -> torch.Tensor:
    """Cheap O(2)-ish invariants: (B, N, 4) = rad, wall, |ψ₆|, knn-mean-d."""
    b, n, _ = u.shape
    rad = torch.linalg.norm(u, dim=-1)
    wall = 1.0 - rad
    dist = torch.cdist(u, u)
    dist = dist + torch.eye(n, device=u.device, dtype=u.dtype) * 1e6
    k_eff = min(k, max(n - 1, 1))
    knn_d, knn_i = dist.topk(k_eff, dim=-1, largest=False)
    d_mean = knn_d.mean(dim=-1)
    # |ψ₆| via kNN angles
    batch = torch.arange(b, device=u.device).view(b, 1, 1).expand(b, n, k_eff)
    nbr = u[batch, knn_i]
    diff = nbr - u.unsqueeze(2)
    theta = torch.atan2(diff[..., 1], diff[..., 0])
    phase = torch.exp(1j * 6.0 * theta.to(torch.complex64))
    psi6 = phase.mean(dim=2).abs().real
    d_ref = d_mean.mean(dim=1, keepdim=True).clamp(min=1e-6)
    return torch.stack(
        [rad, wall, psi6, d_mean / d_ref],
        dim=-1,
    )


class GuiderMLP(nn.Module):
    """Per-node MLP → mean-pool scalar score S(U)."""

    def __init__(self, hidden: int = 64, k: int = 6):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, N, 2) or (N, 2) → score (B,) or ()."""
        squeeze = False
        if u.ndim == 2:
            u = u.unsqueeze(0)
            squeeze = True
        feats = _node_feats(u, k=self.k)
        s = self.net(feats).squeeze(-1).mean(dim=1)
        return s[0] if squeeze else s

    def score(self, u: torch.Tensor) -> torch.Tensor:
        return self.forward(u)


def ranking_loss(s_better: torch.Tensor, s_worse: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    """Hinge: prefer S(better) ≥ S(worse) + margin."""
    return F.relu(margin - (s_better - s_worse)).mean()


def make_guider_force(
    model: GuiderMLP,
    lam: float = 0.05,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return FIRE extra_force_fn = −λ ∇_x S(x)."""

    model.eval()

    def extra_force_fn(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        # x is (B,N,2) under FIRE; need grad through score only
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            s = model.score(xg)
            if s.ndim == 0:
                s = s.unsqueeze(0)
            g = torch.autograd.grad(s.sum(), xg, create_graph=False)[0]
        return (-float(lam) * g).detach().to(dtype=x.dtype)

    return extra_force_fn

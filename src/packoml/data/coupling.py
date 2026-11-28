"""Vogel prior, OT coupling (LAP + Sinkhorn GPU fallback)."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from packoml.data.normalize import project_to_closed_unit_disk, reference_pair_distance


def sample_haar_o2(rng: np.random.Generator) -> np.ndarray:
    """Sample uniform 2x2 rotation/reflection matrix."""
    theta = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    if rng.random() < 0.5:
        return np.array([[c, -s], [s, c]], dtype=np.float64)
    return np.array([[c, s], [s, -c]], dtype=np.float64)


def vogel_spiral(n: int, jitter: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    k = np.arange(n, dtype=np.float64)
    r = np.sqrt((k + 0.5) / n)
    theta = k * np.pi * (3.0 - np.sqrt(5.0))
    u = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    if jitter > 0:
        u = u + rng.normal(scale=jitter, size=u.shape)
    return project_to_closed_unit_disk(u)


def sample_prior_vogel(
    n: int,
    batch: int = 1,
    sigma0: float = 0.45,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> torch.Tensor:
    """O(2)-invariant Vogel prior (B, N, 2)."""
    rng = np.random.default_rng(seed)
    d_ref = reference_pair_distance(n)
    out = []
    for _ in range(batch):
        u = vogel_spiral(n, jitter=0.0, rng=rng)
        Q = sample_haar_o2(rng)
        eps = rng.normal(scale=sigma0 * d_ref, size=u.shape)
        u = project_to_closed_unit_disk(u @ Q.T + eps)
        out.append(u)
    arr = np.stack(out, axis=0).astype(np.float32)
    return torch.tensor(arr, device=device)


def ot_permutation(u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Solve linear assignment min_pi sum ||u0_i - u1_pi(i)||^2."""
    u0 = np.asarray(u0, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    c = ((u0[:, None, :] - u1[None, :, :]) ** 2).sum(axis=-1)
    row, col = linear_sum_assignment(c)
    u1p = np.empty_like(u1)
    u1p[row] = u1[col]
    return u1p


def o2_procrustes_align(u0: np.ndarray, u1: np.ndarray, iters: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Alternate OT and O(2) alignment."""
    u1a = u1.copy()
    for _ in range(iters):
        u1a = ot_permutation(u0, u1a)
        m = u0.T @ u1a
        u, _, vt = np.linalg.svd(m)
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            r = u @ vt
        u1a = u1a @ r.T
    return u1a, r


@torch.no_grad()
def sinkhorn_ot_gpu(
    u0: torch.Tensor,
    u1: torch.Tensor,
    reg: float = 0.05,
    n_iters: int = 40,
) -> torch.Tensor:
    """Log-domain Sinkhorn; greedy rounding to permutation (B, N, 2) -> permuted u1."""
    # u0, u1: (N, 2)
    c = ((u0.unsqueeze(1) - u1.unsqueeze(0)) ** 2).sum(-1)
    log_k = -c / reg
    log_a = torch.full((u0.shape[0],), -np.log(u0.shape[0]), device=u0.device)
    log_b = log_a.clone()
    for _ in range(n_iters):
        log_k = log_k - torch.logsumexp(log_k, dim=1, keepdim=True) - log_a[:, None]
        log_k = log_k - torch.logsumexp(log_k, dim=0, keepdim=True) - log_b[None, :]
    p = torch.softmax(log_k / reg, dim=-1)
    # greedy row-wise
    perm_idx = p.argmax(dim=1)
    return u1[perm_idx]
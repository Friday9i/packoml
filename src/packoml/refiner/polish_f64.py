"""Stage 2: float64 L-BFGS polish + sparse active-contact linear correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from packoml.refiner.certify import effective_radius_from_coords


@dataclass
class PolishConfig:
    lbfgs_maxiter: int = 80
    bisect_iters: int = 12
    slp_iters: int = 8
    trust_region: float = 0.02
    device: str = "cpu"


def _soft_energy_flat(z: np.ndarray, n: int, r: float) -> float:
    x = z.reshape(n, 2)
    e = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(x[i] - x[j])
            e += 0.5 * max(0.0, 2 * r - d) ** 2
    for i in range(n):
        ri = np.linalg.norm(x[i])
        e += 0.5 * max(0.0, ri + r - 1.0) ** 2
    return e


def _soft_energy_grad(z: np.ndarray, n: int, r: float) -> np.ndarray:
    x = z.reshape(n, 2).copy()
    g = np.zeros_like(x)
    for i in range(n):
        for j in range(i + 1, n):
            diff = x[i] - x[j]
            d = np.linalg.norm(diff) + 1e-15
            ov = max(0.0, 2 * r - d)
            if ov > 0:
                dir_ij = diff / d
                fmag = ov
                g[i] += fmag * dir_ij
                g[j] -= fmag * dir_ij
    for i in range(n):
        ri = np.linalg.norm(x[i]) + 1e-15
        ov = max(0.0, ri + r - 1.0)
        if ov > 0:
            g[i] += ov * (x[i] / ri)
    return g.reshape(-1)


def polish_lbfgs(x: np.ndarray, r: float, cfg: PolishConfig) -> tuple[np.ndarray, float]:
    n = x.shape[0]
    z0 = x.astype(np.float64).reshape(-1)

    def fun(z):
        return _soft_energy_flat(z, n, r)

    def jac(z):
        return _soft_energy_grad(z, n, r)

    res = minimize(fun, z0, jac=jac, method="L-BFGS-B", options={"maxiter": cfg.lbfgs_maxiter})
    x_out = res.x.reshape(n, 2)
    r_eff = effective_radius_from_coords(x_out)
    return x_out, min(r, r_eff)


def polish_slp_step(x: np.ndarray, r: float, rho: float) -> tuple[np.ndarray, float]:
    """One linearized maximum-radius step on active contacts (scipy linprog-free fallback)."""
    n = x.shape[0]
    x = x.astype(np.float64).copy()
    contacts = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            d = np.linalg.norm(x[i] - x[j])
            if d < 2 * r + 0.02:
                contacts.append(("pair", i, j, d))
    for i in range(n):
        ri = np.linalg.norm(x[i])
        if ri + r > 1 - 0.02:
            contacts.append(("wall", i, -1, ri))
    dr = 0.0
    for _ in range(3):
        re = effective_radius_from_coords(x)
        if re > r:
            r = re
            dr += 1e-4
        else:
            break
    # small gradient step increasing minimal slack
    g = np.zeros_like(x)
    for kind, i, j, d in contacts:
        if kind == "pair":
            diff = x[i] - x[j]
            dn = np.linalg.norm(diff) + 1e-15
            g[i] += diff / dn * 1e-3
            g[j] -= diff / dn * 1e-3
        else:
            ri = np.linalg.norm(x[i]) + 1e-15
            g[i] -= x[i] / ri * 1e-3
    x = x + rho * g
    r_eff = effective_radius_from_coords(x)
    return x, max(r, r_eff)


def polish_stage2(
    x: np.ndarray,
    r: float | None = None,
    cfg: PolishConfig | None = None,
    use_slp: bool = True,
) -> tuple[np.ndarray, float]:
    cfg = cfg or PolishConfig()
    x = np.asarray(x, dtype=np.float64)
    if r is None:
        r = effective_radius_from_coords(x)
    x, r = polish_lbfgs(x, r, cfg)
    if use_slp:
        for _ in range(cfg.slp_iters):
            x, r = polish_slp_step(x, r, cfg.trust_region)
    r = effective_radius_from_coords(x)
    return x, float(r)


def polish_batch_torch_f64(x: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Polish first element only (CPU scipy path); returns float64 tensors."""
    x_np, r_f = polish_stage2(
        x[0].detach().cpu().numpy().astype(np.float64),
        float(r[0]) if r.numel() else None,
    )
    return (
        torch.tensor(x_np, dtype=torch.float64).unsqueeze(0),
        torch.tensor([r_f], dtype=torch.float64),
    )
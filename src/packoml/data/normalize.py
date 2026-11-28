"""Canonical unit-disk normalization and Cantrell scale utilities."""

from __future__ import annotations

import numpy as np

RHO_HEX = np.pi / (2.0 * np.sqrt(3.0))


def cantrell_upper_bound_ratio(n: int) -> float:
    """Return (1/r)_Cantrell for N circles in the unit container disk."""
    if n < 1:
        raise ValueError("n must be >= 1")
    term = np.sqrt((4.0 * RHO_HEX - 1.0) ** 2 + 16.0 * RHO_HEX * (n - 1))
    return 1.0 + (term - 1.0) / (4.0 * RHO_HEX)


def cantrell_inverse_radius(n: int) -> float:
    """Reference radius r_ref(N) = 1 / (1/r)_Cantrell."""
    return 1.0 / cantrell_upper_bound_ratio(n)


def reference_pair_distance(n: int) -> float:
    """d_ref(N) = 2 r_ref / (1 - r_ref) in unit-disk coordinates."""
    r_ref = cantrell_inverse_radius(n)
    return 2.0 * r_ref / (1.0 - r_ref)


def unit_disk_from_coords(x: np.ndarray, r: float) -> np.ndarray:
    """u_i = x_i / (1 - r), exact float64."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("x must be (N, 2)")
    denom = 1.0 - float(r)
    if denom <= 0:
        raise ValueError("invalid r >= 1")
    return x / denom


def coords_from_unit_disk(u: np.ndarray, r: float | None = None) -> tuple[np.ndarray, float]:
    """Recover (x, r) from unit-disk points; r from d_min if omitted."""
    u = np.asarray(u, dtype=np.float64)
    if r is None:
        r = radius_from_unit_disk(u)
    r = float(r)
    x = (1.0 - r) * u
    return x, r


def min_pairwise_distance(u: np.ndarray) -> float:
    u = np.asarray(u, dtype=np.float64)
    n = u.shape[0]
    if n < 2:
        return float("inf")
    dmin = float("inf")
    for i in range(n - 1):
        d = np.linalg.norm(u[i + 1 :] - u[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return dmin


def radius_from_unit_disk(u: np.ndarray) -> float:
    """r(U) = d_min / (2 + d_min) with d_min = min inter-pair and wall slack."""
    u = np.asarray(u, dtype=np.float64)
    d_pair = min_pairwise_distance(u)
    wall = 1.0 - np.linalg.norm(u, axis=1)
    d_wall = float(np.min(wall))
    d_min = min(d_pair, d_wall)
    if d_min <= 0:
        return 0.0
    return d_min / (2.0 + d_min)


def packing_density(n: int, r: float) -> float:
    return float(n) * float(r) ** 2


def gap_label(r: float, n: int, g0: float = 5e-3) -> float:
    """Relative gap g(U) to Cantrell reference radius."""
    r_ref = cantrell_inverse_radius(n)
    return (r_ref - float(r)) / r_ref


def quality_score(r: float, n: int, g0: float = 5e-3) -> float:
    """CFG quality q(U) in [0, 5] per architecture plan."""
    g = gap_label(r, n, g0=g0)
    inner = max(g + g0, 1e-5)
    q = -np.log10(inner)
    return float(np.clip(q, 0.0, 5.0))


def list_cantrell_violations(
    records: dict[int, float],
) -> list[tuple[int, float, float, float]]:
    """List (N, r, r_cantrell, violation) where r > r_cantrell."""
    out = []
    for n, r in sorted(records.items()):
        r_c = cantrell_inverse_radius(n)
        if r > r_c + 1e-15:
            out.append((n, float(r), float(r_c), float(r - r_c)))
    return out


def project_to_closed_unit_disk(u: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Soft projection onto closed unit disk."""
    u = np.asarray(u, dtype=np.float64).copy()
    rad = np.linalg.norm(u, axis=1, keepdims=True)
    mask = (rad > 1.0 - eps).reshape(-1)
    if np.any(mask):
        u[mask] = u[mask] / rad[mask] * (1.0 - eps)
    return u
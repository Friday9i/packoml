"""Exact float64 and mpmath certification of admissible circle radius."""

from __future__ import annotations

import numpy as np
from mpmath import mp

from packoml.data.normalize import radius_from_unit_disk


def effective_radius_from_coords(x: np.ndarray) -> float:
    """
    r_eff(X) = min( min_{i<j} ||x_i-x_j||/2, min_i (1-||x_i||) ) in container R=1.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return 0.0
    wall = 1.0 - np.linalg.norm(x, axis=1)
    d_wall = float(np.min(wall))
    if n == 1:
        return max(0.0, d_wall)
    # All-pairs exact
    dmin = float("inf")
    for i in range(n - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return min(0.5 * dmin, d_wall)


def certify_radius_f64(x: np.ndarray, r_claimed: float | None = None) -> dict:
    """Certify packing; includes unit-disk r_eff formula for comparison."""
    x = np.asarray(x, dtype=np.float64)
    r_eff = effective_radius_from_coords(x)
    # Collapse / NaN / non-finite polished radii must not crash the campaign
    if not np.isfinite(r_eff) or r_eff <= 0:
        return {
            "r_eff_coords": 0.0,
            "r_unit_disk": 0.0,
            "overlap": True,
            "admissible_r": 0.0,
            "invalid": True,
        }
    u = x / (1.0 - r_eff) if r_eff < 1.0 else x
    # Use stable formula on normalized points when r unknown
    from packoml.data.normalize import unit_disk_from_coords

    r_use = r_claimed
    if r_use is not None and (not np.isfinite(r_use) or not (0.0 < float(r_use) < 1.0)):
        r_use = None
    if r_use is not None and r_use > 0:
        u = unit_disk_from_coords(x, float(r_use))
        r_unit = radius_from_unit_disk(u)
    else:
        r_unit = radius_from_unit_disk(u)
    return {
        "r_eff_coords": float(r_eff),
        "r_unit_disk": float(r_unit),
        "overlap": r_eff < (float(r_use) if r_use is not None else r_eff) - 1e-15
        if r_use is not None
        else False,
        "admissible_r": float(r_eff),
        "invalid": False,
    }


def certify_radius_mpmath(x: np.ndarray, dps: int = 50) -> float:
    """50-digit (default) high-precision certification."""
    mp.dps = dps
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    xs = [[mp.mpf(t) for t in row] for row in x.tolist()]
    r_wall = mp.mpf("inf")
    for i in range(n):
        ri = mp.sqrt(xs[i][0] ** 2 + xs[i][1] ** 2)
        r_wall = min(r_wall, 1 - ri)
    r_pair = mp.mpf("inf")
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i][0] - xs[j][0]
            dy = xs[i][1] - xs[j][1]
            d = mp.sqrt(dx * dx + dy * dy)
            r_pair = min(r_pair, d / 2)
    r_cert = min(r_wall, r_pair)
    return float(r_cert)


def check_no_overlaps(x: np.ndarray, r: float, tol: float = 1e-14) -> bool:
    """True if configuration is overlap-free at radius r within tolerance."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    for i in range(n):
        if np.linalg.norm(x[i]) + r > 1.0 + tol:
            return False
    for i in range(n - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if np.any(d < 2.0 * r - tol):
            return False
    return True
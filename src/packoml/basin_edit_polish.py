"""Shared soft-margin FIRE+polish bridge for BasinEditor train/eval.

Fair metric: same bridge on parent and edit so Δd is comparable.
"""

from __future__ import annotations

import numpy as np

from packoml.data.normalize import cantrell_inverse_radius
from packoml.refiner.certify import check_no_overlaps, effective_radius_from_coords
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def mind(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    dmin = float("inf")
    for i in range(x.shape[0] - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return float(dmin)


def d_from_r(r: float) -> float:
    r = float(r)
    if not (0.0 < r < 1.0):
        return 0.0
    return 2.0 * r / (1.0 - r)


def project_light(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Clip only points outside the unit disk — do not globally shrink."""
    x = np.asarray(x, dtype=np.float64).copy()
    rad = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(rad > 1.0 - eps, x / np.maximum(rad, 1e-12) * (1.0 - eps), x)


def soft_margin(x: np.ndarray, n: int | None = None, margin_eps: float = 1e-4) -> np.ndarray:
    """
    Best/All configs sit at max|z|≈1. FIRE collapses unless there is margin
    for circle radius. Shrink just enough so mx + r_eff < 1.

    For N≥150 mid bassins, pairwise d can be optimistic while wall slack is
    tiny — also enforce Cantrell-scale room so Stage-1 has a feasible start.
    """
    x = project_light(x)
    d = mind(x)
    if not np.isfinite(d) or d <= 0:
        d = 0.05
    r_pair = d / (2.0 + d)
    r_need = r_pair
    if n is not None and n >= 100:
        r_c = float(cantrell_inverse_radius(int(n)))
        # leave room for ~0.85 Cantrell (FIRE climbs from below)
        r_need = max(r_need, 0.85 * r_c)
    mx = max(float(np.max(np.linalg.norm(x, axis=1))), 1e-12)
    need = 1.0 - r_need - margin_eps
    if mx > need:
        x = x * (need / mx)
    return x


def refine_cfg_for_n(n: int, device: str = "cuda", train_fast: bool = False) -> RefineConfig:
    """Longer FIRE for larger N; shorter schedule for RL reward estimates.

    N≥300 uses cell-list forces (RefineConfig.dense_threshold=300) — keep
    batch size 1 for VRAM on 24 GB when N→1000.
    """
    if train_fast:
        if n >= 600:
            steps, phases = 16, 4
        elif n >= 300:
            steps, phases = 20, 5
        else:
            steps, phases = 24, 6
    elif n >= 600:
        steps, phases = 60, 12
    elif n >= 300:
        steps, phases = 70, 14
    elif n >= 150:
        steps, phases = 80, 16
    elif n >= 100:
        steps, phases = 60, 12
    else:
        steps, phases = 40, 10
    return RefineConfig(device=device, steps_per_phase=steps, n_phases=phases)


def _stage2_kwargs(n: int, train_fast: bool) -> dict:
    """Cap float64 polish cost — O(N²) L-BFGS is the bottleneck at N~1000."""
    from packoml.refiner.polish_f64 import PolishConfig

    if train_fast:
        if n >= 600:
            return {"cfg": PolishConfig(lbfgs_maxiter=20, slp_iters=2), "use_slp": True}
        if n >= 300:
            return {"cfg": PolishConfig(lbfgs_maxiter=30, slp_iters=3), "use_slp": True}
        return {"cfg": PolishConfig(lbfgs_maxiter=40, slp_iters=4), "use_slp": True}
    if n >= 600:
        return {"cfg": PolishConfig(lbfgs_maxiter=40, slp_iters=4), "use_slp": True}
    if n >= 300:
        return {"cfg": PolishConfig(lbfgs_maxiter=60, slp_iters=6), "use_slp": True}
    return {"cfg": None, "use_slp": True}


def polish_d(
    x: np.ndarray,
    n: int,
    cfg: RefineConfig | None = None,
    device: str = "cuda",
    train_fast: bool = False,
) -> tuple[float | None, bool, np.ndarray | None]:
    """
    Soft-margin → FIRE → float64 polish. Tries a few shrink ladders if Stage-1
    / Stage-2 returns a non-finite radius (common for N≥150 mid bassins).
    """
    cfg = cfg or refine_cfg_for_n(n, device=device, train_fast=train_fast)
    # Progressive extra shrink factors after the first soft_margin attempt
    if n >= 400:
        ladders = [1.0, 0.99, 0.97, 0.95]
    elif n >= 100:
        ladders = [1.0, 0.995, 0.985, 0.97, 0.95]
    else:
        ladders = [1.0, 0.99]
    s2 = _stage2_kwargs(n, train_fast)
    last_fail: tuple[float | None, bool, np.ndarray | None] = (None, False, None)
    for fac in ladders:
        x0 = soft_margin(x, n=n)
        if fac < 1.0:
            x0 = x0 * fac
        try:
            x1, r1 = refine_batch_stage1(x0, n, cfg=cfg)
            x2, r2 = polish_stage2(x1, r1, cfg=s2["cfg"], use_slp=s2["use_slp"])
        except Exception:
            continue
        if not (np.isfinite(r2) and 0.0 < float(r2) < 1.0):
            continue
        d = d_from_r(float(r2))
        dm = mind(x2)
        if np.isfinite(dm):
            d = max(d, dm)
        r_eff = float(effective_radius_from_coords(x2))
        valid = bool(r_eff > 0 and check_no_overlaps(x2, r_eff, tol=1e-6))
        if r_eff > 0:
            d = max(d, 2.0 * r_eff / max(1.0 - r_eff, 1e-12))
        if not valid:
            last_fail = (float(d), False, x2)
            continue
        return float(d), True, x2
    return last_fail

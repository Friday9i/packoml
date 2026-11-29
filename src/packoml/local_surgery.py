"""Local surgery proto: drop rattler, re-insert into a *local* cavity near the hole.

Unlike global relocate (deepest void anywhere), candidates are restricted to
voids within ``local_radius`` of the removed site. A cheap soft-margin + short
FIRE proxy filters before full ``basin_edit_polish``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from packoml.basin_edit_polish import mind, polish_d, refine_cfg_for_n, soft_margin
from packoml.refiner.fire_f32 import refine_batch_stage1


@dataclass(frozen=True)
class SurgeryCandidate:
    op: str
    x: np.ndarray
    n: int
    score: float
    proxy_d: float | None
    meta: dict


def _project_disk(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).copy()
    rad = np.linalg.norm(x, axis=1)
    over = rad > 1.0 - eps
    if np.any(over):
        x[over] = x[over] / rad[over, None] * (1.0 - eps)
    return x


def _psi6(x: np.ndarray, k: int = 6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return np.ones(n)
    k_eff = min(k, n - 1)
    tree = cKDTree(x)
    _, idx = tree.query(x, k=k_eff + 1)
    nbr = idx[:, 1:]
    psi = np.zeros(n)
    for i in range(n):
        diff = x[nbr[i]] - x[i]
        theta = np.arctan2(diff[:, 1], diff[:, 0])
        psi[i] = float(np.abs(np.exp(1j * 6.0 * theta).mean()))
    return psi


def _rattler_indices(x: np.ndarray, top_k: int = 4) -> list[tuple[int, float]]:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    psi = _psi6(x)
    tree = cKDTree(x)
    dd, _ = tree.query(x, k=2)
    nn_gap = dd[:, 1]
    score = (1.0 - psi) + 0.5 * (nn_gap / (nn_gap.max() + 1e-12))
    order = np.argsort(-score)
    return [(int(i), float(score[int(i)])) for i in order[:top_k]]


def _local_voids(
    x: np.ndarray,
    center: np.ndarray,
    local_radius: float,
    k: int = 6,
    n_probe: int = 800,
) -> list[tuple[np.ndarray, float]]:
    """Void sites near ``center`` (clearance to points & wall)."""
    x = np.asarray(x, dtype=np.float64)
    cands: list[np.ndarray] = []
    try:
        tri = Delaunay(x)
        for a, b, c in tri.simplices:
            A, B, C = x[a], x[b], x[c]
            D = 2.0 * (
                A[0] * (B[1] - C[1]) + B[0] * (C[1] - A[1]) + C[0] * (A[1] - B[1])
            )
            if abs(D) < 1e-14:
                continue
            ux = (
                (A[0] ** 2 + A[1] ** 2) * (B[1] - C[1])
                + (B[0] ** 2 + B[1] ** 2) * (C[1] - A[1])
                + (C[0] ** 2 + C[1] ** 2) * (A[1] - B[1])
            ) / D
            uy = (
                (A[0] ** 2 + A[1] ** 2) * (C[0] - B[0])
                + (B[0] ** 2 + B[1] ** 2) * (A[0] - C[0])
                + (C[0] ** 2 + C[1] ** 2) * (B[0] - A[0])
            ) / D
            pt = np.array([ux, uy], dtype=np.float64)
            if float(np.linalg.norm(pt - center)) <= local_radius:
                cands.append(pt)
    except Exception:
        pass
    rng = np.random.default_rng(1)
    # local annular / disk probes around the hole
    ang = rng.uniform(0, 2 * np.pi, n_probe)
    rad = rng.uniform(0.05 * local_radius, local_radius, n_probe)
    probes = center + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    cands.extend(list(probes))
    if not cands:
        return []
    P = np.vstack(cands)
    radp = np.linalg.norm(P, axis=1)
    mask = (radp < 0.98) & (np.linalg.norm(P - center, axis=1) <= local_radius)
    P = P[mask]
    if P.size == 0:
        return []
    tree = cKDTree(x)
    clear_pts = tree.query(P, k=1)[0]
    clear_wall = 1.0 - np.linalg.norm(P, axis=1)
    clear = np.minimum(clear_pts, clear_wall)
    order = np.argsort(-clear)
    d0 = mind(x)
    sep = 0.4 * d0 if np.isfinite(d0) else 0.04
    keep: list[tuple[np.ndarray, float]] = []
    for idx in order:
        if len(keep) >= k:
            break
        pt = P[int(idx)]
        if any(float(np.linalg.norm(pt - q)) < sep for q, _ in keep):
            continue
        keep.append((pt.copy(), float(clear[int(idx)])))
    return keep


def enumerate_local_surgery(
    x: np.ndarray,
    *,
    top_rattlers: int = 3,
    voids_per_drop: int = 4,
    local_factor: float = 2.5,
) -> list[SurgeryCandidate]:
    """Same-N: remove rattler i, insert into local void near x[i]."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 4:
        return []
    d0 = mind(x)
    if not np.isfinite(d0) or d0 <= 0:
        d0 = 0.05
    local_r = float(local_factor) * d0
    out: list[SurgeryCandidate] = []
    for drop, rscore in _rattler_indices(x, top_k=top_rattlers):
        hole = x[drop].copy()
        y = np.delete(x, drop, axis=0)
        for pt, clear in _local_voids(y, hole, local_r, k=voids_per_drop):
            y2 = _project_disk(np.vstack([y, pt.reshape(1, 2)]))
            out.append(
                SurgeryCandidate(
                    op="local_surgery",
                    x=y2,
                    n=n,
                    score=float(rscore + clear),
                    proxy_d=None,
                    meta={
                        "drop": drop,
                        "site": pt.tolist(),
                        "clear": clear,
                        "local_r": local_r,
                        "hole": hole.tolist(),
                    },
                )
            )
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def proxy_d(x: np.ndarray, n: int, device: str = "cuda") -> float | None:
    """Cheap filter: soft_margin + short FIRE, no Stage-2."""
    cfg = refine_cfg_for_n(n, device=device, train_fast=True)
    # even shorter for proxy
    cfg.steps_per_phase = min(cfg.steps_per_phase, 12)
    cfg.n_phases = min(cfg.n_phases, 4)
    x0 = soft_margin(x, n=n)
    try:
        x1, r1 = refine_batch_stage1(x0, n, cfg=cfg)
    except Exception:
        return None
    if not (np.isfinite(r1) and 0.0 < float(r1) < 1.0):
        return None
    d = 2.0 * float(r1) / max(1.0 - float(r1), 1e-12)
    dm = mind(x1)
    if np.isfinite(dm):
        d = max(d, dm)
    return float(d)


def pick_best_local_surgery(
    parent: np.ndarray,
    n: int,
    *,
    device: str = "cuda",
    top_rattlers: int = 3,
    voids_per_drop: int = 4,
    local_factor: float = 2.5,
    proxy_keep: int = 4,
    max_polish: int = 3,
) -> tuple[SurgeryCandidate | None, float | None, bool, float | None]:
    """
    Enumerate local surgeries → proxy filter → full polish tournament.

    Returns (best_cand, d_edit_polished, valid, best_proxy_d).
    """
    cands = enumerate_local_surgery(
        parent,
        top_rattlers=top_rattlers,
        voids_per_drop=voids_per_drop,
        local_factor=local_factor,
    )
    if not cands:
        return None, None, False, None

    scored: list[SurgeryCandidate] = []
    for c in cands:
        pd = proxy_d(c.x, n, device=device)
        scored.append(
            SurgeryCandidate(
                op=c.op,
                x=c.x,
                n=c.n,
                score=c.score,
                proxy_d=pd,
                meta=c.meta,
            )
        )
    # keep highest proxy_d (fallback to heuristic score if proxy fails)
    scored.sort(
        key=lambda c: (c.proxy_d is not None, c.proxy_d if c.proxy_d is not None else c.score),
        reverse=True,
    )
    shortlist = scored[:proxy_keep]

    cfg = refine_cfg_for_n(n, device=device, train_fast=False)
    best_c: SurgeryCandidate | None = None
    best_d: float | None = None
    best_valid = False
    for c in shortlist[:max_polish]:
        d, valid, _ = polish_d(c.x, n, cfg=cfg, device=device)
        if d is None:
            continue
        if best_d is None or float(d) > best_d:
            best_d = float(d)
            best_c = c
            best_valid = bool(valid)
    best_proxy = shortlist[0].proxy_d if shortlist else None
    return best_c, best_d, best_valid, best_proxy

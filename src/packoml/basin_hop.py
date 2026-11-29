"""Multi-basin explorer proto: MAP-Elites niches + short basin-hop kicks.

Classical exploration over existing Best/All bassins. Optional tiny MLP only
ranks hop candidates by a cheap proxy score (not a center predictor).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from packoml.basin_edit_polish import mind, polish_d, refine_cfg_for_n, soft_margin
from packoml.refiner.fire_f32 import refine_batch_stage1


@dataclass
class Elite:
    x: np.ndarray
    d_proxy: float
    behavior: tuple[float, float]  # (mean |ψ6|, mean radius)
    niche: tuple[int, int]


def _psi6_mean(x: np.ndarray, k: int = 6) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return 1.0
    k_eff = min(k, n - 1)
    tree = cKDTree(x)
    _, idx = tree.query(x, k=k_eff + 1)
    nbr = idx[:, 1:]
    acc = 0.0
    for i in range(n):
        diff = x[nbr[i]] - x[i]
        theta = np.arctan2(diff[:, 1], diff[:, 0])
        acc += float(np.abs(np.exp(1j * 6.0 * theta).mean()))
    return acc / n


def behavior_descriptor(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    return float(_psi6_mean(x)), float(np.mean(np.linalg.norm(x, axis=1)))


def _niche_key(beh: tuple[float, float], grid: int = 5) -> tuple[int, int]:
    # ψ6 in [0,1], mean rad in [0,1]
    i = int(np.clip(beh[0] * grid, 0, grid - 1))
    j = int(np.clip(beh[1] * grid, 0, grid - 1))
    return i, j


def proxy_refine(x: np.ndarray, n: int, device: str = "cuda") -> tuple[float | None, np.ndarray | None]:
    cfg = refine_cfg_for_n(n, device=device, train_fast=True)
    cfg.steps_per_phase = min(cfg.steps_per_phase, 10)
    cfg.n_phases = min(cfg.n_phases, 3)
    x0 = soft_margin(x, n=n)
    try:
        x1, r1 = refine_batch_stage1(x0, n, cfg=cfg)
    except Exception:
        return None, None
    if not (np.isfinite(r1) and 0.0 < float(r1) < 1.0):
        return None, None
    d = 2.0 * float(r1) / max(1.0 - float(r1), 1e-12)
    dm = mind(x1)
    if np.isfinite(dm):
        d = max(d, dm)
    return float(d), x1


class HopRanker(nn.Module):
    """Tiny MLP on (ψ6_mean, rad_mean, proxy_d_norm) → rank score."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)


def _kick(x: np.ndarray, rng: np.random.Generator, frac: float = 0.08, sigma_scale: float = 0.15) -> np.ndarray:
    """Gaussian kick on a random subset of particles (grain anneal style)."""
    y = np.asarray(x, dtype=np.float64).copy()
    n = y.shape[0]
    d0 = mind(y)
    if not np.isfinite(d0) or d0 <= 0:
        d0 = 0.05
    k = max(1, int(round(frac * n)))
    idx = rng.choice(n, size=k, replace=False)
    y[idx] += rng.normal(0.0, sigma_scale * d0, size=(k, 2))
    rad = np.linalg.norm(y, axis=1)
    over = rad > 0.99
    if np.any(over):
        y[over] = y[over] / rad[over, None] * 0.99
    return y


def build_map_elites(
    bassins: np.ndarray,
    d_arr: np.ndarray,
    n: int,
    *,
    device: str = "cuda",
    max_seed: int = 12,
    grid: int = 5,
) -> dict[tuple[int, int], Elite]:
    """Seed MAP-Elites archive from existing bassins (proxy refine)."""
    order = np.argsort(-d_arr)[:max_seed]
    archive: dict[tuple[int, int], Elite] = {}
    for idx in order:
        x = bassins[int(idx)]
        pd, x1 = proxy_refine(x, n, device=device)
        if pd is None or x1 is None:
            beh = behavior_descriptor(x)
            key = _niche_key(beh, grid=grid)
            elite = Elite(x=x.copy(), d_proxy=float(d_arr[int(idx)]), behavior=beh, niche=key)
        else:
            beh = behavior_descriptor(x1)
            key = _niche_key(beh, grid=grid)
            elite = Elite(x=x1, d_proxy=pd, behavior=beh, niche=key)
        prev = archive.get(key)
        if prev is None or elite.d_proxy > prev.d_proxy:
            archive[key] = elite
    return archive


def explore_from_parent(
    parent: np.ndarray,
    n: int,
    bassins: np.ndarray | None = None,
    d_arr: np.ndarray | None = None,
    *,
    device: str = "cuda",
    n_hops: int = 4,
    seed: int = 0,
    use_ranker: bool = True,
    grid: int = 5,
    seed_siblings: bool = False,
) -> tuple[np.ndarray, float | None, bool, dict]:
    """
    MAP-Elites + basin-hop kicks from the parent lineage; full-polish best.

    Default ``seed_siblings=False`` keeps the fair Δd honest: archive starts
    from the parent only (plus hop children). Sibling bassins would trivially
    beat a mid parent by polishing a better All entry.

    Returns (x_best, d_polished, valid, meta).
    """
    rng = np.random.default_rng(seed)
    archive: dict[tuple[int, int], Elite] = {}
    if seed_siblings and bassins is not None and d_arr is not None:
        archive = build_map_elites(bassins, d_arr, n, device=device, grid=grid)

    pd0, x0 = proxy_refine(parent, n, device=device)
    if pd0 is not None and x0 is not None:
        beh = behavior_descriptor(x0)
        key = _niche_key(beh, grid=grid)
        start = Elite(x=x0, d_proxy=pd0, behavior=beh, niche=key)
    else:
        start = Elite(
            x=parent.copy(),
            d_proxy=float(mind(parent)),
            behavior=behavior_descriptor(parent),
            niche=_niche_key(behavior_descriptor(parent), grid=grid),
        )
    if start.niche not in archive or start.d_proxy > archive[start.niche].d_proxy:
        archive[start.niche] = start

    # warm-start niches with a few kicks from parent (still parent lineage)
    candidates: list[Elite] = [start]
    for _ in range(min(3, max(1, n_hops // 2))):
        kicked = _kick(parent, rng)
        pd, x1 = proxy_refine(kicked, n, device=device)
        if pd is None or x1 is None:
            continue
        beh = behavior_descriptor(x1)
        key = _niche_key(beh, grid=grid)
        elite = Elite(x=x1, d_proxy=pd, behavior=beh, niche=key)
        candidates.append(elite)
        if key not in archive or elite.d_proxy > archive[key].d_proxy:
            archive[key] = elite

    ranker = HopRanker() if use_ranker else None
    hops_done = 0
    for _ in range(n_hops):
        elites = sorted(archive.values(), key=lambda e: e.d_proxy, reverse=True)
        if not elites:
            base = start
        elif ranker is not None and len(elites) >= 2:
            feats = []
            for e in elites[: min(6, len(elites))]:
                feats.append([e.behavior[0], e.behavior[1], e.d_proxy])
            ft = torch.tensor(feats, dtype=torch.float32)
            with torch.no_grad():
                scores = ranker(ft).numpy()
            proxy_r = np.argsort(np.argsort([-e.d_proxy for e in elites[: len(feats)]]))
            nn_r = np.argsort(np.argsort(-scores))
            blend = 0.7 * proxy_r + 0.3 * nn_r
            base = elites[int(np.argmin(blend))]
        else:
            base = elites[0]

        kicked = _kick(base.x, rng)
        pd, x1 = proxy_refine(kicked, n, device=device)
        hops_done += 1
        if pd is None or x1 is None:
            continue
        beh = behavior_descriptor(x1)
        key = _niche_key(beh, grid=grid)
        elite = Elite(x=x1, d_proxy=pd, behavior=beh, niche=key)
        candidates.append(elite)
        prev = archive.get(key)
        if prev is None or elite.d_proxy > prev.d_proxy:
            archive[key] = elite

    candidates.sort(key=lambda e: e.d_proxy, reverse=True)
    best_in = candidates[0].x
    cfg = refine_cfg_for_n(n, device=device, train_fast=False)
    d_pol, valid, x_pol = polish_d(best_in, n, cfg=cfg, device=device)
    meta = {
        "n_hops": hops_done,
        "n_niches": len(archive),
        "best_proxy": candidates[0].d_proxy,
        "best_behavior": list(candidates[0].behavior),
        "use_ranker": use_ranker,
        "seed_siblings": seed_siblings,
    }
    return (x_pol if x_pol is not None else best_in), d_pol, bool(valid), meta

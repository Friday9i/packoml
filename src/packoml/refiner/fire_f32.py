"""Stage 1: vectorized float32 FIRE 2.0 with adaptive radius scheduling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from packoml.data.normalize import cantrell_inverse_radius, coords_from_unit_disk
from packoml.refiner.certify import effective_radius_from_coords
from packoml.refiner.neighbors import CellList2D, ForceKernel, choose_neighbor_mode

# Optional soft force: (x (B,N,2), r (B,)) -> force (B,N,2)
ExtraForceFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class RefineConfig:
    """Tuned for 24 GB VRAM: batch 512 @ N<=200 dense, 256 @ N~1000 cell-list."""

    dense_threshold: int = 300
    fire_dt_max: float = 0.5
    fire_dt_grow: float = 1.1
    fire_dt_shrink: float = 0.5
    fire_alpha_start: float = 0.1
    fire_alpha_shrink: float = 0.99
    fire_f_inc: float = 1.5
    fire_f_dec: float = 0.5
    fire_n_min: int = 5
    fire_n_max: int = 20
    steps_per_phase: int = 80
    n_phases: int = 14
    overlap_tol: float = 1e-6
    default_batch_size: int = 512
    batch_size_large_n: int = 256
    large_n_threshold: int = 600
    device: str = "cpu"


def _effective_r_np(x: np.ndarray) -> float:
    return effective_radius_from_coords(x)


@torch.no_grad()
def _fire_step(
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    dt: torch.Tensor,
    alpha: torch.Tensor,
    n_pos: torch.Tensor,
    cfg: RefineConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One FIRE step batched over trajectories still active."""
    f_norm = torch.linalg.norm(f, dim=(1, 2)) + 1e-12
    v_norm = torch.linalg.norm(v, dim=(1, 2)) + 1e-12
    pv = (f * v).sum(dim=(1, 2))
    align = pv > 0
    v = torch.where(align[:, None, None], v, torch.zeros_like(v))
    n_pos = torch.where(align, n_pos + 1, torch.zeros_like(n_pos))
    n_neg = torch.where(~align, torch.ones_like(n_pos), torch.zeros_like(n_pos))
    dt = torch.where(
        align & (n_pos > cfg.fire_n_min),
        torch.minimum(dt * cfg.fire_dt_grow, torch.full_like(dt, cfg.fire_dt_max)),
        dt,
    )
    dt = torch.where(~align, dt * cfg.fire_dt_shrink, dt)
    alpha = torch.where(
        ~align, alpha * cfg.fire_alpha_shrink, torch.full_like(alpha, cfg.fire_alpha_start)
    )
    v = v + dt[:, None, None] * f
    v = v + alpha[:, None, None] * f * v_norm[:, None, None] / f_norm[:, None, None]
    x = x + dt[:, None, None] * v
    return x, v, dt, alpha, n_pos


def refine_batch_stage1(
    x_init: np.ndarray | torch.Tensor,
    n: int,
    cfg: RefineConfig | None = None,
    batch_size: int | None = None,
    extra_force_fn: ExtraForceFn | None = None,
    guider_every: int = 1,
) -> tuple[np.ndarray, float]:
    """
    Refine a single configuration or batch of identical N.
    x_init: (B, N, 2) or (N, 2) in container coordinates.
    Returns (x_best, r_best) for first trajectory (or mean r).

    ``extra_force_fn`` (optional) adds a soft force each ``guider_every``
    FIRE step — used by the refiner-guider proto (score gradient −∇S).
    """
    cfg = cfg or RefineConfig()
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    if isinstance(x_init, np.ndarray):
        xt = torch.tensor(x_init, dtype=torch.float32, device=device)
    else:
        xt = x_init.to(device=device, dtype=torch.float32)
    if xt.ndim == 2:
        xt = xt.unsqueeze(0)
    b, nv, _ = xt.shape
    mode = choose_neighbor_mode(nv, cfg.dense_threshold)
    kernel = ForceKernel(mode=mode)
    cell = CellList2D() if mode == "cell" else None
    r_ref = cantrell_inverse_radius(n)
    every = max(1, int(guider_every))

    r_lo = torch.zeros(b, device=device)
    r_hi = torch.full((b,), min(r_ref * 1.01, 0.5), device=device)
    for bi in range(b):
        xb = xt[bi].detach().cpu().numpy().astype(np.float64)
        re = _effective_r_np(xb)
        r_lo[bi] = re
        r_hi[bi] = min(float(r_ref * 1.01), re + 0.05 * r_ref)

    r_cur = 0.5 * (r_lo + r_hi)
    x = xt.clone()
    best_x = x.clone()
    best_r = r_lo.clone()

    v = torch.zeros_like(x)
    dt = torch.full((b,), 0.1, device=device)
    alpha = torch.full((b,), cfg.fire_alpha_start, device=device)
    n_pos = torch.zeros(b, device=device)
    step_i = 0

    for _phase in range(cfg.n_phases):
        for _ in range(cfg.steps_per_phase):
            f = kernel(x, r_cur, cell)
            if extra_force_fn is not None and (step_i % every == 0):
                try:
                    f = f + extra_force_fn(x, r_cur)
                except Exception:
                    pass
            x, v, dt, alpha, n_pos = _fire_step(x, v, f, dt, alpha, n_pos, cfg)
            step_i += 1
        # evaluate admissibility at r_cur
        for bi in range(b):
            xb = x[bi].detach().cpu().numpy().astype(np.float64)
            re = _effective_r_np(xb)
            if re >= float(r_cur[bi]) - cfg.overlap_tol * float(r_cur[bi]):
                r_lo[bi] = max(r_lo[bi], re)
                best_x[bi] = x[bi].clone()
                best_r[bi] = r_lo[bi].clone()
            else:
                r_hi[bi] = r_cur[bi]
                x[bi] = best_x[bi].clone()
        r_cur = 0.5 * (r_lo + r_hi)

    x_out = best_x[0].detach().cpu().numpy().astype(np.float64)
    r_out = float(best_r[0])
    return x_out, r_out


def random_initialization(n: int, seed: int = 0) -> np.ndarray:
    """Uniform random centers in disk, small initial radius implied by spread."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, size=n)
    rad = np.sqrt(rng.uniform(0, 1, size=n)) * 0.85
    x = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    return x.astype(np.float64)
"""Guided polish: soft_margin → FIRE(+guider −∇S) → float64 polish.

Fair Δd compares this path to plain ``basin_edit_polish.polish_d`` on the
same parent.
"""

from __future__ import annotations

import numpy as np
import torch

from packoml.basin_edit_polish import (
    d_from_r,
    mind,
    refine_cfg_for_n,
    soft_margin,
    _stage2_kwargs,
)
from packoml.model.guider import GuiderMLP, make_guider_force
from packoml.refiner.certify import check_no_overlaps, effective_radius_from_coords
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def polish_d_guided(
    x: np.ndarray,
    n: int,
    model: GuiderMLP,
    *,
    lam: float = 0.05,
    guider_every: int = 2,
    cfg: RefineConfig | None = None,
    device: str = "cuda",
    train_fast: bool = False,
) -> tuple[float | None, bool, np.ndarray | None]:
    """Same ladder as polish_d, but Stage-1 FIRE gets −λ∇S."""
    cfg = cfg or refine_cfg_for_n(n, device=device, train_fast=train_fast)
    model = model.to(device)
    model.eval()
    force_fn = make_guider_force(model, lam=lam)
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
            x1, r1 = refine_batch_stage1(
                x0,
                n,
                cfg=cfg,
                extra_force_fn=force_fn,
                guider_every=guider_every,
            )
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


def load_guider(path, device: str = "cpu") -> tuple[GuiderMLP, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    hidden = int(ckpt.get("hidden", 64))
    model = GuiderMLP(hidden=hidden)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt

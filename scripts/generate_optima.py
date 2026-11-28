#!/usr/bin/env python3
"""Generate diverse suboptimal local optima with optimality-gap labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.coupling import vogel_spiral
from packoml.data.normalize import cantrell_inverse_radius, coords_from_unit_disk, gap_label, quality_score, unit_disk_from_coords
from packoml.data.packomania import PackomaniaCache
from packoml.refiner.fire_f32 import RefineConfig, random_initialization, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "packomania")
    p.add_argument("--n-min", type=int, default=50)
    p.add_argument("--n-max", type=int, default=200)
    p.add_argument("--per-n", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "optima_local.npz")
    args = p.parse_args()

    device = args.device
    if device == "cuda" and not __import__("torch").cuda.is_available():
        device = "cpu"
    cfg = RefineConfig(device=device, steps_per_phase=40, n_phases=8)

    cache = PackomaniaCache(args.cache)
    if cache.coords_dir.exists():
        cache.ensure_scalar_tables()

    records = []
    for n in range(args.n_min, args.n_max + 1, 10):
        r_ref = cantrell_inverse_radius(n)
        for k in range(args.per_n):
            if k % 3 == 0:
                u = vogel_spiral(n, jitter=0.2 * r_ref)
                x, _ = coords_from_unit_disk(u, r_ref * 0.9)
            elif k % 3 == 1:
                x = random_initialization(n, seed=n * 100 + k)
            else:
                try:
                    rec = cache.load_record(n)
                    x = rec.x + np.random.normal(scale=0.02, size=rec.x.shape)
                except FileNotFoundError:
                    x = random_initialization(n, seed=n + k)
            x_ref, r1 = refine_batch_stage1(x, n, cfg=cfg)
            # early stop variant: fewer phases for suboptimal
            if k % 2 == 1:
                cfg_fast = RefineConfig(device=device, steps_per_phase=15, n_phases=4)
                x_ref, r1 = refine_batch_stage1(x_ref, n, cfg=cfg_fast)
            x2, r2 = polish_stage2(x_ref, r1) if k % 4 == 0 else (x_ref, r1)
            g = gap_label(r2, n)
            q = quality_score(r2, n)
            u_fin = unit_disk_from_coords(x2, r2)
            records.append({"n": n, "r": r2, "g": g, "q": q, "u": u_fin, "x": x2})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        meta=np.array([len(records)]),
        **{f"sample_{i}": np.concatenate([np.array([r["n"], r["r"], r["g"], r["q"]]), r["u"].ravel(), r["x"].ravel()]) for i, r in enumerate(records[: min(200, len(records))])},
    )
    print(f"Wrote {len(records)} samples to {args.out}")


if __name__ == "__main__":
    main()
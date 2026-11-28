#!/usr/bin/env python3
"""Benchmark Stage-1/2 refiner on Packomania records (or synthetic if offline)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.packomania import PackomaniaCache
from packoml.refiner.certify import certify_radius_f64
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.neighbors import CellList2D, ForceKernel, dense_forces_soft_sphere, cell_forces_soft_sphere
from packoml.refiner.polish_f64 import polish_stage2

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("CUDA unavailable, using CPU")

    cache = PackomaniaCache(ROOT / "data" / "packomania")
    try:
        rec = cache.load_record(args.n)
        x0 = rec.x
        r_pub = rec.r
    except FileNotFoundError:
        print("Packomania cache missing; using Vogel init")
        from packoml.data.coupling import vogel_spiral
        from packoml.data.normalize import coords_from_unit_disk, cantrell_inverse_radius

        u = vogel_spiral(args.n)
        x0, _ = coords_from_unit_disk(u, cantrell_inverse_radius(args.n) * 0.85)
        r_pub = 0.0

    cfg = RefineConfig(device=device)
    x_batch = np.stack([x0 + np.random.normal(scale=1e-4, size=x0.shape) for _ in range(args.batch)])
    t0 = time.perf_counter()
    x1, r1 = refine_batch_stage1(x_batch, args.n, cfg=cfg)
    t1 = time.perf_counter()
    x2, r2 = polish_stage2(x1, r1)
    t2 = time.perf_counter()
    cert = certify_radius_f64(x2, r2)
    print(f"N={args.n} device={device}")
    print(f"  published r={r_pub:.12f}")
    print(f"  stage1 r={r1:.12f} ({t1-t0:.3f}s)")
    print(f"  stage2 r={r2:.12f} cert={cert['r_eff_coords']:.12f} ({t2-t1:.3f}s)")
    if r_pub > 0:
        print(f"  gap to published: {r2 - r_pub:+.3e}")

    # dense vs cell agreement
    n = args.n
    xt = torch.tensor(x_batch[:1], dtype=torch.float32, device=device)
    rt = torch.tensor([r1], dtype=torch.float32, device=device)
    fd = dense_forces_soft_sphere(xt, rt)
    cell = CellList2D()
    fc = cell_forces_soft_sphere(xt, rt, cell)
    err = (fd - fc).abs().max().item()
    print(f"  dense vs cell-list max |dF| = {err:.3e}")


if __name__ == "__main__":
    main()
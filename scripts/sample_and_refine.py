#!/usr/bin/env python3
"""Sample PackoFlow-S + GPU/CPU refiner; certify zero overlaps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.normalize import coords_from_unit_disk, radius_from_unit_disk
from packoml.model.equivariant_gt import PackoFlowS
from packoml.model.flow_matching import FlowTrainConfig, PackoFlowSampler
from packoml.refiner.certify import check_no_overlaps, certify_radius_f64
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "packoflow_s.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=["scratch", "partial"], default="scratch")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = PackoFlowS().to(device)
    if args.ckpt.exists():
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    else:
        print("No checkpoint; using random init for smoke path")

    sampler = PackoFlowSampler(model, FlowTrainConfig(device=str(device), ode_steps=12))
    if args.mode == "scratch":
        u = sampler.sample(args.n, batch=1, device=device)
    else:
        from packoml.data.packomania import PackomaniaCache
        from packoml.data.normalize import unit_disk_from_coords

        try:
            rec = PackomaniaCache(ROOT / "data" / "packomania").load_record(args.n)
            u0 = torch.tensor(unit_disk_from_coords(rec.x, rec.r)[None], dtype=torch.float32, device=device)
        except FileNotFoundError:
            u0 = sampler.sample(args.n, batch=1, device=device)
        u = sampler.sample_partial(u0, args.n, device=device)

    from packoml.data.coupling import vogel_spiral
    from packoml.data.normalize import cantrell_inverse_radius, coords_from_unit_disk as c_from_u

    r_u = radius_from_unit_disk(u[0].detach().cpu().numpy())
    x, r0 = coords_from_unit_disk(u[0].detach().cpu().numpy(), r_u)
    if not (0 < r0 < 0.5):
        x, r0 = c_from_u(vogel_spiral(args.n), cantrell_inverse_radius(args.n) * 0.9)
    cfg = RefineConfig(device=str(device), steps_per_phase=30, n_phases=6)
    x, r1 = refine_batch_stage1(x, args.n, cfg=cfg)
    x, r2 = polish_stage2(x, r1)
    cert = certify_radius_f64(x, r2)
    ok = check_no_overlaps(x, r2, tol=1e-10)
    print(f"N={args.n} r={r2:.12f} certified={cert['r_eff_coords']:.12f} overlap_free={ok}")


if __name__ == "__main__":
    main()
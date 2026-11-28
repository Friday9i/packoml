#!/usr/bin/env python3
"""Sample PackoFlow-S/M + GPU/CPU refiner; Mode A / Mode B / N±1 surgery."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.normalize import coords_from_unit_disk, radius_from_unit_disk
from packoml.model.equivariant_gt import build_packoflow
from packoml.model.flow_matching import FlowTrainConfig, PackoFlowSampler
from packoml.refiner.certify import check_no_overlaps, certify_radius_f64
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--profile", choices=["small", "medium"], default="small")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--mode",
        choices=["scratch", "partial", "surgery"],
        default="scratch",
        help="Mode A scratch | Mode B partial | Mode B N±1 surgery",
    )
    p.add_argument("--t-start", type=float, default=0.6)
    p.add_argument("--neighbor-delta", type=int, default=1, help="±1 for surgery seed N")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    ckpt = args.ckpt or ROOT / "checkpoints" / (
        "packoflow_m.pt" if args.profile == "medium" else "packoflow_s.pt"
    )
    model = build_packoflow(args.profile).to(device)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"loaded {ckpt} ({state.get('n_params', model.count_parameters())} params)")
    else:
        print("No checkpoint; using random init for smoke path")

    sampler = PackoFlowSampler(model, FlowTrainConfig(device=str(device), ode_steps=12))
    if args.mode == "scratch":
        u = sampler.sample(args.n, batch=1, device=device)
    else:
        from packoml.data.packomania import PackomaniaCache
        from packoml.data.normalize import unit_disk_from_coords
        from packoml.data.coupling import sample_prior_vogel

        seed_n = args.n + args.neighbor_delta if args.mode == "surgery" else args.n
        try:
            rec = PackomaniaCache(ROOT / "data" / "packomania").load_record(seed_n)
            u0 = torch.tensor(
                unit_disk_from_coords(rec.x, rec.r)[None], dtype=torch.float32, device=device
            )
        except FileNotFoundError:
            u0 = sample_prior_vogel(seed_n, batch=1, device=device, seed=0)
            # lightly "crystallize" seed via partial noise reduction
            u0 = 0.85 * u0 + 0.15 * sample_prior_vogel(seed_n, batch=1, device=device, seed=1)
            rad = torch.linalg.norm(u0, dim=-1, keepdim=True)
            u0 = torch.where(rad > 1, u0 / rad.clamp(min=1e-8), u0)

        if args.mode == "partial":
            u = sampler.sample_partial(u0, args.n, t_start=args.t_start, device=device)
        else:
            u = sampler.sample_mode_b_surgery(
                u0, target_n=args.n, t_start=args.t_start, device=device
            )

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
    print(
        f"N={args.n} mode={args.mode} r={r2:.12f} "
        f"certified={cert['r_eff_coords']:.12f} overlap_free={ok}"
    )


if __name__ == "__main__":
    main()

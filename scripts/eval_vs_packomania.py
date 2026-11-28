#!/usr/bin/env python3
"""Mode A / Mode B sample → refine → certify; gap vs Packomania baseline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.normalize import coords_from_unit_disk, unit_disk_from_coords
from packoml.data.packomania import PackomaniaCache
from packoml.model.equivariant_gt import build_packoflow
from packoml.model.flow_matching import FlowTrainConfig, PackoFlowSampler
from packoml.refiner.certify import certify_radius_f64, certify_radius_mpmath
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--profile", choices=["small", "medium"], default="small")
    p.add_argument("--n-list", type=str, default="50,75,100,125,150,175,200")
    p.add_argument("--device", default="cuda")
    p.add_argument("--mode", choices=["scratch", "partial"], default="scratch")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ode-steps", type=int, default=24)
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "packomania")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "eval_vs_packomania.json")
    p.add_argument("--mpmath", action="store_true")
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    n_list = [int(x) for x in args.n_list.split(",") if x.strip()]
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_packoflow(args.profile).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sampler = PackoFlowSampler(
        model, FlowTrainConfig(device=str(device), ode_steps=args.ode_steps)
    )
    cache = PackomaniaCache(args.cache)
    cache.ensure_scalar_tables()
    refine_cfg = RefineConfig(device=str(device), steps_per_phase=40, n_phases=10)

    rows = []
    t0 = time.time()
    for n in n_list:
        try:
            packo = cache.load_record(n)
            r_packo = float(packo.r)
        except FileNotFoundError:
            r_packo = None
        if args.mode == "scratch":
            u = sampler.sample(n, batch=args.batch, device=device)
        else:
            if r_packo is None:
                continue
            u0 = torch.tensor(
                unit_disk_from_coords(packo.x, packo.r)[None],
                dtype=torch.float32,
                device=device,
            ).repeat(args.batch, 1, 1)
            # light noise then partial
            u0 = u0 + 0.02 * torch.randn_like(u0)
            u = sampler.sample_partial(u0, n, t_start=0.6, device=device)
        best = None
        n_invalid = 0
        for bi in range(u.shape[0]):
            ui = u[bi].detach().cpu().numpy()
            try:
                x, r0 = coords_from_unit_disk(ui)
            except Exception:
                from packoml.data.coupling import vogel_spiral
                from packoml.data.normalize import cantrell_inverse_radius

                x, r0 = coords_from_unit_disk(
                    vogel_spiral(n), cantrell_inverse_radius(n) * 0.9
                )
            if not (0.0 < float(r0) < 1.0):
                from packoml.data.coupling import vogel_spiral
                from packoml.data.normalize import cantrell_inverse_radius

                x, r0 = coords_from_unit_disk(
                    vogel_spiral(n), cantrell_inverse_radius(n) * 0.9
                )
            x1, r1 = refine_batch_stage1(x, n, cfg=refine_cfg)
            x2, r2 = polish_stage2(x1, r1)
            if not np.isfinite(r2) or not (0.0 < float(r2) < 1.0):
                n_invalid += 1
                continue
            cert = certify_radius_f64(x2)
            r_f64 = float(cert["admissible_r"])
            if not np.isfinite(r_f64) or r_f64 <= 0:
                n_invalid += 1
                continue
            entry = {
                "batch_i": bi,
                "r_raw": float(r0),
                "r_refine": float(r2),
                "r_f64": r_f64,
                "cert": cert,
            }
            if args.mpmath:
                entry["r_mp"] = float(certify_radius_mpmath(x2, dps=50))
            if best is None or entry["r_f64"] > best["r_f64"]:
                best = entry
                best["x"] = x2
        if best is None:
            row = {
                "n": n,
                "mode": args.mode,
                "r_packo": r_packo,
                "r_best": None,
                "rel_gap": None,
                "beats_packo": False,
                "matches_1e-6": False,
                "n_invalid": n_invalid,
                "detail": {},
            }
            rows.append(row)
            print(f"N={n} FAILED all samples invalid (n_invalid={n_invalid})", flush=True)
            continue
        gap = None if r_packo is None else (best["r_f64"] / r_packo - 1.0)
        row = {
            "n": n,
            "mode": args.mode,
            "r_packo": r_packo,
            "r_best": best["r_f64"],
            "rel_gap": gap,
            "beats_packo": bool(gap is not None and np.isfinite(gap) and gap > 0),
            "matches_1e-6": bool(gap is not None and np.isfinite(gap) and abs(gap) <= 1e-6),
            "n_invalid": n_invalid,
            "detail": {k: v for k, v in best.items() if k != "x"},
        }
        rows.append(row)
        gap_s = "n/a" if gap is None or not np.isfinite(gap) else f"{gap:+.3e}"
        print(f"N={n} r={best['r_f64']:.8f} packo={r_packo} gap={gap_s}", flush=True)

    finite_gaps = [
        r["rel_gap"]
        for r in rows
        if r["rel_gap"] is not None and np.isfinite(r["rel_gap"])
    ]
    summary = {
        "ckpt": str(args.ckpt),
        "profile": args.profile,
        "mode": args.mode,
        "device": str(device),
        "wall_s": time.time() - t0,
        "rows": rows,
        "mean_rel_gap": float(np.mean(finite_gaps)) if finite_gaps else None,
        "n_beats": sum(1 for r in rows if r.get("beats_packo")),
        "n_match_1e-6": sum(1 for r in rows if r.get("matches_1e-6")),
        "n_finite": len(finite_gaps),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

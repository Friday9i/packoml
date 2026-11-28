#!/usr/bin/env python3
"""
Benchmark Mode B (OT-aligned partial flow + grain-boundary annealing ± N±1 surgery)
against multi-start Vogel and simple random perturbation baselines.

Methodology
-----------
For each N in {300, 500, 800, 1000} (or a CPU proxy subset):
  1. Build a seed packing (Packomania record if cached, else Vogel + light refine).
  2. Allocate a fixed refiner budget B (same Stage-1 FIRE phases for every method).
  3. Compare three proposal methods, each producing B candidates then refined:
       - multi_start: B independent Vogel/random inits → refine
       - random_perturb: seed + isotropic noise (σ = 0.3 d_ref) → refine
       - mode_b: OT-aligned partial flow from seed (t_start∈[0.4,0.8]) → refine
       - mode_b_surgery (optional): N±1 surgery seed → Mode B → refine
  4. Report mean/max packing radius r and density φ = N r² after identical refine budgets.

CPU proxy (default when CUDA unavailable):
  N ∈ {80, 120, 160}, B=2, fewer FIRE phases — verifies ranking machinery & Mode B plumbing.
GPU (24 GB):
  python scripts/benchmark_mode_b.py --device cuda --n-list 300,500,800,1000 --batch 4 \\
      --profile medium --ckpt checkpoints/packoflow_m.pt
"""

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

from packoml.data.coupling import sample_prior_vogel, vogel_spiral
from packoml.data.normalize import (
    cantrell_inverse_radius,
    coords_from_unit_disk,
    packing_density,
    radius_from_unit_disk,
    reference_pair_distance,
    unit_disk_from_coords,
)
from packoml.model.equivariant_gt import build_packoflow
from packoml.model.flow_matching import FlowTrainConfig, PackoFlowSampler
from packoml.refiner.fire_f32 import RefineConfig, random_initialization, refine_batch_stage1
from packoml.refiner.neighbors import estimate_force_memory_bytes


def _load_seed(n: int, device: torch.device) -> torch.Tensor:
    from packoml.data.packomania import PackomaniaCache

    cache = PackomaniaCache(ROOT / "data" / "packomania")
    try:
        rec = cache.load_record(n)
        u = unit_disk_from_coords(rec.x, rec.r)
        return torch.tensor(u[None], dtype=torch.float32, device=device)
    except FileNotFoundError:
        u = vogel_spiral(n, jitter=0.05 * reference_pair_distance(n))
        return torch.tensor(u[None], dtype=torch.float32, device=device)


def _refine_u(u: np.ndarray, n: int, cfg: RefineConfig) -> float:
    r_u = radius_from_unit_disk(u)
    x, _ = coords_from_unit_disk(u, r_u if 0 < r_u < 0.5 else cantrell_inverse_radius(n) * 0.9)
    _, r = refine_batch_stage1(x, n, cfg=cfg)
    return float(r)


def run_for_n(
    n: int,
    sampler: PackoFlowSampler | None,
    device: torch.device,
    batch: int,
    refine_cfg: RefineConfig,
    t_start: float,
    include_surgery: bool,
) -> dict:
    seed_u = _load_seed(n, device)
    d_ref = reference_pair_distance(n)
    results = {"n": n, "methods": {}}

    # --- multi-start ---
    t0 = time.perf_counter()
    rs = []
    for i in range(batch):
        x = random_initialization(n, seed=n * 10 + i)
        _, r = refine_batch_stage1(x, n, cfg=refine_cfg)
        rs.append(r)
    results["methods"]["multi_start"] = {
        "r_mean": float(np.mean(rs)),
        "r_max": float(np.max(rs)),
        "phi_max": packing_density(n, float(np.max(rs))),
        "seconds": time.perf_counter() - t0,
    }

    # --- random perturbation ---
    t0 = time.perf_counter()
    rs = []
    seed_np = seed_u[0].detach().cpu().numpy()
    for i in range(batch):
        noise = np.random.default_rng(i).normal(scale=0.3 * d_ref, size=seed_np.shape)
        u = seed_np + noise
        rad = np.linalg.norm(u, axis=1, keepdims=True)
        u = np.where(rad > 1, u / np.maximum(rad, 1e-8), u)
        rs.append(_refine_u(u, n, refine_cfg))
    results["methods"]["random_perturb"] = {
        "r_mean": float(np.mean(rs)),
        "r_max": float(np.max(rs)),
        "phi_max": packing_density(n, float(np.max(rs))),
        "seconds": time.perf_counter() - t0,
    }

    # --- Mode B ---
    if sampler is not None:
        t0 = time.perf_counter()
        rs = []
        for i in range(batch):
            u = sampler.sample_partial(
                seed_u, n=n, t_start=t_start, device=device, seed=10 + i
            )
            rs.append(_refine_u(u[0].detach().cpu().numpy(), n, refine_cfg))
        results["methods"]["mode_b"] = {
            "r_mean": float(np.mean(rs)),
            "r_max": float(np.max(rs)),
            "phi_max": packing_density(n, float(np.max(rs))),
            "seconds": time.perf_counter() - t0,
        }

        if include_surgery:
            t0 = time.perf_counter()
            rs = []
            # Prefer N+1 seed when possible
            seed_np1 = _load_seed(n + 1, device)
            for i in range(batch):
                u = sampler.sample_mode_b_surgery(
                    seed_np1, target_n=n, t_start=t_start, device=device, seed=20 + i
                )
                rs.append(_refine_u(u[0].detach().cpu().numpy(), n, refine_cfg))
            results["methods"]["mode_b_surgery"] = {
                "r_mean": float(np.mean(rs)),
                "r_max": float(np.max(rs)),
                "phi_max": packing_density(n, float(np.max(rs))),
                "seconds": time.perf_counter() - t0,
            }

    # Memory estimate for neighbor kernels
    results["memory_est_bytes"] = {
        "dense_B1": estimate_force_memory_bytes(1, n, "dense"),
        "cell_B1": estimate_force_memory_bytes(1, n, "cell"),
        "dense_B8": estimate_force_memory_bytes(8, n, "dense"),
        "cell_B8": estimate_force_memory_bytes(8, n, "cell"),
    }
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu")
    p.add_argument("--profile", choices=["small", "medium"], default="medium")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--n-list", default=None, help="Comma-separated N values")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--t-start", type=float, default=0.6)
    p.add_argument("--surgery", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "mode_b_benchmark.json")
    p.add_argument("--no-model", action="store_true", help="Baselines only (no Mode B)")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"

    if args.n_list:
        n_list = [int(x) for x in args.n_list.split(",")]
    elif cuda:
        n_list = [300, 500, 800, 1000]
    else:
        # CPU proxy: smaller N, still exercises Mode B vs baselines
        n_list = [80, 120, 160]
        print("CPU proxy mode: N∈{80,120,160}. For full GPU suite use --device cuda --n-list 300,500,800,1000")

    batch = args.batch if args.batch is not None else (4 if cuda else 2)
    refine_cfg = RefineConfig(
        device=str(device),
        steps_per_phase=20 if not cuda else 40,
        n_phases=4 if not cuda else 8,
        dense_threshold=300,
    )

    sampler = None
    if not args.no_model:
        model = build_packoflow(args.profile).to(device)
        ckpt = args.ckpt or ROOT / "checkpoints" / (
            "packoflow_m.pt" if args.profile == "medium" else "packoflow_s.pt"
        )
        if ckpt.exists():
            state = torch.load(ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            print(f"Loaded {ckpt}")
        else:
            print("WARNING: no checkpoint — Mode B uses randomly initialized weights (plumbing check)")
        sampler = PackoFlowSampler(
            model, FlowTrainConfig(device=str(device), ode_steps=8 if not cuda else 24)
        )
        print(f"Model {model.name}: {model.count_parameters()/1e6:.2f}M params")

    report = {
        "device": str(device),
        "cuda": cuda,
        "batch": batch,
        "n_list": n_list,
        "proxy": not cuda,
        "methodology": (
            "Equal Stage-1 FIRE budget per candidate; compare multi_start, "
            "random_perturb, mode_b (± surgery). See script docstring."
        ),
        "results": [],
    }

    for n in n_list:
        print(f"\n=== N={n} ===")
        row = run_for_n(
            n, sampler, device, batch, refine_cfg, args.t_start, args.surgery and sampler is not None
        )
        report["results"].append(row)
        for name, m in row["methods"].items():
            print(f"  {name:18s} r_max={m['r_max']:.6f} phi_max={m['phi_max']:.5f} ({m['seconds']:.2f}s)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}")

    # Summarize Mode B gain when model present
    if sampler is not None:
        print("\nMode B vs baselines (Δr_max):")
        for row in report["results"]:
            mb = row["methods"].get("mode_b")
            if not mb:
                continue
            ms = row["methods"]["multi_start"]["r_max"]
            rp = row["methods"]["random_perturb"]["r_max"]
            print(
                f"  N={row['n']}: mode_b - multi_start = {mb['r_max']-ms:+.3e}; "
                f"mode_b - random_perturb = {mb['r_max']-rp:+.3e}"
            )


if __name__ == "__main__":
    main()

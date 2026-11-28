#!/usr/bin/env python3
"""
PackoML discovery loop (Jalon 4): MAP-Elites buffer + Expert Iteration.

Smoke (CPU, tiny N):
  python scripts/run_discovery.py --smoke

Future full hunt (GPU, Cantrell-violation N in [500,1000]):
  python scripts/run_discovery.py --config configs/self_improve.yaml --preset campaign \\
      --ckpt checkpoints/packoflow_m.pt --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.normalize import unit_disk_from_coords
from packoml.loop.expert_iter import DiscoveryConfig, ExpertIterationLoop
from packoml.loop.replay_buffer import MAPElitesBuffer, UCBBandit
from packoml.model.equivariant_gt import build_packoflow


def load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def build_seed_loader(cache_root: Path):
    """Optional Packomania unit-disk seed loader (returns None if missing)."""

    def _load(n: int):
        try:
            from packoml.data.packomania import PackomaniaCache

            cache = PackomaniaCache(cache_root)
            rec = cache.load_record(n)
            return unit_disk_from_coords(rec.x, rec.r)
        except Exception:
            return None

    return _load


def main() -> None:
    p = argparse.ArgumentParser(description="PackoML Expert Iteration discovery")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "self_improve.yaml")
    p.add_argument(
        "--preset",
        choices=["smoke", "campaign", "campaign_s"],
        default="smoke",
        help="smoke | campaign_s (PackoFlow-S N≤200) | campaign (PackoFlow-M Cantrell band)",
    )
    p.add_argument("--smoke", action="store_true", help="Alias for --preset smoke")
    p.add_argument("--n-list", type=str, default=None, help="Comma-separated N values")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--profile", choices=["small", "medium"], default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--export-dir", type=Path, default=None)
    p.add_argument("--no-mpmath", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.smoke:
        args.preset = "smoke"

    y = load_yaml(args.config)
    disc_y = (y.get("discovery") or {}).get(args.preset) or {}
    buf_y = y.get("buffer") or {}
    samp_y = y.get("sampling") or {}
    path_y = y.get("paths") or {}
    train_y = y.get("train_hook") or {}

    n_list = (
        [int(x) for x in args.n_list.split(",")]
        if args.n_list
        else list(disc_y.get("n_list", [8, 10, 12]))
    )
    profile = args.profile or disc_y.get("profile", "small")
    device_s = args.device or disc_y.get("device", "cpu")
    export_dir = args.export_dir or Path(path_y.get("export_dir", "artifacts/discovery"))
    if not export_dir.is_absolute():
        export_dir = ROOT / export_dir
    buffer_path = Path(path_y.get("buffer_path", export_dir / "buffer.json"))
    if not buffer_path.is_absolute():
        buffer_path = ROOT / buffer_path

    device = torch.device(
        device_s if device_s != "cuda" or torch.cuda.is_available() else "cpu"
    )

    # Tiny model for smoke when no ckpt — still exercises the full loop
    if args.preset == "smoke" and profile == "small":
        from packoml.model.equivariant_gt import PackoFlowS

        model = PackoFlowS(
            c_s=32, c_v=8, n_layers=2, n_heads=2, cond_dim=16, edge_dim=8, time_dim=8
        ).to(device)
    else:
        model = build_packoflow(profile).to(device)

    ckpt = args.ckpt or ROOT / path_y.get(
        "checkpoint",
        "checkpoints/packoflow_m.pt" if profile == "medium" else "checkpoints/packoflow_s.pt",
    )
    if Path(ckpt).exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        print(f"loaded checkpoint {ckpt}")
    else:
        print(f"no checkpoint at {ckpt}; random init (smoke OK)")

    # Optional Packomania baselines for record detection
    baselines: dict[int, float] = {}
    cache_root = ROOT / path_y.get("packomania_cache", "data/packomania")
    try:
        from packoml.data.packomania import PackomaniaCache

        cache = PackomaniaCache(cache_root)
        radii = cache.load_radius_table()
        for n in n_list:
            if n in radii:
                baselines[n] = float(radii[n])
    except Exception:
        pass

    cfg = DiscoveryConfig(
        n_list=n_list,
        iterations=args.iterations if args.iterations is not None else int(disc_y.get("iterations", 2)),
        batch_size=args.batch if args.batch is not None else int(disc_y.get("batch_size", 2)),
        mode_a_frac=float(samp_y.get("mode_a_frac", 0.5)),
        mode_b_frac=float(samp_y.get("mode_b_frac", 0.5)),
        t_start=float(samp_y.get("t_start", 0.6)),
        profile=profile,
        device=str(device),
        ode_steps=int(disc_y.get("ode_steps", 8)),
        refine_phases=int(disc_y.get("refine_phases", 4)),
        refine_steps=int(disc_y.get("refine_steps", 15)),
        retrain_every=int(disc_y.get("retrain_every", 2)),
        retrain_steps=int(disc_y.get("retrain_steps", 5)),
        retrain_batch=int(disc_y.get("retrain_batch", 4)),
        lr=float(train_y.get("lr", 2e-3 if args.preset == "smoke" else 2e-4)),
        use_mpmath_on_record=not args.no_mpmath
        and bool(disc_y.get("use_mpmath_on_record", True)),
        export_dir=str(export_dir),
        buffer_path=str(buffer_path),
        max_elites_per_n=int(buf_y.get("max_elites_per_n", 32 if args.preset == "smoke" else 128)),
        max_suboptimal_per_n=int(
            buf_y.get("max_suboptimal_per_n", 8 if args.preset == "smoke" else 32)
        ),
        suboptimal_frac=float(buf_y.get("suboptimal_frac", 0.20)),
        dedup_threshold=float(buf_y.get("dedup_threshold", 0.08)),
        cantrell_bonus=float(buf_y.get("cantrell_bonus", disc_y.get("cantrell_bonus", 2.0))),
        seed=args.seed,
        baselines=baselines,
        plot_best=bool(args.plot or disc_y.get("plot_best", False)),
    )

    viol_range = tuple(buf_y.get("violation_range", [500, 1000]))
    bandit = UCBBandit(
        n_list,
        cantrell_bonus=cfg.cantrell_bonus,
        violation_range=viol_range,
        seed=args.seed,
    )
    if baselines:
        marked = bandit.mark_cantrell_violations(baselines)
        if marked:
            print(f"Cantrell-priority N: {marked[:20]}{'...' if len(marked) > 20 else ''}")

    buffer = MAPElitesBuffer(
        n_values=n_list,
        max_elites_per_n=cfg.max_elites_per_n,
        max_suboptimal_per_n=cfg.max_suboptimal_per_n,
        suboptimal_frac=cfg.suboptimal_frac,
        dedup_threshold=cfg.dedup_threshold,
        bandit=bandit,
        seed=args.seed,
    )

    loop = ExpertIterationLoop(
        model,
        cfg=cfg,
        buffer=buffer,
        seed_loader=build_seed_loader(cache_root),
    )
    stats = loop.run()
    summary_path = export_dir / "discovery_summary.json"
    summary_path.write_text(json.dumps(stats.to_dict(), indent=2))
    print(f"done. stats -> {summary_path}")
    print(
        f"candidates={stats.candidates} inserted={stats.inserted} "
        f"records={stats.records} retrain_steps={stats.retrain_steps}"
    )
    print(f"buffer -> {buffer_path}")
    print(f"exports -> {export_dir}")


if __name__ == "__main__":
    main()

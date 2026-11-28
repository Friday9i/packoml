#!/usr/bin/env python3
"""Generate diverse suboptimal local optima with optimality-gap labels (small + large N)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.coupling import vogel_spiral
from packoml.data.normalize import (
    cantrell_inverse_radius,
    coords_from_unit_disk,
    gap_label,
    quality_score,
    unit_disk_from_coords,
)
from packoml.data.packomania import PackomaniaCache
from packoml.refiner.fire_f32 import RefineConfig, random_initialization, refine_batch_stage1
from packoml.refiner.neighbors import choose_neighbor_mode
from packoml.refiner.polish_f64 import polish_stage2


def _write_h5(path: Path, records: list[dict]) -> None:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["n_records"] = len(records)
        for i, r in enumerate(records):
            grp = f.create_group(f"s{i:06d}")
            grp.create_dataset("u", data=np.asarray(r["u"], dtype=np.float32), compression="gzip")
            grp.create_dataset("x", data=np.asarray(r["x"], dtype=np.float64), compression="gzip")
            grp.attrs["n"] = int(r["n"])
            grp.attrs["r"] = float(r["r"])
            grp.attrs["g"] = float(r["g"])
            grp.attrs["q"] = float(r["q"])
            grp.attrs["neighbor_mode"] = str(r["neighbor_mode"])
            grp.attrs["init"] = str(r.get("init", ""))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "packomania")
    p.add_argument("--n-min", type=int, default=50)
    p.add_argument("--n-max", type=int, default=200)
    p.add_argument("--per-n", type=int, default=16, help="Optima per N (multi-quality)")
    p.add_argument("--stride", type=int, default=1, help="Step between N values")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "optima_synthetic.h5")
    p.add_argument(
        "--profile",
        choices=["small", "medium"],
        default="small",
        help="medium → larger stride defaults for N up to 1200",
    )
    p.add_argument("--meta-out", type=Path, default=None, help="Optional JSON summary path")
    args = p.parse_args()

    if args.profile == "medium" and args.n_max <= 200 and args.n_min == 50:
        args.n_min = 100
        args.n_max = 1200
        args.stride = 50
        args.per_n = min(args.per_n, 4)
        if args.out == ROOT / "data" / "optima_synthetic.h5":
            args.out = ROOT / "data" / "optima_medium.h5"

    device = args.device
    if device == "cuda" and not __import__("torch").cuda.is_available():
        device = "cpu"
    cfg = RefineConfig(device=device, steps_per_phase=40, n_phases=8)

    cache = PackomaniaCache(args.cache)
    if cache.coords_dir.exists():
        cache.ensure_scalar_tables()

    t0 = time.time()
    records: list[dict] = []
    n_values = list(range(args.n_min, args.n_max + 1, args.stride))
    for n in n_values:
        mode = choose_neighbor_mode(n, cfg.dense_threshold)
        if device == "cpu" and n > 400:
            cfg_n = RefineConfig(device=device, steps_per_phase=15, n_phases=4, dense_threshold=300)
        else:
            cfg_n = cfg
        r_ref = cantrell_inverse_radius(n)
        for k in range(args.per_n):
            if k % 3 == 0:
                u = vogel_spiral(n, jitter=0.2 * r_ref)
                x, _ = coords_from_unit_disk(u, r_ref * 0.9)
                init = "vogel"
            elif k % 3 == 1:
                x = random_initialization(n, seed=n * 100 + k)
                init = "random"
            else:
                try:
                    rec = cache.load_record(n)
                    # Small noise — large noise collapses Stage-1 (inf r) for N≥~50
                    x = rec.x + np.random.normal(scale=0.005 * max(rec.r, 1e-3), size=rec.x.shape)
                    init = "packo_noise"
                except FileNotFoundError:
                    x = random_initialization(n, seed=n + k)
                    init = "random_fallback"
            try:
                x_ref, r1 = refine_batch_stage1(x, n, cfg=cfg_n)
                if k % 2 == 1:
                    cfg_fast = RefineConfig(
                        device=device, steps_per_phase=15, n_phases=4, dense_threshold=300
                    )
                    x_ref, r1 = refine_batch_stage1(x_ref, n, cfg=cfg_fast)
                x2, r2 = polish_stage2(x_ref, r1) if k % 4 == 0 else (x_ref, r1)
                r2 = float(r2)
                if not (0.0 < r2 < 1.0):
                    print(f"N={n} k={k} SKIP invalid r={r2} init={init}", flush=True)
                    continue
                g = gap_label(r2, n)
                q = quality_score(r2, n)
                u_fin = unit_disk_from_coords(x2, r2)
            except Exception as exc:  # noqa: BLE001 — keep campaign alive on bad seeds
                print(f"N={n} k={k} SKIP {type(exc).__name__}: {exc}", flush=True)
                continue
            records.append(
                {
                    "n": n,
                    "r": r2,
                    "g": g,
                    "q": q,
                    "u": u_fin,
                    "x": x2,
                    "neighbor_mode": mode,
                    "init": init,
                }
            )
            print(f"N={n} k={k} r={r2:.6f} q={q:.2f} mode={mode} init={init}", flush=True)
            if len(records) % 50 == 0:
                _write_h5(args.out, records)
                print(f"checkpoint {len(records)} → {args.out}", flush=True)

    if not records:
        raise SystemExit("no valid optima generated")
    _write_h5(args.out, records)
    # Keep a compact npz mirror for older tools (all samples, not truncated)
    npz_path = args.out.with_suffix(".npz")
    payload = {
        "meta": np.array([len(records), args.n_min, args.n_max, args.stride], dtype=np.int64),
        "n": np.array([r["n"] for r in records], dtype=np.int32),
        "r": np.array([r["r"] for r in records], dtype=np.float64),
        "g": np.array([r["g"] for r in records], dtype=np.float64),
        "q": np.array([r["q"] for r in records], dtype=np.float64),
    }
    np.savez_compressed(npz_path, **payload)

    wall = time.time() - t0
    summary = {
        "n_records": len(records),
        "n_min": args.n_min,
        "n_max": args.n_max,
        "stride": args.stride,
        "per_n": args.per_n,
        "n_values": len(n_values),
        "device": device,
        "out_h5": str(args.out),
        "out_npz": str(npz_path),
        "wall_s": wall,
        "q_mean": float(np.mean([r["q"] for r in records])),
        "q_min": float(np.min([r["q"] for r in records])),
        "q_max": float(np.max([r["q"] for r in records])),
        "r_mean": float(np.mean([r["r"] for r in records])),
    }
    meta_path = args.meta_out or args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Wrote {len(records)} samples to {args.out} (+ {npz_path.name}) in {wall:.1f}s",
        flush=True,
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Seed basin → BasinEditor ΔU → FIRE+polish → report d vs parent / All best."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.maxmin_all import resolve_all_dir
from packoml.model.basin_editor import build_basin_editor
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def mind(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    dmin = float("inf")
    for i in range(x.shape[0] - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return float(dmin)


def d_from_r(r: float) -> float:
    r = float(r)
    if not (0.0 < r < 1.0):
        return 0.0
    return 2.0 * r / (1.0 - r)


def project_light(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Clip only points outside the unit disk — do not globally shrink."""
    x = np.asarray(x, dtype=np.float64).copy()
    rad = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(rad > 1.0 - eps, x / np.maximum(rad, 1e-12) * (1.0 - eps), x)


def soft_margin(x: np.ndarray) -> np.ndarray:
    """
    Best/All configs sit at max|z|≈1. FIRE collapses unless there is margin
    for circle radius d/2. Shrink just enough so mx + d/2 < 1, same for parent
    and edit so Δd stays fair.
    """
    x = project_light(x)
    d = mind(x)
    if not np.isfinite(d) or d <= 0:
        d = 0.05
    mx = max(float(np.max(np.linalg.norm(x, axis=1))), 1e-12)
    need = 1.0 - 0.5 * d - 1e-4
    if mx > need:
        x = x * (need / mx)
    return x


def polish_d(x: np.ndarray, n: int, cfg: RefineConfig) -> tuple[float | None, bool, np.ndarray | None]:
    x0 = soft_margin(x)
    x1, r1 = refine_batch_stage1(x0, n, cfg=cfg)
    x2, r2 = polish_stage2(x1, r1)
    if not (np.isfinite(r2) and 0.0 < float(r2) < 1.0):
        return None, False, None
    d = d_from_r(float(r2))
    dm = mind(x2)
    if np.isfinite(dm):
        d = max(d, dm)
    from packoml.refiner.certify import check_no_overlaps, effective_radius_from_coords

    r_eff = float(effective_radius_from_coords(x2))
    valid = bool(r_eff > 0 and check_no_overlaps(x2, r_eff, tol=1e-6))
    if r_eff > 0:
        d = max(d, 2.0 * r_eff / max(1.0 - r_eff, 1e-12))
    return float(d), valid, x2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "basin_editor.pt")
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-list", default="50,100,150,200")
    p.add_argument("--seeds-per-n", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "basin_edit_eval.json")
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    all_dir = resolve_all_dir(args.all_dir)
    model = build_basin_editor(max_step=0.06)
    if args.ckpt.exists():
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        # allow max_step mismatch
        model.load_state_dict(state["model"], strict=False)
        print(f"loaded {args.ckpt} ({state.get('n_params')} params)", flush=True)
    else:
        print("WARNING: no ckpt — random editor weights", flush=True)
    model.to(device).eval()
    refine_cfg = RefineConfig(device=str(device), steps_per_phase=40, n_phases=10)

    rows = []
    ns = [int(x) for x in args.n_list.split(",")]
    print(
        "| N | seed | d_parent_raw | d_parent_pol | d_edit_pol | Δd (edit−parent pol) | vs All | valid_edit |",
        flush=True,
    )
    print("|---:|---:|---:|---:|---:|---:|---:|:---:|", flush=True)
    for n in ns:
        z = np.load(all_dir / f"{n}.npz", allow_pickle=True)
        best = np.asarray(z["best"], dtype=np.float64)
        d_best = mind(best)
        bassins = np.asarray(z["bassins"], dtype=np.float64)
        d_arr = np.asarray(z["d"], dtype=np.float64)
        # Mid-tier parents: around median d (room to improve, still a real basin)
        order = np.argsort(d_arr)  # ascending
        mid = len(order) // 2
        lo = max(0, mid - args.seeds_per_n // 2)
        picks = order[lo : lo + args.seeds_per_n]
        if len(picks) == 0:
            picks = order[: args.seeds_per_n]
        d_ref = float(max(2.0 / np.sqrt(n), 1e-3))
        for si, idx in enumerate(picks):
            parent = bassins[int(idx)]
            d_parent_raw = float(d_arr[int(idx)])
            d_parent_pol, valid_p, _ = polish_d(parent, n, refine_cfg)

            u = torch.tensor(parent[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                u2 = model.apply_edit(u, n, d_ref)
            x_edit = u2[0].cpu().numpy()
            delta_rms = float(np.sqrt(((x_edit - parent) ** 2).mean()))
            d_edit_pol, valid_e, _ = polish_d(x_edit, n, refine_cfg)

            if d_parent_pol is not None and d_edit_pol is not None:
                delta_d = d_edit_pol - d_parent_pol
            else:
                delta_d = None
            gap_best = None if d_edit_pol is None else d_edit_pol / d_best - 1.0
            row = {
                "n": n,
                "seed_i": int(si),
                "bassin_idx": int(idx),
                "d_parent_raw": d_parent_raw,
                "d_parent_polished": d_parent_pol,
                "d_edit_polished": d_edit_pol,
                "delta_d": delta_d,
                "d_all_best": d_best,
                "gap_vs_all_best": gap_best,
                "valid_parent": valid_p,
                "valid_edit": valid_e,
                "delta_rms": delta_rms,
            }
            rows.append(row)
            dp = f"{d_parent_pol:.6f}" if d_parent_pol is not None else "FAIL"
            de = f"{d_edit_pol:.6f}" if d_edit_pol is not None else "FAIL"
            dd = f"{delta_d:+.3e}" if delta_d is not None else "n/a"
            gb = f"{100*gap_best:+.2f}%" if gap_best is not None else "n/a"
            print(
                f"| {n} | {si} | {d_parent_raw:.6f} | {dp} | {de} | {dd} | {gb} | {valid_e} |",
                flush=True,
            )

    finite = [r for r in rows if r["delta_d"] is not None and r["valid_edit"]]
    summary = {
        "ckpt": str(args.ckpt),
        "all_dir": str(all_dir),
        "n_trials": len(rows),
        "n_valid_edit": sum(1 for r in rows if r["valid_edit"]),
        "n_valid_parent": sum(1 for r in rows if r["valid_parent"]),
        "n_improved": sum(1 for r in finite if r["delta_d"] > 0),
        "mean_delta_d": float(np.mean([r["delta_d"] for r in finite])) if finite else None,
        "best_delta_d": float(max(r["delta_d"] for r in finite)) if finite else None,
        "mean_delta_rms": float(np.mean([r["delta_rms"] for r in rows])),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"summary valid_edit={summary['n_valid_edit']}/{summary['n_trials']} "
        f"improved={summary['n_improved']} mean_Δd={summary['mean_delta_d']} "
        f"best_Δd={summary['best_delta_d']} mean_rms={summary['mean_delta_rms']:.4f}",
        flush=True,
    )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

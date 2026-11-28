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

from packoml.basin_edit_polish import mind, polish_d, refine_cfg_for_n
from packoml.data.maxmin_all import resolve_all_dir
from packoml.model.basin_editor import build_basin_editor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "basin_editor.pt")
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-list", default="50,100,150,200")
    p.add_argument("--seeds-per-n", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-step", type=float, default=0.06)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "basin_edit_eval.json")
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    all_dir = resolve_all_dir(args.all_dir)
    model = build_basin_editor(max_step=args.max_step)
    if args.ckpt.exists():
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        print(f"loaded {args.ckpt} ({state.get('n_params')} params mode={state.get('mode')})", flush=True)
    else:
        print("WARNING: no ckpt — random editor weights", flush=True)
    model.to(device).eval()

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
        order = np.argsort(d_arr)  # ascending
        mid = len(order) // 2
        lo = max(0, mid - args.seeds_per_n // 2)
        picks = order[lo : lo + args.seeds_per_n]
        if len(picks) == 0:
            picks = order[: args.seeds_per_n]
        d_ref = float(max(2.0 / np.sqrt(n), 1e-3))
        cfg = refine_cfg_for_n(n, device=str(device), train_fast=False)
        for si, idx in enumerate(picks):
            parent = bassins[int(idx)]
            d_parent_raw = float(d_arr[int(idx)])
            d_parent_pol, valid_p, _ = polish_d(parent, n, cfg=cfg, device=str(device))

            u = torch.tensor(parent[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                u2 = model.apply_edit(u, n, d_ref)
            x_edit = u2[0].cpu().numpy()
            delta_rms = float(np.sqrt(((x_edit - parent) ** 2).mean()))
            d_edit_pol, valid_e, _ = polish_d(x_edit, n, cfg=cfg, device=str(device))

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

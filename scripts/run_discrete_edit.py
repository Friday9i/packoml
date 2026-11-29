#!/usr/bin/env python3
"""Discrete edits on Best/All mid basins → fair Δd after GPU polish.

Fair metric (same as BasinEditor): Δd = d(polish(edit)) − d(polish(parent)).
Same-N ops (flip / swap / relocate) drive the main table; N±1 are reported
separately when --include-npm1 is set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.basin_edit_polish import mind, polish_d, refine_cfg_for_n
from packoml.data.maxmin_all import resolve_all_dir
from packoml.discrete_edit import enumerate_candidates, pick_best_after_polish


def _pick_mid_bassins(d_arr: np.ndarray, seeds: int) -> np.ndarray:
    order = np.argsort(d_arr)
    mid = len(order) // 2
    lo = max(0, mid - seeds // 2)
    picks = order[lo : lo + seeds]
    if len(picks) == 0:
        picks = order[:seeds]
    return picks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-list", default="50,100,200,400,600,800")
    p.add_argument("--seeds-per-n", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--top-flip", type=int, default=5)
    p.add_argument("--top-swap", type=int, default=3)
    p.add_argument("--top-relocate", type=int, default=3)
    p.add_argument("--top-void", type=int, default=2)
    p.add_argument("--top-remove", type=int, default=2)
    p.add_argument("--max-try", type=int, default=5, help="polish budget per parent")
    p.add_argument(
        "--min-edit-rms",
        type=float,
        default=0.0,
        help="skip near-identity candidates (set ~1e-3 to match continuous ΔU scale)",
    )
    p.add_argument("--no-swap", action="store_true", help="disable local_swap ops")
    p.add_argument("--include-npm1", action="store_true", help="also try N±1 ops")
    p.add_argument("--try-n1000", action="store_true", help="add N=1000 if parent polish OK")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "discrete_edit_eval.json")
    args = p.parse_args()

    device = args.device
    if device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                device = "cpu"
                print("WARNING: CUDA unavailable — falling back to cpu", flush=True)
        except Exception:
            device = "cpu"

    all_dir = resolve_all_dir(args.all_dir)
    ns = [int(x) for x in args.n_list.split(",") if x.strip()]
    if args.try_n1000 and 1000 not in ns:
        ns.append(1000)

    rows: list[dict] = []
    t0 = time.perf_counter()
    print(
        "| N | seed | op | d_parent_pol | d_edit_pol | Δd | vs All | valid |",
        flush=True,
    )
    print("|---:|---:|:---|---:|---:|---:|---:|:---:|", flush=True)

    for n in ns:
        path = all_dir / f"{n}.npz"
        if not path.exists():
            print(f"| {n} | — | SKIP missing {path.name} |", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        best = np.asarray(z["best"], dtype=np.float64)
        d_best = mind(best)
        bassins = np.asarray(z["bassins"], dtype=np.float64)
        d_arr = np.asarray(z["d"], dtype=np.float64)
        picks = _pick_mid_bassins(d_arr, args.seeds_per_n)
        cfg = refine_cfg_for_n(n, device=device, train_fast=False)

        def polish_fn(x, nn, _cfg_cache={}):
            c = _cfg_cache.get(nn)
            if c is None:
                c = refine_cfg_for_n(nn, device=device, train_fast=False)
                _cfg_cache[nn] = c
            return polish_d(x, nn, cfg=c, device=device)

        for si, idx in enumerate(picks):
            parent = bassins[int(idx)]
            d_parent_raw = float(d_arr[int(idx)])
            d_parent_pol, valid_p, _ = polish_d(parent, n, cfg=cfg, device=device)

            if n == 1000 and (d_parent_pol is None or not valid_p):
                row = {
                    "n": n,
                    "seed_i": int(si),
                    "bassin_idx": int(idx),
                    "d_parent_raw": d_parent_raw,
                    "d_parent_polished": d_parent_pol,
                    "d_edit_polished": None,
                    "delta_d": None,
                    "d_all_best": d_best,
                    "gap_vs_all_best": None,
                    "valid_parent": bool(valid_p),
                    "valid_edit": False,
                    "op": None,
                    "n_edit": n,
                    "skip_reason": "parent_polish_fail",
                }
                rows.append(row)
                print(
                    f"| {n} | {si} | — | FAIL | n/a | n/a | n/a | False |",
                    flush=True,
                )
                continue

            cands = enumerate_candidates(
                parent,
                top_flip=args.top_flip,
                top_swap=0 if args.no_swap else args.top_swap,
                top_relocate=args.top_relocate,
                top_void=args.top_void,
                top_remove=args.top_remove,
                include_n_pm1=args.include_npm1,
            )
            best_c, d_edit_pol, valid_e, _, pre_rms = pick_best_after_polish(
                parent,
                n,
                cands,
                polish_fn,
                max_try=args.max_try,
                same_n_only=True,
                min_edit_rms=args.min_edit_rms,
            )

            # Optional: also try best N±1 candidate (reported, not in fair Δd)
            npm1_row = None
            if args.include_npm1:
                npm1 = [c for c in cands if c.n != n][: args.max_try]
                best_npm1 = None
                best_npm1_d = None
                best_npm1_valid = False
                for c in npm1:
                    d, valid, _xo = polish_fn(c.x, c.n)
                    if d is None:
                        continue
                    if best_npm1_d is None or float(d) > best_npm1_d:
                        best_npm1_d = float(d)
                        best_npm1 = c
                        best_npm1_valid = bool(valid)
                if best_npm1 is not None:
                    npm1_row = {
                        "op": best_npm1.op,
                        "n_edit": best_npm1.n,
                        "d_edit_polished": best_npm1_d,
                        "valid_edit": best_npm1_valid,
                        "meta": best_npm1.meta,
                    }

            if d_parent_pol is not None and d_edit_pol is not None:
                delta_d = d_edit_pol - d_parent_pol
            else:
                delta_d = None
            gap_best = None if d_edit_pol is None else d_edit_pol / d_best - 1.0
            op_name = best_c.op if best_c is not None else None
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
                "valid_parent": bool(valid_p),
                "valid_edit": bool(valid_e),
                "op": op_name,
                "n_edit": n,
                "n_candidates": len(cands),
                "pre_edit_rms": pre_rms,
                "min_edit_rms": args.min_edit_rms,
                "npm1": npm1_row,
            }
            rows.append(row)
            dp = f"{d_parent_pol:.6f}" if d_parent_pol is not None else "FAIL"
            de = f"{d_edit_pol:.6f}" if d_edit_pol is not None else "FAIL"
            dd = f"{delta_d:+.3e}" if delta_d is not None else "n/a"
            gb = f"{100 * gap_best:+.2f}%" if gap_best is not None else "n/a"
            print(
                f"| {n} | {si} | {op_name or '—'} | {dp} | {de} | {dd} | {gb} | {valid_e} |",
                flush=True,
            )

    finite = [r for r in rows if r.get("delta_d") is not None and r.get("valid_edit")]
    wall = time.perf_counter() - t0
    summary = {
        "mode": "discrete_v0_heuristic",
        "all_dir": str(all_dir),
        "device": device,
        "n_list": ns,
        "seeds_per_n": args.seeds_per_n,
        "max_try": args.max_try,
        "min_edit_rms": args.min_edit_rms,
        "no_swap": bool(args.no_swap),
        "include_npm1": bool(args.include_npm1),
        "wall_s": wall,
        "n_trials": len(rows),
        "n_valid_edit": sum(1 for r in rows if r.get("valid_edit")),
        "n_valid_parent": sum(1 for r in rows if r.get("valid_parent")),
        "n_improved": sum(1 for r in finite if r["delta_d"] > 0),
        "mean_delta_d": float(np.mean([r["delta_d"] for r in finite])) if finite else None,
        "best_delta_d": float(max(r["delta_d"] for r in finite)) if finite else None,
        "op_counts": {
            op: sum(1 for r in rows if r.get("op") == op)
            for op in sorted({r.get("op") for r in rows if r.get("op")})
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # also copy under results/
    res = ROOT / "results" / args.out.name
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"summary valid_edit={summary['n_valid_edit']}/{summary['n_trials']} "
        f"improved={summary['n_improved']} mean_Δd={summary['mean_delta_d']} "
        f"best_Δd={summary['best_delta_d']} wall={wall:.1f}s",
        flush=True,
    )
    print(f"wrote {args.out}", flush=True)
    print(f"wrote {res}", flush=True)


if __name__ == "__main__":
    main()

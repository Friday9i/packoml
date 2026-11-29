#!/usr/bin/env python3
"""Fair Δd eval for local surgery on mid Best/All bassins."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.basin_edit_polish import polish_d, refine_cfg_for_n
from packoml.data.maxmin_all import resolve_all_dir
from packoml.local_surgery import pick_best_local_surgery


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
    p.add_argument("--seeds-per-n", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--top-rattlers", type=int, default=3)
    p.add_argument("--voids-per-drop", type=int, default=3)
    p.add_argument("--local-factor", type=float, default=2.5)
    p.add_argument("--proxy-keep", type=int, default=3)
    p.add_argument("--max-polish", type=int, default=2)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "local_surgery_eval.json")
    args = p.parse_args()

    device = args.device
    try:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            print("WARNING: CUDA unavailable — cpu", flush=True)
    except Exception:
        device = "cpu"

    all_dir = resolve_all_dir(args.all_dir)
    ns = [int(x) for x in args.n_list.split(",") if x.strip()]
    rows: list[dict] = []
    t0 = time.perf_counter()
    print(
        "| N | seed | d_parent_pol | d_edit_pol | Δd | proxy | valid |",
        flush=True,
    )
    print("|---:|---:|---:|---:|---:|---:|:---:|", flush=True)

    for n in ns:
        path = all_dir / f"{n}.npz"
        if not path.exists():
            print(f"| {n} | — | SKIP |", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        bassins = np.asarray(z["bassins"], dtype=np.float64)
        d_arr = np.asarray(z["d"], dtype=np.float64)
        picks = _pick_mid_bassins(d_arr, args.seeds_per_n)
        cfg = refine_cfg_for_n(n, device=device, train_fast=False)

        for si, idx in enumerate(picks):
            parent = bassins[int(idx)]
            d_parent, valid_p, _ = polish_d(parent, n, cfg=cfg, device=device)
            best_c, d_edit, valid_e, best_proxy = pick_best_local_surgery(
                parent,
                n,
                device=device,
                top_rattlers=args.top_rattlers,
                voids_per_drop=args.voids_per_drop,
                local_factor=args.local_factor,
                proxy_keep=args.proxy_keep,
                max_polish=args.max_polish,
            )
            delta = None
            if d_parent is not None and d_edit is not None:
                delta = float(d_edit) - float(d_parent)
            row = {
                "n": n,
                "seed_i": int(si),
                "bassin_idx": int(idx),
                "d_parent_raw": float(d_arr[int(idx)]),
                "d_parent_polished": d_parent,
                "d_edit_polished": d_edit,
                "delta_d": delta,
                "valid_parent": bool(valid_p),
                "valid_edit": bool(valid_e),
                "op": best_c.op if best_c else None,
                "proxy_d": best_proxy,
                "meta": best_c.meta if best_c else None,
            }
            rows.append(row)
            dp = f"{d_parent:.6f}" if d_parent is not None else "FAIL"
            de = f"{d_edit:.6f}" if d_edit is not None else "FAIL"
            dd = f"{delta:+.3e}" if delta is not None else "n/a"
            px = f"{best_proxy:.5f}" if best_proxy is not None else "n/a"
            print(f"| {n} | {si} | {dp} | {de} | {dd} | {px} | {valid_e} |", flush=True)

    finite = [r for r in rows if r.get("delta_d") is not None and r.get("valid_edit")]
    wall = time.perf_counter() - t0
    summary = {
        "mode": "local_surgery_proto",
        "all_dir": str(all_dir),
        "device": device,
        "n_list": ns,
        "seeds_per_n": args.seeds_per_n,
        "top_rattlers": args.top_rattlers,
        "voids_per_drop": args.voids_per_drop,
        "local_factor": args.local_factor,
        "proxy_keep": args.proxy_keep,
        "max_polish": args.max_polish,
        "wall_s": wall,
        "n_trials": len(rows),
        "n_valid_edit": sum(1 for r in rows if r.get("valid_edit")),
        "n_valid_parent": sum(1 for r in rows if r.get("valid_parent")),
        "n_improved": sum(1 for r in finite if r["delta_d"] > 0),
        "mean_delta_d": float(np.mean([r["delta_d"] for r in finite])) if finite else None,
        "best_delta_d": float(max(r["delta_d"] for r in finite)) if finite else None,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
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


if __name__ == "__main__":
    main()

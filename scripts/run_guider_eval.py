#!/usr/bin/env python3
"""Fair Δd eval for refiner guider vs plain polish on mid Best/All bassins.

Adds diversity/collapse sanity checks and optional lambda/frequency sweeps.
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

from packoml.basin_edit_polish import polish_d, refine_cfg_for_n
from packoml.data.maxmin_all import resolve_all_dir
from packoml.guider_polish import load_guider, polish_d_guided


def _pick_mid_bassins(d_arr: np.ndarray, seeds: int) -> np.ndarray:
    order = np.argsort(d_arr)
    mid = len(order) // 2
    lo = max(0, mid - seeds // 2)
    picks = order[lo : lo + seeds]
    if len(picks) == 0:
        picks = order[:seeds]
    return picks


def _diversity_from_rows(rows: list[dict], decimals: int = 9) -> dict:
    per_n: dict[int, dict] = {}
    collapse_hits = 0
    for n in sorted({int(r["n"]) for r in rows}):
        rn = [r for r in rows if int(r["n"]) == n and r.get("valid_edit")]
        if not rn:
            continue
        d_edit = np.asarray([float(r["d_edit_polished"]) for r in rn], dtype=np.float64)
        delta = np.asarray([float(r["delta_d"]) for r in rn if r.get("delta_d") is not None], dtype=np.float64)
        uniq = len(np.unique(np.round(d_edit, decimals=decimals)))
        std_delta = float(np.std(delta)) if delta.size else 0.0
        # collapse-ish if almost all seeds converge to same polished d and tiny spread
        collapsed = bool(uniq <= 2 and std_delta < 5e-6 and len(rn) >= 4)
        if collapsed:
            collapse_hits += 1
        per_n[n] = {
            "n_valid": len(rn),
            "unique_d_edit_rounded": int(uniq),
            "std_delta_d": std_delta,
            "collapsed_flag": collapsed,
        }
    n_buckets = max(len(per_n), 1)
    collapse_ratio = collapse_hits / n_buckets
    warn = collapse_ratio >= 0.5
    return {
        "per_n": per_n,
        "collapse_hits": collapse_hits,
        "collapse_ratio": collapse_ratio,
        "warn_collapse": warn,
        "warning": (
            "Potential attractor collapse: >=50% N buckets have low diversity."
            if warn
            else None
        ),
    }


def evaluate_config(
    *,
    ckpt: Path,
    all_dir: Path,
    ns: list[int],
    seeds_per_n: int,
    lam: float,
    guider_every: int,
    device: str,
    print_rows: bool = True,
) -> dict:
    model, meta = load_guider(ckpt, device=device)
    rows: list[dict] = []
    t0 = time.perf_counter()
    if print_rows:
        print("| N | seed | d_parent_pol | d_guided_pol | Δd | valid |", flush=True)
        print("|---:|---:|---:|---:|---:|:---:|", flush=True)

    for n in ns:
        path = all_dir / f"{n}.npz"
        if not path.exists():
            if print_rows:
                print(f"| {n} | — | SKIP |", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        bassins = np.asarray(z["bassins"], dtype=np.float64)
        d_arr = np.asarray(z["d"], dtype=np.float64)
        picks = _pick_mid_bassins(d_arr, seeds_per_n)
        cfg = refine_cfg_for_n(n, device=device, train_fast=False)

        for si, idx in enumerate(picks):
            parent = bassins[int(idx)]
            d_parent, valid_p, _ = polish_d(parent, n, cfg=cfg, device=device)
            d_edit, valid_e, _ = polish_d_guided(
                parent,
                n,
                model,
                lam=lam,
                guider_every=guider_every,
                cfg=cfg,
                device=device,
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
                "op": "guider_fire",
            }
            rows.append(row)
            if print_rows:
                dp = f"{d_parent:.6f}" if d_parent is not None else "FAIL"
                de = f"{d_edit:.6f}" if d_edit is not None else "FAIL"
                dd = f"{delta:+.3e}" if delta is not None else "n/a"
                print(f"| {n} | {si} | {dp} | {de} | {dd} | {valid_e} |", flush=True)

    finite = [r for r in rows if r.get("delta_d") is not None and r.get("valid_edit")]
    wall = time.perf_counter() - t0
    div = _diversity_from_rows(rows)
    return {
        "mode": "guider_hardened",
        "ckpt": str(ckpt),
        "ckpt_meta": {k: meta[k] for k in meta if k != "state_dict"},
        "all_dir": str(all_dir),
        "device": device,
        "lam": lam,
        "guider_every": guider_every,
        "n_list": ns,
        "seeds_per_n": seeds_per_n,
        "wall_s": wall,
        "n_trials": len(rows),
        "n_valid_edit": sum(1 for r in rows if r.get("valid_edit")),
        "n_valid_parent": sum(1 for r in rows if r.get("valid_parent")),
        "n_improved": sum(1 for r in finite if r["delta_d"] > 0),
        "mean_delta_d": float(np.mean([r["delta_d"] for r in finite])) if finite else None,
        "best_delta_d": float(max(r["delta_d"] for r in finite)) if finite else None,
        "diversity": div,
        "rows": rows,
    }


def _write_summary(summary: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    res = ROOT / "results" / out.name
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"summary valid_edit={summary['n_valid_edit']}/{summary['n_trials']} "
        f"improved={summary['n_improved']} mean_Δd={summary['mean_delta_d']} "
        f"best_Δd={summary['best_delta_d']} wall={summary['wall_s']:.1f}s",
        flush=True,
    )
    div = summary.get("diversity", {})
    print(
        f"diversity collapse_hits={div.get('collapse_hits', 0)} "
        f"ratio={div.get('collapse_ratio', 0.0):.2f} warn={div.get('warn_collapse', False)}",
        flush=True,
    )
    if div.get("warning"):
        print(f"WARNING: {div['warning']}", flush=True)
    print(f"wrote {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "guider_proto.pt")
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-list", default="50,100,200,400,600,800")
    p.add_argument("--seeds-per-n", type=int, default=2)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--guider-every", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "guider_eval.json")
    p.add_argument(
        "--sweep",
        default="",
        help="Comma-separated lam:every pairs, e.g. '0.02:1,0.05:2'.",
    )
    p.add_argument(
        "--sweep-out",
        type=Path,
        default=ROOT / "artifacts" / "guider_sweep.json",
    )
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

    if args.sweep:
        configs: list[tuple[float, int]] = []
        for tok in args.sweep.split(","):
            t = tok.strip()
            if not t:
                continue
            l_s, e_s = t.split(":")
            configs.append((float(l_s), int(e_s)))
        sweep_rows: list[dict] = []
        print("| λ | every | improved | mean Δd | best Δd | collapse_warn |", flush=True)
        print("|---:|---:|---:|---:|---:|:---:|", flush=True)
        for lam, every in configs:
            s = evaluate_config(
                ckpt=args.ckpt,
                all_dir=all_dir,
                ns=ns,
                seeds_per_n=args.seeds_per_n,
                lam=lam,
                guider_every=every,
                device=device,
                print_rows=False,
            )
            d = s["diversity"]
            sweep_rows.append(
                {
                    "lam": lam,
                    "guider_every": every,
                    "n_improved": s["n_improved"],
                    "mean_delta_d": s["mean_delta_d"],
                    "best_delta_d": s["best_delta_d"],
                    "warn_collapse": d["warn_collapse"],
                    "collapse_ratio": d["collapse_ratio"],
                }
            )
            print(
                f"| {lam:.3f} | {every} | {s['n_improved']} | {s['mean_delta_d']:+.3e} | "
                f"{s['best_delta_d']:+.3e} | {d['warn_collapse']} |",
                flush=True,
            )
        out = {
            "mode": "guider_sweep",
            "ckpt": str(args.ckpt),
            "all_dir": str(all_dir),
            "device": device,
            "n_list": ns,
            "seeds_per_n": args.seeds_per_n,
            "configs": sweep_rows,
        }
        args.sweep_out.parent.mkdir(parents=True, exist_ok=True)
        args.sweep_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        res = ROOT / "results" / args.sweep_out.name
        res.parent.mkdir(parents=True, exist_ok=True)
        res.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.sweep_out}", flush=True)
        # choose stable config: no collapse warning, highest mean then best
        good = [r for r in sweep_rows if not r["warn_collapse"]]
        pool = good if good else sweep_rows
        pick = sorted(
            pool,
            key=lambda r: (r["mean_delta_d"], r["best_delta_d"], r["n_improved"]),
            reverse=True,
        )[0]
        print(
            f"recommended λ={pick['lam']} every={pick['guider_every']} "
            f"(mean={pick['mean_delta_d']:+.3e}, best={pick['best_delta_d']:+.3e})",
            flush=True,
        )
        return

    summary = evaluate_config(
        ckpt=args.ckpt,
        all_dir=all_dir,
        ns=ns,
        seeds_per_n=args.seeds_per_n,
        lam=args.lam,
        guider_every=args.guider_every,
        device=device,
        print_rows=True,
    )
    _write_summary(summary, args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download Packomania cci archive, parse, re-polish baselines float64."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tqdm import tqdm

from packoml.data.normalize import list_cantrell_violations
from packoml.data.packomania import PackomaniaCache
from packoml.refiner.certify import certify_radius_f64, certify_radius_mpmath
from packoml.refiner.polish_f64 import polish_stage2


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch and polish Packomania baselines")
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "packomania")
    p.add_argument("--polish", action="store_true", help="Re-polish all records in float64")
    p.add_argument("--n-list", type=str, default="10,50,100,200", help="Comma N for spot check")
    p.add_argument("--mpmath-check", action="store_true")
    args = p.parse_args()

    cache = PackomaniaCache(args.cache)
    print("Downloading cci_coords.tar.gz ...")
    cache.ensure_coords_archive()
    cache.ensure_scalar_tables()
    ns = cache.list_available_n()
    print(f"Parsed coord files: {len(ns)}")
    radius_tab = cache.load_radius_table()
    baselines = {}
    out_dir = args.cache / "baselines_f64"
    out_dir.mkdir(parents=True, exist_ok=True)

    target = ns if args.polish else [int(x) for x in args.n_list.split(",") if x.strip()]
    for n in tqdm(target, desc="polish"):
        rec = cache.load_record(n)
        x, r = rec.x, rec.r
        if args.polish:
            x, r = polish_stage2(x, r)
        cert = certify_radius_f64(x, r)
        baselines[n] = float(cert["r_eff_coords"])
        np_path = out_dir / f"cci{n}_f64.npz"
        import numpy as np

        np.savez(np_path, x=x, r=r, r_cert=cert["r_eff_coords"])
        if args.mpmath_check and n in (10, 50, 100):
            r_mp = certify_radius_mpmath(x)
            print(f"N={n} mpmath r={r_mp:.15e}")

    meta = {"count": len(baselines), "path": str(out_dir)}
    if radius_tab:
        diffs = []
        for n, r_tab in radius_tab.items():
            if n in baselines:
                diffs.append(abs(baselines[n] - r_tab))
        if diffs:
            meta["max_abs_diff_radius_txt"] = max(diffs)
            print(f"max |r_f64 - radius.txt| = {meta['max_abs_diff_radius_txt']:.3e}")
    viol = list_cantrell_violations(baselines if len(baselines) > 100 else radius_tab)
    meta["cantrell_violations_sample"] = len(viol)
    cache.save_meta(meta)
    (args.cache / "baselines_index.json").write_text(json.dumps({str(k): v for k, v in baselines.items()}, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
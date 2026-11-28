# PackoML

GPU-oriented toolkit for **equal-circle packing in a circle** ([Packomania `cci`](https://www.packomania.com/cci/cci.html)):

- **Milestone 0** — Packomania downloader/parser, canonical unit-disk normalization, Cantrell bounds, exact `float64` + `mpmath` certification
- **Milestone 1** — Two-stage refiner: vectorized **FIRE 2.0** (`float32`) + **L-BFGS / SLP** polish (`float64`), dense (N≤300) and cell-list/Verlet (N up to 1000+ on 24 GB VRAM)
- **Milestone 2** — **PackoFlow-S** (~2.8M) O(2)×S_N-equivariant conditional Flow Matching with Vogel prior, OT coupling, and CFG

## Install

```bash
pip install -e ".[dev]"
```

## GPU quickstart (24 GB VRAM defaults)

```bash
# Cache Packomania coordinates + re-polish baselines (float64)
python scripts/fetch_packomania.py --cache data/packomania --polish --n-list 10,50,100,200

# Benchmark refiner (Stage 1 + 2) on N=200
python scripts/benchmark_refiner.py --n 200 --device cuda --batch 32

# Generate local optima with optimality-gap labels
python scripts/generate_optima.py --n-min 50 --n-max 200 --device cuda

# Train PackoFlow-S
python scripts/train.py --n 100 --steps 500 --batch 32 --device cuda

# Sample + refine + certify
python scripts/sample_and_refine.py --n 100 --device cuda --ckpt checkpoints/packoflow_s.pt
```

On CPU-only hosts, omit `--device cuda` (all scripts fall back automatically).

## Tests

```bash
pytest -q
pytest -q tests/test_smoke_e2e.py
```

## Layout

```
src/packoml/     core library
scripts/         CLI entry points
configs/         24 GB–calibrated YAML defaults
tests/           unit + e2e smoke tests
```

## Canonical geometry

Unit-disk points \(u_i = x_i/(1-r)\) with \(r = d_{\min}/(2+d_{\min})\). Certification uses all-pairs `float64`:

\[
r_{\mathrm{eff}} = \min\left(\tfrac{1}{2}\min_{i<j}\|x_i-x_j\|,\;\min_i(1-\|x_i\|)\right).
\]

## License

MIT
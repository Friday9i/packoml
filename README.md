# PackoML

GPU-oriented toolkit for **equal-circle packing in a circle** ([Packomania `cci`](https://www.packomania.com/cci/cci.html)):

- **Milestone 0** — Packomania downloader/parser, canonical unit-disk normalization, Cantrell bounds, exact `float64` + `mpmath` certification
- **Milestone 1** — Two-stage refiner: vectorized **FIRE 2.0** (`float32`) + **L-BFGS / SLP** polish (`float64`), dense (N≤300) and cell-list/Verlet (N up to 1000+ on 24 GB VRAM)
- **Milestone 2** — **PackoFlow-S** (~2.8M) O(2)×S_N-equivariant conditional Flow Matching with Vogel prior, OT coupling, and CFG
- **Milestone 3** — **PackoFlow-M** (~6.4M) for \(N=100\ldots1200\), concentric radial-ring pooling, per-node \(t_i\), and **Mode B** (OT-aligned partial flow + grain-boundary annealing + \(N\pm1\) surgery)
- **Milestone 4** — Expert Iteration loop: **MAP-Elites** replay buffer (O(2)×S_N fingerprint dedup, ~20% suboptimal CFG contrast), **UCB** bandit over \(N\) (Cantrell-violation priority in \([500,1000]\)), sample → refine → certify → retrain hook, Packomania-format export + optional `mpmath`

## Install

```bash
pip install -e ".[dev]"
```

## GPU quickstart (24 GB VRAM defaults)

```bash
# Cache Packomania coordinates + re-polish baselines (float64)
python scripts/fetch_packomania.py --cache data/packomania --polish --n-list 10,50,100,200,500,1000

# Benchmark refiner (Stage 1 + 2) on N=200 / large N
python scripts/benchmark_refiner.py --n 200 --device cuda --batch 32
python scripts/benchmark_refiner.py --n 1000 --device cuda --batch 8

# Generate local optima (vertical slice / large-N)
python scripts/generate_optima.py --n-min 50 --n-max 200 --device cuda
python scripts/generate_optima.py --profile medium --device cuda

# Train PackoFlow-S / PackoFlow-M
python scripts/train.py --profile small --n 100 --steps 500 --batch 32 --device cuda
python scripts/train.py --profile medium --config configs/model_medium.yaml --steps 20000 --device cuda

# Sample + refine + certify (Mode A / Mode B / surgery)
python scripts/sample_and_refine.py --n 100 --profile small --device cuda --mode scratch
python scripts/sample_and_refine.py --n 500 --profile medium --device cuda --mode partial --t-start 0.6
python scripts/sample_and_refine.py --n 500 --profile medium --device cuda --mode surgery --neighbor-delta 1

# Mode B vs multi-start / random perturbation benchmark
python scripts/benchmark_mode_b.py --device cuda --profile medium --n-list 300,500,800,1000 --batch 4 --surgery \
    --ckpt checkpoints/packoflow_m.pt --out artifacts/mode_b_benchmark.json

# Jalon 4 — discovery / self-improvement (smoke on CPU)
python scripts/run_discovery.py --smoke

# Future full hunt (GPU): Cantrell-priority N in [500,1000], longer campaign
python scripts/run_discovery.py --preset campaign --ckpt checkpoints/packoflow_m.pt --device cuda
```

On CPU-only hosts, omit `--device cuda` (all scripts fall back automatically). CPU Mode B benchmark uses proxy \(N\in\{80,120,160\}\).

### Memory targets (24 GB GPU)

| Regime | Neighbor mode | Train batch (PackoFlow-M) | Target VRAM |
| --- | --- | --- | --- |
| \(N\le300\) | dense | 16–32 | < 16 GB train |
| \(N=300\ldots1000+\) | cell-list + Verlet | 4–8 | < 16 GB train / < 8 GB infer |

## Tests

```bash
pytest -q
pytest -q tests/test_mode_b.py tests/test_packoflow_m.py
pytest -q tests/test_smoke_e2e.py
pytest -q tests/test_replay_buffer.py tests/test_discovery_smoke.py
```

## Layout

```
src/packoml/     core library (incl. loop/: replay_buffer, expert_iter)
scripts/         CLI entry points (train, sample, run_discovery, Mode B benchmark)
configs/         YAML (model_small / model_medium / self_improve)
tests/           unit + e2e smoke tests
```

## Canonical geometry

Unit-disk points \(u_i = x_i/(1-r)\) with \(r = d_{\min}/(2+d_{\min})\). Certification uses all-pairs `float64`:

\[
r_{\mathrm{eff}} = \min\left(\tfrac{1}{2}\min_{i<j}\|x_i-x_j\|,\;\min_i(1-\|x_i\|)\right).
\]

## License

MIT

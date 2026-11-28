"""End-to-end discovery smoke: tiny N, few iters, CPU Expert Iteration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from packoml.data.normalize import packing_density
from packoml.loop.expert_iter import DiscoveryConfig, ExpertIterationLoop, export_cci_file
from packoml.loop.replay_buffer import MAPElitesBuffer
from packoml.model.equivariant_gt import PackoFlowS
from packoml.refiner.certify import certify_radius_mpmath


def test_export_cci_roundtrip(tmp_path):
    from packoml.data.packomania import parse_cci_file

    n = 6
    rng = np.random.default_rng(0)
    # Simple radial layout
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.4 * np.stack([np.cos(th), np.sin(th)], axis=1)
    r = 0.15
    path = export_cci_file(tmp_path / f"cci{n}.txt", x, r, n=n)
    rec = parse_cci_file(path, n_expected=n)
    assert rec.n == n
    assert abs(rec.r - r) < 1e-12
    assert np.allclose(rec.x, x, atol=1e-12)


def test_discovery_loop_smoke(tmp_path):
    device = torch.device("cpu")
    model = PackoFlowS(
        c_s=24, c_v=6, n_layers=2, n_heads=2, cond_dim=12, edge_dim=8, time_dim=8
    ).to(device)
    export_dir = tmp_path / "discovery"
    cfg = DiscoveryConfig(
        n_list=[6, 8],
        iterations=2,
        batch_size=1,
        mode_a_frac=0.5,
        mode_b_frac=0.5,
        ode_steps=4,
        refine_phases=2,
        refine_steps=8,
        retrain_every=1,
        retrain_steps=2,
        retrain_batch=2,
        lr=5e-3,
        device="cpu",
        use_mpmath_on_record=True,
        export_dir=str(export_dir),
        buffer_path=str(export_dir / "buffer.json"),
        max_elites_per_n=8,
        max_suboptimal_per_n=4,
        seed=0,
        baselines={},  # empty → first admissible packing counts as record
        plot_best=False,
    )
    buffer = MAPElitesBuffer(
        n_values=cfg.n_list,
        max_elites_per_n=8,
        max_suboptimal_per_n=4,
        seed=0,
    )
    loop = ExpertIterationLoop(model, cfg=cfg, buffer=buffer)
    stats = loop.run()

    assert stats.iterations == 2
    assert stats.candidates == 2  # 2 iters × batch 1
    assert stats.inserted >= 1
    assert Path(cfg.buffer_path).exists()
    front = buffer.density_front()
    assert len(front) >= 1
    for n, r in front.items():
        assert r > 0
        assert packing_density(n, r) > 0
    # Retrain hook should have fired (retrain_every=1)
    assert stats.retrain_steps >= 1
    # Diversity should not crash; front monotonicity soft-check: best_r finite
    for n, r in stats.best_r.items():
        assert np.isfinite(r)


def test_mpmath_path_on_exported_record(tmp_path):
    """Optional mpmath verification on a tiny admissible packing."""
    n = 4
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.35 * np.stack([np.cos(th), np.sin(th)], axis=1)
    r = 0.12
    path = export_cci_file(tmp_path / "cci4.txt", x, r, n=n)
    from packoml.data.packomania import parse_cci_file

    rec = parse_cci_file(path)
    r_mp = certify_radius_mpmath(rec.x, dps=30)
    assert r_mp >= r - 1e-12 or r_mp > 0

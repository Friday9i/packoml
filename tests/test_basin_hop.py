"""Smoke tests for MAP-Elites + basin-hop explorer."""

from __future__ import annotations

import numpy as np

from packoml.basin_hop import behavior_descriptor, build_map_elites, _kick


def test_behavior_and_kick():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 2)) * 0.3
    beh = behavior_descriptor(x)
    assert 0.0 <= beh[0] <= 1.0 + 1e-6
    assert beh[1] >= 0.0
    y = _kick(x, rng, frac=0.1, sigma_scale=0.1)
    assert y.shape == x.shape
    assert np.max(np.linalg.norm(y, axis=1)) <= 0.991


def test_map_elites_seeds_cpu():
    rng = np.random.default_rng(1)
    n, k = 16, 6
    bassins = rng.normal(size=(k, n, 2)) * 0.28
    d_arr = np.linspace(0.1, 0.2, k)
    arch = build_map_elites(bassins, d_arr, n, device="cpu", max_seed=4, grid=4)
    assert len(arch) >= 1

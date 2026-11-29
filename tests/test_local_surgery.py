"""Smoke tests for local surgery enumeration + proxy."""

from __future__ import annotations

import numpy as np

from packoml.local_surgery import enumerate_local_surgery, proxy_d


def test_enumerate_local_keeps_n_and_moves_near_hole():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 2)) * 0.35
    x = x / max(float(np.max(np.linalg.norm(x, axis=1))), 1e-6) * 0.85
    cands = enumerate_local_surgery(x, top_rattlers=2, voids_per_drop=2, local_factor=2.5)
    assert len(cands) >= 1
    for c in cands:
        assert c.n == 30
        assert c.x.shape == (30, 2)
        drop = int(c.meta["drop"])
        hole = np.asarray(c.meta["hole"])
        site = np.asarray(c.meta["site"])
        assert float(np.linalg.norm(site - hole)) <= c.meta["local_r"] + 1e-9
        assert drop >= 0


def test_proxy_d_finite_cpu():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 2)) * 0.3
    d = proxy_d(x, 16, device="cpu")
    assert d is None or (np.isfinite(d) and d > 0)

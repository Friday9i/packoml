"""Unit tests for discrete edit candidate enumeration (no GPU polish)."""

from __future__ import annotations

import numpy as np

from packoml.discrete_edit import (
    enumerate_candidates,
    iter_flip_candidates,
    iter_local_swap_candidates,
    iter_rattler_remove_candidates,
    iter_relocate_candidates,
    iter_void_insert_candidates,
)


def _ring(n: int, rad: float = 0.7, jitter: float = 0.02, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    x += rng.normal(0, jitter, size=x.shape)
    # add a few interior points if n large enough
    if n >= 20:
        m = n // 5
        ri = rng.uniform(0.05, 0.35, size=m)
        ai = rng.uniform(0, 2 * np.pi, size=m)
        interior = np.stack([ri * np.cos(ai), ri * np.sin(ai)], axis=1)
        x = np.vstack([x[: n - m], interior])
    return x


def test_flip_candidates_same_n():
    x = _ring(30, seed=1)
    cands = list(iter_flip_candidates(x, top_k=5))
    assert len(cands) >= 1
    for c in cands:
        assert c.n == 30
        assert c.x.shape == (30, 2)
        assert c.op.startswith("flip")


def test_void_insert_and_remove_change_n():
    x = _ring(25, seed=2)
    ins = list(iter_void_insert_candidates(x, top_k=2))
    assert len(ins) >= 1
    assert all(c.n == 26 for c in ins)
    rem = list(iter_rattler_remove_candidates(x, top_k=2))
    assert len(rem) >= 1
    assert all(c.n == 24 for c in rem)


def test_relocate_and_swap_same_n():
    x = _ring(28, seed=3)
    rel = list(iter_relocate_candidates(x, top_k=3))
    assert len(rel) >= 1
    assert all(c.n == 28 and c.x.shape[0] == 28 for c in rel)
    swaps = list(iter_local_swap_candidates(x, top_k=3))
    # swaps may be empty on near-perfect rings; tolerate
    for c in swaps:
        assert c.n == 28


def test_enumerate_orders_same_n_first():
    x = _ring(24, seed=4)
    cands = enumerate_candidates(x, top_flip=3, top_swap=2, top_relocate=2, top_void=2, top_remove=2)
    assert len(cands) >= 3
    # first same-N then N±1
    saw_npm1 = False
    for c in cands:
        if c.n != 24:
            saw_npm1 = True
        elif saw_npm1:
            raise AssertionError("same-N candidate after N±1")


def test_edit_rms_and_min_filter():
    from packoml.discrete_edit import edit_rms, pick_best_after_polish

    x = _ring(20, seed=5)
    y = x.copy()
    y[0] = y[0] + 0.05
    assert edit_rms(x, y) > 1e-3
    assert edit_rms(x, x) < 1e-12

    def fake_polish(z, n):
        return float(np.linalg.norm(z)), True, z

    from packoml.discrete_edit import DiscreteCandidate

    near = DiscreteCandidate("local_swap", x.copy(), 20, 10.0, {})
    far = DiscreteCandidate("flip_delaunay", y, 20, 1.0, {})
    best, d, valid, _, rms = pick_best_after_polish(
        x, 20, [near, far], fake_polish, max_try=2, min_edit_rms=1e-3
    )
    assert best is far
    assert rms is not None and rms > 1e-3

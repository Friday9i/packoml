"""Unit tests: MAP-Elites insert/dedup, CFG suboptimal mix, UCB bandit."""

from __future__ import annotations

import numpy as np

from packoml.data.coupling import vogel_spiral
from packoml.data.normalize import cantrell_inverse_radius, coords_from_unit_disk
from packoml.loop.replay_buffer import (
    MAPElitesBuffer,
    UCBBandit,
    fingerprint_distance,
    structural_fingerprint,
)


def _packing(n: int, jitter: float, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    u = vogel_spiral(n, jitter=jitter, rng=rng)
    r = cantrell_inverse_radius(n) * (0.85 + 0.1 * rng.random())
    x, r = coords_from_unit_disk(u, r)
    return x, r


def test_fingerprint_o2_invariant():
    x, r = _packing(12, 0.05, seed=0)
    fp0 = structural_fingerprint(x, r)
    # Rotate 90°
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    x_rot = x @ rot.T
    fp1 = structural_fingerprint(x_rot, r)
    assert fingerprint_distance(fp0, fp1) < 1e-9
    # Permute circles
    perm = np.random.default_rng(1).permutation(x.shape[0])
    fp2 = structural_fingerprint(x[perm], r)
    assert fingerprint_distance(fp0, fp2) < 1e-9


def test_dedup_rejects_rotated_clone():
    buf = MAPElitesBuffer(n_values=[10], max_elites_per_n=8, dedup_threshold=0.05, seed=0)
    x, r = _packing(10, 0.02, seed=2)
    s1 = buf.insert(10, x, r, source="a")
    assert s1 in ("elite_new", "elite_replace", "dup_better", "suboptimal")
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    s2 = buf.insert(10, x @ rot.T, r, source="clone")
    assert s2 == "rejected"
    assert len(buf.archives[10].elites) == 1


def test_suboptimal_pool_and_training_mix():
    buf = MAPElitesBuffer(
        n_values=[8],
        max_elites_per_n=4,
        max_suboptimal_per_n=8,
        suboptimal_frac=0.25,
        seed=1,
    )
    # Insert strong then weak packings
    for i in range(6):
        x, r = _packing(8, 0.05 + 0.02 * i, seed=10 + i)
        # Scale r down for later ones to force suboptimal path
        if i >= 3:
            r = r * 0.7
            buf.insert(8, x, r, force_suboptimal=True)
        else:
            buf.insert(8, x, r)
    arch = buf.archives[8]
    assert len(arch.elites) >= 1
    assert len(arch.suboptimal) >= 1
    mix = buf.sample_batch(20, n=8)
    assert len(mix) == 20
    n_sub = sum(1 for e in mix if not e.elite)
    # Roughly ~25% suboptimal (allow slack from sampling)
    assert 1 <= n_sub <= 12


def test_ucb_prioritizes_cantrell_range():
    n_values = [50, 100, 200, 500, 750, 1000]
    bandit = UCBBandit(
        n_values,
        cantrell_bonus=5.0,
        violation_range=(500, 1000),
        known_violations=[500, 750, 1000],
        c=0.1,
        seed=0,
    )
    # Pull each once so UCB engages
    for n in n_values:
        bandit.update(n, reward=0.1, r=0.01)
    # Drain more pulls; priority N should dominate
    counts = {n: 0 for n in n_values}
    for _ in range(60):
        n = bandit.select()
        counts[n] += 1
        # Slightly better reward for non-priority to ensure bonus matters
        reward = 1.0 if n < 500 else 0.5
        bandit.update(n, reward=reward, r=0.02)
    pri = counts[500] + counts[750] + counts[1000]
    non = counts[50] + counts[100] + counts[200]
    assert pri > non


def test_buffer_save_load(tmp_path):
    buf = MAPElitesBuffer(n_values=[10, 12], seed=0)
    x, r = _packing(10, 0.03, seed=5)
    buf.insert(10, x, r)
    path = tmp_path / "buf.json"
    buf.save(path)
    buf2 = MAPElitesBuffer.load(path)
    assert buf2.best_entry(10) is not None
    assert abs(buf2.best_entry(10).r - r) < 1e-15
